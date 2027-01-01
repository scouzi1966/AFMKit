import Foundation
import os
import Hub
import MLX
import MLXNN
import MLXLLM
@preconcurrency import MLXLMCommon
import Tokenizers

/// Request-local token matches. The index contains only confirmed positions.
/// Cap search work on repeated runs, including pathological uniform prompts.
struct V41Lookup {
    private var ids = [Int]()
    private var positions = [Int: [Int]]()
    private let deep: Bool

    init(deep: Bool = false) { self.deep = deep }

    // A common punctuation token can occur thousands of times in a long
    // document. Index the final three 17-bit IDs together so unrelated
    // occurrences cannot evict a useful early match from our search.
    private var key: Int? {
        guard deep else { return ids.last }
        let n = ids.count
        guard n >= 5 else { return nil }
        return (ids[n - 3] << 34) | (ids[n - 2] << 17) | ids[n - 1]
    }

    mutating func append(_ tokens: [Int]) {
        for token in tokens {
            ids.append(token)
            if let key { positions[key, default: []].append(ids.count - 1) }
        }
    }

    func continuation(limit: Int) -> [Int] {
        guard limit > 0, let key, let matches = positions[key] else { return [] }
        var best = 4
        var next = ids.count
        let candidates = matches.dropLast()
        let budget = deep ? 256 : 64
        let recent = candidates.suffix(budget)
        let early = candidates.dropLast(recent.count).prefix(deep ? 64 : 0)
        for i in 0..<(recent.count + early.count) {
            let end = i < recent.count ? recent[recent.endIndex - 1 - i] : early[i - recent.count]
            let cap = min(48, end + 1)
            if cap <= best { continue }
            var length = 1
            while length < cap && ids[end - length] == ids[ids.count - 1 - length] {
                length += 1
            }
            if length > best {
                best = length
                next = end + 1
                if best == 48 { break }
            }
        }
        // Spend a wide verifier pass only after a sustained exact match.
        let budgeted = deep && best < 32 ? min(15, limit) : limit
        let count = min(limit, ids.count - next, best < 9 ? 5 : budgeted)
        return Array(ids[next..<(next + count)])
    }
}

/// Collect counts only after verifier rollback, so abandoned tail proposals are
/// never counted as accepted. No prompt, token, or output data is logged.
struct V41DraftMetrics {
    private(set) var rounds = 0
    private(set) var accepted = 0
    private(set) var proposed = 0
    private(set) var copies = 0
    private(set) var copied = 0
    private var start: UInt64 = 0
    private var copying = false
    private var draftTime = 0.0
    private var roundTime = 0.0
    private var probabilities = [Float]()
    private var triedByChance = [Int](repeating: 0, count: 10)
    private var keptByChance = [Int](repeating: 0, count: 10)
    private var droppedByChance = [Int](repeating: 0, count: 10)

    mutating func begin(copying: Bool) {
        self.copying = copying
        probabilities.removeAll(keepingCapacity: true)
        start = DispatchTime.now().uptimeNanoseconds
    }

    mutating func confidence(_ values: [Float]) {
        probabilities = values
    }

    mutating func drafted() {
        draftTime += Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
    }

    mutating func record(blockSize: Int, consumed: Int) {
        roundTime += Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
        rounds += 1
        accepted += consumed - 1
        proposed += blockSize - 1
        if copying {
            copies += 1
            copied += consumed - 1
        } else {
            var chance: Float = 1
            for (i, probability) in probabilities.enumerated() {
                guard (0...1).contains(probability) else { break }
                chance *= probability
                let bin = min(9, Int(chance * 10))
                if i + 1 >= blockSize {
                    droppedByChance[bin] += 1
                } else {
                    triedByChance[bin] += 1
                    if i + 1 < consumed { keptByChance[bin] += 1 }
                }
            }
        }
        if rounds.isMultiple(of: 32) {
            print("DSpark rounds=\(rounds) accepted=\(accepted) attempted=\(proposed) " +
                  "copies=\(copies) copied=\(copied) draftMS=\(draftTime / Double(rounds)) " +
                  "roundMS=\(roundTime / Double(rounds))")
        }
        if rounds.isMultiple(of: 128) {
            print("DSpark cumulative confidence deciles kept=\(keptByChance) " +
                  "tried=\(triedByChance) dropped=\(droppedByChance)")
        }
    }
}

/// Diagnostic fences are expensive. Capture a single warmup request per
/// process, ignoring tiny startup probes. All other requests leave this nil.
final class V41WarmupProfile {
    private static let available = OSAllocatedUnfairLock(initialState:
        ProcessInfo.processInfo.environment["AFM_V41_PROFILE"] == "1")

    static func claim(count: Int) -> V41WarmupProfile? {
        guard count >= 1024 else { return nil }
        let granted = available.withLock { enabled in
            defer { enabled = false }
            return enabled
        }
        return granted ? V41WarmupProfile() : nil
    }

    private var start = DispatchTime.now().uptimeNanoseconds
    private var totals = [String: Double]()
    private var decodes = 0

    func begin(decode: Bool) -> V41WarmupProfile? {
        if decode {
            guard decodes < 5 else { return nil }
            decodes += 1
        }
        totals.removeAll(keepingCapacity: true)
        start = DispatchTime.now().uptimeNanoseconds
        return self
    }

    func mark(_ phase: String, layer: Int, _ values: MLXArray...) {
        MLX.eval(values)
        let now = DispatchTime.now().uptimeNanoseconds
        let group = layer < 20 ? "encoder" : "decoder"
        totals[group + "." + phase, default: 0] += Double(now - start) * 1e-6
        start = now
    }

    func finish(rows: Int, offset: Int) {
        let fields = totals.keys.sorted().map { "\($0)=\(String(format: "%.2f", totals[$0] ?? 0))" }
        print("V41 warmup ms rows=\(rows) offset=\(offset) decode=\(decodes) " + fields.joined(separator: " "))
    }
}

/// One CED cache per request. Generic radix snapshots cannot serialize Engram
/// history and cross-layer indices. Batches retain a separate cache per request.
final class V41Sequence: ArraysCache {
    let attention = V41AttentionCache()
    var history = [Int]()
    var lookup: V41Lookup
    var hidden: MLXArray?
    var draftWindows = [Int: MLXArray]()
    var block = [Int]()
    var verified: MLXArray?
    var consumed = 0
    var metrics: V41DraftMetrics?
    var warmupProfile: V41WarmupProfile?

    let allowsDraft: Bool
    var draftRandom: MLXRandom.RandomState?
    var distributions = [MLXArray]()
    private static let blockSampling = ProcessInfo.processInfo.environment["AFM_V41_BLOCK"] == "1"

    func prepareSampling(_ logits: MLXArray, enabled: Bool = V41Sequence.blockSampling) -> MLXArray {
        let length = block.count - 1
        guard enabled, length >= 2, distributions.count >= length else { return logits }
        // The final row predicts the unproposed bonus token. Leave it intact.
        let p = softmax(logits[0, ..<length], axis: -1)
        let q = concatenated(Array(distributions.prefix(length)), axis: 0)
        let adjusted = V41BlockVerification.apply(
            target: p, draft: q, tokens: Array(block.dropFirst()))
        distributions.removeAll(keepingCapacity: true)
        return concatenated([adjusted.expandedDimensions(axis: 0), logits[0..., length...]], axis: 1)
    }
    var failure: Error?
    var cancelled: (@Sendable () -> Bool)?

    func commitVerifiedPrefix() {
        guard verified != nil else { return }
        attention.finishVerification(discard: block.count - consumed)
        metrics?.record(blockSize: block.count, consumed: consumed)
        hidden = hidden.map { $0[..<consumed] }
        verified = nil
        distributions.removeAll(keepingCapacity: true)
    }

    // Only arm this for the ordinary categorical sampler. Grammar constraints,
    // filtered sampling and logprob requests always receive raw target logits.
    func configureDraftSampling(_ parameters: GenerateParameters) {
        draftRandom = nil
        guard allowsDraft, ProcessInfo.processInfo.environment["AFM_V41_RESIDUAL"] != "0",
              parameters.temperature == 1, parameters.topP == 1,
              !parameters.computeLogprobs, parameters.processor() == nil else { return }
        if let seed = parameters.seed {
            draftRandom = MLXRandom.RandomState(seed: seed &+ 0x9e3779b97f4a7c15)
        } else {
            draftRandom = MLXRandom.RandomState()
        }
    }

    // For a proposal j from q, accept with probability min(1, p[j]/q[j]).
    // Otherwise draw from the normalized positive part of p-q. Combining
    // both outcomes into a single categorical draw keeps the marginal p.
    static func conditional(target p: MLXArray, proposal q: MLXArray, token: Int) -> MLXArray {
        let accept = minimum(1, p[.ellipsis, token] / maximum(q[.ellipsis, token], Float.leastNormalMagnitude))
        let remainder = maximum(p - q, 0)
        let total = remainder.sum(axis: -1, keepDims: true)
        let fallback = remainder / maximum(total, Float.leastNormalMagnitude)
        let point = (arange(p.dim(-1)) .== token).asType(.float32)
        return which(total .> 0, point * accept + fallback * (1 - accept), point)
    }

    func row(_ logits: MLXArray, at index: Int) -> MLXArray {
        let raw = logits[0..., index..<(index + 1)]
        guard index < distributions.count, index + 1 < block.count else { return raw }
        let p = softmax(raw, axis: -1)
        let distribution = Self.conditional(target: p, proposal: distributions[index], token: block[index + 1])
        return log(distribution)
    }

    init(allowsDraft: Bool = false) {
        self.allowsDraft = allowsDraft
        lookup = V41Lookup(deep: allowsDraft && ProcessInfo.processInfo.environment["AFM_V41_DEEP_LOOKUP"] == "1")
        if allowsDraft && ProcessInfo.processInfo.environment["AFM_V41_STATS"] == "1" {
            metrics = V41DraftMetrics()
        }
        super.init(size: 1)
    }
}

/// One SIMD group adds a Markov correction to a vocabulary logit. With
/// group > 1 the draft alone keeps one candidate per contiguous bucket.
/// Sampling then expands q onto the full vocabulary before verification.
enum V41Markov {
    private static let score = MLXFast.metalKernel(name: "afm_v41_markov",
        inputNames: ["embed", "markov", "base"], outputNames: ["scores", "ids"],
        source: """
            uint t = thread_position_in_grid.x;
            uint k = t >> 5;
            uint lane = t & 31u;
            uint id = k;
            if (Group > 1) {
                uint candidate = k * Group + lane;
                float value = lane < Group ? base[candidate] : -INFINITY;
                float peak = simd_max(value);
                uint best = simd_min(value == peak ? lane : 32u);
                id = k * Group + min(best, uint(Group - 1));
            }
            auto v = reinterpret_cast<const device bfloat4*>(embed);
            auto w = reinterpret_cast<const device bfloat4*>(markov) + id * 64;
            float sum = dot(float4(w[lane]), float4(v[lane]))
                      + dot(float4(w[lane+32]), float4(v[lane+32]));
            float bias = simd_sum(sum);
            if (lane == 0) {
                scores[k] = base[id] + float(bfloat(bias));
                ids[k] = id;
            }
            """)
    static func project(_ embed: MLXArray, weight: MLXArray, base: MLXArray,
                        group: Int) -> (MLXArray, MLXArray) {
        precondition([1, 2, 4, 8, 16, 32].contains(group))
        precondition(embed.size == 256 && embed.dtype == .bfloat16)
        precondition(weight.shape == [base.size, 256] && weight.dtype == .bfloat16)
        precondition(base.dtype == .float32 && base.size.isMultiple(of: group))
        let rows = weight.dim(0) / group
        let output = score([embed, weight, base], template: [("Group", group)],
            grid: (rows * 32, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, rows], [1, rows]], outputDTypes: [.float32, .int32],
            cacheConfiguration: true)
        return (output[0], output[1])
    }
}

/// Text backbone of the official DeepSeek V4.1 Flash checkpoint. All state
/// that advances during generation belongs to V41Sequence, never to the model.
final class DeepseekV41Model: Module, LanguageModel {
    /// The draft may use a smaller projection. The target always evaluates
    /// the original BF16 head, including every prompt-lookup proposal.
    struct DraftHead {
        let codes: MLXArray
        let scales: MLXArray
        let biases: MLXArray?

        init(weight: MLXArray) {
            let packed = MLX.quantized(weight, groupSize: 64, bits: 8, mode: .affine)
            codes = packed.wq
            scales = packed.scales
            biases = packed.biases
            MLX.eval([codes, scales] + [biases].compactMap { $0 })
        }

        func callAsFunction(_ norm: MLXArray) -> MLXArray {
            quantizedMM(norm, codes, scales: scales, biases: biases, groupSize: 64, bits: 8)
                .expandedDimensions(axis: 0).asType(.float32)
        }
    }

    private static let skipBoundary = ProcessInfo.processInfo.environment["AFM_V41_KV_EDGE"] == "1"
    private static let fuseResidual = ProcessInfo.processInfo.environment["AFM_V41_FUSED_RESIDUAL"] == "1"
    private static let submitEach = ProcessInfo.processInfo.environment["AFM_V41_SUBMIT_EACH"] == "1"
    private static let parallelProposals = ProcessInfo.processInfo.environment["AFM_V41_PARALLEL_DRAFT"] == "1"
    let batchDraft = ProcessInfo.processInfo.environment["AFM_V41_BATCH_DRAFT"] == "1"
    let markovGroup: Int
    let draftHead: DraftHead?
    let tiledHead: V41TiledHead?
    let preNormConfidence: Bool
    let copyLimit: Int
    let confidenceFloor: Float
    let useLookup: Bool
    let draftDepth: Int
    let weights: V41Weights
    let engram: V41Engram
    static let widePrefill = V41AttentionMath.directPrefill &&
        ProcessInfo.processInfo.environment["AFM_V41_WIDE_PREFILL"] == "1"
    let boundedPrefill = ProcessInfo.processInfo.environment["AFM_V41_CED_PREFILL"] == "1"
    static let contextLimit = 32768
    static let width = 5120
    static let epsilon: Float = 1e-20
    let identity = MLXArray([Float(1), 0, 0, 0])
    let normWeight = MLXArray.ones([4 * width], dtype: .float32)

    static func recognizes(_ directory: URL) -> Bool {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return (raw["model_type"] as? String)?.lowercased() == "deepseek_v41"
    }

    static func load(directory: URL, configuration: ModelConfiguration) async throws -> ModelContainer {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let config = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw MLXServiceError.loadFailed("Invalid DeepSeek V4.1 configuration")
        }
        let layout = try AFMDeepseekV41Layout.flashConfiguration(config)
        let depth = Int(ProcessInfo.processInfo.environment["AFM_V41_DSPARK"] ?? "0") ?? -1
        guard (0...5).contains(depth) else {
            throw MLXServiceError.loadFailed("AFM_V41_DSPARK expects a draft depth of 0 through 5")
        }
        if depth > 0 && !AFMDeepseekV41Layout.supportsDSpark(config) {
            throw MLXServiceError.loadFailed("Unsupported DeepSeek V4.1 DSpark configuration")
        }
        let env = ProcessInfo.processInfo.environment
        var requiredGiB = depth > 0 ? 302 : 290
        if env["AFM_V41_TILE_DENSE"] == "1" { requiredGiB += 8 }
        if env["AFM_V41_TILE_HEAD"] == "1" { requiredGiB += 2 }
        if Self.widePrefill, env["AFM_V41_CED_PREFILL"] == "1" { requiredGiB += 24 }
        guard GPU.deviceInfo().maxRecommendedWorkingSetSize >= requiredGiB * 1024 * 1024 * 1024 else {
            throw MLXServiceError.loadFailed("The official DeepSeek V4.1 Flash text weights need about 280 GiB of Metal memory plus workspace.")
        }
        var configuration = configuration
        configuration.eosTokenIds = [1]
        let processor = try await V41TextProcessor(configuration: configuration)
        let weights = try V41Weights(directory: directory, layout: layout, draft: depth > 0)
        let engram = try V41Engram(directory: directory, weights: weights)
        let model = DeepseekV41Model(weights: weights, engram: engram, draftDepth: depth)
        return ModelContainer(context: ModelContext(
            configuration: configuration, model: model, processor: processor, tokenizer: processor.tokenizer))
    }

    private init(weights: V41Weights, engram: V41Engram, draftDepth: Int) {
        let env = ProcessInfo.processInfo.environment
        let group = Int(env["AFM_V41_MARKOV"] ?? "") ?? 0
        self.markovGroup = [1, 2, 4, 8, 16, 32].contains(group) ? group : 0
        self.tiledHead = env["AFM_V41_TILE_HEAD"] == "1"
            ? V41TiledHead(weight: weights["head.weight"]) : nil
        self.draftHead = draftDepth > 0 && env["AFM_V41_DRAFT_Q8"] == "1"
            ? DraftHead(weight: weights["head.weight"]) : nil
        self.preNormConfidence = env["AFM_V41_DRAFT_PRENORM"] == "1"
        // A complete verification block, including its anchor, must fit
        // the 128-row target activation window retained for the drafter.
        self.copyLimit = max(1, min(127, Int(env["AFM_V41_COPY_LIMIT"] ?? "") ?? 31))
        let floor = Float(env["AFM_V41_CONFIDENCE"] ?? "") ?? 0.18
        self.confidenceFloor = (0...1).contains(floor) ? floor : 0.18
        self.draftDepth = draftDepth
        self.useLookup = draftDepth > 0 && env["AFM_V41_LOOKUP"] != "0"
        self.weights = weights
        self.engram = engram
        super.init()
        for layer in 0..<(draftDepth > 0 ? 43 : 40) {
            let yarn = layer < 40 && weights.layout.layers[layer].compressionRatio != 0
            decodeInput.append(MLX.compile { [unowned self] (v: [MLXArray]) -> [MLXArray] in
                let input = self.attentionInput(v[0], pre: v[1], layer: layer)
                let mix = self.mix(v[0], prefix: V41Weights.root(layer) + "hc_attn")
                let qkv = V41Projections.project(input, layer: layer, position: v[2],
                    frequencies: yarn ? v[3] : nil, weights: self.weights)
                return [input, mix.pre, mix.post, mix.comb, qkv.latent, qkv.query, qkv.kv]
            })
            decodeFFN.append(MLX.compile { [unowned self] (v: [MLXArray]) -> [MLXArray] in
                let attention = V41Projections.output(v[1], layer: layer, position: v[5],
                    frequencies: yarn ? v[6] : nil, weights: self.weights)
                let (output, pre) = self.feedForward(
                    layer: layer, streams: v[0], attention: attention, mix: (v[2], v[3], v[4]))
                return [output, pre]
            })
        }
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [V41Sequence(allowsDraft: draftDepth > 0)]
    }
    var consumesHostTokenIDs: Bool { true }

    struct PrefillChunk {
        let range: Range<Int>
        let encoderOnly: Bool
        var skipDecoderRows = 0
    }

    /// Bounded replay is opt-in. The decoder starts with empty local windows
    /// and the complete global bank. Never discard an existing decoder window.
    static func prefillChunks(
        count: Int, offset: Int, step: Int?, bounded: Bool, retained: Int = 128,
        joinTail: Bool = false, wide: Bool = false
    ) -> [PrefillChunk] {
        let split = bounded && offset == 0 ? max(0, count - retained) : 0
        // Wider chunks amortize partial tiles across more routed tokens.
        // Only use them with direct indexed attention, which avoids expanding
        // a [chunk,512,512] FP32 key tensor for each selection.
        // Use the standard schedule until there is at least one
        // full wide tile. This also bounds the short prompt working set.
        let cap = wide && retained == 128 && count >= 8192 ? 8192 : 4096
        let limit = max(1, min(step ?? 512, split > 0 ? cap : 512))
        var chunks = [PrefillChunk]()
        var start = 0
        while start < count {
            let stepSize = start >= split && retained > 128 ? min(512, limit) : limit
            let end = min(start + stepSize, start < split ? split : count)
            chunks.append(PrefillChunk(range: start..<end, encoderOnly: start < split))
            start = end
        }
        // Encoder layers are evaluated for every token. Avoid an additional
        // small pass over their expert banks when the decoder tail already
        // fits in the last prompt chunk. Keep the requested step as a hard cap.
        if joinTail && retained == 128 && split > 0 && chunks.count >= 2,
           chunks[chunks.count - 2].encoderOnly, !chunks[chunks.count - 1].encoderOnly {
            let start = chunks[chunks.count - 2].range.lowerBound
            if count - start <= limit {
                chunks.removeLast(2)
                chunks.append(PrefillChunk(range: start..<count, encoderOnly: false,
                                           skipDecoderRows: split - start))
            }
        }
        return chunks
    }

    /// Keep prompt chunks, draft verification and speculative runs on the
    /// original submission cadence. Only the ordinary single-token path opts in.
    static func submitEveryDecodeLayer(
        enabled: Bool, count: Int, logits: Bool, verify: Bool, draftDepth: Int
    ) -> Bool {
        enabled && count == 1 && logits && !verify && draftDepth == 0
    }

    // Keep the original encoder chunk boundaries. The draft head needs
    // intermediate hidden states that a pruned decoder may not produce.
    static func useAlignedCone(enabled: Bool, offset: Int, bounded: Bool, draftDepth: Int) -> Bool {
        enabled && offset == 0 && !bounded && draftDepth == 0
    }

    // Layer 20 must compress even a chunk with no local decoder work. The
    // last consuming layer only publishes a window unless logits are needed.
    static func groupFrontier(layer: Int, ends: [Int], logits: Bool) -> Int {
        if layer < 20 { return 0 }
        return ends.indices.first { ends[$0] > layer + 1 || (logits && $0 == ends.count - 1) }
            ?? ends.count
    }

    // Run complete chunks layer by layer. Attention publishes windows in
    // token order. Only the suffix that still needs FFN output shares an
    // expert plan. Incomplete chunks stay on the ordinary forward path.
    private func forwardGroup(
        _ ids: [Int], ends: [Int], sequence: V41Sequence, logits: Bool
    ) throws -> MLXArray {
        let offset = sequence.offset
        guard ids.allSatisfy({ (0..<129280).contains($0) }), offset + ids.count <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
        }
        precondition(ids.count == 512 * ends.count && ends.count >= 2)
        let reads = try engram.prefetch(tokens: ids, history: sequence.history)
        let embedding = weights["embed.weight"].take(MLXArray(ids), axis: 0)
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [ids.count, 4, Self.width])
        var pre = broadcast(identity, to: [ids.count, 4])
        var states = Array(repeating: V41AttentionCache.ChunkSelection(), count: ends.count)
        var prior: MLXArray?
        var first = 0
        for (i, layer) in weights.layout.layers.enumerated() {
            try Task.checkCancellation()
            if sequence.cancelled?() == true { throw CancellationError() }
            if layer.engram != nil {
                streams = try engram.apply(streams, layer: i, tokens: ids, history: sequence.history, read: reads[i])
            }
            let keep = Self.groupFrontier(layer: i, ends: ends, logits: logits)
            let freqs = layer.compressionRatio == 0 ? nil : sequence.attention.frequencies
            let input = attentionInput(streams, pre: pre, layer: i)
            var parts = [MLXArray]()
            for j in first..<ends.count {
                let start = (j - first) * 512
                let base = offset + j * 512
                let position = MLXArray(Int32(base))
                let x = input[start..<(start + 512)]
                if i == 20 && ends[j] == 20 {
                    sequence.attention.compress(x, layer: i, ratio: layer.compressionRatio,
                                                offset: base, weights: weights)
                    continue
                }
                let qkv = V41Projections.project(x, layer: i, position: position,
                                                 frequencies: freqs, weights: weights)
                if j < keep && Self.onlyNeedsWindow(
                    layer: i, decoderEnd: ends[j], compressor: layer.compressedKVSource,
                    logits: false, verify: false, draftDepth: 0
                ) {
                    _ = sequence.attention.appendWindow(qkv.kv, layer: i)
                    continue
                }
                let values = sequence.attention.attendChunk(
                    qkv, input: x, layer: i, offset: base, weights: weights, state: &states[j])
                if j >= keep {
                    parts.append(V41Projections.output(values, layer: i, position: position,
                                                        frequencies: freqs, weights: weights))
                }
            }
            if parts.isEmpty { break }
            if keep > first {
                streams = streams[((keep - first) * 512)...]
                first = keep
            }
            let attnMix = mix(streams, prefix: V41Weights.root(i) + "hc_attn", grouped: true)
            let projected = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
            (streams, pre) = feedForward(layer: i, streams: streams, attention: projected,
                                         mix: attnMix, grouped: true)
            asyncEval(streams, pre)
            if let prior { MLX.eval(prior) }
            prior = streams
        }
        sequence.history = Array(ids.suffix(3))
        sequence.offset += ids.count
        guard logits else { return streams }
        let last = Self.collapse(streams[(-1)...], pre[(-1)...])
        return targetHead(MLXFast.rmsNorm(last, weight: weights["norm.weight"], eps: Self.epsilon))
    }

    static func onlyNeedsWindow(
        layer: Int, decoderEnd: Int, compressor: Int?, logits: Bool, verify: Bool, draftDepth: Int
    ) -> Bool {
        !logits && !verify && draftDepth == 0 && layer > 20 && layer + 1 == decoderEnd && compressor != layer
    }

    // Layer 20 publishes global KV for all higher layers. Beyond that,
    // each layer extends the dependency of the final 128 states by at
    // most 127 positions. Skip only whole chunks outside that dependency.
    static func decoderEnd(trailing: Int) -> Int {
        guard trailing >= 128 else { return 40 }
        return max(20, 39 - (trailing - 128) / 127)
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        guard let sequence = cache.first as? V41Sequence, input.image == nil, input.video == nil else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 requires a single text sequence")
        }
        let ids = input.text.tokens.asArray(Int.self)
        guard !ids.isEmpty, ids.count + sequence.offset <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 expects a prompt of 1 to 32768 tokens")
        }
        sequence.commitVerifiedPrefix()
        sequence.warmupProfile = V41WarmupProfile.claim(count: ids.count)
        if useLookup { sequence.lookup.append(ids) }
        let aligned = Self.useAlignedCone(
            enabled: ProcessInfo.processInfo.environment["AFM_V41_ALIGNED_CONE"] == "1",
            offset: sequence.offset, bounded: boundedPrefill, draftDepth: draftDepth)
        let cone = !aligned && !boundedPrefill && sequence.offset == 0 &&
            ProcessInfo.processInfo.environment["AFM_V41_CONE"] == "1"
        let chunks = Self.prefillChunks(count: ids.count, offset: sequence.offset,
                                        step: windowSize, bounded: boundedPrefill || cone,
                                        retained: cone ? 128 + 19 * 127 : 128,
                                        joinTail: boundedPrefill && ProcessInfo.processInfo.environment["AFM_V41_JOIN_TAIL"] == "1",
                                        wide: boundedPrefill && Self.widePrefill)
        func decoderEnd(_ chunk: PrefillChunk) -> Int {
            guard aligned || cone else { return 40 }
            return Self.decoderEnd(trailing: ids.count - chunk.range.upperBound)
        }
        if ProcessInfo.processInfo.environment["AFM_V41_STATS"] == "1" {
            let largest = chunks.map { $0.range.count }.max() ?? 0
            let skipped = chunks.reduce(0) { total, chunk in
                total + (chunk.encoderOnly || decoderEnd(chunk) == 20 ? chunk.range.count : chunk.skipDecoderRows)
            }
            print("[V4.1] prefill chunks=\(chunks.count) maxStep=\(largest) skippedDecoderRows=\(skipped) draftDepth=\(draftDepth) alignedCone=\(aligned)")
        }
        let requested = Int(ProcessInfo.processInfo.environment["AFM_V41_EXPERT_GROUP"] ?? "") ?? 0
        let grouping = aligned && Self.skipBoundary && weights.promptTiles && (requested == 4 || requested == 8)
            && Device.defaultDevice().deviceType == .gpu
        var preparedReads: [Int: V41Engram.Read]?
        var index = 0
        while index < chunks.count {
            try Task.checkCancellation()
            if sequence.cancelled?() == true { throw CancellationError() }
            let chunk = chunks[index]
            if grouping && chunk.range.count == 512 {
                let count = min(requested, (ids.count - chunk.range.lowerBound) / 512)
                if count >= 2 {
                    let next = index + count
                    let range = chunk.range.lowerBound..<chunks[next - 1].range.upperBound
                    let output = try forwardGroup(Array(ids[range]), ends: chunks[index..<next].map(decoderEnd),
                                                  sequence: sequence, logits: next == chunks.count)
                    if next == chunks.count { return .logits(LMOutput(logits: output)) }
                    sequence.attention.materialize()
                    index = next
                    continue
                }
            }
            let last = chunk.range.upperBound == ids.count
            let output = try forward(Array(ids[chunk.range]), sequence: sequence, logits: last,
                                     encoderOnly: chunk.encoderOnly,
                                     decoderEnd: decoderEnd(chunk),
                                     preparedReads: preparedReads, skipDecoderRows: chunk.skipDecoderRows)
            if last { return .logits(LMOutput(logits: output)) }
            // At most one future chunk. Use the committed three-token history
            // while the GPU finishes the last couple of layers for this chunk.
            if V41Engram.pipeline && index + 1 < chunks.count {
                try Task.checkCancellation()
                if sequence.cancelled?() == true { throw CancellationError() }
                preparedReads = try engram.prefetch(tokens: Array(ids[chunks[index + 1].range]),
                                                    history: sequence.history)
            }
            // Materialize the retained windows, including an odd pending
            // compression row, before the next chunk extends their graphs.
            sequence.attention.materialize()
            index += 1
        }
        throw MLXServiceError.loadFailed("Empty DeepSeek V4.1 input")
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?,
                        hostTokenIDs: [Int]?) -> LMOutput {
        LMOutput(logits: decode(hostTokenIDs ?? input.tokens.asArray(Int.self), cache: cache))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        decode(inputs.asArray(Int.self), cache: cache)
    }

    func decode(_ ids: [Int], cache: [KVCache]?) -> MLXArray {
        let sequence = (cache?.first as? V41Sequence) ?? V41Sequence()
        do {
            if let failure = sequence.failure { throw failure }
            if useLookup { sequence.lookup.append(ids) }
            if draftDepth > 0 {
                return try speculative(ids, sequence: sequence)
            }
            return try forward(ids, sequence: sequence, logits: true)
        } catch {
            // LanguageModel.decode is nonthrowing. End the iterator, then
            // surface the original I/O error to the AFM caller after it joins.
            sequence.failure = error
            let eos = MLXArray.full([1, 1, 129280], values: MLXArray(-Float.infinity))
            eos[0, 0, 1] = MLXArray(Float(0))
            return eos
        }
    }

    enum V41Plan {
        case ready(MLXArray)
        case plain([Int])
        case verify([Int])
    }

    func speculative(_ ids: [Int], sequence s: V41Sequence) throws -> MLXArray {
        switch try planSpeculation(ids, sequence: s) {
        case .ready(let logits): return logits
        case .plain(let tokens): return try forward(tokens, sequence: s, logits: true)
        case .verify(let tokens):
            let start = s.offset
            let history = s.history
            let logits = try forward(tokens, sequence: s, logits: true, verify: true)
            return finishSpeculation(logits, sequence: s, start: start, history: history)
        }
    }

    /// A waiting DSpark proposal carries only one request's activations.
    private struct DraftLane {
        let index: Int
        let sequence: V41Sequence
        let first: Int
        let depth: Int
        let main: MLXArray
    }

    func planSpeculation(_ ids: [Int], sequence s: V41Sequence) throws -> V41Plan {
        var pending = [DraftLane]()
        if let plan = preparePlan(ids, sequence: s, index: 0, pending: &pending) {
            return plan
        }
        let proposals = try propose(pending)
        return startVerification(ids + proposals[0], sequence: s)
    }

    /// Called once per scheduler tick. Only sequences without a cached verifier
    /// result or a prompt copy participate in the packed drafter pass.
    func planBatchSpeculation(_ tokens: [Int], sequences: [V41Sequence]) throws -> [V41Plan] {
        guard tokens.count == sequences.count,
              Set(sequences.map { ObjectIdentifier($0) }).count == sequences.count else {
            throw MLXServiceError.loadFailed("Invalid or repeated DeepSeek V4.1 sequence")
        }
        var plans = [V41Plan?](repeating: nil, count: sequences.count)
        var pending = [DraftLane]()
        for (index, s) in sequences.enumerated() {
            if let failure = s.failure { throw failure }
            let ids = [tokens[index]]
            if useLookup { s.lookup.append(ids) }
            if draftDepth == 0 {
                plans[index] = .plain(ids)
            } else if batchDraft {
                plans[index] = preparePlan(ids, sequence: s, index: index, pending: &pending)
            } else {
                plans[index] = try planSpeculation(ids, sequence: s)
            }
        }
        // Up to four five-row blocks per pass, below the draft router's
        // 64-route sorting threshold, without padding or dummy requests.
        for begin in stride(from: 0, to: pending.count, by: 4) {
            let lanes = Array(pending[begin..<min(begin + 4, pending.count)])
            let proposals = try propose(lanes)
            for (lane, proposal) in zip(lanes, proposals) {
                plans[lane.index] = startVerification([lane.first] + proposal, sequence: lane.sequence)
            }
        }
        return try plans.map { plan in
            guard let plan else { throw MLXServiceError.loadFailed("Missing DeepSeek V4.1 plan") }
            return plan
        }
    }

    // Only the actual sampler advances the logical sequence. Later rows of
    // a verification batch are valid as long as every preceding ID matches.
    private func preparePlan(_ ids: [Int], sequence s: V41Sequence, index: Int,
                             pending: inout [DraftLane]) -> V41Plan? {
        if let verified = s.verified {
            let i = s.consumed
            if ids.count == 1, i < s.block.count, ids[0] == s.block[i] {
                s.history = Array((s.history + ids).suffix(3))
                s.offset += 1
                s.consumed += 1
                return .ready(s.row(verified, at: i))
            }
            s.commitVerifiedPrefix()
        }
        let remaining = Self.contextLimit - s.offset - 1
        guard ids.count == 1, (0..<129280).contains(ids[0]), remaining > 0 else {
            return .plain(ids)
        }
        let copied = useLookup ? s.lookup.continuation(limit: min(remaining, copyLimit)) : []
        s.metrics?.begin(copying: !copied.isEmpty)
        if draftDepth > 0, let hidden = s.hidden {
            let main = MLXFast.rmsNorm(weights.linear(hidden, "mtp.0.main_proj"),
                weight: weights["mtp.0.main_norm.weight"], eps: Self.epsilon)
            let lane = DraftLane(index: index, sequence: s, first: ids[0],
                                 depth: min(draftDepth, remaining), main: main)
            if copied.isEmpty {
                pending.append(lane)
                return nil
            }
            // Even when copying, retain the confirmed taps for later proposals.
            for layer in 40..<43 { _ = ingest(lane, layer: layer) }
        }
        if copied.isEmpty { return .plain(ids) }
        return startVerification(ids + copied, sequence: s)
    }

    private func startVerification(_ block: [Int], sequence s: V41Sequence) -> V41Plan {
        s.block = block
        s.hidden = nil
        s.metrics?.drafted()
        s.attention.beginVerification()
        return .verify(s.block)
    }

    func finishSpeculation(_ logits: MLXArray, sequence s: V41Sequence, start: Int, history: [Int]) -> MLXArray {
        let sampled = s.prepareSampling(logits)
        s.verified = sampled
        s.consumed = 1
        s.offset = start + 1
        s.history = Array((history + s.block.prefix(1)).suffix(3))
        return s.row(sampled, at: 0)
    }

    private func ingest(_ lane: DraftLane, layer: Int) -> MLXArray {
        let key = V41Weights.root(layer)
        let s = lane.sequence
        let raw = weights.linear(lane.main, key + "attn.qkv")[.ellipsis, 1280...]
        let norm = MLXFast.rmsNorm(raw, weight: weights[key + "attn.kv_norm.weight"], eps: Self.epsilon)
        var window = V41AttentionMath.rotate(norm, offset: s.offset - lane.main.dim(0),
                                            frequencies: nil, roundFP8: true)
        if let prior = s.draftWindows[layer] {
            window = concatenated([prior, window], axis: 0)
        }
        window = window[max(0, window.dim(0) - 128)...]
        s.draftWindows[layer] = window
        return window
    }

    /// DSpark attends bidirectionally within each five-token block. There
    /// is never a concatenated key bank containing more than one request.
    static func draftAttention(_ query: MLXArray, kv: MLXArray, windows: [MLXArray],
                               sinks: MLXArray) -> MLXArray {
        precondition(query.dim(0) == windows.count * 5 && kv.dim(0) == query.dim(0))
        let parts = windows.enumerated().map { index, window in
            let span = (index * 5)..<(index * 5 + 5)
            let keys = concatenated([window, windows.count == 1 ? kv : kv[span]], axis: 0).asType(.float32)
            return V41AttentionMath.attend(windows.count == 1 ? query : query[span],
                local: .init(keys: keys, visible: nil), shared: nil, sinks: sinks)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    /// Pack row-local projections only. Draft random numbers, confidence
    /// cutoffs, and the accepted-length rollback stay private to each lane.
    private func propose(_ lanes: [DraftLane]) throws -> [[Int]] {
        precondition(!lanes.isEmpty)
        let tokens = MLXArray(lanes.flatMap { [$0.first, 128799, 128799, 128799, 128799] })
        let embedding = weights["embed.weight"].take(tokens, axis: 0)
        let rows = lanes.count * 5
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [rows, 4, Self.width])
        var pre = broadcast(identity, to: [rows, 4])
        let position = lanes.count == 1 ? MLXArray(Int32(lanes[0].sequence.offset))
            : MLXArray(lanes.flatMap { lane in (0..<5).map { Int32(lane.sequence.offset + $0) } })
        for layer in 40..<43 {
            let key = V41Weights.root(layer)
            let windows = lanes.map { ingest($0, layer: layer) }
            let v = decodeInput[layer]([streams, pre, position, position])
            guard v.count == 7 else {
                throw MLXServiceError.loadFailed("DSpark attention projection failed")
            }
            let values = Self.draftAttention(v[5], kv: v[6], windows: windows,
                                              sinks: weights[key + "attn.attn_sink"])
            let output = decodeFFN[layer]([streams, values, v[1], v[2], v[3], position, position])
            guard output.count == 2 else {
                throw MLXServiceError.loadFailed("DSpark feed-forward projection failed")
            }
            (streams, pre) = (output[0], output[1])
            if Self.parallelProposals && layer == 40 { asyncEval(streams, pre) }
        }
        let collapsed = Self.collapse(streams, pre)
        let norm = MLXFast.rmsNorm(collapsed, weight: weights["mtp.2.norm.weight"], eps: Self.epsilon)
        // For a single proposal the optional draft-only Q8 projection is faster.
        // With multiple requests, share one BF16 tile across all lanes instead.
        let packed = lanes.count > 1
            ? (tiledHead?(norm) ?? draftHead?(norm))
            : (draftHead?(norm) ?? tiledHead?(norm))
        if Self.parallelProposals, let packed { asyncEval(packed) }
        let confidenceInput = preNormConfidence ? collapsed : norm
        var chains = [(ids: MLXArray, confidence: MLXArray)]()
        var evaluate = [MLXArray]()
        for (index, lane) in lanes.enumerated() {
            let span = (index * 5)..<(index * 5 + 5)
            let logits: MLXArray
            if let packed {
                logits = lanes.count == 1 ? packed : packed[0..., span]
            } else {
                logits = V41Weights.projectHead(lanes.count == 1 ? norm : norm[span],
                                                weight: weights["head.weight"])
            }
            let chain = draftChain(first: lane.first, depth: lane.depth, sequence: lane.sequence,
                logits: logits, confidenceInput: lanes.count == 1 ? confidenceInput : confidenceInput[span])
            chains.append(chain)
            evaluate += [chain.ids, chain.confidence] + lane.sequence.distributions
        }
        MLX.eval(evaluate)
        return chains.enumerated().map { index, chain in
            let confidence = chain.confidence.asArray(Float.self)
            lanes[index].sequence.metrics?.confidence(confidence)
            let count = Self.verificationDepth(confidence, floor: confidenceFloor)
            return Array(chain.ids.asArray(Int.self).prefix(count))
        }
    }

    private func draftChain(first: Int, depth: Int, sequence s: V41Sequence, logits: MLXArray,
                            confidenceInput: MLXArray) -> (ids: MLXArray, confidence: MLXArray) {
        var last = MLXArray([first])
        var proposals = [MLXArray]()
        var embeddings = [MLXArray]()
        for i in 0..<depth {
            let embed = weights["mtp.2.markov_head.embed.weight"].take(last, axis: 0)
            embeddings.append(embed)
            let weight = weights["mtp.2.markov_head.head.weight"]
            let scores: MLXArray
            let candidates: MLXArray?
            if markovGroup > 0 {
                let projected = V41Markov.project(embed, weight: weight, base: logits[0, i], group: markovGroup)
                scores = projected.0
                candidates = markovGroup > 1 ? projected.1 : nil
            } else {
                scores = logits[0, i] + matmul(embed, weight.T).asType(.float32)
                candidates = nil
            }
            if let random = s.draftRandom {
                let proposal = scores * 1.25
                let q = softmax(proposal, axis: -1)
                if let candidates {
                    let full = MLXArray.zeros([1, weight.dim(0)], dtype: .float32)
                    s.distributions.append(putAlong(full, candidates, values: q, axis: 1))
                } else {
                    s.distributions.append(q)
                }
                if Self.parallelProposals, q.size == 129280 {
                    let u = MLXRandom.uniform(0.0 ..< 1.0, [1], key: random)
                    last = V41DraftCDF.sample(q, uniform: u)
                } else {
                    last = MLXRandom.categorical(proposal, key: random)
                }
            } else {
                last = argMax(scores, axis: -1)
            }
            if let candidates {
                last = takeAlong(candidates, last.reshaped(1, 1), axis: 1).reshaped(1)
            }
            proposals.append(last)
        }
        let features = concatenated([confidenceInput[..<depth], concatenated(embeddings, axis: 0)], axis: -1)
        let projection = weights["mtp.2.confidence_head.proj.weight"].asType(.float32)
        let confidence = sigmoid(matmul(features.asType(.float32), projection.T))
        let ids = concatenated(proposals, axis: 0)
        return (ids, confidence)
    }

    /// Skip expensive expert reads for the tail of unlikely continuations.
    static func verificationDepth(_ confidence: [Float], floor: Float = 0.18) -> Int {
        var chance: Float = 1
        for (i, value) in confidence.enumerated() {
            chance *= value
            if !(chance >= floor) { return max(1, i) }
        }
        return confidence.count
    }

    func mix(_ streams: MLXArray, prefix: String, grouped: Bool = false) -> (pre: MLXArray, post: MLXArray, comb: MLXArray) {
        let flat = streams.reshaped(-1, 4 * Self.width).asType(.float32)
        let norm = MLXFast.rmsNorm(flat, weight: normWeight, eps: Self.epsilon)
        let matrix = weights[prefix + "_fn"].T
        let mixes: MLXArray
        if grouped && norm.dim(0) > 512 {
            mixes = concatenated(stride(from: 0, to: norm.dim(0), by: 512).map {
                matmul(norm[$0..<($0 + 512)], matrix)
            }, axis: 0)
        } else { mixes = matmul(norm, matrix) }
        return DeepseekV4Math.hcSplitSinkhorn(mixes: mixes, scale: weights[prefix + "_scale"],
                                              base: weights[prefix + "_base"], hcMult: 4)
    }

    /// Collapse the four residual streams without materializing a Float32
    /// copy and a second full-size tensor of weighted values.
    static let collapseKernel = MLXFast.metalKernel(
        name: "afm_v41_collapse",
        inputNames: ["streams", "pre"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            uint row = i / Width;
            auto x = streams + row * (4 * Width) + (i % Width);
            auto p = pre + row * 4;
            float sum = float(x[0]) * p[0];
            sum += float(x[Width]) * p[1];
            sum += float(x[2 * Width]) * p[2];
            sum += float(x[3 * Width]) * p[3];
            out[i] = static_cast<bfloat>(sum);
            """
    )

    static func collapse(_ streams: MLXArray, _ pre: MLXArray) -> MLXArray {
        let rows = streams.dim(0)
        return collapseKernel(
            [streams, pre], template: [("Width", width)],
            grid: (rows * width, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, width]], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

    /// Trace the two fixed-shape parts of each layer once per model. The
    /// position is an input, and the variable-size KV caches stay outside.
    var decodeInput = [@Sendable ([MLXArray]) -> [MLXArray]]()
    var decodeFFN = [@Sendable ([MLXArray]) -> [MLXArray]]()

    func attentionInput(_ streams: MLXArray, pre: MLXArray, layer: Int) -> MLXArray {
        MLXFast.rmsNorm(Self.collapse(streams, pre),
            weight: weights[V41Weights.root(layer) + "attn_norm.weight"], eps: Self.epsilon)
    }

    func feedForward(
        layer: Int, streams: MLXArray, attention: MLXArray,
        mix attnMix: (pre: MLXArray, post: MLXArray, comb: MLXArray), grouped: Bool = false
    ) -> (MLXArray, MLXArray) {
        let key = V41Weights.root(layer)
        let residual = DeepseekV4Math.hcExpand4(blockOut: attention, residual: streams,
            post: attnMix.post, comb: attnMix.comb, hiddenSize: Self.width)
        let ffnMix = mix(residual, prefix: key + "hc_ffn", grouped: grouped)
        let hidden = MLXFast.rmsNorm(Self.collapse(residual, attnMix.pre),
            weight: weights[key + "ffn_norm.weight"], eps: Self.epsilon)
        if Self.fuseResidual, draftDepth == 0, layer < 40,
           residual.shape == [1, 4, Self.width], residual.dtype == .bfloat16,
           Device.defaultDevice().deviceType == .gpu {
            return (weights.moe(hidden, layer: layer, expand: (residual, ffnMix.post, ffnMix.comb)), ffnMix.pre)
        }
        let output = DeepseekV4Math.hcExpand4(blockOut: weights.moe(hidden, layer: layer, grouped: grouped), residual: residual,
            post: ffnMix.post, comb: ffnMix.comb, hiddenSize: Self.width)
        return (output, ffnMix.pre)
    }

    func retainTargets(_ targets: [MLXArray], sequence: V41Sequence, logits: Bool) {
        if !targets.isEmpty {
            var rows = concatenated(targets, axis: -1)
            if let old = sequence.hidden, rows.dim(0) < 128 {
                rows = concatenated([old, rows], axis: 0)
            }
            sequence.hidden = rows[max(0, rows.dim(0) - 128)...]
            if !logits, let hidden = sequence.hidden { asyncEval(hidden) }
        }
    }

    func forward(_ ids: [Int], sequence: V41Sequence, logits: Bool,
                         encoderOnly: Bool = false, verify: Bool = false, decoderEnd: Int = 40,
                         preparedReads: [Int: V41Engram.Read]? = nil, skipDecoderRows: Int = 0) throws -> MLXArray {
        guard !ids.isEmpty, ids.allSatisfy({ (0..<129280).contains($0) }),
              sequence.offset + ids.count <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
        }
        let submitEach = Self.submitEveryDecodeLayer(
            enabled: Self.submitEach, count: ids.count, logits: logits, verify: verify, draftDepth: draftDepth)
        let profile = sequence.warmupProfile?.begin(decode: verify || (logits && ids.count == 1))
        let offset = sequence.offset
        defer { profile?.finish(rows: ids.count, offset: offset) }
        let embedding = weights["embed.weight"].take(MLXArray(ids), axis: 0)
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [ids.count, 4, Self.width])
        var pre = broadcast(identity, to: [ids.count, 4])
        var layerOffset = offset
        var position = MLXArray(Int32(layerOffset))
        let frequencies = sequence.attention.frequencies
        var targets = [MLXArray]()
        let reads = try preparedReads ?? engram.prefetch(tokens: ids, history: sequence.history)
        var previous: MLXArray?
        for (i, layer) in weights.layout.layers.enumerated() {
            let key = "layers.\(i)."
            if layer.engram != nil {
                streams = try engram.apply(streams, layer: i, tokens: ids, history: sequence.history, read: reads[i])
                profile?.mark("engram", layer: i, streams)
            }
            if i == decoderEnd && i > 20 { break }
            if i == 20 && skipDecoderRows > 0 {
                precondition(!verify && !encoderOnly && logits && ids.count - skipDecoderRows == 128)
                let prefix = attentionInput(streams[..<skipDecoderRows], pre: pre[..<skipDecoderRows], layer: i)
                sequence.attention.compress(prefix, layer: i, ratio: layer.compressionRatio,
                                            offset: offset, weights: weights)
                // The usual layer-20 attention call appends the remaining
                // 128 positions including any pending compression group.
                streams = streams[skipDecoderRows...]
                pre = pre[skipDecoderRows...]
                layerOffset += skipDecoderRows
                position = MLXArray(Int32(layerOffset))
            }
            if draftDepth > 0 && i >= 37 && decoderEnd == 40 {
                targets.append(streams[max(0, streams.dim(0) - 128)...].mean(axis: 1))
            }
            if (ids.count == 1 || (verify && ids.count <= 10)) && logits {
                let v = decodeInput[i]([streams, pre, position, frequencies])
                // MLX.compile returns an empty result on recoverable apply failures.
                guard v.count == 7 else {
                    throw MLXServiceError.loadFailed("V4.1 attention projection failed at layer \(i)")
                }
                let qkv = V41Projections(latent: v[4], query: v[5], kv: v[6])
                profile?.mark("input", layer: i, v[5], v[6], v[1], v[2], v[3])
                let values = qkv.attend(v[0], layer: i, offset: layerOffset,
                                        weights: weights, cache: sequence.attention)
                profile?.mark("attention", layer: i, values)
                let output = decodeFFN[i]([streams, values, v[1], v[2], v[3], position, frequencies])
                guard output.count == 2 else {
                    throw MLXServiceError.loadFailed("V4.1 feed-forward projection failed at layer \(i)")
                }
                (streams, pre) = (output[0], output[1])
            } else {
                let input = attentionInput(streams, pre: pre, layer: i)
                if (encoderOnly || decoderEnd == 20) && i == 20 {
                    // Every prefix token contributes to the decoder's shared KV
                    // and index. Queries and local windows start in the tail.
                    sequence.attention.compress(input, layer: i, ratio: layer.compressionRatio,
                                                offset: sequence.offset, weights: weights)
                    break
                }
                let freqs = layer.compressionRatio == 0 ? nil : frequencies
                // Unlike V4, each sublayer computes the *next* sublayer's pre-mix.
                let attnMix = mix(streams, prefix: key + "hc_attn")
                let qkv = V41Projections.project(input, layer: i, position: position,
                                                frequencies: freqs, weights: weights)
                if Self.skipBoundary, Self.onlyNeedsWindow(
                    layer: i, decoderEnd: decoderEnd, compressor: layer.compressedKVSource,
                    logits: logits, verify: verify, draftDepth: draftDepth
                ) {
                    // Only this layer’s local window crosses the chunk boundary.
                    // Per-chunk selections are discarded by materialize().
                    _ = sequence.attention.appendWindow(qkv.kv, layer: i)
                    break
                }
                profile?.mark("input", layer: i, qkv.query, qkv.kv, attnMix.pre, attnMix.post, attnMix.comb)
                let values = qkv.attend(input, layer: i, offset: layerOffset,
                                        weights: weights, cache: sequence.attention)
                profile?.mark("attention", layer: i, values)
                if !logits && i == weights.layout.layers.count - 1 { break }
                let attention = V41Projections.output(values, layer: i, position: position,
                                                      frequencies: freqs, weights: weights)
                profile?.mark("output", layer: i, attention)
                (streams, pre) = feedForward(layer: i, streams: streams, attention: attention, mix: attnMix)
            }
            profile?.mark(logits && (ids.count == 1 || (verify && ids.count <= 10)) ? "outputFFN" : "ffn",
                          layer: i, streams, pre)
            if streams.dim(0) >= 256 {
                // Keep only two submitted layers in flight on large prompts.
                asyncEval(streams, pre)
                if let previous { MLX.eval(previous) }
                previous = streams
            } else if submitEach || ((ids.count == 1 || verify) && (i.isMultiple(of: 4) || i == 13)) {
                // Overlap native graph construction and Engram reads with Metal.
                asyncEval(streams, pre)
            }
        }
        retainTargets(targets, sequence: sequence, logits: logits)
        sequence.history = Array((sequence.history + ids).suffix(3))
        sequence.offset += ids.count
        guard logits else { return streams }
        let last = verify ? Self.collapse(streams, pre) : Self.collapse(streams[(-1)...], pre[(-1)...])
        let norm = MLXFast.rmsNorm(last, weight: weights["norm.weight"], eps: Self.epsilon)
        let projected = targetHead(norm)
        profile?.mark("head", layer: 39, projected)
        return projected
    }

    func targetHead(_ norm: MLXArray) -> MLXArray {
        let count = norm.dim(0)
        if let tiledHead, count >= 5 {
            if count <= 32 { return tiledHead(norm) }
            return concatenated(stride(from: 0, to: count, by: 32).map { begin in
                tiledHead(norm[begin..<min(count, begin + 32)])
            }, axis: 1)
        }
        let head = weights["head.weight"]
        if count <= 6 { return V41Weights.projectHead(norm, weight: head) }
        return concatenated(stride(from: 0, to: count, by: 6).map { begin in
            V41Weights.projectHead(norm[begin..<min(count, begin + 6)], weight: head)
        }, axis: 1)
    }
}
