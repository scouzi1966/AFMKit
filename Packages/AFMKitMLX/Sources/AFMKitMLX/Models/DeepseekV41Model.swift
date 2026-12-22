import Foundation
import Hub
import MLX
import MLXNN
import MLXLLM
@preconcurrency import MLXLMCommon
import Tokenizers

/// One CED cache per request. Generic radix snapshots cannot serialize Engram
/// history and cross-layer indices, so this model only uses the serial path.
final class V41Sequence: ArraysCache {
    let attention = V41AttentionCache()
    var history = [Int]()
    var failure: Error?

    init() { super.init(size: 1) }
}

/// Text backbone of the official DeepSeek V4.1 Flash checkpoint. All state
/// that advances during generation belongs to V41Sequence, never to the model.
final class DeepseekV41Model: Module, LanguageModel {
    private let weights: V41Weights
    private let engram: V41Engram
    private let boundedPrefill = ProcessInfo.processInfo.environment["AFM_V41_CED_PREFILL"] == "1"
    static let contextLimit = 32768
    private static let width = 5120
    private static let epsilon: Float = 1e-20
    private let identity = MLXArray([Float(1), 0, 0, 0])
    private let normWeight = MLXArray.ones([4 * width], dtype: .float32)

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
        guard GPU.deviceInfo().maxRecommendedWorkingSetSize >= 290 * 1024 * 1024 * 1024 else {
            throw MLXServiceError.loadFailed("The official DeepSeek V4.1 Flash text weights need about 280 GiB of Metal memory plus workspace.")
        }
        var configuration = configuration
        configuration.eosTokenIds = [1]
        let processor = try await V41TextProcessor(configuration: configuration)
        let weights = try V41Weights(directory: directory, layout: layout)
        let engram = try V41Engram(directory: directory, weights: weights)
        let model = DeepseekV41Model(weights: weights, engram: engram)
        return ModelContainer(context: ModelContext(
            configuration: configuration, model: model, processor: processor, tokenizer: processor.tokenizer))
    }

    private init(weights: V41Weights, engram: V41Engram) {
        self.weights = weights
        self.engram = engram
        super.init()
        for (layer, config) in weights.layout.layers.enumerated() {
            let yarn = config.compressionRatio != 0
            decodeInput.append(MLX.compile { [unowned self] (v: [MLXArray]) -> [MLXArray] in
                let input = self.attentionInput(v[0], pre: v[1], layer: layer)
                let mix = self.mix(v[0], prefix: "layers.\(layer).hc_attn")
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

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [V41Sequence()] }
    var consumesHostTokenIDs: Bool { true }

    struct PrefillChunk {
        let range: Range<Int>
        let encoderOnly: Bool
    }

    /// Bounded replay is opt-in. The decoder starts with empty local windows
    /// and the complete global bank. Never discard an existing decoder window.
    static func prefillChunks(count: Int, offset: Int, step: Int?, bounded: Bool) -> [PrefillChunk] {
        let split = bounded && offset == 0 ? max(0, count - 128) : 0
        let limit = max(1, min(step ?? 512, split > 0 ? 1024 : 512))
        var chunks = [PrefillChunk]()
        var start = 0
        while start < count {
            let end = min(start + limit, start < split ? split : count)
            chunks.append(PrefillChunk(range: start..<end, encoderOnly: start < split))
            start = end
        }
        return chunks
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        guard let sequence = cache.first as? V41Sequence, input.image == nil, input.video == nil else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 requires a single text sequence")
        }
        let ids = input.text.tokens.asArray(Int.self)
        guard !ids.isEmpty, ids.count + sequence.offset <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 expects a prompt of 1 to 32768 tokens")
        }
        let chunks = Self.prefillChunks(count: ids.count, offset: sequence.offset,
                                        step: windowSize, bounded: boundedPrefill)
        for chunk in chunks {
            try Task.checkCancellation()
            let last = chunk.range.upperBound == ids.count
            let output = try forward(Array(ids[chunk.range]), sequence: sequence, logits: last,
                                     encoderOnly: chunk.encoderOnly)
            if last { return .logits(LMOutput(logits: output)) }
            // Materialize the retained windows, including an odd pending
            // compression row, before the next chunk extends their graphs.
            sequence.attention.materialize()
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

    private func decode(_ ids: [Int], cache: [KVCache]?) -> MLXArray {
        let sequence = (cache?.first as? V41Sequence) ?? V41Sequence()
        do {
            if let failure = sequence.failure { throw failure }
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

    private func mix(_ streams: MLXArray, prefix: String) -> (pre: MLXArray, post: MLXArray, comb: MLXArray) {
        let flat = streams.reshaped(-1, 4 * Self.width).asType(.float32)
        let norm = MLXFast.rmsNorm(flat, weight: normWeight, eps: Self.epsilon)
        let mixes = matmul(norm, weights[prefix + "_fn"].T)
        return DeepseekV4Math.hcSplitSinkhorn(mixes: mixes, scale: weights[prefix + "_scale"],
                                              base: weights[prefix + "_base"], hcMult: 4)
    }

    /// Collapse the four residual streams without materializing a Float32
    /// copy and a second full-size tensor of weighted values.
    private static let collapseKernel = MLXFast.metalKernel(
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
    private var decodeInput = [@Sendable ([MLXArray]) -> [MLXArray]]()
    private var decodeFFN = [@Sendable ([MLXArray]) -> [MLXArray]]()

    private func attentionInput(_ streams: MLXArray, pre: MLXArray, layer: Int) -> MLXArray {
        MLXFast.rmsNorm(Self.collapse(streams, pre),
            weight: weights["layers.\(layer).attn_norm.weight"], eps: Self.epsilon)
    }

    private func feedForward(
        layer: Int, streams: MLXArray, attention: MLXArray,
        mix attnMix: (pre: MLXArray, post: MLXArray, comb: MLXArray)
    ) -> (MLXArray, MLXArray) {
        let key = "layers.\(layer)."
        let residual = DeepseekV4Math.hcExpand4(blockOut: attention, residual: streams,
            post: attnMix.post, comb: attnMix.comb, hiddenSize: Self.width)
        let ffnMix = mix(residual, prefix: key + "hc_ffn")
        let hidden = MLXFast.rmsNorm(Self.collapse(residual, attnMix.pre),
            weight: weights[key + "ffn_norm.weight"], eps: Self.epsilon)
        let output = DeepseekV4Math.hcExpand4(blockOut: weights.moe(hidden, layer: layer), residual: residual,
            post: ffnMix.post, comb: ffnMix.comb, hiddenSize: Self.width)
        return (output, ffnMix.pre)
    }

    private func forward(_ ids: [Int], sequence: V41Sequence, logits: Bool,
                         encoderOnly: Bool = false) throws -> MLXArray {
        guard !ids.isEmpty, ids.allSatisfy({ (0..<129280).contains($0) }),
              sequence.offset + ids.count <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
        }
        let embedding = weights["embed.weight"].take(MLXArray(ids), axis: 0)
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [ids.count, 4, Self.width])
        var pre = broadcast(identity, to: [ids.count, 4])
        let position = MLXArray(Int32(sequence.offset))
        let frequencies = sequence.attention.frequencies
        var previous: MLXArray?
        for (i, layer) in weights.layout.layers.enumerated() {
            let key = "layers.\(i)."
            if layer.engram != nil {
                streams = try engram.apply(streams, layer: i, tokens: ids, history: sequence.history)
            }
            if ids.count == 1 && logits {
                let v = decodeInput[i]([streams, pre, position, frequencies])
                // MLX.compile returns an empty result on recoverable apply failures.
                guard v.count == 7 else {
                    throw MLXServiceError.loadFailed("V4.1 attention projection failed at layer \(i)")
                }
                let qkv = V41Projections(latent: v[4], query: v[5], kv: v[6])
                let values = qkv.attend(v[0], layer: i, offset: sequence.offset,
                                        weights: weights, cache: sequence.attention)
                let output = decodeFFN[i]([streams, values, v[1], v[2], v[3], position, frequencies])
                guard output.count == 2 else {
                    throw MLXServiceError.loadFailed("V4.1 feed-forward projection failed at layer \(i)")
                }
                (streams, pre) = (output[0], output[1])
            } else {
                let input = attentionInput(streams, pre: pre, layer: i)
                if encoderOnly && i == 20 {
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
                let values = qkv.attend(input, layer: i, offset: sequence.offset,
                                        weights: weights, cache: sequence.attention)
                if !logits && i == weights.layout.layers.count - 1 { break }
                let attention = V41Projections.output(values, layer: i, position: position,
                                                      frequencies: freqs, weights: weights)
                (streams, pre) = feedForward(layer: i, streams: streams, attention: attention, mix: attnMix)
            }
            if ids.count >= 256 {
                // Keep only two submitted layers in flight on large prompts.
                asyncEval(streams, pre)
                if let previous { MLX.eval(previous) }
                previous = streams
            } else if ids.count == 1 && (i.isMultiple(of: 4) || i == 13) {
                // Overlap native graph construction and Engram reads with Metal.
                asyncEval(streams, pre)
            }
        }
        sequence.history = Array((sequence.history + ids).suffix(3))
        sequence.offset += ids.count
        guard logits else { return streams }
        let last = Self.collapse(streams[(-1)...], pre[(-1)...])
        let norm = MLXFast.rmsNorm(last, weight: weights["norm.weight"], eps: Self.epsilon)
        return V41Weights.projectHead(norm, weight: weights["head.weight"])
    }
}
