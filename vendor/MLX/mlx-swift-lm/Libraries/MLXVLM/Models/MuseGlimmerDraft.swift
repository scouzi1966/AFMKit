// Copyright © 2026 AFMKit contributors.
// Muse Glimmer 1.5 DFlash2. The draft proposes a block, but only the target
// model decides which tokens can be emitted. A new context owns each turn.
// Uses AFMKit's Qwen4DFlash.swift conventions for the two-tap convolutions
// and the candidate selector, with Muse's noncausal proposal attention.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class MuseGlimmerDraftGenerator {
    private let model: MuseGlimmer
    private let weights: MuseDraftWeights
    public let depth: Int

    public init(model: MuseGlimmer, directory: URL, depth: Int) throws {
        let target = model.config.textConfiguration
        guard target.hiddenSize == 6656, target.hiddenLayers == 52,
              target.kvHeads == 2, target.headDimensions == 128,
              target.slidingWindow == 2048, target.vocabularySize == 202048,
              (1...15).contains(depth) else { throw MuseDraftWeights.Failure.incompatibleConfiguration }
        self.model = model
        self.depth = depth
        self.weights = try MuseDraftWeights(directory: directory)
    }

    /// Given a block starting with an already emitted token, consume just
    /// the longest matching prefix, plus the target's next token.
    static func acceptedCount(proposals: [Int32], winners: [Int32]) -> Int {
        zip(proposals, winners).prefix { $0.0 == $0.1 }.count
    }

    public func generate(
        promptIds: [Int], maxTokens: Int, eosIds: Set<Int>, prefillStepSize: Int?,
        onPrepared: (() -> Void)? = nil, onToken: ((Int) -> Bool)? = nil
    ) -> [Int] {
        guard !promptIds.isEmpty, maxTokens > 0, !Task.isCancelled else { return [] }
        let draft = MuseDraftContext(weights: weights)
        let cache = model.newCache(parameters: nil)
        let tokens = MLXArray(promptIds.map { Int32($0) }).reshaped(1, -1)
        let step = max(1, prefillStepSize ?? MuseDraftHistory.window)
        var start = 0
        while start < promptIds.count - 1 {
            if Task.isCancelled { return [] }
            let end = min(start + step, promptIds.count - 1)
            // The assistant only uses its final sliding window.
            let keep = end > promptIds.count - MuseDraftHistory.window
            _ = model.draftForward(tokens[0..., start..<end], cache: cache,
                                   capture: keep ? draft : nil, prefill: true)
            if keep {
                draft.commit(count: end - start)
            } else {
                draft.advance(to: end)
            }
            eval(cache)
            start = end
        }
        let scores = model.draftForward(tokens[0..., start...], cache: cache,
                                        capture: draft, prefill: false)
        let first = MLX.argMax(scores, axis: -1).item(Int.self)
        onPrepared?()
        var output = [Int]()
        func emit(_ id: Int) -> Bool {
            guard !Task.isCancelled else { return false }
            output.append(id)
            if eosIds.contains(id) { return false }
            if let onToken, !onToken(id) { return false }
            return output.count < maxTokens
        }
        guard emit(first) else { return output }
        var current = first
        // All preceding prefill chunks were already committed or skipped by
        // absolute offset. Only the last prompt token is still pending.
        draft.commit(count: 1)
        assert(draft.position == promptIds.count)
        var rounds = 0
        var accepted = 0
        generation: while !Task.isCancelled && output.count < maxTokens {
            let proposed = draft.propose(model: model, primary: current, depth: depth)
            let ids = concatenated([MLXArray(Int32(current)).reshaped(1, 1), proposed], axis: 1)
            let scores = model.draftForward(ids, cache: cache, capture: draft, prefill: false)
            let selected = MLX.argMax(scores, axis: -1).asType(.int32)
            let winners = selected.asArray(Int32.self)
            let matched = Self.acceptedCount(proposals: proposed.asArray(Int32.self), winners: winners)
            let committed = matched + 1
            rounds += 1
            let before = output.count
            for token in winners.prefix(committed) {
                current = Int(token)
                if !emit(current) {
                    // EOS, cancellation or a token cap may cut a matching block short.
                    accepted += min(matched, output.count - before)
                    break generation
                }
            }
            accepted += matched
            guard !Task.isCancelled, !eosIds.contains(current), output.count < maxTokens else { break }
            let rejected = depth - matched
            if rejected > 0 {
                for layer in cache {
                    if let ring = layer as? RotatingKVCache {
                        ring.discardSpeculativeSuffix(rejected)
                    } else {
                        _ = layer.trim(rejected)
                    }
                }
            }
            draft.commit(count: committed)
        }
        if ProcessInfo.processInfo.environment["AFM_MUSE_STATS"] == "1" {
            let stats = "[Muse DFlash] rounds=\(rounds) accepted=\(accepted) output=\(output.count)\n"
            FileHandle.standardError.write(Data(stats.utf8))
        }
        return output
    }
}

/// Only verified target rows enter this cache. RoPE offsets remain absolute
/// when old prompt chunks are skipped or evicted from the sliding window.
struct MuseDraftHistory {
    static let window = 2048
    private(set) var position = 0
    private(set) var layers = [(MLXArray, MLXArray)]()

    mutating func skipPrefix(to offset: Int) {
        precondition(layers.isEmpty && offset >= position)
        position = offset
    }

    mutating func append(_ projected: [(MLXArray, MLXArray)], count: Int) {
        if layers.isEmpty || count >= Self.window {
            layers = projected
        } else {
            let start = max(0, layers[0].0.dim(2) + count - Self.window)
            func join(_ old: MLXArray, _ new: MLXArray) -> MLXArray {
                concatenated([old[0..., 0..., start..., 0...], new], axis: 2)
            }
            layers = zip(layers, projected).map { old, new in
                (join(old.0, new.0), join(old.1, new.1))
            }
        }
        position += count
        asyncEval(layers.flatMap { [$0.0, $0.1] })
    }
}

final class MuseDraftContext {
    private let weights: MuseDraftWeights
    private var pending = [MLXArray]()
    private var history = MuseDraftHistory()
    var position: Int { history.position }
    init(weights: MuseDraftWeights) { self.weights = weights }

    func record(_ hidden: MLXArray, at index: Int) {
        switch index {
        case 1, 13, 25, 37, 49: pending.append(hidden)
        default: break
        }
    }

    func advance(to offset: Int) { history.skipPrefix(to: offset) }

    func commit(count: Int) {
        precondition(count > 0 && pending.count == 5)
        let first = max(0, count - MuseDraftHistory.window)
        let rows = pending.map { $0[0..., first..<count, 0...] }
        pending.removeAll(keepingCapacity: true)
        let w = weights
        let ctx = w.norm(w.linear(concatenated(rows, axis: -1), "fc"), "hidden_norm")
        var next = [(MLXArray, MLXArray)]()
        for i in 0..<5 {
            let name = "layers.\(i).self_attn."
            next.append(w.kv(ctx, name, offset: position + first))
        }
        history.append(next, count: count)
    }

    func propose(model: MuseGlimmer, primary: Int, depth: Int) -> MLXArray {
        let length = depth + 1
        let ids = [Int32(primary)] + [Int32](repeating: 201818, count: depth)
        var h = model.draftEmbedding(MLXArray(ids).reshaped(1, length))
        let past = history.layers[0].0.dim(2)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
        if past + depth > MuseDraftHistory.window {
            let row = MLXArray(0..<length).reshaped(length, 1)
            let col = MLXArray(0..<(past + length)).reshaped(1, past + length)
            mask = .array(col .>= row + (past - MuseDraftHistory.window))
        } else {
            mask = .none
        }
        let w = weights
        for i in 0..<5 {
            let base = "layers.\(i)."
            let a = base + "self_attn."
            let (x, kernel) = w.prepare(w.norm(h, base + "input_layernorm"), base + "attention_conv")
            let q = w.rotate(w.linear(x, a + "q_proj"), heads: 32, norm: a + "q_norm", offset: position)
            let (k, v) = w.kv(x, a, offset: position)
            let y = MLXFast.scaledDotProductAttention(queries: q,
                keys: concatenated([history.layers[i].0, k], axis: 2),
                values: concatenated([history.layers[i].1, v], axis: 2),
                scale: 1 / sqrt(Float(128)), mask: mask)
            let out = w.linear(y.transposed(0, 2, 1, 3).reshaped(1, length, 4096), a + "o_proj")
            h = h + w.convolve(out, kernel, base + "attention_conv", 1)
            let (z, mk) = w.prepare(w.norm(h, base + "post_attention_layernorm"), base + "mlp_conv")
            let gate = silu(w.linear(z, base + "mlp.gate_proj"))
            let down = w.linear(gate * w.linear(z, base + "mlp.up_proj"), base + "mlp.down_proj")
            h = h + w.convolve(down, mk, base + "mlp_conv", 1)
        }
        let hidden = w.norm(h[0..., 1..., 0...], "norm")
        return w.select(hidden, logits: model.draftLogits(hidden), anchor: primary)
    }
}

final class MuseDraftWeights {

    private let tensors: [String: MLXArray]
    private let projections: [String: (MLXArray, MLXArray, MLXArray)]

    func norm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.rmsNorm(x, weight: tensors[name + ".weight"]!, eps: 1e-5)
    }

    func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        let (w, scales, biases) = projections[name]!
        if let out = MuseGlimmerKernels.project(x, w, scales, biases, 64, 4) { return out }
        return MLX.quantizedMM(x, w, scales: scales, biases: biases, groupSize: 64, bits: 4)
    }

    func rotate(_ x: MLXArray, heads: Int, norm name: String, offset: Int) -> MLXArray {
        let shaped = x.reshaped(1, x.dim(1), heads, 128)
        let normalized = norm(shaped, name).transposed(0, 2, 1, 3)
        return MLXFast.RoPE(normalized, dimensions: 128, traditional: false,
            base: 500_000, scale: 1, offset: offset)
    }

    func kv(_ x: MLXArray, _ name: String, offset: Int) -> (MLXArray, MLXArray) {
        let k = rotate(linear(x, name + "k_proj"), heads: 8, norm: name + "k_norm", offset: offset)
        let v = linear(x, name + "v_proj").reshaped(1, x.dim(1), 8, 128)
        return (k, v.transposed(0, 2, 1, 3))
    }

    func prepare(_ x: MLXArray, _ name: String) -> (MLXArray, MLXArray) {
        let kernel = linear(x, name + ".kernel_projection").reshaped(x.dim(1), 2, 2, 416)
        return (convolve(x, kernel, name, 0), kernel)
    }

    func convolve(_ x: MLXArray, _ kernel: MLXArray, _ name: String, _ stage: Int) -> MLXArray {
        let base = tensors[name + ".base_kernel"]!.reshaped(2, 2, 416, 16)
        let dynamic = kernel[0..., stage, 0..., 0...].expandedDimensions(axis: -1)
        let coeff = base[stage, 0..., 0..., 0...] + dynamic
        let prev = Self.previousProposalRows(x)
        let current = x * coeff[0..., 0, 0..., 0...].reshaped(x.shape)
        return current + prev * coeff[0..., 1, 0..., 0...].reshaped(x.shape)
    }

    // DFlash2 convolves the anchor and masks within one proposal only.
    // Prefill supplies K/V directly, never convolution inputs. Carrying the
    // previous block's last mask here would leak an unverified prediction.
    static func previousProposalRows(_ x: MLXArray) -> MLXArray {
        concatenated([MLXArray.zeros([1, 1, x.dim(2)], dtype: x.dtype),
            x[0..., ..<(x.dim(1) - 1), 0...]], axis: 1)
    }

    private static let fastCandidates =
        ProcessInfo.processInfo.environment["AFM_MUSE_SHORTLIST"] == "1"

    // The Metal argPartition backend fully sorts the vocabulary. Reduce
    // 512 contiguous entries to 16 in one SIMD group, then repeat on the
    // winners. An entry below 16th in any tile cannot be in the global 16.
    // Earlier tiles always precede later ones, preserving stable token ties.
    private static let shortlist = MLXFast.metalKernel(
        name: "afm_muse_shortlist", inputNames: ["logits", "from"],
        outputNames: ["out"], source: """
            uint lane = thread_position_in_threadgroup.x;
            uint tile = threadgroup_position_in_grid.x;
            uint row = threadgroup_position_in_grid.y;
            uint keys[16];
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                uint local = lane + j * 32;
                uint i = tile * 512 + local;
                keys[j] = 0;
                if (i < Width) {
                    uint token = First ? i : uint(from[row * Width + i]);
                    if (token < Vocab) {
                        uint bits = as_type<ushort>(logits[row * Vocab + token]);
                        uint mag = bits & 0x7fffu;
                        // Both zeros compare equal. NaNs follow -infinity.
                        uint score = mag > 0x7f80u ? 0u :
                            ((bits & 0x8000u) ? 0x8000u - mag : 0x8000u + mag);
                        keys[j] = (score << 16) | (512u - local);
                    }
                }
            }
            #pragma clang loop unroll(disable)
            for (uint r = 0; r < 16; ++r) {
                uint best = 0;
                #pragma unroll
                for (uint j = 0; j < 16; ++j) best = metal::max(best, keys[j]);
                uint winner = metal::simd_max(best);
                if (lane == r) {
                    uint i = tile * 512 + (512u - (winner & 65535u));
                    int value = -1;
                    if (winner != 0) value = First ? int(i) : from[row * Width + i];
                    out[(row * Tiles + tile) * 16 + r] = value;
                }
                #pragma unroll
                for (uint j = 0; j < 16; ++j) if (keys[j] == winner) keys[j] = 0;
            }
            """)

    static func candidateIDs(_ logits: MLXArray, accelerated: Bool) -> MLXArray {
        guard accelerated, logits.dtype == .bfloat16, logits.ndim == 3,
              logits.dim(0) == 1, (1...15).contains(logits.dim(1)), logits.dim(2) == 202048,
              Device.defaultDevice().deviceType == .gpu else {
            return MLX.argPartition(-logits, kth: 15, axis: -1)[0, 0..., ..<16].asType(.int32)
        }
        let rows = logits.dim(1), vocab = logits.dim(2)
        var width = vocab
        // The first pass has no predecessor. MLX binds size-one inputs
        // as scalars, so provide a two-element buffer for the unused pointer.
        var ids = MLXArray.zeros([2], dtype: .int32)
        repeat {
            let tiles = (width + 511) / 512
            ids = shortlist([logits, ids],
                template: [("Vocab", vocab), ("Width", width), ("Tiles", tiles), ("First", width == vocab)],
                grid: (tiles * 32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, tiles * 16]], outputDTypes: [.int32], cacheConfiguration: true)[0]
            width = tiles * 16
        } while width > 16
        return ids
    }

    // Condition each position's top-16 candidates on the preceding proposal.
    func select(_ hidden: MLXArray, logits: MLXArray, anchor: Int) -> MLXArray {
        let ids = Self.candidateIDs(logits, accelerated: Self.fastCandidates && MuseGlimmerKernels.supported)
        let scores = MLX.takeAlong(logits[0, 0..., 0...], ids, axis: -1).asType(.float32)
        let projected = linear(hidden, "candidate_selector.hidden_projection")[0].asType(.float32)
        let pred = tensors["candidate_selector.predecessor_codebook"]!
        let succ = MLX.take(tensors["candidate_selector.successor_codebook"]!, ids, axis: 0)
        return Self.conditionedIDs(ids, scores: scores, projected: projected, pred: pred, succ: succ,
                                   anchor: anchor, transitions: Self.useTransitions && MuseGlimmerKernels.supported)
    }

    private static let useTransitions =
        ProcessInfo.processInfo.environment["AFM_MUSE_TRANSITIONS"] == "1"

    // Each predecessor belongs to the preceding row's shortlist. Score all
    // possible transitions together, then follow the winning chain on device.
    private static let follow = MLXFast.metalKernel(
        name: "afm_muse_follow", inputNames: ["ids", "next"], outputNames: ["out"],
        source: """
            uint slot = 0;
            for (int row = 0; row < Depth; ++row) {
                slot = next[row * 16 + slot];
                out[row] = ids[row * 16 + slot];
            }
            """)

    static func conditionedIDs(
        _ ids: MLXArray, scores: MLXArray, projected: MLXArray, pred: MLXArray, succ: MLXArray,
        anchor: Int, transitions: Bool
    ) -> MLXArray {
        let depth = ids.dim(0)
        if transitions, (3...7).contains(depth), ids.shape == [depth, 16], ids.dtype == .int32,
           scores.shape == ids.shape, projected.shape == [depth, 256], pred.ndim == 2, pred.dim(1) == 256,
           succ.shape == [depth, 16, 256], Device.defaultDevice().deviceType == .gpu {
            let starts = MLXArray.full([1, 16], values: MLXArray(Int32(anchor)))
            let parents = concatenated([starts, ids[..<(depth - 1)]], axis: 0)
            let features = MLX.take(pred, parents, axis: 0).asType(.float32) * projected.expandedDimensions(axis: 1)
            let pairs = succ.asType(.float32).expandedDimensions(axis: 1) * features.expandedDimensions(axis: 2)
            let next = MLX.argMax(scores.expandedDimensions(axis: 1) + pairs.sum(axis: -1), axis: -1)
            return follow([ids, next], template: [("Depth", depth)], grid: (1, 1, 1),
                          threadGroup: (1, 1, 1), outputShapes: [[1, depth]], outputDTypes: [.int32],
                          cacheConfiguration: true)[0]
        }
        var previous = MLXArray(Int32(anchor))
        var result = [MLXArray]()
        for i in 0..<depth {
            let features = MLX.take(pred, previous, axis: 0).asType(.float32) * projected[i]
            let adjustment = (succ[i].asType(.float32) * features).sum(axis: -1)
            previous = MLX.take(ids[i], MLX.argMax(scores[i] + adjustment), axis: 0)
            result.append(previous)
        }
        return stacked(result, axis: 0).reshaped(1, -1)
    }

    enum Failure: Error {
        case incompatibleConfiguration
        case invalidTensor(String)
    }

    static func validate(_ config: [String: Any]) throws {
        guard config["rms_norm_eps"] as? Double == 1e-5,
              config["hidden_act"] as? String == "silu",
              config["layer_types"] as? [String] == Array(repeating: "sliding_attention", count: 5),
              config["architectures"] as? [String] == ["DFlash2DraftModel"],
              config["hidden_size"] as? Int == 6656,
              config["num_hidden_layers"] as? Int == 5,
              config["intermediate_size"] as? Int == 19968,
              config["num_attention_heads"] as? Int == 32,
              config["num_key_value_heads"] as? Int == 8,
              config["head_dim"] as? Int == 128,
              config["num_target_layers"] as? Int == 52,
              config["vocab_size"] as? Int == 202048,
              config["sliding_window"] as? Int == 2048,
              config["max_position_embeddings"] as? Int == 1_048_576,
              let rope = config["rope_parameters"] as? [String: Any],
              rope["rope_type"] as? String == "default",
              rope["rope_theta"] as? Int == 500_000,
              config["is_causal"] as? Bool == false,
              let d = config["dflash_config"] as? [String: Any],
              d["target_layer_ids"] as? [Int] == [1, 13, 25, 37, 49],
              d["block_size"] as? Int == 16, d["mask_token_id"] as? Int == 201818,
              d["conv_kernel_size"] as? Int == 2, d["conv_group_size"] as? Int == 16,
              d["selector_rank"] as? Int == 256, d["selector_top_k"] as? Int == 16
        else { throw Failure.incompatibleConfiguration }
    }

    init(directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let config = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.incompatibleConfiguration }
        try Self.validate(config)
        let raw = try MLX.loadArrays(url: directory.appendingPathComponent("model.safetensors"))
        var fixed = [String: MLXArray]()
        var packed = [String: (MLXArray, MLXArray, MLXArray)]()
        func tensor(_ name: String, _ shape: [Int]) throws -> MLXArray {
            guard let t = raw[name], t.shape == shape, t.dtype == .bfloat16
            else { throw Failure.invalidTensor(name) }
            return t
        }
        func matrix(_ name: String, _ rows: Int, _ cols: Int) throws {
            let weight = try tensor(name + ".weight", [rows, cols])
            let (matrix, scales, biases) = MLX.quantized(weight, groupSize: 64, bits: 4)
            guard let biases else { throw Failure.invalidTensor(name) }
            packed[name] = (matrix, scales, biases)
        }
        func keep(_ name: String, _ shape: [Int]) throws {
            fixed[name] = try tensor(name, shape)
        }
        try matrix("fc", 6656, 33280)
        try keep("hidden_norm.weight", [6656])
        try keep("norm.weight", [6656])
        try matrix("candidate_selector.hidden_projection", 256, 6656)
        for name in ["predecessor", "successor"] {
            try keep("candidate_selector." + name + "_codebook", [202048, 256])
        }
        for i in 0..<5 {
            let b = "layers.\(i)."
            for n in ["input_layernorm", "post_attention_layernorm"] {
                try keep(b + n + ".weight", [6656])
            }
            for n in ["attention_conv", "mlp_conv"] {
                try keep(b + n + ".base_kernel", [2, 2, 6656])
                try matrix(b + n + ".kernel_projection", 1664, 6656)
            }
            for n in ["q", "k"] { try keep(b + "self_attn." + n + "_norm.weight", [128]) }
            try matrix(b + "self_attn.q_proj", 4096, 6656)
            try matrix(b + "self_attn.o_proj", 6656, 4096)
            for n in ["k", "v"] { try matrix(b + "self_attn." + n + "_proj", 1024, 6656) }
            for n in ["gate", "up"] { try matrix(b + "mlp." + n + "_proj", 19968, 6656) }
            try matrix(b + "mlp.down_proj", 6656, 19968)
        }
        eval(Array(fixed.values) + packed.values.flatMap { [$0.0, $0.1, $0.2] })
        tensors = fixed
        projections = packed
    }
}
