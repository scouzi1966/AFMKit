// Native MLX Swift implementation of the RadixArk Qwen4 causal DFlash2 drafter.
// Reference: jundot/omlx v0.8.6rc1, omlx/speculative/dflash (Apache-2.0).
// See LICENSE-APACHE-2.0. Uses per-request committed KV windows, no Python.
import Foundation
import MLX
import MLXNN
import MLXLMCommon

extension Qwen4ExpMTPGenerator {
    public static func isDFlashDirectory(_ directory: URL) -> Bool {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return config["architectures"] as? [String] == ["DFlash2DraftModel"]
    }
}

final class Qwen4DraftContext {
    private let weights: Qwen4DFlashWeights
    private var pending = [MLXArray]()
    private var history = [(MLXArray, MLXArray)]()
    private(set) var position = 0
    init(weights: Qwen4DFlashWeights) { self.weights = weights }

    // Target IDs mark layer outputs. The next mixed attention input is the
    // corresponding 2048-wide feature, after PLE and the gated residual read.
    func capture(at layer: Int) -> Qwen4DraftContext? {
        switch layer {
        case 20, 24, 28, 32, 36: return self
        default: return nil
        }
    }
    func record(_ feature: MLXArray) { pending.append(feature) }
    func discardPending() { pending.removeAll(keepingCapacity: true) }

    // A verifier may expose more rows than it accepts. Only committed rows
    // enter the drafter. Rotate with absolute positions even after eviction.
    func commit(count: Int) {
        precondition(count > 0 && (pending.count == 5 || pending.count == count * 5))
        let first = max(0, count - 2048)
        let rows: [MLXArray]
        if pending.count == 5 {
            rows = pending.map { $0[0..., first..<count, 0...] }
        } else {
            rows = (0..<5).map { layer in
                concatenated((0..<count).map { pending[5 * $0 + layer] }, axis: 1)
            }
        }
        discardPending()
        let w = weights
        let ctx = w.norm(w.linear(concatenated(rows, axis: -1), "fc"), "hidden_norm")
        var next = [(MLXArray, MLXArray)]()
        for i in 0..<5 {
            let name = "layers.\(i).self_attn."
            let (k, v) = w.kv(ctx, name, offset: position + first)
            if history.isEmpty || count >= 2048 {
                next.append((k, v))
            } else {
                let (oldK, oldV) = history[i]
                let start = max(0, oldK.dim(2) + count - 2048)
                func append(_ old: MLXArray, _ x: MLXArray) -> MLXArray {
                    concatenated([old[0..., 0..., start..., 0...], x], axis: 2)
                }
                next.append((append(oldK, k), append(oldV, v)))
            }
        }
        history = next
        position += count
        asyncEval(next.flatMap { [$0.0, $0.1] })
    }

    func propose(model: Qwen4ExpModel, primary: Int, depth: Int) -> MLXArray {
        let length = depth + 1
        let ids = [Int32(primary)] + [Int32](repeating: 248077, count: depth)
        let h = model.embedTokens(MLXArray(ids).reshaped(1, length))
        let past = history[0].0.dim(2)
        let mask = Self.attentionMask(past: past, length: length)
        return propose(model: model, primary: primary, initial: h, mask: mask)
    }

    static func attentionMask(past: Int, length: Int) -> MLXArray {
        let row = MLXArray(0..<length).reshaped(length, 1)
        let col = MLXArray(0..<(past + length)).reshaped(1, past + length)
        return (col .<= row + past) .&& (col .>= row + (past - 2048))
    }

    private func propose(model: Qwen4ExpModel, primary: Int, initial: MLXArray, mask: MLXArray) -> MLXArray {
        let w = weights
        let length = initial.dim(1)
        var h = initial
        for i in 0..<5 {
            let base = "layers.\(i)."
            let a = base + "self_attn."
            let (x, kernel) = w.prepare(w.norm(h, base + "input_layernorm"), base + "attention_conv")
            let q = w.rotate(w.linear(x, a + "q_proj"), heads: 16, norm: a + "q_norm", offset: position)
            let (k, v) = w.kv(x, a, offset: position)
            let y = MLXFast.scaledDotProductAttention(queries: q,
                keys: concatenated([history[i].0, k], axis: 2),
                values: concatenated([history[i].1, v], axis: 2),
                scale: 1 / sqrt(Float(128)), mask: .array(mask))
            let out = w.linear(y.transposed(0, 2, 1, 3).reshaped(1, length, 2048), a + "o_proj")
            h = h + w.convolve(out, kernel, base + "attention_conv", 1)
            let (z, mk) = w.prepare(w.norm(h, base + "post_attention_layernorm"), base + "mlp_conv")
            let gate = silu(w.linear(z, base + "mlp.gate_proj"))
            let down = w.linear(gate * w.linear(z, base + "mlp.up_proj"), base + "mlp.down_proj")
            h = h + w.convolve(down, mk, base + "mlp_conv", 1)
        }
        let hidden = w.norm(h[0..., 1..., 0...], "norm")
        return w.select(hidden, logits: model.projectLMHead(hidden), anchor: primary)
    }
}

final class Qwen4DFlashWeights {
    let promptBackoff: Int

    // Mirror MLXReplayPrefill's near-end checkpoint and final singleton
    // without publishing an incomplete target-only replay snapshot.
    static func prefillEnd(offset: Int, end: Int, count: Int, backoff: Int) -> Int {
        guard backoff > 0 else { return end }
        let checkpoint = count - backoff
        if checkpoint > offset && checkpoint < end { return checkpoint }
        if count - 1 > offset { return min(end, count - 1) }
        return end
    }

    private let tensors: [String: MLXArray]
    private let projections: [String: (MLXArray, MLXArray, MLXArray?)]

    func norm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.rmsNorm(x, weight: tensors[name + ".weight"]!, eps: 1e-6)
    }

    func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        let (w, scales, biases) = projections[name]!
        return MLX.quantizedMM(x, w, scales: scales, biases: biases, groupSize: 64, bits: 4)
    }

    func rotate(_ x: MLXArray, heads: Int, norm name: String, offset: Int) -> MLXArray {
        let shaped = x.reshaped(1, x.dim(1), heads, 128)
        let normalized = norm(shaped, name).transposed(0, 2, 1, 3)
        return MLXFast.RoPE(normalized, dimensions: 128, traditional: false,
            base: 10_000_000, scale: 1, offset: offset)
    }

    func kv(_ x: MLXArray, _ name: String, offset: Int) -> (MLXArray, MLXArray) {
        let k = rotate(linear(x, name + "k_proj"), heads: 2, norm: name + "k_norm", offset: offset)
        let v = linear(x, name + "v_proj").reshaped(1, x.dim(1), 2, 128)
        return (k, v.transposed(0, 2, 1, 3))
    }

    func prepare(_ x: MLXArray, _ name: String) -> (MLXArray, MLXArray) {
        let kernel = linear(x, name + ".kernel_projection").reshaped(x.dim(1), 2, 2, 128)
        return (convolve(x, kernel, name, 0), kernel)
    }

    func convolve(_ x: MLXArray, _ kernel: MLXArray, _ name: String, _ stage: Int) -> MLXArray {
        let count = x.dim(1)
        let base = tensors[name + ".base_kernel"]!.reshaped(2, 2, 128, 16)
        let dynamic = kernel[0..., stage, 0..., 0...].expandedDimensions(axis: -1)
        let coeff = base[stage, 0..., 0..., 0...] + dynamic
        let prev = concatenated([MLXArray.zeros([1, 1, 2048], dtype: x.dtype),
            x[0..., ..<(count - 1), 0...]], axis: 1)
        let current = x * coeff[0..., 0, 0..., 0...].reshaped(x.shape)
        return current + prev * coeff[0..., 1, 0..., 0...].reshaped(x.shape)
    }

    // Condition each position's top-16 candidates on the preceding proposal.
    func select(_ hidden: MLXArray, logits: MLXArray, anchor: Int) -> MLXArray {
        let ids = MLX.argPartition(-logits, kth: 15, axis: -1)[0, 0..., ..<16].asType(.int32)
        let scores = MLX.takeAlong(logits[0, 0..., 0...], ids, axis: -1).asType(.float32)
        let projected = linear(hidden, "candidate_selector.hidden_projection")[0].asType(.float32)
        let pred = tensors["candidate_selector.predecessor_codebook"]!
        let succ = MLX.take(tensors["candidate_selector.successor_codebook"]!, ids, axis: 0)
        var previous = MLXArray(Int32(anchor))
        var result = [MLXArray]()
        for i in 0..<hidden.dim(1) {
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
        guard config["architectures"] as? [String] == ["DFlash2DraftModel"],
              config["hidden_size"] as? Int == 2048,
              config["num_hidden_layers"] as? Int == 5,
              config["intermediate_size"] as? Int == 6144,
              config["num_attention_heads"] as? Int == 16,
              config["num_key_value_heads"] as? Int == 2,
              config["head_dim"] as? Int == 128,
              config["sliding_window"] as? Int == 2048,
              config["rope_theta"] as? Int == 10_000_000,
              config["is_causal"] as? Bool == true,
              let d = config["dflash_config"] as? [String: Any],
              d["target_layer_ids"] as? [Int] == [19, 23, 27, 31, 35],
              d["block_size"] as? Int == 8, d["mask_token_id"] as? Int == 248077,
              d["conv_kernel_size"] as? Int == 2, d["conv_group_size"] as? Int == 16,
              d["selector_rank"] as? Int == 256, d["selector_top_k"] as? Int == 16
        else { throw Failure.incompatibleConfiguration }
    }

    init(directory: URL, target: Qwen4ExpTextConfiguration, promptBackoff: Int) throws {
        self.promptBackoff = promptBackoff
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard target.modelType == "qwen4_moe_text", target.hiddenSize == 2048,
              target.hiddenLayers >= 36, target.vocabularySize == 248320,
              let config = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.incompatibleConfiguration }
        try Self.validate(config)
        let raw = try MLX.loadArrays(url: directory.appendingPathComponent("model.safetensors"))
        var fixed = [String: MLXArray]()
        var packed = [String: (MLXArray, MLXArray, MLXArray?)]()
        func tensor(_ name: String, _ shape: [Int]) throws -> MLXArray {
            guard let t = raw[name], t.shape == shape, t.dtype == .bfloat16
            else { throw Failure.invalidTensor(name) }
            return t
        }
        func matrix(_ name: String, _ rows: Int, _ cols: Int) throws {
            let weight = try tensor(name + ".weight", [rows, cols])
            packed[name] = MLX.quantized(weight, groupSize: 64, bits: 4)
        }
        func keep(_ name: String, _ shape: [Int]) throws {
            fixed[name] = try tensor(name, shape)
        }
        try matrix("fc", 2048, 10240)
        try keep("hidden_norm.weight", [2048])
        try keep("norm.weight", [2048])
        try matrix("candidate_selector.hidden_projection", 256, 2048)
        for name in ["predecessor", "successor"] {
            try keep("candidate_selector." + name + "_codebook", [248320, 256])
        }
        for i in 0..<5 {
            let b = "layers.\(i)."
            for n in ["input_layernorm", "post_attention_layernorm"] {
                try keep(b + n + ".weight", [2048])
            }
            for n in ["attention_conv", "mlp_conv"] {
                try keep(b + n + ".base_kernel", [2, 2, 2048])
                try matrix(b + n + ".kernel_projection", 512, 2048)
            }
            for n in ["q", "k"] { try keep(b + "self_attn." + n + "_norm.weight", [128]) }
            for n in ["q", "o"] { try matrix(b + "self_attn." + n + "_proj", 2048, 2048) }
            for n in ["k", "v"] { try matrix(b + "self_attn." + n + "_proj", 256, 2048) }
            for n in ["gate", "up"] { try matrix(b + "mlp." + n + "_proj", 6144, 2048) }
            try matrix(b + "mlp.down_proj", 2048, 6144)
        }
        eval(Array(fixed.values) + packed.values.flatMap { [$0.0, $0.1, $0.2!] })
        tensors = fixed
        projections = packed
    }
}
