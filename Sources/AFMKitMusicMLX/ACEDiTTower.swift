// Swift implementation of the ACE Music V1 Flash DiT towers.
// Adapted from ACE-Music/ACE-Music-V1-Flash, acemusic/backend/mlx/dit.py (Apache-2.0).

import Foundation
import MLX
import MLXLLM
import MLXNN

struct ACEDiTError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { "ACE Music DiT: " + message }
}

struct ACEDiTTower {
    struct Config: Decodable {
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let num_key_value_heads: Int
        let head_dim: Int
        let linear_num_key_heads: Int
        let linear_num_value_heads: Int
        let linear_key_head_dim: Int
        let linear_value_head_dim: Int
        let linear_conv_kernel_dim: Int
        let rms_norm_eps: Float
        let full_attention_interval: Int?
        struct Rope: Decodable {
            let rope_theta: Float?
            let partial_rotary_factor: Float?
        }
        let rope_parameters: Rope?
        var ropeBase: Float { rope_parameters?.rope_theta ?? 100_000 }
        var rotary: Int { Int(Float(head_dim) * (rope_parameters?.partial_rotary_factor ?? 0.25)) }
    }

    private let config: Config
    private let layers: [[String: MLXArray]]
    private let norm: MLXArray
    private let bidirectional: Bool

    init(_ config: Config, weights: [String: MLXArray], prefix: String, norm: String,
         bidirectional: Bool) throws {
        let c = config
        let h = c.hidden_size
        guard (1...64).contains(c.num_hidden_layers),
              (1...16384).contains(h),
              (1...256).contains(c.num_attention_heads),
              (1...256).contains(c.num_key_value_heads),
              (1...256).contains(c.linear_num_key_heads),
              (1...256).contains(c.linear_num_value_heads),
              (1...512).contains(c.head_dim),
              (1...512).contains(c.linear_value_head_dim),
              (32...512).contains(c.linear_key_head_dim), c.linear_key_head_dim % 32 == 0,
              (1...64).contains(c.linear_conv_kernel_dim), c.rms_norm_eps > 0,
              c.linear_num_value_heads % c.linear_num_key_heads == 0,
              c.num_attention_heads % c.num_key_value_heads == 0,
              c.ropeBase > 0, (0...1).contains(c.rope_parameters?.partial_rotary_factor ?? 0.25),
              c.rotary > 0, c.rotary % 2 == 0, (c.full_attention_interval ?? 4) > 0,
              let finalNorm = weights[norm], finalNorm.shape == [h] else {
            throw ACEDiTError("incompatible \(prefix) configuration")
        }
        self.config = c
        self.norm = finalNorm
        self.bidirectional = bidirectional
        var layers = [[String: MLXArray]]()
        for i in 0..<c.num_hidden_layers {
            let path = prefix + ".transformer.layers.\(i)."
            var layer = [String: MLXArray]()
            func load(_ name: String, _ expected: [Int]) throws {
                guard let tensor = weights[path + name], tensor.shape == expected else {
                    throw ACEDiTError("missing or incompatible \(path + name), expected \(expected)")
                }
                layer[name] = tensor.asType(name == "refiner_scale" ? .float32 : .bfloat16)
            }
            try load("input_layernorm.weight", [h])
            try load("post_attention_layernorm.weight", [h])
            guard let intermediate = weights[path + "mlp.gate_proj.weight"]?.shape.first else {
                throw ACEDiTError("missing MLP in \(path)")
            }
            try load("mlp.gate_proj.weight", [intermediate, h])
            try load("mlp.up_proj.weight", [intermediate, h])
            try load("mlp.down_proj.weight", [h, intermediate])
            let full = (i + 1) % (c.full_attention_interval ?? 4) == 0
            if full {
                let q = c.num_attention_heads * c.head_dim
                let kv = c.num_key_value_heads * c.head_dim
                try load("self_attn.q_proj.weight", [q * 2, h])
                try load("self_attn.k_proj.weight", [kv, h])
                try load("self_attn.v_proj.weight", [kv, h])
                try load("self_attn.o_proj.weight", [h, q])
                try load("self_attn.q_norm.weight", [c.head_dim])
                try load("self_attn.k_norm.weight", [c.head_dim])
            } else {
                let v = c.linear_num_value_heads * c.linear_value_head_dim
                let combined = v + 2 * c.linear_num_key_heads * c.linear_key_head_dim
                try load("linear_attn.in_proj_qkv.weight", [combined, h])
                try load("linear_attn.in_proj_z.weight", [v, h])
                try load("linear_attn.in_proj_a.weight", [c.linear_num_value_heads, h])
                try load("linear_attn.in_proj_b.weight", [c.linear_num_value_heads, h])
                try load("linear_attn.A_log", [c.linear_num_value_heads])
                try load("linear_attn.dt_bias", [c.linear_num_value_heads])
                try load("linear_attn.norm.weight", [c.linear_value_head_dim])
                try load("linear_attn.out_proj.weight", [h, v])
                let conv = "linear_attn.conv1d.weight"
                try load(conv, [combined, 1, c.linear_conv_kernel_dim])
                layer[conv] = layer[conv]!.transposed(0, 2, 1)
            }
            if bidirectional && i >= 18 {
                let heads = full ? c.num_attention_heads : c.linear_num_key_heads
                let dim = full ? c.head_dim : c.linear_key_head_dim
                guard heads * dim == h else { throw ACEDiTError("unsupported refiner width in \(path)") }
                try load("refiner_scale", [])
                for name in ["refiner_key", "refiner_value"] {
                    try load(name, [16, h])
                    layer[name] = layer[name]!.reshaped(1, 16, heads, dim).transposed(0, 2, 1, 3)
                }
            }
            layers.append(layer)
        }
        self.layers = layers
    }

    private func rms(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        let offset = w.asType(.float32) + 1
        return MLXFast.rmsNorm(x.asType(.float32), weight: offset, eps: config.rms_norm_eps).asType(x.dtype)
    }

    // Some Metal backends materialize the full attention score matrix for
    // wide heads. Split only queries, keeping the entire song visible to each
    // row. Force each tile before constructing the next one to bound live work.
    static func fullAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
                              scale: Float, tile: Int = 512) throws -> MLXArray {
        var pieces = [MLXArray]()
        for start in stride(from: 0, to: q.dim(2), by: tile) {
            try Task.checkCancellation()
            let stop = min(q.dim(2), start + tile)
            let rows = q[0..., 0..., start..<stop, 0...]
            let part = MLXFast.scaledDotProductAttention(queries: rows, keys: k, values: v, scale: scale, mask: .none)
            try checkedEval(part)
            pieces.append(part)
        }
        return concatenated(pieces, axis: 2)
    }

    // Internal batches always contain a single, unpadded sequence.
    private func attention(_ x: MLXArray, _ weights: [String: MLXArray]) throws -> (MLXArray, MLXArray) {
        let length = x.dim(1)
        let d = config.head_dim
        func project(_ name: String) -> MLXArray {
            matmul(x, weights["self_attn.\(name)_proj.weight"]!.T)
        }
        func rotate(_ x: MLXArray, _ name: String) -> MLXArray {
            let normalized = rms(x, weights["self_attn.\(name)_norm.weight"]!)
            return MLXFast.RoPE(normalized.transposed(0, 2, 1, 3), dimensions: config.rotary,
                                traditional: false, base: config.ropeBase, scale: 1, offset: 0)
        }
        let (q, gate) = project("q").reshaped(1, length, -1, 2 * d).split(axis: -1)
        let queries = rotate(q, "q")
        let keys = rotate(project("k").reshaped(1, length, -1, d), "k")
        let values = project("v").reshaped(1, length, -1, d).transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = bidirectional ? .none : .causal
        let scale = 1 / Float(d).squareRoot()
        let result: MLXArray
        if bidirectional && length > 4096 {
            result = try Self.fullAttention(queries, keys, values, scale: scale)
        } else {
            result = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        let gated = result.transposed(0, 2, 1, 3) * sigmoid(gate)
        let output = matmul(gated.reshaped(1, length, -1), weights["self_attn.o_proj.weight"]!.T)
        return (output, queries)
    }

    private func recurrent(_ x: MLXArray, _ weights: [String: MLXArray]) -> (MLXArray, MLXArray) {
        let length = x.dim(1)
        let hk = config.linear_num_key_heads, dk = config.linear_key_head_dim
        let hv = config.linear_num_value_heads, dv = config.linear_value_head_dim
        func project(_ name: String) -> MLXArray {
            matmul(x, weights["linear_attn.in_proj_\(name).weight"]!.T)
        }
        let qkv = project("qkv")
        let pad = MLXArray.zeros([1, config.linear_conv_kernel_dim - 1, qkv.dim(2)], dtype: x.dtype)
        let convolved = conv1d(concatenated([pad, qkv], axis: 1),
                               weights["linear_attn.conv1d.weight"]!, groups: qkv.dim(2))
        let parts = silu(convolved).split(indices: [hk * dk, 2 * hk * dk], axis: -1)
        let q = parts[0].reshaped(1, length, hk, dk)
        let k = parts[1].reshaped(1, length, hk, dk)
        let v = parts[2].reshaped(1, length, hv, dv)
        func unit(_ z: MLXArray) -> MLXArray {
            let inv = rsqrt((z * z).sum(axis: -1, keepDims: true) + 1e-6)
            return (z * inv).asType(.float32)
        }
        let beta = sigmoid(project("b")).asType(.float32)
        let step = softplus(project("a").asType(.float32) + weights["linear_attn.dt_bias"]!)
        let logRate = weights["linear_attn.A_log"]!.asType(.float32)
        let state = MLXArray.zeros([1, hv, dv, dk], dtype: .float32)
        let (output, _) = musicGatedDelta(
            q: unit(q) / Float(dk).squareRoot(), k: unit(k), v: v.asType(.float32),
            g: exp(-exp(logRate) * step), beta: beta, state: state)
        let rounded = output.asType(x.dtype).asType(.float32)
        let normalized = MLXFast.rmsNorm(rounded, weight: MLXArray.ones([dv], dtype: .float32),
                                         eps: config.rms_norm_eps).asType(x.dtype)
        let z = silu(project("z").reshaped(1, length, hv, dv).asType(.float32))
        let gated = (normalized * weights["linear_attn.norm.weight"]! * z).asType(x.dtype)
        return (matmul(gated.reshaped(1, length, -1), weights["linear_attn.out_proj.weight"]!.T),
                q.transposed(0, 2, 1, 3))
    }

    func callAsFunction(_ sequence: MLXArray, audioStart: Int = 0, staged: Bool = false,
                        beforeLastMLP: Bool = false) throws -> MLXArray {
        var x = sequence.expandedDimensions(axis: 0)
        let length = sequence.dim(0)
        let reverse = MLXArray((0..<length).reversed().map(Int32.init))
        for (index, weights) in layers.enumerated() {
            try Task.checkCancellation()
            let input = rms(x, weights["input_layernorm.weight"]!)
            var update: MLXArray
            let query: MLXArray
            if weights["self_attn.q_proj.weight"] != nil {
                (update, query) = try attention(input, weights)
            } else if bidirectional && !index.isMultiple(of: 2) {
                let (value, reversedQuery) = recurrent(input.take(reverse, axis: 1), weights)
                update = value.take(reverse, axis: 1)
                query = reversedQuery.take(reverse, axis: 2)
            } else {
                (update, query) = recurrent(input, weights)
            }
            if let scale = weights["refiner_scale"] {
                let delta = MLXFast.scaledDotProductAttention(
                    queries: query[0..., 0..., audioStart..., 0...], keys: weights["refiner_key"]!,
                    values: weights["refiner_value"]!, scale: 1 / Float(query.dim(3)).squareRoot(), mask: nil)
                let flat = delta.transposed(0, 2, 1, 3).reshaped(1, length - audioStart, -1)
                let adjustment = (flat.asType(.float32) * scale).asType(update.dtype)
                let refined = update[0..., audioStart..., 0...] + adjustment
                update = concatenated([update[0..., ..<audioStart, 0...], refined], axis: 1)
            }
            x = x + update
            if beforeLastMLP && index == layers.count - 1 { return x[0] }
            x = feedForward(x, weights)
            // Keep the full context and math intact while bounding the lazy
            // graph for long songs. Do not keep multiple layers in flight.
            if staged && length > 1024 { try checkedEval(x) }
        }
        return rms(x, norm)[0]
    }

    private func feedForward(_ x: MLXArray, _ weights: [String: MLXArray]) -> MLXArray {
        let hidden = rms(x, weights["post_attention_layernorm.weight"]!)
        let gates = silu(matmul(hidden, weights["mlp.gate_proj.weight"]!.T))
        let up = matmul(hidden, weights["mlp.up_proj.weight"]!.T)
        return x + matmul(gates * up, weights["mlp.down_proj.weight"]!.T)
    }

    /// Same FP32 merge and BF16 projection as the exported adapter. Only
    /// the low-rank pairs are differentiation arguments.
    func adaptedTail(_ residual: MLXArray, factors: [MLXArray]) -> MLXArray {
        var last = layers[layers.count - 1]
        for (index, projection) in ACEDiTTrainer.projections.enumerated() {
            let key = "mlp.\(projection).weight"
            let weight = last[key]!
            let delta = matmul(factors[2 * index + 1], factors[2 * index])
            last[key] = (weight.asType(.float32) + delta).asType(weight.dtype)
        }
        return rms(feedForward(residual, last), norm)
    }
}
