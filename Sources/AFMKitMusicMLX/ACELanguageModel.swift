// Swift adaptation of ACE Music V1 Flash, acemusic/lm/flash_loop.py (Apache-2.0).
// The model checkpoint is supplied separately by the caller.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private struct ACELanguageError: LocalizedError {
    private let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { "ACE Music language model: " + message }
}

/// One incremental decoding session. Calls append to the existing prompt until reset().
final class ACELanguageModel {
    private static let context = 24_576
    private static let width = 2_048
    private static let vocabulary = 280_845
    // Share the eight core layers, but give the second visit independent GDN and KV state.
    private static let visits = Array(0..<16) + Array(8..<24)

    private let model: Qwen3_5MoEModel
    private let loop: Loop
    private var cache: [any KVCache] = []
    private var reducedHead: (rows: [Int], projection: Linear)?

    static func validatePrecision(bits: Int?, folder: String) throws {
        // The original unquantized checkpoint uses "lm". Engine selects only MLX folders.
        guard folder != "lm" else { return }
        guard let bits, [4, 8].contains(bits),
              try NativeACEMusic.languageFolder(bits: String(bits)) == folder else {
            throw ACELanguageError("ACE Music quantization does not match the selected model \(folder).")
        }
    }

    init(directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Qwen3_5MoEConfiguration.self, from: data)
        let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let text = raw?["text_config"] as? [String: Any],
              text["tie_word_embeddings"] as? Bool == true,
              (text["num_experts"] as? Int ?? 0) == 0,
              (text["full_attention_interval"] as? Int ?? 4) == 4
        else { throw ACELanguageError("Expected a dense, tied Qwen3.5 Flash checkpoint.") }

        let dimensions = [
            "hidden_size": Self.width, "vocab_size": Self.vocabulary,
            "num_hidden_layers": 24, "intermediate_size": 6144, "num_attention_heads": 8,
            "num_key_value_heads": 2, "head_dim": 256, "linear_num_key_heads": 16,
            "linear_num_value_heads": 16, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        ]
        for (key, value) in dimensions where text[key] as? Int != value {
            throw ACELanguageError("Expected \(key) = \(value) for ACE Music V1 Flash.")
        }

        let quantization = raw?["quantization"] as? [String: Any]
        try Self.validatePrecision(bits: quantization?["bits"] as? Int, folder: directory.lastPathComponent)
        let backbone = Qwen3_5MoEModel(config)
        var weights = [String: MLXArray]()
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil)
        for file in files where file.pathExtension == "safetensors" {
            try Task.checkCancellation()
            try weights.merge(MLX.loadArrays(url: file)) { _, _ in
                throw ACELanguageError("Duplicate weights in \(file.lastPathComponent).")
            }
        }
        guard !weights.isEmpty else { throw ACELanguageError("Missing model weights.") }
        weights = backbone.sanitize(weights: weights)
        if let quant = quantization {
            guard let bits = quant["bits"] as? Int, [4, 8].contains(bits),
                  quant["group_size"] as? Int == 64,
                  (quant["mode"] as? String ?? "affine") == "affine"
            else { throw ACELanguageError("Expected MLX affine weights in groups of 64.") }
            MLXNN.quantize(
                model: backbone, groupSize: 64, bits: bits, mode: .affine,
                filter: { path, _ in weights[path + ".scales"] != nil })
        }
        try backbone.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        backbone.train(false)
        try checkedEval(backbone)
        self.model = backbone
        self.loop = try Loop(directory: directory.appendingPathComponent("loop"))
        reset()
    }

    func reset() {
        let first = model.newCache(parameters: nil)
        let second = model.newCache(parameters: nil)
        cache = Array(first.prefix(16)) + Array(second.dropFirst(8))
    }

    /// Return the final token's logits, in the caller's requested order for a restricted head.
    func logits(_ tokens: [Int], rows: [Int]? = nil) throws -> MLXArray {
        try Task.checkCancellation()
        guard !tokens.isEmpty, tokens.allSatisfy((0..<Self.vocabulary).contains) else {
            throw ACELanguageError("Empty prompt or invalid token ID.")
        }
        // Layer 3 is the first full-attention cache and records the absolute position.
        guard tokens.count <= Self.context - cache[3].offset else {
            throw ACELanguageError("Prompt and output exceed the \(Self.context)-token context.")
        }
        let head = try rows.map { try projection(for: $0) }
        var remaining = tokens[...]
        // Bound prefill memory. Only the last position needs an output projection.
        while remaining.count > 512 {
            _ = forward(remaining.prefix(512))
            try checkedEval(cache.flatMap { $0.state })
            try Task.checkCancellation()
            remaining = remaining.dropFirst(512)
        }
        let last = forward(remaining)[0..., remaining.count - 1, 0...]
        let logits = (head?(last) ?? model.projectLMHead(last)).reshaped(-1)
        try checkedEval(logits)
        return logits
    }

    private func forward(_ tokens: ArraySlice<Int>) -> MLXArray {
        let start = cache[3].offset
        let ids = MLXArray(tokens.map(Int32.init)).reshaped(1, -1)
        var write: MLXArray?
        return model.recurrentHidden(ids, visits: Self.visits, cache: cache) { position, h in
            if position == 8 {
                let injection = matmul(h, loop.projection.T) * loop.scale
                write = injection
                return loop.inject(injection, into: loop.initial[start..<(start + tokens.count)])
            }
            if position == 16, let write {
                return loop.inject(write, into: h)
            }
            return h
        }
    }

    /// Gather the quantized music rows once, including their per-group scales and biases.
    private func projection(for rows: [Int]) throws -> Linear {
        if let reducedHead, reducedHead.rows == rows { return reducedHead.projection }
        guard !rows.isEmpty, rows.allSatisfy((0..<Self.vocabulary).contains) else {
            throw ACELanguageError("Invalid output token IDs.")
        }
        let ids = MLXArray(rows.map(Int32.init))
        let table = model.tiedTokenTable
        let head: Linear
        if let quant = table as? QuantizedEmbedding {
            head = QuantizedLinear(
                weight: quant.weight[ids], scales: quant.scales[ids],
                biases: quant.biases.map { $0[ids] }, groupSize: quant.groupSize,
                bits: quant.bits, mode: quant.mode)
        } else {
            head = Linear(weight: table.weight[ids], bias: nil)
        }
        try checkedEval(head)
        reducedHead = (rows, head)
        return head
    }

    private struct Loop {
        let initial: MLXArray
        let projection: MLXArray
        let scale: MLXArray
        let decay: MLXArray
        let epsilon: Float?

        init(directory: URL) throws {
            let width = ACELanguageModel.width
            let context = ACELanguageModel.context
            let configURL = directory.appendingPathComponent("config.json")
            if FileManager.default.fileExists(atPath: configURL.path) {
                let data = try Data(contentsOf: configURL)
                let config = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                guard let config, (config["depth"] as? Int ?? 2) == 2,
                      (config["layout"] as? [Int] ?? [8, 8, 8]) == [8, 8, 8]
                else { throw ACELanguageError("Unsupported loop configuration.") }
                if config["injection"] as? String == "orthoinj" {
                    guard let eps = (config["ortho_eps"] as? NSNumber)?.floatValue,
                          eps.isFinite, eps > 0
                    else { throw ACELanguageError("Expected a positive finite ortho_eps.") }
                    epsilon = eps
                } else {
                    epsilon = nil
                }
            } else {
                epsilon = nil
            }

            let weights = try MLX.loadArrays(url: directory.appendingPathComponent("weights.safetensors"))
            guard let matrix = weights["projection.weight"], matrix.shape == [width, width],
                  let bias = weights["dt_bias"], bias.shape == [width],
                  let logA = weights["log_a"], logA.shape == [width]
            else { throw ACELanguageError("Missing or incompatible loop weights.") }
            let step = softplus(bias.asType(.float32))
            projection = matrix.asType(.bfloat16)
            scale = step.asType(.bfloat16)
            decay = MLX.exp(-step * MLX.exp(logA.asType(.float32))).asType(.bfloat16)

            let table = directory.appendingPathComponent("initial_state.safetensors")
            if FileManager.default.fileExists(atPath: table.path) {
                guard let state = try MLX.loadArrays(url: table)["initial_state"],
                      state.shape == [context, width]
                else { throw ACELanguageError("Incompatible initial loop state.") }
                initial = state
            } else {
                // The official checkpoint omits this deterministic table.
                initial = MLXRandom.normal([context, width], dtype: .bfloat16, key: MLXRandom.key(42))
                    / sqrt(Float(width))
            }
            try checkedEval(initial, projection, scale, decay)
        }

        func inject(_ write: MLXArray, into state: MLXArray) -> MLXArray {
            var retained = state * decay
            if let epsilon {
                let value = retained.asType(.float32)
                let anchor = write.asType(.float32)
                let dot = (value * anchor).sum(axis: -1, keepDims: true)
                let norm = (anchor * anchor).sum(axis: -1, keepDims: true)
                retained = (value - (dot / (norm + epsilon)) * anchor).asType(retained.dtype)
            }
            return retained + write
        }
    }
}
