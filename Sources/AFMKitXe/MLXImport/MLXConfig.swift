import Foundation

struct MLXConfig: Decodable {
    struct Quantization: Decodable {
        let bits, groupSize: Int
        let mode: String?
    }
    struct Scaling: Decodable {
        let ropeType: String
        let factor, lowFreqFactor, highFreqFactor: Float
        let originalMaxPositionEmbeddings: Int
    }

    let modelType, hiddenAct: String
    let hiddenSize, intermediateSize, numHiddenLayers, vocabSize: Int
    let numAttentionHeads, numKeyValueHeads, maxPositionEmbeddings: Int
    let headDim: Int?
    let tieWordEmbeddings, attentionBias, mlpBias: Bool?
    let useSlidingWindow: Bool?
    let rmsNormEps, ropeTheta: Float
    let ropeScaling: Scaling?
    let quantization: Quantization
    let quantizationConfig: Quantization?

    static func read(from directory: URL) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try decoder.decode(Self.self, from: data)
        try config.validate()
        return config
    }

    private func validate() throws {
        let q = quantization
        guard ["llama", "qwen3"].contains(modelType), hiddenAct == "silu",
              attentionBias != true, mlpBias != true, useSlidingWindow != true,
              q.bits == 4, [32, 64, 128].contains(q.groupSize), (q.mode ?? "affine") == "affine" else {
            throw ImportFailure("Expected dense Llama or Qwen3 with MLX affine 4-bit groups of 32, 64 or 128.")
        }
        if let other = quantizationConfig {
            guard other.bits == q.bits, other.groupSize == q.groupSize, (other.mode ?? "affine") == "affine" else {
                throw ImportFailure("Conflicting quantization settings.")
            }
        }
        // Bound dimensions before any size arithmetic or allocation.
        guard (1...256).contains(numHiddenLayers), (1...1024).contains(numAttentionHeads),
              (1...numAttentionHeads).contains(numKeyValueHeads), numAttentionHeads % numKeyValueHeads == 0,
              (1...65536).contains(hiddenSize), (1...262144).contains(intermediateSize),
              (1...524288).contains(vocabSize), (32...16777216).contains(maxPositionEmbeddings),
              hiddenSize % numAttentionHeads == 0, hiddenSize % q.groupSize == 0,
              intermediateSize % q.groupSize == 0, (32...512).contains(width), width % 2 == 0,
              (modelType == "qwen3" || attentionSize == hiddenSize), attentionSize % q.groupSize == 0,
              ropeTheta > 0, rmsNormEps > 0 else {
            throw ImportFailure("Unsupported dimensions or attention settings.")
        }
        if let s = ropeScaling {
            guard modelType == "llama", s.ropeType == "llama3", s.originalMaxPositionEmbeddings > 0,
                  s.factor >= 1, s.lowFreqFactor > 0, s.highFreqFactor > s.lowFreqFactor else {
                throw ImportFailure("Expected Llama 3 rotary scaling.")
            }
        }
    }

    private var width: Int { headDim ?? hiddenSize / numAttentionHeads }
    private var attentionSize: Int { width * numAttentionHeads }

    func metadata(format: XeMLXImporter.Format) -> GGUFHeader {
        var h = GGUFHeader()
        h.set("general.architecture", modelType)
        h.set("general.type", "model")
        h.set("general.name", "MLX \(modelType)")
        h.set("general.file_type", format == .q4_1 ? 3 : 1)
        h.set("general.quantization_version", 2)
        h.set("\(modelType).block_count", numHiddenLayers)
        h.set("\(modelType).context_length", maxPositionEmbeddings)
        h.set("\(modelType).embedding_length", hiddenSize)
        h.set("\(modelType).feed_forward_length", intermediateSize)
        h.set("\(modelType).attention.head_count", numAttentionHeads)
        h.set("\(modelType).attention.head_count_kv", numKeyValueHeads)
        h.set("\(modelType).attention.layer_norm_rms_epsilon", rmsNormEps)
        h.set("\(modelType).attention.key_length", width)
        h.set("\(modelType).attention.value_length", width)
        h.set("\(modelType).rope.dimension_count", width)
        h.set("\(modelType).rope.freq_base", ropeTheta)
        h.set("\(modelType).vocab_size", vocabSize)
        return h
    }

    private func rotaryFactors(_ s: Scaling) -> [Float] {
        (0..<(width / 2)).map { i in
            let frequency = 1 / pow(ropeTheta, Float(i * 2) / Float(width))
            // Round 2π to nearest Float, matching the reference tensor calculation.
            let wavelength = Float(2 * Double.pi) * (1 / frequency)
            let cycles = Float(s.originalMaxPositionEmbeddings) / wavelength
            if cycles >= s.highFreqFactor { return 1 }
            if cycles <= s.lowFreqFactor { return s.factor }
            let blend = (cycles - s.lowFreqFactor) / (s.highFreqFactor - s.lowFreqFactor)
            return 1 / ((1 - blend) / s.factor + blend)
        }
    }

    func plan(tensors: inout [String: SafeTensors.Tensor], format: XeMLXImporter.Format) throws -> [GGUFTensor] {
        var plan = [GGUFTensor]()
        let group = quantization.groupSize
        let kv = width * numKeyValueHeads

        func take(_ key: String, _ dtype: String, _ shape: [Int]) throws -> Data {
            guard let tensor = tensors.removeValue(forKey: key), tensor.dtype == dtype, tensor.shape == shape else {
                throw ImportFailure("Missing or incompatible tensor \(key), expected \(dtype) \(shape).")
            }
            return tensor.bytes
        }
        func norm(_ source: String, _ target: String, size: Int) throws {
            let key = source + ".weight"
            let dtype = tensors[key]?.dtype ?? ""
            guard ["F16", "BF16", "F32"].contains(dtype) else { throw ImportFailure("Invalid norm: \(key)") }
            let data = try take(key, dtype, [size])
            let values = data.withUnsafeBytes { bytes in
                (0..<size).map { i -> Float in
                    if dtype == "F32" { return bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self) }
                    let bits = bytes.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self)
                    return dtype == "BF16" ? Float(bitPattern: UInt32(bits) << 16) : Float(Float16(bitPattern: bits))
                }
            }
            guard values.allSatisfy(\.isFinite) else { throw ImportFailure("Invalid norm: \(source)") }
            plan.append(.vector(target + ".weight", values))
        }
        func matrix(_ source: String, _ target: String, rows: Int, columns: Int, rotary: Bool = false) throws {
            let coefficients = [rows, columns / group]
            let dtype = tensors[source + ".scales"]?.dtype ?? ""
            guard dtype == "F16" || dtype == "BF16" else { throw ImportFailure("Expected affine scales for \(source).") }
            let matrix = try MLXMatrix(
                weights: take(source + ".weight", "U32", [rows, columns / 8]),
                scales: take(source + ".scales", dtype, coefficients),
                biases: take(source + ".biases", dtype, coefficients), bfloat: dtype == "BF16",
                rows: rows, columns: columns, group: group, headWidth: rotary ? width : nil)
            plan.append(matrix.tensor(target + ".weight", format: format))
        }

        if let s = ropeScaling { plan.append(.vector("rope_freqs.weight", rotaryFactors(s))) }
        try matrix("model.embed_tokens", "token_embd", rows: vocabSize, columns: hiddenSize)
        if tieWordEmbeddings != true { try matrix("lm_head", "output", rows: vocabSize, columns: hiddenSize) }
        try norm("model.norm", "output_norm", size: hiddenSize)
        for layer in 0..<numHiddenLayers {
            let src = "model.layers.\(layer)."
            let dst = "blk.\(layer)."
            try norm(src + "input_layernorm", dst + "attn_norm", size: hiddenSize)
            try norm(src + "post_attention_layernorm", dst + "ffn_norm", size: hiddenSize)
            if modelType == "qwen3" {
                try norm(src + "self_attn.q_norm", dst + "attn_q_norm", size: width)
                try norm(src + "self_attn.k_norm", dst + "attn_k_norm", size: width)
            }
            try matrix(src + "self_attn.q_proj", dst + "attn_q", rows: attentionSize, columns: hiddenSize, rotary: modelType == "llama")
            try matrix(src + "self_attn.k_proj", dst + "attn_k", rows: kv, columns: hiddenSize, rotary: modelType == "llama")
            try matrix(src + "self_attn.v_proj", dst + "attn_v", rows: kv, columns: hiddenSize)
            try matrix(src + "self_attn.o_proj", dst + "attn_output", rows: hiddenSize, columns: attentionSize)
            try matrix(src + "mlp.gate_proj", dst + "ffn_gate", rows: intermediateSize, columns: hiddenSize)
            try matrix(src + "mlp.up_proj", dst + "ffn_up", rows: intermediateSize, columns: hiddenSize)
            try matrix(src + "mlp.down_proj", dst + "ffn_down", rows: hiddenSize, columns: intermediateSize)
        }
        return plan
    }
}

private extension GGUFTensor {
    static func vector(_ name: String, _ values: [Float]) -> Self {
        Self(name: name, dimensions: [values.count], type: .f32) { file in
            try values.withUnsafeBytes { try file.write(contentsOf: $0) }
        }
    }
}
