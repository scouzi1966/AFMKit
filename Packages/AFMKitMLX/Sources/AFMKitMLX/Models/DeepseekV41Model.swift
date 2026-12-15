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
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [V41Sequence()] }
    var consumesHostTokenIDs: Bool { true }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        guard let sequence = cache.first as? V41Sequence, input.image == nil, input.video == nil else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 requires a single text sequence")
        }
        let ids = input.text.tokens.asArray(Int.self)
        guard !ids.isEmpty, ids.count + sequence.offset <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 expects a prompt of 1 to 32768 tokens")
        }
        let step = max(1, min(windowSize ?? 512, 512))
        for start in stride(from: 0, to: ids.count, by: step) {
            try Task.checkCancellation()
            let end = min(start + step, ids.count)
            let last = end == ids.count
            let output = try forward(Array(ids[start..<end]), sequence: sequence, logits: last)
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

    private func collapse(_ streams: MLXArray, _ pre: MLXArray) -> MLXArray {
        (streams.asType(.float32) * pre.expandedDimensions(axis: -1)).sum(axis: 1).asType(.bfloat16)
    }

    private func forward(_ ids: [Int], sequence: V41Sequence, logits: Bool) throws -> MLXArray {
        guard !ids.isEmpty, ids.allSatisfy({ (0..<129280).contains($0) }),
              sequence.offset + ids.count <= Self.contextLimit else {
            throw MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
        }
        let embedding = weights["embed.weight"].take(MLXArray(ids), axis: 0)
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [ids.count, 4, Self.width])
        var pre = broadcast(identity, to: [ids.count, 4])
        for (i, layer) in weights.layout.layers.enumerated() {
            let key = "layers.\(i)."
            if layer.engram != nil {
                streams = try engram.apply(streams, layer: i, tokens: ids, history: sequence.history)
            }
            // Unlike V4, each sublayer computes the *next* sublayer's pre-mix.
            let attnMix = mix(streams, prefix: key + "hc_attn")
            let input = MLXFast.rmsNorm(collapse(streams, pre), weight: weights[key + "attn_norm.weight"],
                                        eps: Self.epsilon)
            let attention = v41Attention(input, layer: i, offset: sequence.offset,
                                         weights: weights, cache: sequence.attention)
            // Intermediate prefill chunks only need the final attention state.
            if !logits && i == weights.layout.layers.count - 1 { break }
            streams = DeepseekV4Math.hcExpand4(blockOut: attention, residual: streams,
                post: attnMix.post, comb: attnMix.comb, hiddenSize: Self.width)
            let ffnMix = mix(streams, prefix: key + "hc_ffn")
            let hidden = MLXFast.rmsNorm(collapse(streams, attnMix.pre),
                weight: weights[key + "ffn_norm.weight"], eps: Self.epsilon)
            streams = DeepseekV4Math.hcExpand4(blockOut: weights.moe(hidden, layer: i), residual: streams,
                post: ffnMix.post, comb: ffnMix.comb, hiddenSize: Self.width)
            pre = ffnMix.pre
        }
        sequence.history = Array((sequence.history + ids).suffix(3))
        sequence.offset += ids.count
        guard logits else { return streams }
        let last = collapse(streams[(-1)...], pre[(-1)...])
        let norm = MLXFast.rmsNorm(last, weight: weights["norm.weight"], eps: Self.epsilon)
        return weights.linear(norm.asType(.float32), "head").reshaped(1, 1, -1)
    }
}
