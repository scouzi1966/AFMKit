#if Xe
import AFMKitCore
import AFMKitEmbeddings
import CAFMKitLlama
import Foundation

/// Last-token pooling for decoder-only embedding models such as Qwen3-Embedding.
/// The host supplies any task-specific query instruction as part of the input.
public actor XeEmbeddingBackend: EmbeddingBackend, AFMTextTokenizing {
    public nonisolated let modelID: String
    public nonisolated let nativeDimension: Int
    public nonisolated let maxInputTokens: Int
    private let backend: XeBackend
    private let runtime: XeRuntime

    public init(configuration: XeConfiguration) throws {
        let loaded = try XeRuntime(configuration, embedding: true)
        guard llama_pooling_type(loaded.context) == LLAMA_POOLING_TYPE_LAST else {
            throw EmbeddingError.backendUnavailable(id: configuration.modelID, reason: "Last-token pooling required.")
        }
        modelID = configuration.modelID
        backend = configuration.backend
        nativeDimension = Int(llama_model_n_embd_inp(loaded.model))
        maxInputTokens = configuration.contextSize
        runtime = loaded
    }

    public nonisolated func resolver(createdEpoch: Int) -> PreloadedEmbeddingResolver {
        let entry = EmbeddingModelEntry(
            id: modelID, backend: .xe, nativeDimension: nativeDimension, supportsMatryoshka: false,
            pooling: .lastToken, normalized: true, maxInputTokens: maxInputTokens,
            description: "Local GGUF embedding via \(backend.rawValue)", createdEpoch: createdEpoch)
        return PreloadedEmbeddingResolver(entry: entry, backend: self)
    }

    public func tokenize(text: String) throws -> [Int] {
        try runtime.tokens(text).map(Int.init)
    }

    public func embed(_ inputs: [String]) throws -> EmbedResult {
        try evaluate(inputs) { text in
            guard !text.isEmpty else { throw EmbeddingError.invalidInput("Empty text.") }
            return try runtime.tokens(text)
        }
    }

    /// IDs are consumed exactly as supplied, including any model-specific special tokens.
    public func embedTokenIDs(_ inputs: [[Int]]) throws -> EmbedResult {
        let size = Int(llama_vocab_n_tokens(runtime.vocabulary))
        return try evaluate(inputs) { ids in
            guard ids.count <= maxInputTokens, ids.allSatisfy({ (0..<size).contains($0) }) else {
                throw EmbeddingError.invalidInput("Invalid token IDs or sequence too long.")
            }
            return ids.map(Int32.init)
        }
    }

    private func evaluate<Input>(_ inputs: [Input], encode: (Input) throws -> [Int32]) throws -> EmbedResult {
        guard !inputs.isEmpty else { throw EmbeddingError.invalidInput("Empty batch.") }
        var vectors = [[Float]]()
        var counts = [Int]()
        for input in inputs {
            try Task.checkCancellation()
            let ids = try encode(input)
            guard !ids.isEmpty else { throw EmbeddingError.invalidInput("Empty sequence.") }
            runtime.reset()
            try runtime.decode(ids)
            guard let ptr = llama_get_embeddings_seq(runtime.context, 0) else {
                throw EmbeddingError.internalFailure
            }
            let values = Array(UnsafeBufferPointer(start: ptr, count: nativeDimension))
            let vector = EmbeddingMath.l2Normalize(values)
            guard vector.allSatisfy(\.isFinite), vector.contains(where: { $0 != 0 }) else {
                throw EmbeddingError.internalFailure
            }
            vectors.append(vector)
            counts.append(ids.count)
        }
        return EmbedResult(vectors: vectors, tokenCounts: counts)
    }
}
#endif
