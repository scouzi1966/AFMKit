#if Xe
import AFMKitCore
import CAFMKitLlama
import Foundation

/// Only the host's catalog is addressable through the provider registry.
public struct XeProvider: AFMProviderFactory {
    public let descriptor = AFMProviderDescriptor(id: "xe", displayName: "Xe GGUF", privacyBoundary: .device)
    private let models: [XeConfiguration]

    public init(models: [XeConfiguration]) throws {
        guard Set(models.map(\.modelID)).count == models.count else {
            throw AFMError.invalidRequest("Duplicate Xe model ID.")
        }
        self.models = models
    }

    public func modelDescriptors() async throws -> [AFMModelDescriptor] { models.map(\.descriptor) }

    public func makeModel(id: AFMModelID, configuration: AFMProviderConfiguration) throws -> AnyAFMModel {
        guard configuration.values.isEmpty else {
            throw AFMError.invalidRequest("Configure Xe models when registering the provider.")
        }
        guard let config = models.first(where: { $0.modelID == id.rawValue }) else {
            throw AFMError.modelNotFound(provider: descriptor.id, model: id)
        }
        return AnyAFMModel(XeLanguageModel(configuration: config))
    }
}

/// Requests run serially on one resident model. Each prompt starts with fresh KV state.
public actor XeLanguageModel: AFMModel, AFMTextTokenizing {
    public nonisolated let descriptor: AFMModelDescriptor
    private let config: XeConfiguration
    private var runtime: XeRuntime?

    public init(configuration: XeConfiguration) {
        config = configuration
        descriptor = configuration.descriptor
    }

    public func availability() -> AFMModelAvailability {
        if runtime != nil { return .available }
        guard FileManager.default.isReadableFile(atPath: config.file.path) else {
            return .unavailable(reason: "GGUF is not readable.")
        }
        guard XeDevice.available().contains(where: { $0.backend == config.backend && $0.pciAddress == config.pciAddress }) else {
            return .unavailable(reason: "\(config.backend.rawValue) device is unavailable.")
        }
        return .available
    }

    private func session() throws -> XeRuntime {
        try Task.checkCancellation()
        if let runtime { return runtime }
        let loaded = try XeRuntime(config)
        guard llama_model_chat_template(loaded.model, nil) != nil else {
            throw AFMError.loadingFailed("Expected a chat GGUF with a template.")
        }
        try Task.checkCancellation()
        runtime = loaded
        return loaded
    }

    public func load(progress: (@Sendable (Double) -> Void)?) throws -> AFMModelDescriptor {
        progress?(0)
        _ = try session()
        progress?(1)
        return descriptor
    }

    public func unload() async { runtime = nil }

    public func tokenize(text: String) throws -> [Int] {
        try session().tokens(text).map(Int.init)
    }

    public func respond(to request: AFMRequest) throws -> AFMModelResponse {
        try generate(request) { _ in }
    }

    public nonisolated func streamResponse(to request: AFMRequest) -> AsyncThrowingStream<AFMGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    _ = try await self.generate(request) { event in
                        if case .terminated = continuation.yield(event) { throw CancellationError() }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func generate(
        _ request: AFMRequest, emit: @Sendable (AFMGenerationEvent) throws -> Void
    ) throws -> AFMModelResponse {
        try request.validateXe()
        let engine = try session()
        let prompt = try engine.prompt(request.messages)
        let space = config.contextSize - prompt.count
        let limit = request.options.maximumResponseTokens ?? min(256, space)
        guard limit > 0, limit <= space else {
            throw AFMError.invalidRequest("Prompt and requested output exceed context.")
        }
        let sampler = try xeSampler(request.options, prompt: prompt)
        defer { llama_sampler_free(sampler) }
        engine.reset()
        try engine.decode(prompt)
        var output = XeOutput(stops: request.options.stopSequences)
        var response = AFMModelResponse(usage: .init(inputTokens: prompt.count), finishReason: .length)
        var pendingCount = 0
        func publish(_ text: String) throws {
            guard !text.isEmpty else { return }
            response.text += text
            try emit(.responseText(action: .append, text: text, tokenCount: pendingCount))
            pendingCount = 0
        }
        for i in 0..<limit {
            try Task.checkCancellation()
            let token = llama_sampler_sample(sampler, engine.context, -1)
            guard token >= 0 else { throw AFMError.generationFailed("Sampling failed.") }
            response.usage.outputTokens += 1
            if llama_vocab_is_eog(engine.vocabulary, token) {
                response.finishReason = .stop
                break
            }
            pendingCount += 1
            try publish(output.append(engine.piece(token)))
            if output.stopped {
                response.finishReason = .stop
                break
            }
            if i + 1 < limit { try engine.decode([token]) }
        }
        try Task.checkCancellation()
        try publish(output.finish())
        try emit(.usage(response.usage))
        try emit(.completed(response.finishReason))
        return response
    }
}
#endif
