#if Xe
import AFMKitCore
import AFMKitEmbeddings
import AFMKitInference
import AFMKitXe
import AFMOpenAICompat
import Foundation
import XCTest

/// Opt-in qualification with local files only. A configured device must be present.
final class HardwareTests: XCTestCase {
    private func config(_ variable: String) throws -> XeConfiguration {
        guard let path = ProcessInfo.processInfo.environment[variable] else {
            throw XCTSkip("Set \(variable) to a local GGUF.")
        }
        return try config(file: URL(fileURLWithPath: path))
    }

    private func config(file: URL) throws -> XeConfiguration {
        let env = ProcessInfo.processInfo.environment
        let pci = try XCTUnwrap(env["AFMKIT_XE_PCI"])
        let backend = try XCTUnwrap(XeBackend(rawValue: env["AFMKIT_XE_BACKEND"] ?? "vulkan"))
        let device = try XCTUnwrap(XeDevice.available().first { $0.backend == backend && $0.pciAddress == pci })
        print("Xe test device: \(device)")
        return try XeConfiguration(modelID: "local", file: file, pciAddress: pci, contextSize: 2048, backend: backend)
    }

    func testImportedMLXChat() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFMKIT_XE_MLX"] else {
            throw XCTSkip("Set AFMKIT_XE_MLX to a local MLX chat checkpoint directory.")
        }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).gguf")
        let config = try config(file: file)
        try XeMLXImporter.convert(checkpoint: URL(fileURLWithPath: path), to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let registry = AFMProviderRegistry()
        try registry.register(XeProvider(models: [config]))
        let engine = try AFMEngine(providerID: "xe", modelID: "local", registry: registry)
        try await engine.load()
        let response = try await engine.respond(
            to: [Message(role: "user", content: "What is the capital of France? Reply with just the city name.")],
            .init(temperature: 0, maxTokens: 24))
        XCTAssertTrue(response.content.lowercased().contains("paris"))
        await engine.unload()
    }

    func testChat() async throws {
        let config = try config("AFMKIT_XE_CHAT")
        let registry = AFMProviderRegistry()
        try registry.register(XeProvider(models: [config]))
        let engine = try AFMEngine(providerID: "xe", modelID: "local", registry: registry)
        let descriptor = try await engine.load()
        XCTAssertEqual(descriptor, config.descriptor)
        let messages = [Message(role: "user", content: "What is the capital of France? Reply with just the city name.")]
        let options = GenerationConfig(temperature: 0, maxTokens: 24)
        let response = try await engine.respond(to: messages, options)
        print("Xe response: \(response.content), tokens: \(response.promptTokens) + \(response.completionTokens)")
        XCTAssertTrue(response.content.lowercased().contains("paris"))
        XCTAssertGreaterThan(response.promptTokens, 0)
        XCTAssertTrue((1...24).contains(response.completionTokens))
        var streamed = ""
        for try await delta in engine.streamRespond(to: messages, options) { streamed += delta }
        XCTAssertEqual(streamed, response.content)
        let short = try await engine.respond(to: messages, .init(temperature: 0, maxTokens: 1))
        XCTAssertEqual(short.completionTokens, 1)
        XCTAssertEqual(short.finishReason, .length)
        let stopped = try await engine.respond(to: messages, .init(temperature: 0, maxTokens: 24, stop: ["Paris"]))
        XCTAssertEqual(stopped.finishReason, .stop)
        XCTAssertFalse(stopped.content.contains("Paris"))
        do {
            _ = try await engine.respond(to: messages, .init(maxTokens: Int.max))
            XCTFail("Output budget should be rejected before decoding")
        } catch AFMError.invalidRequest {}

        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await engine.respond(to: messages, options)
        }
        do {
            _ = try await cancelled.value
            XCTFail("Cancelled request succeeded")
        } catch is CancellationError {}
        let replay = try await engine.respond(to: messages, options)
        XCTAssertEqual(replay.content, response.content)
        await engine.unload()

        let other: XeBackend = config.backend == .vulkan ? .sycl : .vulkan
        if !XeDevice.available().contains(where: { $0.pciAddress == config.pciAddress && $0.backend == other }) {
            let mismatch = try XeConfiguration(modelID: "other", file: config.file,
                                               pciAddress: config.pciAddress, backend: other)
            do {
                _ = try await XeLanguageModel(configuration: mismatch).load()
                XCTFail("A different backend on the same PCI address must not be selected")
            } catch AFMError.unavailable {}
        }
        let missing = try XeConfiguration(modelID: "missing", file: config.file, pciAddress: "ffff:ff:1f.7", backend: config.backend)
        let unbound = XeLanguageModel(configuration: missing)
        do {
            _ = try await unbound.load()
            XCTFail("A missing device must not fall back to another GPU or CPU")
        } catch AFMError.unavailable {}
    }

    func testEmbeddings() async throws {
        let backend = try XeEmbeddingBackend(configuration: config("AFMKIT_XE_EMBED"))
        let resolver = backend.resolver(createdEpoch: 0)
        let (entry, model) = try await resolver.resolve(requestedModelID: "local")
        XCTAssertEqual(entry.backend, .xe)
        XCTAssertEqual(entry.nativeDimension, 1024)
        let question = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the capital of France?"
        let result = try await model.embed([question, "Paris is the capital of France.", "A violin is a string instrument."])
        XCTAssertEqual(result.vectors.count, 3)
        XCTAssertEqual(result.truncatedInputCount, 0)
        func dot(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map(*).reduce(0, +) }
        for vector in result.vectors {
            XCTAssertEqual(vector.count, entry.nativeDimension)
            XCTAssertEqual(dot(vector, vector), 1, accuracy: 0.0001)
        }
        let vectors = result.vectors
        let related = dot(vectors[0], vectors[1])
        let unrelated = dot(vectors[0], vectors[2])
        print("Xe embedding: \(entry.nativeDimension) dimensions, cosine \(related) vs \(unrelated)")
        XCTAssertGreaterThan(related, unrelated)
        let ids = try await backend.tokenize(text: question)
        let fromIDs = try await model.embedTokenIDs([ids])
        XCTAssertEqual(fromIDs.tokenCounts, [ids.count])
        XCTAssertEqual(result.tokenCounts[0], ids.count)
        XCTAssertEqual(dot(vectors[0], fromIDs.vectors[0]), 1, accuracy: 0.0001)
        // Exercise consecutive asynchronous copies across microbatch boundaries.
        let long = Array(repeating: ids[0], count: 1025)
        let longer = try await model.embedTokenIDs([Array(long.prefix(513)), long, ids, long])
        XCTAssertEqual(longer.tokenCounts, [513, 1025, ids.count, 1025])
        XCTAssertEqual(dot(vectors[0], longer.vectors[2]), 1, accuracy: 0.0001)
        XCTAssertEqual(dot(longer.vectors[1], longer.vectors[3]), 1, accuracy: 0.0001)
        for invalid in [[], [-1], [Int.max], Array(repeating: 1, count: entry.maxInputTokens + 1)] {
            do {
                _ = try await model.embedTokenIDs([invalid])
                XCTFail("Expected invalid token sequence to fail")
            } catch EmbeddingError.invalidInput {}
        }
    }
}
#endif
