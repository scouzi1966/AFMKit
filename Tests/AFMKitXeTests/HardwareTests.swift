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
        let env = ProcessInfo.processInfo.environment
        guard let path = env[variable] else { throw XCTSkip("Set \(variable) to a local GGUF.") }
        let pci = try XCTUnwrap(env["AFMKIT_XE_PCI"])
        let device = try XCTUnwrap(XeDevice.available().first { $0.pciAddress == pci })
        print("Xe test device: \(device)")
        return try XeConfiguration(modelID: "local", file: URL(fileURLWithPath: path), pciAddress: pci,
                                   contextSize: 2048)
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
        try Task.checkCancellation()
        await engine.unload()
    }
}
#endif
