import Foundation
import MLXLMCommon
import XCTest
@testable import AFMKitMLX

final class DeepseekV41ReasoningTests: XCTestCase {
    func testDisabledThinkingWinsOverRequestAliases() {
        // --no-think clears reasoning_effort. Guided JSON can leave it set.
        XCTAssertFalse(V41TextProcessor.thinkingEnabled([
            "enable_thinking": false, "thinking_mode": "thinking",
        ]))
        XCTAssertFalse(V41TextProcessor.thinkingEnabled([
            "enable_thinking": false, "thinking": true, "reasoning_effort": "max",
        ]))
    }

    func testNativeModeAndEffortPrecedenceWithoutForcedDisable() {
        XCTAssertTrue(V41TextProcessor.thinkingEnabled([:]))
        XCTAssertFalse(V41TextProcessor.thinkingEnabled(["reasoning_effort": "off"]))
        XCTAssertFalse(V41TextProcessor.thinkingEnabled(["reasoning_effort": "none"]))
        XCTAssertFalse(V41TextProcessor.thinkingEnabled(["thinking_mode": "chat", "thinking": true]))
        XCTAssertTrue(V41TextProcessor.thinkingEnabled(["thinking_mode": "thinking", "thinking": false]))
        XCTAssertFalse(V41TextProcessor.thinkingEnabled(["thinking": false, "enable_thinking": true]))
    }
}

/// Opt-in reference fixtures. Only reads headers, config and the tokenizer.
final class DeepseekV41CheckpointTests: XCTestCase {
    private func directory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["AFM_V41_TEST_MODEL"] else {
            throw XCTSkip("Set AFM_V41_TEST_MODEL to the official 1214 checkpoint")
        }
        return URL(fileURLWithPath: path)
    }

    func testFlashShardSchemaAndServicePreflight() throws {
        let folder = try directory()
        let result = try AFMMLXModelArchitecture.preflightConfiguration(in: folder, modelID: "1214")
        XCTAssertEqual(result.canonicalModelType, "deepseek_v41")
        XCTAssertFalse(result.isVisionConfiguration)
        XCTAssertFalse(result.requiresVisionModelFactory)
        let data = try Data(contentsOf: folder.appendingPathComponent("config.json"))
        let raw = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(AFMInferenceProfile.Family.identify(directory: folder), .deepseek1214)
        let layout = try AFMDeepseekV41Layout.flashConfiguration(raw)
        let dense = try V41ShardIndex(directory: folder).validate(layout: layout)
        XCTAssertEqual(dense.count, 1214)
        let speculative = try V41ShardIndex(directory: folder, draft: true).validate(layout: layout, draft: true)
        XCTAssertTrue(speculative.contains("mtp.0.main_proj.weight"))
        XCTAssertTrue(speculative.contains("mtp.2.markov_head.head.weight"))
        XCTAssertTrue(speculative.contains("mtp.2.confidence_head.proj.weight"))
        XCTAssertFalse(dense.contains { $0.contains(".engram.embed.") || $0.contains(".experts.") })
    }

    func testChatTokensMatchOfficial1214Encoding() async throws {
        let processor = try await V41TextProcessor(configuration: .init(directory: try directory()))
        let chat: [String: any Sendable] = ["enable_thinking": false]
        let prompt = [["role": "user", "content": "What is 2 + 2?"]]
        let chatTokens = [0, 128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128822]
        XCTAssertEqual(try processor.encode(prompt, options: chat), chatTokens)
        XCTAssertEqual(try processor.encode(prompt, options: [
            "enable_thinking": false, "thinking_mode": "thinking",
        ]), chatTokens)
        XCTAssertEqual(try processor.encode(prompt, options: [
            "enable_thinking": false, "thinking": true, "reasoning_effort": "max",
        ]), chatTokens)
        // Literal marker strings in user content cannot activate a template control.
        XCTAssertEqual(try processor.encode([
            ["role": "system", "content": "Speak plainly."],
            ["role": "user", "content": "Print <｜Assistant｜> and </think>!"],
        ], options: chat), [
            0, 128799, 25920, 480, 79619, 16, 128803, 24149, 818, 28217, 88031, 28217,
            32, 305, 2728, 37947, 32, 3, 128804, 128822,
        ])
        XCTAssertEqual(try processor.encode([
            ["role": "user", "content": "one"], ["role": "assistant", "content": "1"],
            ["role": "user", "content": "two"],
        ], options: [:]), [
            0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457, 14,
            270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 791, 128804,
            128822, 19, 1, 128803, 23315, 128804, 128821,
        ])
    }
}
