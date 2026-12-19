import Foundation
import AFMOpenAICompat
import MLX
import MLXLMCommon
@testable import MLXVLM
import XCTest
@testable import AFMKitMLX

final class MuseGlimmer15Tests: XCTestCase {
    private let effortTemplate = "{{ reasoning_effort_map[reasoning_effort] }}"

    func testProviderSeparatesRecipientsAtEveryChunkBoundary() {
        let text = " to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>Checking."
            + "<|eom|><|start|>assistant to=weather<|message|>payload<|eom|>"
            + "<|start|>assistant to=user<|message|>Ottawa<|eot|>ignored"
        for chunks in [[text], text.map(String.init)] {
            var translator = MLXStreamEventTranslator(
                thinkStartTag: nil, thinkEndTag: nil, maximumResponseTokens: nil)
            translator.responseChannelFormat = .muse
            var events = chunks.flatMap { translator.consume(StreamChunk(text: $0)) }
            events += translator.finish()
            var visible = ""
            var reasoning = ""
            for event in events {
                switch event {
                case .responseText(_, let part, _): visible += part
                case .reasoningText(_, let part, _): reasoning += part
                default: break
                }
            }
            XCTAssertEqual(visible, "Checking.\n\nOttawa")
            XCTAssertEqual(reasoning, "private")
        }
    }

    func testEffortFollowsTemplateIncludingRenamedModels() {
        for (requested, expected) in [
            ("low", "low"), ("MEDIUM", "medium"), ("high", "high"), ("xhigh", "xhigh"),
            ("max", "xhigh"), ("minimal", "low"), ("off", "low"), ("none", "low"),
        ] {
            let result = MLXModelService.normalizeReasoningKwargs(
                ["reasoning_effort": requested, "enable_thinking": true],
                canonicalModelType: "muse_glimmer", forceDisableThinking: false,
                template: effortTemplate)
            XCTAssertEqual(result.kwargs["reasoning_effort"] as? String, expected)
            XCTAssertNil(result.kwargs["reasoning_strength"])
            XCTAssertNil(result.kwargs["enable_thinking"])
        }
        let legacy = MLXModelService.normalizeReasoningKwargs(
            ["reasoning_effort": "high"], canonicalModelType: "muse_glimmer",
            forceDisableThinking: false, template: "{{ reasoning_strength }}")
        XCTAssertEqual(legacy.kwargs["reasoning_strength"] as? String, "high")
        XCTAssertNil(legacy.kwargs["reasoning_effort"])
    }

    func testTemplateDefaultAndExplicitControls() {
        func normalize(_ kwargs: [String: any Sendable], force: Bool = false) -> String? {
            MLXModelService.normalizeReasoningKwargs(
                kwargs, canonicalModelType: "muse_glimmer", forceDisableThinking: force,
                template: effortTemplate).kwargs["reasoning_effort"] as? String
        }
        XCTAssertNil(normalize([:]))
        XCTAssertEqual(normalize(["reasoning_strength": "medium"]), "medium")
        XCTAssertEqual(normalize(["reasoning_strength": "medium", "reasoning_effort": "high"]), "high")
        XCTAssertEqual(normalize(["reasoning_effort": "xhigh"], force: true), "low")
        XCTAssertEqual(normalize(["enable_thinking": false, "reasoning_effort": "high"]), "low")
    }

    func testRectangularPositionGridAndLegacyCheckpoint() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let table = MLXArray([Float(0), 1, 2, 3], [4, 1])
        func positions(_ json: String) throws -> [Float] {
            let config = try JSONDecoder().decode(
                MuseGlimmerVisionConfiguration.self, from: Data(json.utf8))
            let result = museInterpolatedPositionEmbeddings(
                grid: [THW(1, 1, 2)], side: 2, useIJPositionEncoding: config.useIJPositionEncoding
            ) { table[$0] }
            return result.asArray(Float.self)
        }
        // With one row, ij averages the rows at each column. Legacy xy
        // averages the columns at each row. Square inputs hide this difference.
        XCTAssertEqual(try positions(#"{"use_ij_pos_encoding":true}"#), [1, 2])
        XCTAssertEqual(try positions(#"{"use_ij_pos_encoding":false}"#), [0.5, 2.5])
        XCTAssertEqual(try positions("{}"), [0.5, 2.5])
    }

    func testNamedToolResultsAndStructuredCallsSurviveMessageConversion() throws {
        let generator = MuseGlimmerMessageGenerator()
        let call: [String: Any] = ["function": ["name": "weather", "arguments": ["city": "Toronto"]]]
        let assistant = generator.generate(message: .init(role: .assistant, content: "", toolCalls: [call]))
        let calls = try XCTUnwrap(assistant["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["arguments"] as? [String: String], ["city": "Toronto"])
        let tool = generator.generate(message: .init(role: .tool, content: "clear", name: "weather"))
        XCTAssertEqual(tool["name"] as? String, "weather")
        XCTAssertEqual(tool["content"] as? String, "clear")
        XCTAssertTrue(MLXModelService.templateOwnsToolHistory(canonicalModelType: "muse_glimmer", parser: nil))
        XCTAssertFalse(MLXModelService.templateOwnsToolHistory(canonicalModelType: "muse_glimmer", parser: "hermes"))
    }
}
