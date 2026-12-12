@testable import AFMKitMLX
import AFMOpenAICompat
import Foundation
import XCTest

final class Qwen4APICompatibilityTests: XCTestCase {
    func testReasoningEffortAndExplicitOverrides() {
        for model in ["qwen4_moe", "qwen4_exp"] {
            for (input, output) in [("minimal","low"), ("low","low"), ("medium","high"),
                                    ("high","high"), ("max","xhigh"), ("xhigh","xhigh"), ("none","off"), ("off","off")] {
                let result = MLXModelService.normalizeReasoningKwargs(
                    ["reasoning_effort": input, "enable_thinking": true],
                    canonicalModelType: model, forceDisableThinking: false).kwargs
                XCTAssertEqual(result["reasoning_effort"] as? String, output)
                XCTAssertEqual(result["enable_thinking"] as? Bool, output != "off")
            }
            for force in [true, false] {
                let result = MLXModelService.normalizeReasoningKwargs(
                    ["reasoning_effort": "medium", "enable_thinking": force],
                    canonicalModelType: model, forceDisableThinking: force).kwargs
                XCTAssertEqual(result["reasoning_effort"] as? String, "off")
                XCTAssertEqual(result["enable_thinking"] as? Bool, false)
            }
        }
        XCTAssertEqual(MLXModelService.normalizeReasoningKwargs(
            ["reasoning_effort": "medium"], canonicalModelType: "qwen3_5",
            forceDisableThinking: false).kwargs["reasoning_effort"] as? String, "medium")
    }

    func testMissingObjectArrayBrackets() throws {
        let schema: [String: Any] = ["type": "array", "items": ["type": "object"]]
        let body = #"{"text":"First, question","options":["Red","Blue"]}, {"text":"Second","options":["Cat","Dog"]}"#
        let parameters = try JSONDecoder().decode(AnyCodable.self, from: JSONSerialization.data(
            withJSONObject: ["type": "object", "properties": ["questions": schema]] as [String: Any]))
        let tool = RequestTool(type: "function", function: .init(
            name: "ask_questions", description: "Ask", parameters: parameters, strict: false))
        let data = try JSONSerialization.data(withJSONObject: ["questions": body, "title": "Test"])
        let raw = ResponseToolCall(index: 0, id: "call_1", type: "function", function: .init(
            name: "ask_questions", arguments: String(decoding: data, as: UTF8.self)))
        let call = MLXModelService.coerceArgumentTypes(raw, tools: [tool], repairArguments: false)
        let decoded = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(call.function.arguments.utf8)) as? [String: Any])
        XCTAssertEqual(decoded["title"] as? String, "Test")
        XCTAssertEqual(call.id, raw.id)
        let result = try XCTUnwrap(decoded["questions"] as? [[String: Any]])
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result.first?["text"] as? String, "First, question")
        XCTAssertEqual(result.last?["options"] as? [String], ["Cat", "Dog"])
        XCTAssertEqual(MLXModelService.objectArrayArgument(["text": "Single"], schema: schema)?.count, 1)
        for invalid in ["{}, 1, {}", "{invalid}", "[{}]", "{},"] {
            XCTAssertNil(MLXModelService.objectArrayArgument(invalid, schema: schema))
        }
        XCTAssertNil(MLXModelService.objectArrayArgument(body, schema: ["type": "string"]))
        XCTAssertNil(MLXModelService.objectArrayArgument(body, schema: ["type": "array", "items": ["type": "string"]]))
    }
}
