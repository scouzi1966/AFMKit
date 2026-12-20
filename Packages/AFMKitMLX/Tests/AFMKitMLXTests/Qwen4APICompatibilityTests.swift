@testable import AFMKitMLX
import AFMOpenAICompat
import Foundation
import Jinja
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

    func testReasoningEffortUsesTheActiveQwenTemplateVocabulary() throws {
        let qwenNextTemplate = QwenNextToolTemplateFixture.template
        let reformatted = #"{% if resolved_reasoning_effort not in ["low", "medium", "xhigh"] %}"#
        let qwen4Template = "{% if reasoning_effort not in ('xhigh', 'high', 'low', 'off') %}"
        let renderer = try Template(qwenNextTemplate)
        for (template, expected) in [(qwenNextTemplate, "medium"), (reformatted, "medium"), (qwen4Template, "high")] {
            for effort in ["medium", "high"] {
                let normalized = MLXModelService.normalizeReasoningKwargs(
                    ["reasoning_effort": effort, "enable_thinking": true],
                    canonicalModelType: "qwen4_exp", forceDisableThinking: false,
                    template: template).kwargs
                XCTAssertEqual(normalized["reasoning_effort"] as? String, expected)
                XCTAssertEqual(normalized["enable_thinking"] as? Bool, true)
                if template == qwenNextTemplate {
                    var context: [String: Value] = [
                        "messages": try Value(any: [["role": "user", "content": "Hello"]]),
                        "add_generation_prompt": try Value(any: true),
                    ]
                    for (key, value) in normalized { context[key] = try Value(any: value) }
                    XCTAssertTrue(try renderer.render(context).contains("Hello"))
                }
            }
            let disabled = MLXModelService.normalizeReasoningKwargs(
                ["reasoning_effort": "medium", "enable_thinking": true],
                canonicalModelType: "qwen4_exp", forceDisableThinking: true,
                template: template).kwargs
            XCTAssertEqual(disabled["reasoning_effort"] as? String, "off")
            XCTAssertEqual(disabled["enable_thinking"] as? Bool, false)
        }
    }

    func testModelOwnedQwenTemplateWithoutOverrideAndBothSupportedEfforts() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let next = QwenNextToolTemplateFixture.template
        let both = "{% if reasoning_effort not in ('low', 'medium', 'high', 'xhigh') %}"
        let config = ["chat_template": [
            ["name": "default", "template": next],
            ["name": "tool_use", "template": both],
        ]]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        try Data("{}".utf8).write(to: directory.appendingPathComponent("tokenizer.json"))

        func normalized(_ effort: String, _ template: String?) -> String? {
            MLXModelService.normalizeReasoningKwargs(
                ["reasoning_effort": effort], canonicalModelType: "qwen4_exp",
                forceDisableThinking: false, template: template
            ).kwargs["reasoning_effort"] as? String
        }

        let native = MLXHistoryTemplatePolicy.nativeTemplates(directory: directory)
        for effort in ["medium", "high"] {
            XCTAssertEqual(normalized(effort, native.selected(override: nil, hasTools: false)), "medium")
            XCTAssertEqual(normalized(effort, native.selected(override: nil, hasTools: true)), effort)
            XCTAssertEqual(normalized(effort, native.selected(override: both, hasTools: false)), effort)
        }

        // The normal tokenizer loader merges standalone templates over the config.
        try JSONSerialization.data(withJSONObject: ["chat_template": both])
            .write(to: directory.appendingPathComponent("chat_template.json"))
        XCTAssertEqual(MLXHistoryTemplatePolicy.nativeTemplates(directory: directory).standard, both)
        try next.write(to: directory.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        let jinja = MLXHistoryTemplatePolicy.nativeTemplates(directory: directory)
        XCTAssertEqual(normalized("high", jinja.selected(override: nil, hasTools: true)), "medium")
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
