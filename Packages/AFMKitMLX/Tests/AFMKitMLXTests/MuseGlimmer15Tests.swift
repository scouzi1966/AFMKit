import Foundation
import AFMOpenAICompat
import MLX
import MLXLMCommon
@testable import MLXVLM
import XCTest
@testable import AFMKitMLX

final class MuseGlimmer15Tests: XCTestCase {
    private let effortTemplate = "{{ reasoning_effort_map[reasoning_effort] }}"

    func testMuseCenteredKernelMatchesMLXLMBFloat16Rounding() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        guard HardwareInfo.isModelOwnedCompiledDecodeSupported,
              Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("Requires a supported Apple GPU")
        }
        for count in [1, 5, 33, 2048] {
            let width = 6656
            let x = sin(MLXArray(0 ..< count * width).asType(.float32) * 0.07)
                .asType(.bfloat16).reshaped(1, count, width)
            let w = (cos(MLXArray(0 ..< width).asType(.float32)) * 0.01).asType(.bfloat16)
            for eps: Float in [1e-5, 1e-8] {
                let r = eps == 1e-8 ? x : nil
                let expected = MLXFast.rmsNorm(x, weight: 1.0 + w, eps: eps)
                let result = try XCTUnwrap(MuseCenteredNormKernel.apply(
                    x, weight: w, eps: eps, residual: r))
                XCTAssertTrue(arrayEqual(result, r.map { $0 + expected } ?? expected).item(Bool.self))
            }
        }
        let other = MLXArray.zeros([1, 1, 512]).asType(.bfloat16)
        XCTAssertNil(MuseCenteredNormKernel.apply(
            other, weight: other.reshaped(-1), eps: 1e-5, residual: nil))
    }

    func testMusePrepareScoresOnlyLastTokenAndRetainsAllKVPositions() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        MLXRandom.seed(150)
        let spec = """
        {
          "text_config": {
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
            "num_hidden_layers": 2, "num_attention_heads": 2, "head_dim": 32,
            "num_key_value_heads": 1, "sliding_window": 32
          },
          "vision_config": {
            "num_hidden_layers": 1, "num_attention_heads": 2, "hidden_size": 32,
            "intermediate_size": 64
          },
          "out_hidden_size": 64, "projector_hidden_size": 32
        }
        """
        let config = try JSONDecoder().decode(MuseGlimmerConfiguration.self, from: Data(spec.utf8))
        let model = MuseGlimmer(config)
        let ids = MLXArray(0 ..< 40)
        let referenceCache = model.newCache(parameters: nil)
        let full = model(ids.reshaped(1, -1), cache: referenceCache)
        XCTAssertEqual(full.shape, [1, 40, 128])
        let cache = model.newCache(parameters: nil)
        guard case let .logits(output) = try model.prepare(
            LMInput(tokens: ids), cache: cache, windowSize: 2048)
        else { return XCTFail("Expected final prompt scores") }
        XCTAssertEqual(output.logits.shape, [1, 1, 128])
        XCTAssertTrue(cache.allSatisfy { $0.offset == 40 })
        let expected = full[0..., 39..., 0...]
        XCTAssertLessThan(abs(output.logits - expected).max().item(Float.self), 0.0001)
        let next = MLXArray([42]).reshaped(1, 1)
        let referenceNext = model(next, cache: referenceCache)
        // A full forward pass scores all 40 tokens together. Prepare scores
        // the final token separately, which can change the reduction order.
        let preparedNext = model(next, cache: cache)
        XCTAssertLessThan(abs(preparedNext - referenceNext).max().item(Float.self), 0.0001)

        let splitCache = model.newCache(parameters: nil)
        _ = model(ids[..<39].reshaped(1, -1), cache: splitCache)
        eval(splitCache)
        let last = model(ids[39...].reshaped(1, -1), cache: splitCache)
        XCTAssertTrue(arrayEqual(output.logits, last).item(Bool.self))
        XCTAssertTrue(arrayEqual(preparedNext, model(next, cache: splitCache)).item(Bool.self))

        let chunkCache = model.newCache(parameters: nil)
        guard case let .logits(chunked) = try model.prepare(
            LMInput(tokens: ids), cache: chunkCache, windowSize: 24)
        else { return XCTFail("Expected chunked prompt scores") }
        XCTAssertEqual(chunked.logits.shape, [1, 1, 128])
        XCTAssertTrue(chunkCache.allSatisfy { $0.offset == 40 })
        XCTAssertLessThan(abs(chunked.logits - expected).max().item(Float.self), 0.0001)
        let chunkNext = model(next, cache: chunkCache)
        XCTAssertLessThan(abs(chunkNext - referenceNext).max().item(Float.self), 0.0001)
    }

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
