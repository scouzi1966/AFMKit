import Foundation
import AFMOpenAICompat
import MLX
import MLXLMCommon
@testable import MLXVLM
import XCTest
@testable import AFMKitMLX

final class MuseGlimmer15Tests: XCTestCase {
    func testMuseCandidateTransitionsPreserveEverySelectedToken() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let rows = 1031
        let base = arange(rows * 256).asType(.float32).reshaped(rows, 256)
        let pred = sin(base / 11).asType(.bfloat16)
        let succ = cos(base / 13).asType(.bfloat16)
        for depth in [1, 3, 5, 6, 7, 8] {
            for seed in [0, 9, 67, 199, 419] {
                let ids = ((arange(depth * 16) * 157 + seed) % rows).asType(.int32).reshaped(depth, 16)
                let scores = (ids % 3).asType(.float32) * Float(seed)
                let projected = sin(base[..<depth] * Float(seed))
                let selected = MLX.take(succ, ids, axis: 0)
                func compute(_ enabled: Bool) -> [Int32] {
                    MuseDraftWeights.conditionedIDs(
                        ids, scores: scores, projected: projected, pred: pred, succ: selected,
                        anchor: seed, transitions: enabled).asArray(Int32.self)
                }
                XCTAssertEqual(compute(true), compute(false))
            }
        }
    }

    func testMuseShortlistMatchesSortedCandidates() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let vocab = 202048
        let logits = (arange(5 * vocab).asType(.float32) % 359 - 175).reshaped(1, 5, vocab)
        // Equal winners cross tile boundaries and include the partial final tile.
        var edge = [Float](repeating: -.infinity, count: vocab)
        for i in [1, 511, 512, 513, 16383, 16384, vocab - 1] { edge[i] = .infinity }
        edge[0] = .nan
        edge[2] = -0.0
        edge[3] = 0
        let sparse = MLXArray(edge).asType(.bfloat16).reshaped(1, 1, vocab)
        for scores in [sparse, logits, logits.asType(.bfloat16), MLXArray.zeros([1, 3, vocab], dtype: .bfloat16),
                       arange(vocab).asType(.bfloat16).reshaped(1, 1, vocab)] {
            let expected = MuseDraftWeights.candidateIDs(scores, accelerated: false)
            let actual = MuseDraftWeights.candidateIDs(scores, accelerated: true)
            XCTAssertEqual(actual.asArray(Int32.self), expected.asArray(Int32.self))
        }
    }

    func testPipelineLimitedToQualifiedAssistantVerification() {
        for width in 1...16 {
            let shape = [1, width, 6656]
            XCTAssertEqual(museGlimmerPipelineVerification(
                enabled: true, verifying: true, shape: shape, layerCount: 52, includeBalanced: true),
                [4, 6, 8].contains(width))
            XCTAssertEqual(museGlimmerPipelineVerification(
                enabled: true, verifying: true, shape: shape, layerCount: 52), width == 4 || width == 8)
        }
        for shape in [[], [4, 6656], [2, 4, 6656], [1, 4, 2048], [1, 32, 6656]] {
            XCTAssertFalse(museGlimmerPipelineVerification(
                enabled: true, verifying: true, shape: shape, layerCount: 52))
        }
        for (enabled, verifying, count) in [(false, true, 52), (true, false, 52), (true, true, 51)] {
            XCTAssertFalse(museGlimmerPipelineVerification(
                enabled: enabled, verifying: verifying, shape: [1, 8, 6656], layerCount: count))
        }
    }

    private let effortTemplate = "{{ reasoning_effort_map[reasoning_effort] }}"

    // Frozen BF16 samples from MLX 0.33 on M3 Ultra. Use integer inputs with
    // exact power-of-two scaling so the fixtures do not depend on an RNG.
    private func vector(_ shape: [Int], _ stride: Int) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0..<count).map { Float(($0 * stride) % 1009 - 504) / 256 }
        return MLXArray(values).reshaped(shape).asType(.bfloat16)
    }

    private func requireMuseKernels() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        guard MuseGlimmerKernels.supported, Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("Requires M3 Ultra Metal kernels")
        }
    }

    func testMuseAffineRoundingAndSmallBatchTails() throws {
        try requireMuseKernels()
        let w = MLXArray((0..<(4096 * 512)).map { UInt32($0) &* 2_654_435_761 })
            .reshaped(4096, 512)
        let scales = vector([4096, 64], 97)
        let biases = vector([4096, 64], 107)
        let cases: [(Int, [Float])] = [
            (1, [-712, -422, 236, -298, 165, -0.2099609375, 696, 520]),
            (4, [-372, 104, 282, -532, 310, -70.5, -236, 880]),
            (5, [-48.25, -169, 139, 51.5, 230, 844, 692, -260]),
            (8, [-640, 167, 233, 90, -90, 340, -446, -78.5]),
            (9, [1072, 252, 8.4375, 54.25, -15.5625, -13.9375, -328, -209]),
            (16, [-142, 252, -40.75, 414, 24, 296, 25.75, -12]),
        ]
        for (m, expected) in cases {
            let x = vector([1, m, 4096], 379)
            let y = try XCTUnwrap(MuseGlimmerKernels.project(x, w, scales, biases, 64, 4))
            XCTAssertEqual(y.shape, [1, m, 4096])
            XCTAssertEqual(y[0, m-1, 32..<40].asType(.float32).asArray(Float.self), expected)
        }
        for m in [2, 3, 17] {
            let x = vector([1, m, 4096], 379)
            XCTAssertNil(MuseGlimmerKernels.project(x, w, scales, biases, 64, 4))
        }
    }

    func testMuseSplitAttentionCausalAndPartialTiles() throws {
        try requireMuseKernels()
        let cases: [(Int, Int, [Float])] = [
            (3, 128, [0.049072265625, 0.03662109375, -0.1484375, 0.140625]),
            (5, 4101, [0.0038604736328125, -0.00921630859375, -0.00482177734375, 0.00885009765625]),
            (8, 255, [0.0242919921875, -0.0810546875, 0.08056640625, 0.05224609375]),
        ]
        for (m, length, expected) in cases {
            let q = vector([1, 32, m, 128], 183)
            let k = vector([1, 2, length, 128], 223)
            let v = vector([1, 2, length, 128], 317)
            let y = try XCTUnwrap(MuseGlimmerKernels.attention(q, k, v, scale: 1 / sqrt(128)))
            XCTAssertEqual(y.shape, q.shape)
            XCTAssertEqual(y[0, 31, m-1, 0..<4].asType(.float32).asArray(Float.self), expected)
        }
    }

    func testDraftStreamPreservesSplitScalarsCombiningMarksAndTruncatedTail() {
        for input in [Array("Aé🇨🇦e\u{301}".utf8), [0x41, 0xE2, 0x82], [0xEF, 0xBF, 0xBD]] {
            var decoder = MuseStreamDecoder { String(decoding: $0.map(UInt8.init), as: UTF8.self) }
            var streamed = ""
            for byte in input { streamed += decoder.append(Int(byte)) }
            streamed += decoder.finish()
            XCTAssertEqual(Array(streamed.utf8), Array(String(decoding: input, as: UTF8.self).utf8))
            XCTAssertEqual(decoder.finish(), "")
        }
    }

    func testDraftPromptHistoryKeepsSuffixAndAbsolutePosition() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        var history = MuseDraftHistory()
        let window = MuseDraftHistory.window
        history.skipPrefix(to: window)
        func append(_ ids: Range<Int>) {
            let rows = MLXArray(ids).reshaped(1, 1, -1, 1)
            history.append([(rows, rows + 1)], count: ids.count)
        }
        append(window..<(2 * window))
        append((2 * window)..<(2 * window + 1)) // last prompt token before first draft
        XCTAssertEqual(history.position, 2 * window + 1)
        XCTAssertEqual(history.layers[0].0.asArray(Int32.self).map(Int.init), Array((window + 1)...(2 * window)))
        append((2 * window + 1)..<(2 * window + 4)) // verified prefix
        XCTAssertEqual(history.position, 2 * window + 4)
        XCTAssertEqual(history.layers[0].1.asArray(Int32.self).map(Int.init), Array((window + 5)...(2 * window + 4)))
    }

    func testDraftConvolutionRestartsAtEachAnchor() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for anchor in [11, 22] {
            let block = MLXArray([Int32(anchor), 99, 98]).reshaped(1, 3, 1)
            let previous = MuseDraftWeights.previousProposalRows(block)
            XCTAssertEqual(previous.asArray(Int32.self), [0, Int32(anchor), 99])
        }
    }

    func testDraftAcceptsOnlyTheMatchingPrefix() {
        let count = MuseGlimmerDraftGenerator.acceptedCount
        XCTAssertEqual(count([], [12]), 0)
        XCTAssertEqual(count([9, 8], [7, 8, 6]), 0)
        XCTAssertEqual(count([7, 8, 9], [7, 6, 9, 5]), 1)
        XCTAssertEqual(count([7, 8, 9], [7, 8, 9, 5]), 3)
        XCTAssertThrowsError(try MuseDraftWeights.validate([:]))
    }

    func testDraftRollbackAfterWrappingRestoresKeysAndValues() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let cache = RotatingKVCache(maxSize: 4)
        func append(_ ids: [Int32]) {
            let x = MLXArray(ids).reshaped(1, 1, -1, 1)
            _ = cache.update(keys: x, values: x + 10)
        }
        append([0, 1, 2, 3, 4])
        append([5, 88, 99])
        cache.discardSpeculativeSuffix(2)
        XCTAssertEqual(cache.offset, 6)
        XCTAssertEqual(cache.innerState()[0].asArray(Int32.self), [2, 3, 4, 5])
        XCTAssertEqual(cache.innerState()[1].asArray(Int32.self), [12, 13, 14, 15])
        append([6, 7, 8, 99])
        cache.discardSpeculativeSuffix(1)
        XCTAssertEqual(cache.offset, 9)
        XCTAssertEqual(cache.innerState()[0].asArray(Int32.self), [5, 6, 7, 8])
    }

    func testDraftWindowMasksOldKeysAndFutureValues() throws {
        try requireMuseKernels()
        // Every query attends uniformly to 2048 keys. The first value leaves
        // after row zero and the last value enters only on the final row.
        let q = MLXArray.zeros([1, 32, 8, 128], dtype: .bfloat16)
        let k = MLXArray.zeros([1, 2, 2055, 128], dtype: .bfloat16)
        let edge = MLXArray.ones([1, 2, 1, 128], dtype: .bfloat16) * 2048
        let v = concatenated([edge, k[0..., 0..., 1..<2054, 0...], edge * 2], axis: 2)
        let y = try XCTUnwrap(MuseGlimmerKernels.attention(q, k, v, scale: 1, sliding: true))
        for head in [0, 15, 16, 31] {
            XCTAssertEqual(y[0, head, 0..., 0].asType(.float32).asArray(Float.self),
                           [1, 0, 0, 0, 0, 0, 0, 2])
        }
    }

    func testMusePreciseGate() throws {
        try requireMuseKernels()
        let x = vector([1, 1, 4096], 193)
        let values = vector([1, 1, 4096], 307)
        let cases: [(Bool, [Float])] = [
            (false, [0.0281982421875, 0.69921875, -1.0546875, -0.224609375]),
            (true, [-0.0159912109375, 0.1318359375, -0.9921875, -0.37890625]),
        ]
        for (swish, expected) in cases {
            let y = MuseGlimmerKernels.gate(x, values, swish: swish, inference: true)
            XCTAssertEqual(y[0, 0, 28..<32].asType(.float32).asArray(Float.self), expected)
        }
    }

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

    func testRawMuseToolRecipientsAreStructuredAndNeverVisible() throws {
        let weather = RequestTool(type: "function", function: RequestToolFunction(
            name: "weather", description: nil, parameters: nil, strict: nil))
        let xml = #"<atem:function_calls><atem:invoke name="weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke></atem:function_calls>"#
        for body in [xml, #"{"city":"Tokyo"}"#] {
            let message = "to=weather<|message|>" + body + "<|eot|>"
            for chunks in [[message], message.map(String.init)] {
                var translator = MLXStreamEventTranslator(
                    thinkStartTag: nil, thinkEndTag: nil, maximumResponseTokens: nil, tools: [weather])
                translator.responseChannelFormat = .muse
                var events = chunks.flatMap { translator.consume(StreamChunk(text: $0)) }
                events += translator.finish()
                var completed = 0
                for event in events {
                    switch event {
                    case .responseText, .reasoningText: XCTFail("Exposed tool payload")
                    case .toolCall(let call, .completed):
                        completed += 1
                        XCTAssertEqual(call.name, "weather")
                        let args = try JSONDecoder().decode([String: String].self, from: Data(call.arguments.utf8))
                        XCTAssertEqual(args["city"], "Tokyo")
                    default: break
                    }
                }
                XCTAssertEqual(completed, 1)
                guard case .completed(.toolCalls) = events.last else { return XCTFail("Missed tool finish") }
            }
        }
    }

    func testMuseDiscardedRecipientDoesNotChargeNextText() {
        var translator = MLXStreamEventTranslator(
            thinkStartTag: nil, thinkEndTag: nil, maximumResponseTokens: nil)
        translator.responseChannelFormat = .muse
        for text in ["to=unknown<|message|>", "{}", "<|eom|>"] {
            XCTAssertTrue(translator.consume(StreamChunk(text: text)).isEmpty)
        }
        let events = translator.consume(StreamChunk(text: "to=user<|message|>Yes<|eot|>"))
        guard case .responseText(_, "Yes", let count) = events.first else {
            return XCTFail("Missing user message")
        }
        XCTAssertEqual(count, 1)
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
