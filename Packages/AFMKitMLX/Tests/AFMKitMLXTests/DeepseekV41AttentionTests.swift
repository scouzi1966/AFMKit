import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41AttentionTests: XCTestCase {
    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    func testBoundedReplayCoversAllTokensAndKeepsTheFullDecoderTail() {
        for count in [1, 127, 128, 129, 513, 1153, 16530, 32768] {
            for step in [63, 512, 1024, 4096] {
                let chunks = DeepseekV41Model.prefillChunks(count: count, offset: 0, step: step, bounded: true)
                XCTAssertEqual(chunks.flatMap { $0.range }, Array(0..<count))
                XCTAssertTrue(chunks.allSatisfy { $0.range.count <= min(step, 1024) })
                let tail = chunks.filter { !$0.encoderOnly }.flatMap { $0.range }
                XCTAssertEqual(tail, Array(max(0, count - 128)..<count))
            }
        }
    }

    func testDefaultAndContinuingSequencesKeepAllDecoderPositions() {
        for (offset, enabled) in [(0, false), (7, true)] {
            let chunks = DeepseekV41Model.prefillChunks(count: 1025, offset: offset, step: nil, bounded: enabled)
            XCTAssertEqual(chunks.map { $0.range }, [0..<512, 512..<1024, 1024..<1025])
            XCTAssertFalse(chunks.contains { $0.encoderOnly })
        }
    }

    func testPartialCompressionCarriesOnlyUnpairedRowsByLayer() throws {
        let state = V41AttentionCache()
        func rows(_ start: Int, _ end: Int, _ layer: Int) -> MLXArray? {
            state.completeGroups(arange(start, end).reshaped(-1, 1), layer: layer, ratio: 2)
        }
        XCTAssertNil(rows(0, 1, 2))
        XCTAssertNil(rows(10, 11, 8))
        state.materialize()
        XCTAssertEqual(try XCTUnwrap(rows(1, 5, 2)).asArray(Int32.self), [0, 1, 2, 3])
        XCTAssertEqual(try XCTUnwrap(rows(11, 12, 8)).asArray(Int32.self), [10, 11])
        XCTAssertEqual(try XCTUnwrap(rows(5, 6, 2)).asArray(Int32.self), [4, 5])
    }

    func testCausalWindowMatchesOneTokenDecodeAcrossWraps() throws {
        let state = V41AttentionCache()
        func run(_ start: Int, _ end: Int) -> [Float] {
            let block = arange(start, end).asType(.float32).reshaped(-1, 1)
            let window = state.appendWindow(block, layer: 0)
            let output = V41AttentionMath.attend(
                MLXArray.zeros([end - start, 1, 1]), local: window, shared: nil,
                sinks: MLXArray([Float(0)]))
            state.materialize()
            return output.asArray(Float.self)
        }
        let values = run(0, 13) + run(13, 310) + run(310, 311)
        for (i, value) in values.enumerated() {
            let start = max(0, i - 127)
            let count = Float(i - start + 1)
            // Equal logits. The zero-value sink is always in the denominator.
            let expected = (Float(start + i) / 2) * count / (count + 1)
            XCTAssertEqual(value, expected, accuracy: 0.001)
        }
    }

    func testLocalAndCompressedKeysUseOneSoftmaxWithPerHeadSinks() {
        let local = V41AttentionMath.Memory(
            keys: MLXArray([Float(2), 4]).reshaped(2, 1),
            visible: MLXArray([true, false, true, true]).reshaped(2, 2))
        let bank = MLXArray([Float(8), 16, 32, 64]).reshaped(4, 1)
        let scores = MLXArray([Float(1), -.infinity, -.infinity, -.infinity,
                               0, 5, 1, 4]).reshaped(2, 4)
        let shared = V41AttentionMath.select(
            bank, scores: scores, lengths: MLXArray([Int32(1), 4]).reshaped(2, 1), topK: 2)
        let output = V41AttentionMath.attend(
            MLXArray.zeros([2, 2, 1]), local: local, shared: shared,
            sinks: MLXArray([Float(0), log(Float(2))]))
        let expected: [Float] = [10 / 3, 10 / 4, 86 / 5, 86 / 6]
        XCTAssertTrue(allClose(output.reshaped(4), MLXArray(expected)).item(Bool.self))
    }

    func testCandidateBlocksRetainPartialTailAndDropUnreachableBlocks() {
        var scores = [Float](repeating: -1, count: 19)
        scores[2] = 10
        scores[9] = 4
        let unreachable = [Float](repeating: -.infinity, count: 11)
        let input = MLXArray(scores + Array(scores.prefix(8)) + unreachable).reshaped(2, 19)
        let mask = V41AttentionMath.candidateBlocks(
            input, lengths: MLXArray([Int32(19), 8]).reshaped(2, 1), limit: 2)
        XCTAssertEqual(mask[0].asArray(Bool.self), (0..<19).map { $0 < 8 || $0 >= 16 })
        XCTAssertEqual(mask[1].asArray(Bool.self), (0..<19).map { $0 < 8 })
    }

    func testIndexScoreRectifiesBeforeWeightingHeads() {
        var headGates = [Float](repeating: 0, count: 32)
        headGates[0] = -1
        headGates[1] = 3
        var query = [Float](repeating: 0, count: 32 * 128)
        query[0] = 2
        query[128] = -4
        let keys = MLXArray([Float(1), -1]).reshaped(2, 1) * MLXArray.ones([2, 128])
        let result = V41AttentionMath.indexScores(
            MLXArray(query).reshaped(1, 32, 128), keys: keys, gates: MLXArray(headGates).reshaped(1, 32))
        XCTAssertEqual(result.asArray(Float.self), [-2 / 64, 12 / 64])
    }

    func testCompiledRotaryUsesCurrentPositionAcrossDecodeSteps() throws {
        let rotate = MLX.compile { (inputs: [MLXArray]) -> [MLXArray] in
            [V41AttentionMath.rotate(inputs[0], position: inputs[1], frequencies: nil, roundFP8: true)]
        }
        let x = MLXArray.ones([1, 3, 512], dtype: .bfloat16)
        for offset in [17, 18] {
            let actual = try XCTUnwrap(rotate([x, MLXArray(Int32(offset))]).first)
            let expected = V41AttentionMath.rotate(x, offset: offset, frequencies: nil, roundFP8: true)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }
    }

    func testFusedRotaryMatchesTrailingRoPEAndSeparateFP8Rounding() {
        for length in [1, 7] {
            let shape = [length, 3, 512]
            let data = arange(length * 3 * 512).asType(.float32) % 311
            let x = ((data - 159) / 11).reshaped(shape).asType(.bfloat16)
            let frequencies = (arange(32).asType(.float32) + 1) * 17
            for yarn in [true, false] {
                let freqs = yarn ? frequencies : nil
                for inverse in [true, false] {
                    let heads = x[.ellipsis, 448...].transposed(1, 0, 2)
                    let tail = MLXFast.RoPE(
                        heads, dimensions: 64, traditional: true,
                        base: yarn ? nil : 10_000, scale: inverse ? -1 : 1,
                        offset: 16381, freqs: freqs)
                    let expected = concatenated(
                        [x[.ellipsis, ..<448], tail.transposed(1, 0, 2)], axis: -1)
                    for rounded in [true, false] {
                        let actual = V41AttentionMath.rotate(
                            x, offset: 16381, frequencies: freqs, inverse: inverse, roundFP8: rounded)
                        let reference = rounded ? V41Weights.fp8(expected) : expected
                        XCTAssertTrue((actual .== reference).all().item(Bool.self))
                    }
                }
            }
        }
    }

    func testRotaryGroupsUseFirstTokenAndOnlyTrailingPairs() {
        let input = arange(2 * 3 * 128).reshaped(2, 3, 128).asType(.float32) / 128
        let grouped = V41AttentionMath.rotate(input, offset: 7, frequencies: nil, stride: 2)
        let direct = V41AttentionMath.rotate(input[1...], offset: 16, frequencies: nil)
        XCTAssertTrue(allClose(grouped[1...], direct).item(Bool.self))
        XCTAssertTrue(allClose(grouped[.ellipsis, ..<64], input[.ellipsis, ..<64]).item(Bool.self))
        let original = V41AttentionMath.rotate(
            grouped, offset: 7, frequencies: nil, stride: 2, inverse: true)
        XCTAssertTrue(allClose(original, input, atol: 1e-5).item(Bool.self))
    }

    func testFP4CodebookUsesEvenTiesAndIndependentHalfWarpScales() {
        // Peak 6 -> unit scale. The second half has peak 3, so 0.25
        // becomes zero with a shared scale and is exact with a separate scale.
        let first: [Float] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]
        let second: [Float] = [0.25, 3, 0, 0, 0, 0, 0, 0]
        let values = MLXArray(first + first.map { -$0 } + second + second).reshaped(1, 32)
        let shared = V41AttentionMath.fp4(values, e4m3: false).asArray(Float.self)
        let split = V41AttentionMath.fp4(values.asType(.bfloat16), e4m3: true).asArray(Float.self)
        let expected: [Float] = [0, 1, 1, 2, 2, 4, 4, 6]
        XCTAssertEqual(Array(shared.prefix(16)), expected + expected.map { -$0 })
        XCTAssertEqual(Array(split.prefix(16)), Array(shared.prefix(16)))
        XCTAssertEqual(shared[16], 0)
        XCTAssertEqual(split[16], 0.25)
    }
}
