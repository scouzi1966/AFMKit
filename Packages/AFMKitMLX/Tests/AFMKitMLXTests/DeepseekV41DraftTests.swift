import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41DraftTests: XCTestCase {
    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    func testDeepLookupFindsEarlyOccurrenceAndGatesLongSpans() {
        var lookup = V41Lookup(deep: true)
        let source = Array(0..<200)
        lookup.append(source)
        for _ in 0..<300 { lookup.append([999, 37, 38, 39]) }
        lookup.append(Array(0..<10))
        XCTAssertEqual(lookup.continuation(limit: 63), Array(10..<25))
        lookup.append(Array(10..<40))
        XCTAssertEqual(lookup.continuation(limit: 47), Array(40..<87))
        XCTAssertEqual(lookup.continuation(limit: 3), Array(40..<43))
        lookup.append([1000])
        XCTAssertEqual(lookup.continuation(limit: 47), [])
    }

    func testFusedMarkovMatchesDenseProjectionOnItsSelectedRows() {
        let embed = (arange(256) % 3).reshaped(1, 256).asType(.bfloat16)
        let weight = (arange(128 * 256) % 5 - 2).reshaped(128, 256).asType(.bfloat16)
        let base = (arange(128) % 4).asType(.float32)
        let all = base + matmul(embed, weight.T).asType(.float32)
        for group in [1, 2, 4, 8, 16, 32] {
            let (scores, candidates) = V41Markov.project(embed, weight: weight, base: base, group: group)
            // Equal logits within a group choose the smallest vocabulary ID.
            let expected = stride(from: 0, to: 128, by: group).map { $0 + min(group - 1, 3) }
            XCTAssertEqual(candidates.asArray(Int.self), expected)
            XCTAssertTrue(allClose(scores, takeAlong(all, candidates, axis: 1)).item(Bool.self))
            let q = softmax(scores, axis: -1)
            let full = putAlong(MLXArray.zeros([1, 128]), candidates, values: q, axis: 1)
            XCTAssertTrue(allClose(q, takeAlong(full, candidates, axis: 1)).item(Bool.self))
            XCTAssertEqual(full.sum().item(Float.self), 1, accuracy: 1e-5)
        }
    }

    func testDraftHeadShapesAndApproximation() {
        let source = sin(arange(256 * 512).asType(.float32) * 0.003)
            .reshaped(256, 512).asType(.bfloat16)
        let head = DeepseekV41Model.DraftHead(weight: source)
        let input = cos(arange(5 * 512).asType(.float32) * 0.003)
            .reshaped(5, 512).asType(.bfloat16)
        let result = head(input)
        XCTAssertEqual(result.shape, [1, 5, 256])
        XCTAssertEqual(result.dtype, .float32)
        let expected = matmul(input.asType(.float32), source.asType(.float32).T)
        let relative = (result - expected).abs().max() / expected.abs().max()
        XCTAssertLessThan(relative.item(Float.self), 0.02)
    }

    func testDepthCutoffUsesOnlyPrecedingProbabilities() {
        // The inclusion of proposal j cannot depend on j's own token. Its
        // confidence features include at most the previous Markov embedding.
        let probabilities: [Float] = [0.8, 0.75, 0.5, 0.5, 0.5]
        XCTAssertEqual(DeepseekV41Model.verificationDepth(probabilities, floor: 0.25), 3)
        XCTAssertEqual(DeepseekV41Model.verificationDepth(probabilities, floor: 0.1), 4)
        XCTAssertEqual(DeepseekV41Model.verificationDepth(probabilities, floor: 0), 5)
        XCTAssertEqual(DeepseekV41Model.verificationDepth(probabilities, floor: 1), 1)
        XCTAssertEqual(DeepseekV41Model.verificationDepth([0.8, .nan, 1], floor: 0), 1)
    }

    func testPackedDraftAttentionSeesOnlyItsOwnHistoryAndNoiseBlock() {
        let query = sin(arange(10 * 2 * 32).asType(.float32) * 0.02).reshaped(10, 2, 32)
        let kv = cos(arange(10 * 32).asType(.float32) * 0.1).reshaped(10, 32)
        let windows = [MLXArray.ones([128, 32]), MLXArray.zeros([9, 32])]
        let sinks = MLXArray([Float(0.4), 0])
        let packed = DeepseekV41Model.draftAttention(query, kv: kv, windows: windows, sinks: sinks)
        for i in 0..<2 {
            let span = (i * 5)..<(i * 5 + 5)
            let direct = V41AttentionMath.attend(query[span],
                local: .init(keys: concatenated([windows[i], kv[span]], axis: 0), visible: nil),
                shared: nil, sinks: sinks)
            XCTAssertTrue(allClose(packed[span], direct).item(Bool.self))
        }
        let disturbedKV = concatenated([kv[..<5], kv[5...] + 100], axis: 0)
        let disturbed = DeepseekV41Model.draftAttention(query, kv: disturbedKV,
            windows: [windows[0], windows[1] - 100], sinks: sinks)
        XCTAssertTrue(allClose(packed[..<5], disturbed[..<5]).item(Bool.self))
        XCTAssertFalse(allClose(packed[5...], disturbed[5...]).item(Bool.self))
    }

    func testVerificationCommitTrimsTapsAndCountsOnlyAcceptedDrafts() {
        let s = V41Sequence(allowsDraft: true)
        s.metrics = V41DraftMetrics()
        for (size, consumed) in [(10, 4), (3, 1), (4, 4)] {
            s.metrics?.begin(copying: size == 10)
            s.metrics?.drafted()
            s.attention.beginVerification()
            s.block = Array(0..<size)
            s.verified = MLXArray.zeros([1, size, 12])
            s.distributions = [MLXArray.zeros([1, 12])]
            s.hidden = arange(size).reshaped(size, 1)
            s.consumed = consumed
            s.commitVerifiedPrefix()
            XCTAssertEqual(s.hidden?.asArray(Int.self), Array(0..<consumed))
            XCTAssertNil(s.verified)
            XCTAssertTrue(s.distributions.isEmpty)
            s.commitVerifiedPrefix()
        }
        XCTAssertEqual(s.metrics?.rounds, 3)
        XCTAssertEqual(s.metrics?.accepted, 6)
        XCTAssertEqual(s.metrics?.proposed, 14)
        XCTAssertEqual(s.metrics?.copies, 1)
        XCTAssertEqual(s.metrics?.copied, 3)
    }
}
