import Darwin
import Foundation
import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41WeightsTests: XCTestCase {
    func testExpertCacheDiscardPreservesShardAndHandlesPartialPagesAndGaps() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let page = Int(getpagesize())
        let original = Data((0..<(page * 8)).map { UInt8(truncatingIfNeeded: $0) })
        try original.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        func tensor(_ start: Int, _ end: Int) -> V41ShardIndex.Tensor {
            V41ShardIndex.Tensor(url: url, offset: UInt64(start), size: end - start,
                                 shape: [end - start], dtype: "I8")
        }
        let spans = [
            tensor(11, page + 40), tensor(page + 40, 3 * page + 1),
            tensor(4 * page + 1, 4 * page + 2), tensor(6 * page, 8 * page)
        ]
        XCTAssertTrue(V41ExpertCache.pageRanges([]).isEmpty)
        let p = UInt64(page)
        XCTAssertEqual(V41ExpertCache.pageRanges(spans), [p..<(3 * p), (6 * p)..<(8 * p)])
        for _ in 0..<2 {
            V41ExpertCache.discard(spans, file: handle)
            XCTAssertEqual(try handle.offset(), 0)
            XCTAssertEqual(try Data(contentsOf: url), original)
        }
    }

    func testExpertActivationMatchesSeparateClippingScoringAndRounding() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for shape in [[1, 6, 1, 2304], [18, 1, 2304], [3, 2304]] {
            let n = shape.reduce(1, *)
            let values = arange(n).asType(.float32)
            let gate = (((values % 113) - 63) / 4).asType(.bfloat16).reshaped(shape)
            let up = ((((values * 7) % 131) - 57) / 5).asType(.bfloat16).reshaped(shape)
            var expected = V41Weights.swiglu(gate, up)
            var scores: MLXArray?
            if shape.count > 2 {
                let factors = (arange(n / 2304).asType(.float32) + 1) / 24
                scores = factors.reshaped(Array(shape.dropLast()) + [1])
                expected = expected * scores!
            }
            let actual = V41Weights.expertHidden(gate, up, scores: scores)
            XCTAssertEqual(actual.dtype, .bfloat16)
            XCTAssertEqual(actual.shape, shape)
            let rounded = V41Weights.fp8(expected.asType(.bfloat16))
            XCTAssertTrue((actual .== rounded).all().item(Bool.self))
            let paired = V41Weights.expertHidden(concatenated([gate, up], axis: -1), scores: scores)
            XCTAssertTrue((paired .== rounded).all().item(Bool.self))
        }
    }

    func testRouteMatchesUnbiasedScoresAndStableTiesAcrossSIMDGroups() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for rows in [1, 13] {
            let index = arange(rows * 384).asType(.float32)
            let logits = (((index * 127) % 653 - 337) / 32).reshaped(rows, 384)
            let bias = (arange(384).asType(.float32) % 13 - 6) / 5
            let (ids, weights) = V41Weights.route(logits, bias: bias)
            let raw = sqrt(logAddExp(logits, 0))
            let order = argPartition(-(raw + bias), kth: 5, axis: -1)[.ellipsis, 0..<6]
            let scores = takeAlong(raw, order, axis: -1)
            let expected = (scores / (scores.sum(axis: -1, keepDims: true) + 1e-20)) * 1.5
            XCTAssertEqual(ids.asArray(Int.self), order.asArray(Int.self))
            XCTAssertTrue(allClose(weights, expected, rtol: 1e-6, atol: 1e-7).item(Bool.self))
        }
        let tied = V41Weights.route(.zeros([1, 384]), bias: .zeros([384]))
        XCTAssertEqual(tied.ids.asArray(Int.self), [0, 1, 2, 3, 4, 5])
    }

    func testRouteAlwaysSelectsSixDistinctExpertsWithNonfiniteInputs() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let zeros = [Float](repeating: 0, count: 384)
        let badGroup = [Float](repeating: .nan, count: 32) + zeros.dropFirst(32)
        let invalid = [Float](repeating: -.infinity, count: 384)
        for (logits, bias, first) in [
            (zeros, badGroup, 32), (zeros, invalid, 0), (badGroup, zeros, 32),
            ([Float](repeating: .infinity, count: 384), zeros, 0)
        ] {
            let result = V41Weights.route(MLXArray(logits, [1, 384]), bias: MLXArray(bias))
            XCTAssertEqual(result.ids.asArray(Int.self), Array(first..<(first + 6)))
            XCTAssertTrue(result.scores.asArray(Float.self).allSatisfy(\.isFinite))
        }
    }

    func testCombineExpertsKeepsFP32SumUntilAfterSharedExpert() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let rows = 3
        let values = arange(rows * 6 * 5120).asType(.float32) % 1021 - 509
        let routed = values.asType(.bfloat16).reshaped(rows, 6, 1, 5120)
        let shared = MLXArray.ones([rows, 5120], dtype: .bfloat16) * 7
        let sum = routed.reshaped(rows, 6, 5120).asType(.float32).sum(axis: 1)
        let expected = (sum + shared.asType(.float32)).asType(.bfloat16)
        let result = V41Weights.combine(routed, shared: shared)
        XCTAssertEqual(result.shape, [rows, 5120])
        XCTAssertTrue((result .== expected).all().item(Bool.self))
    }

    func testCollapsePreservesEachTokensResidualMix() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let streams = ((arange(3 * 4 * 5120).asType(.float32) % 37 - 17) / 16)
            .reshaped(3, 4, 5120).asType(.bfloat16)
        let pre = MLXArray([Float(1), 0, 0, 0, 0.5, 0.25, 0.125, 0, 0, 0, 0, 1], [3, 4])
        let expected = (streams.asType(.float32) * pre.expandedDimensions(axis: -1))
            .sum(axis: 1).asType(.bfloat16)
        let actual = DeepseekV41Model.collapse(streams, pre)
        XCTAssertEqual(actual.shape, [3, 5120])
        XCTAssertEqual(actual.dtype, .bfloat16)
        XCTAssertTrue((actual .== expected).all().item(Bool.self))
    }

    func testHeadMatchesFP32AccumulationWithBF16Weights() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let width = 5120
        let x = (arange(width).asType(.float32) % 19 - 9) / 16
        let weight = ((arange(17 * width).asType(.float32) % 31 - 15) / 32)
            .asType(.bfloat16).reshaped(17, width)
        let actual = V41Weights.projectHead(x, weight: weight)
        let expected = matmul(weight.asType(.float32), x)
        XCTAssertEqual(actual.dtype, .float32)
        XCTAssertEqual(actual.shape, [1, 1, 17])
        XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
        XCTAssertFalse(allClose(actual, actual.asType(.bfloat16).asType(.float32)).item(Bool.self))
    }

    private func fixture(end: Int = 4) throws -> Data {
        let metadata: [String: Any] = [
            "layers.1.engram.embed.weight": [
                "dtype": "F8_E4M3", "shape": [1, 4], "data_offsets": [0, end]
            ]
        ]
        let json = try JSONSerialization.data(withJSONObject: metadata)
        var length = UInt64(json.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(json)
        data.append(contentsOf: [1, 2, 3, 4])
        return data
    }

    func testIndexUsesAbsoluteFileOffsetsAndRejectsDuplicateAndTruncatedTensors() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let first = directory.appendingPathComponent("part1.safetensors")
        let second = directory.appendingPathComponent("part2.safetensors")
        let data = try fixture()
        try data.write(to: first)
        let index = try V41ShardIndex(directory: directory)
        let tensor = try index.tensor("layers.1.engram.embed.weight")
        XCTAssertEqual(tensor.offset, UInt64(data.count - 4))
        XCTAssertEqual(tensor.size, 4)
        XCTAssertEqual(tensor.shape, [1, 4])
        XCTAssertEqual(tensor.dtype, "F8_E4M3")
        XCTAssertThrowsError(try index.tensor("layers.1.engram.embed.scale"))
        try data.write(to: second)
        XCTAssertThrowsError(try V41ShardIndex(directory: directory))
        try FileManager.default.removeItem(at: second)
        try fixture(end: 5).write(to: first)
        XCTAssertThrowsError(try V41ShardIndex(directory: directory))
        try Data([0, 0, 0]).write(to: first)
        XCTAssertThrowsError(try V41ShardIndex(directory: directory))
    }

    func testFP8UsesIndependentBlocksAndRoundsHalfwayCasesToEven() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // 448 makes the first block's scale 1. 449 in the second block
        // doubles it, so the subnormal spacing doubles from 2^-9 to 2^-8.
        var x = [Float](repeating: 0, count: 64)
        x[0] = 448
        x[1] = 1.0625
        x[2] = -1.1875
        x[3] = 1.0 / 512
        x[32] = 449
        x[33] = 1.0 / 512
        x[34] = 3.0 / 512
        let y = V41Weights.fp8(MLXArray(x, [2, 32])).asArray(Float.self)
        XCTAssertEqual(y[0], 448)
        XCTAssertEqual(y[1], 1)
        XCTAssertEqual(y[2], -1.25)
        XCTAssertEqual(y[3], 1.0 / 512)
        XCTAssertEqual(y[32], 448)
        XCTAssertEqual(y[33], 0)
        XCTAssertEqual(y[34], 4.0 / 512)
    }

    func testFP8GroupedProjectionKeepsRowsAndGroupsSeparate() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // E4M3 0x38 encodes +1. The second group's scale is twice the first.
        let weight = MLXArray([UInt32](repeating: 0x38383838, count: 2 * 128 * 32), [2, 128, 32])
        let scales = MLXArray([UInt8](repeating: 127, count: 512) +
                              [UInt8](repeating: 128, count: 512), [2, 128, 4])
        let input = MLXArray([Float](repeating: 1, count: 256) +
                             [Float](repeating: 3, count: 256), [2, 2, 128]).asType(.bfloat16)
        let out = V41Weights.projectFP8(input, weight: weight, scale: scales)
        for columns in [1, 2, 4] {
            let result = V41DecodeMetal.project(input, weight: weight, scale: scales, columns: columns)
            XCTAssertTrue((result .== out).all().item(Bool.self))
        }
        XCTAssertEqual(out.shape, [2, 2, 128])
        XCTAssertEqual(out.dtype, .bfloat16)
        XCTAssertEqual(out[.ellipsis, 0].asType(.float32).asArray(Float.self), [128, 256, 384, 768])
    }

    func testMXFP4ExpertGatherSupportsUnsortedAndSortedRoutes() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // E2M1 0x2 and 0x4 encode +1 and +2. The first input has two routes.
        let weight = MLXArray([UInt32](repeating: 0x22222222, count: 128 * 16) +
                              [UInt32](repeating: 0x44444444, count: 128 * 16), [2, 128, 16])
        let scales = MLXArray([UInt8](repeating: 127, count: 2 * 128 * 4), [2, 128, 4])
        let bank = V41Weights.Projection(weight: weight, scales: scales)
        let x = MLXArray.ones([1, 1, 1, 128], dtype: .bfloat16)
        let decode = bank(x, MLXArray([1, 0], [1, 2]), sorted: false)
        XCTAssertEqual(decode.shape, [1, 2, 1, 128])
        XCTAssertEqual(decode[.ellipsis, 0].asType(.float32).asArray(Float.self), [256, 128])
        let prompt = MLXArray.ones([64, 1, 128], dtype: .bfloat16)
        let ids = MLXArray([Int](repeating: 0, count: 32) + [Int](repeating: 1, count: 32))
        let prefill = bank(prompt, ids, sorted: true)
        XCTAssertEqual(prefill.shape, [64, 1, 128])
        XCTAssertEqual(prefill[.ellipsis, 0].asType(.float32).asArray(Float.self),
                       [Float](repeating: 128, count: 32) + [Float](repeating: 256, count: 32))
    }

    func testGateBiasOnlyAffectsExpertSelection() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let logits = MLXArray.zeros([1, 8], dtype: .float32)
        let bias = MLXArray([Float(-1), 10, 6, -2, 3, 2, 1, 4])
        let (ids, scores) = V41Weights.route(logits, bias: bias)
        XCTAssertEqual(ids.asArray(Int.self).sorted(), [1, 2, 4, 5, 6, 7])
        for score in scores.asArray(Float.self) {
            XCTAssertEqual(score, 0.25, accuracy: 1e-6)
        }
    }

    func testClampedSwiGLUOnlyCapsGateFromAbove() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let gate = MLXArray([Float(-20), 20, 20])
        let up = MLXArray([Float(20), 20, -20])
        let output = V41Weights.swiglu(gate, up).asArray(Float.self)
        XCTAssertEqual(output[0], -200 / (1 + exp(Float(20))), accuracy: 1e-8)
        XCTAssertEqual(output[1], 100 / (1 + exp(Float(-10))), accuracy: 1e-4)
        XCTAssertEqual(output[2], -output[1], accuracy: 1e-4)
    }
}

extension DeepseekV41WeightsTests {
    func testVerificationHeadMatchesSeparateCalls() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let x = ((arange(6 * 5120).asType(.float32) % 29 - 14) / 16).reshaped(6, 5120)
        let weights = ((arange(17 * 5120).asType(.float32) % 31 - 15) / 32)
            .asType(.bfloat16).reshaped(17, 5120)
        for n in 2...6 {
            let result = V41Weights.projectHead(x[..<n], weight: weights)
            XCTAssertEqual(result.shape, [1, n, 17])
            for i in 0..<n {
                XCTAssertEqual(result[0, i].asArray(Float.self),
                               V41Weights.projectHead(x[i], weight: weights).asArray(Float.self))
            }
        }
    }
}
