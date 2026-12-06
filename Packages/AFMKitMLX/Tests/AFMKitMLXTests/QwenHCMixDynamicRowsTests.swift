import MLX
import MLXNN
import MLXLMCommon
@testable import MLXLLM
@testable import AFMKitMLX
import XCTest

final class QwenHCMixDynamicRowsTests: XCTestCase {
    func testQwen4SingletonNormUsesOnlyEagerPath() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let hidden = 2048, streams = 4
        let index = MLXArray(0..<(streams * hidden)).asType(.float32)
        let weight = (cos(index * 0.17) * 0.8).asType(.bfloat16)
        let input = (sin(index * 0.07) * 3).asType(.bfloat16).reshaped(1, 1, streams * hidden)
        func fused() -> MLXArray? {
            Qwen4ExpHyperConnectionFusion.normalizeGroupedPrefill(
                input: input, normWeight: weight, groupSize: hidden, epsilon: 1e-6)
        }
        XCTAssertNil(CompiledDecodeTrace.withActive { fused() })
        let actual = try XCTUnwrap(fused())
        let x = input.asType(.float32).reshaped(1, 1, streams, hidden)
        let normalized = x * rsqrt(mean(x * x, axis: -1, keepDims: true) + Float(1e-6))
        let gamma = (weight + 1).asType(.float32).reshaped(streams, hidden)
        let expected = (normalized * gamma).reshaped(input.shape).asType(.bfloat16)
        XCTAssertEqual(actual.shape, input.shape)
        XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
    }

    func testQwen4SingletonMixMatchesNativeBF16() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let hidden = 2048, streams = 4
        let index = MLXArray(0..<(streams * hidden)).asType(.float32)
        let up = (sin(index * 0.07) * 12).asType(.bfloat16).reshaped(1, 1, streams * hidden)
        let normalized = cos(index * 0.13).asType(.bfloat16).reshaped(up.shape)
        let actual = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: up, normalized: normalized, groupSize: hidden, forceEnabledForTesting: true))
        let expected = (sigmoid(up).reshaped(1, 1, streams, hidden)
            * normalized.reshaped(1, 1, streams, hidden)).mean(axis: -2)
        XCTAssertEqual(actual.shape, [1, 1, hidden])
        XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
        XCTAssertNil(Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: up, normalized: normalized, groupSize: 1024, forceEnabledForTesting: true))
        let pair = concatenated([up, up], axis: 1)
        XCTAssertNil(Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: pair, normalized: pair, groupSize: hidden, forceEnabledForTesting: true))
    }

    func testChangingRowCountsPreservesNativeArithmeticAndOutputExtent() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let hidden = 256, streams = 4
        // Reuse the same compiled kernel across changing, non-power-of-two
        // extents. Return to a previous extent to catch stale captured counts.
        for rows in [128, 129, 257, 128] {
            let index = MLXArray(0..<(rows * streams * hidden)).asType(.float32)
            let up = sin(index * 0.07).asType(.bfloat16).reshaped(1, rows, streams * hidden)
            let normalized = cos(index * 0.13).asType(.bfloat16).reshaped(up.shape)
            let actual = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
                up: up, normalized: normalized, groupSize: hidden, forceEnabledForTesting: true))
            let expected = (sigmoid(up).reshaped(1, rows, streams, hidden)
                * normalized.reshaped(1, rows, streams, hidden)).mean(axis: -2)
            XCTAssertEqual(actual.shape, [1, rows, hidden])
            XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
        }
    }
}
