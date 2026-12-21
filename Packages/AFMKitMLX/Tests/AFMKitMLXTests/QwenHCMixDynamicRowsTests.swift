import MLX
import MLXNN
import MLXLMCommon
@testable import MLXLLM
@testable import AFMKitMLX
import XCTest

final class QwenHCMixDynamicRowsTests: XCTestCase {
    func testCommunitySingletonProjectionsMatchMLX() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        try checkSingletonProjections(bits: 4)
        try checkSingletonProjections(bits: 8)
    }

    private func checkSingletonProjections(bits: Int) throws {
        let hidden = 2048, columns = hidden * 4, rank = 256
        func projection(_ rows: Int, _ width: Int, _ seed: UInt32) -> QuantizedLinear {
            var state = seed
            let values: [Float] = (0..<(rows * width)).map { _ in
                state = state &* 1664525 &+ 1013904223
                return Float(Int32(bitPattern: state)) / Float(Int32.max) / 32
            }
            return QuantizedLinear(weight: MLXArray(values).asType(.bfloat16).reshaped(rows, width),
                bias: nil, groupSize: 64, bits: bits)
        }
        let down = projection(rank, columns, 11)
        let up = projection(columns, rank, 22)
        let inject = projection(4, columns, 33)
        let index = MLXArray(0..<columns).asType(.float32)
        for frequency: Float in [0.013, 0.171, 0.77, 1.41] {
            let x = sin(index * frequency).asType(.bfloat16).reshaped(1, 1, columns)
            let actual = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.decodeProjections(
                x, down: down, up: up, inject: inject, parallelForTesting: true, vectorUpForTesting: true))
            if bits == 4 {
                let original = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.decodeProjections(
                    x, down: down, up: up, inject: inject, parallelForTesting: false, vectorUpForTesting: false))
                XCTAssertTrue(arrayEqual(actual.0, original.0).item(Bool.self))
                XCTAssertTrue(arrayEqual(actual.1, original.1).item(Bool.self))
            }
            let projected = up(silu(down(x) / Float(4)))
            let expected = (sigmoid(projected).reshaped(1, 1, 4, hidden)
                * x.reshaped(1, 1, 4, hidden)).mean(axis: -2)
            let gates = 2 * sigmoid(inject(x) / Float(4))
            XCTAssertEqual(actual.0.shape, expected.shape)
            XCTAssertEqual(actual.1.shape, gates.shape)
            XCTAssertTrue(arrayEqual(actual.0, expected).item(Bool.self), "mix at \(frequency)")
            XCTAssertTrue(arrayEqual(actual.1, gates).item(Bool.self), "gate at \(frequency)")
        }
        let mixedGate = QuantizedLinear(weight: MLXArray.zeros([4, columns], dtype: .bfloat16),
            bias: nil, groupSize: 64, bits: bits == 8 ? 4 : 8)
        XCTAssertNil(Qwen4ExpHyperConnectionFusion.decodeProjections(
            index.asType(.bfloat16).reshaped(1, 1, columns), down: down, up: up, inject: mixedGate))
        let pair = MLXArray.zeros([1, 2, columns], dtype: .bfloat16)
        XCTAssertNil(Qwen4ExpHyperConnectionFusion.decodeProjections(
            pair, down: down, up: up, inject: inject))
        XCTAssertNil(Qwen4ExpHyperConnectionFusion.decodeProjections(
            index.reshaped(1, 1, columns), down: down, up: up, inject: inject))
    }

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

extension QwenHCMixDynamicRowsTests {
    func testPendingProjectionsMatchSeparateDispatches() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        func projection(_ rows: Int, _ width: Int, _ seed: Float, bits: Int = 4) -> QuantizedLinear {
            let idx = MLXArray(0..<(rows * width)).asType(.float32)
            let w = (sin(idx * seed) / Float(32)).asType(.bfloat16).reshaped(rows, width)
            return QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: bits)
        }
        let down = projection(256, 8192, 0.013)
        let up = projection(8192, 256, 0.062)
        let inject = projection(4, 8192, 0.023)
        let idx = MLXArray(0..<8192).asType(.float32)
        let norm = (cos(idx * 0.17) * 0.8).asType(.bfloat16)
        let gates = MLXArray([Float(0.03), 0.75, 1.03, 1.97]).asType(.bfloat16).reshaped(1, 1, 4)
        for seed: Float in [0.013, 0.025, 0.18, 0.79, 1.12] {
            let x = (sin(idx * seed) * 3).asType(.bfloat16).reshaped(1, 1, 8192)
            let y = (cos(idx[..<2048] * seed) * 2).asType(.bfloat16).reshaped(1, 1, 2048)
            func run(_ compiled: Bool, _ gate: Linear) -> Qwen4ExpHyperConnectionFusionOutput? {
                Qwen4ExpHyperConnectionFusion.mixPendingDecode(
                    input: x, normWeight: norm, output: y, weights: gates, epsilon: 1e-6,
                    compiled: compiled, down: down, up: up, inject: gate, enabledForTesting: true)
            }
            XCTAssertNil(run(true, inject))
            XCTAssertNil(run(false, projection(4, 8192, 0.023, bits: 8)))
            for compiled in [false, true] {
                let actual = try XCTUnwrap(compiled
                    ? CompiledDecodeTrace.withActive { run(true, inject) } : run(false, inject))
                let ref = Qwen4ExpHyperConnectionFusion.normalizeQuantizedRows(
                    input: x, normWeight: norm, hcCount: 4, hiddenSize: 2048,
                    epsilon: 1e-6, pendingOutput: y, pendingWeights: gates,
                    matchFusedInjection: true, compiledMean: compiled)
                let (mixed, injection) = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.decodeProjections(
                    ref.normalized, down: down, up: up, inject: inject))
                XCTAssertTrue(arrayEqual(actual.stream, ref.stream).item(Bool.self))
                XCTAssertTrue(arrayEqual(actual.mixed, mixed).item(Bool.self))
                XCTAssertTrue(arrayEqual(actual.injection, injection).item(Bool.self))
            }
        }
    }

    func testPendingDecodePreservesStreamAndBothNormalizationModes() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let index = MLXArray(0..<8192).asType(.float32)
        let weight = (cos(index * 0.17) * 0.8).asType(.bfloat16)
        let gates = MLXArray([Float(0.03), 0.75, 1.03, 1.97]).asType(.bfloat16).reshaped(1, 1, 4)
        for seed: Float in [0.013, 0.025, 0.18, 0.79, 1.12] {
            let x = (sin(index * seed) * 3).asType(.bfloat16).reshaped(1, 1, 8192)
            let y = (cos(index[..<2048] * seed) * 2).asType(.bfloat16).reshaped(1, 1, 2048)
            let stream = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.inject(
                output: y, residual: x, weights: gates, hcCount: 4, hiddenSize: 2048))
            func run(_ compiled: Bool) -> (normalized: MLXArray, stream: MLXArray)? {
                Qwen4ExpHyperConnectionFusion.normalizePendingDecode(
                    input: x, normWeight: weight, output: y, weights: gates,
                    epsilon: 1e-6, compiled: compiled)
            }
            XCTAssertNil(run(true))
            for compiled in [false, true] {
                let actual = try XCTUnwrap(compiled ? CompiledDecodeTrace.withActive { run(true) } : run(false))
                let expected = Qwen4ExpHyperConnectionFusion.normalizeQuantizedRows(
                    input: stream, normWeight: weight, hcCount: 4, hiddenSize: 2048,
                    epsilon: 1e-6, compiledMean: compiled)
                XCTAssertTrue(arrayEqual(actual.stream, stream).item(Bool.self))
                XCTAssertTrue(arrayEqual(actual.normalized, expected.normalized).item(Bool.self))
            }
        }
    }

    func testCommunityCompiledNormalizationMatchesTracedMean() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let index = MLXArray(0..<8192).asType(.float32)
        let weight = (cos(index * 0.17) * 0.8).asType(.bfloat16)
        let reference = compile(shapeless: false) { (input: MLXArray) -> MLXArray in
            let x = input.reshaped(1, 1, 4, 2048).asType(.float32)
            let normalized = x * rsqrt(mean(x * x, axis: -1, keepDims: true) + Float(1e-6))
            let gamma = (weight + 1).asType(.float32).reshaped(4, 2048)
            return (normalized * gamma).reshaped(input.shape).asType(input.dtype)
        }
        for i in 1...32 {
            let x = (sin(index * (0.013 * Float(i))) * 3).asType(.bfloat16).reshaped(1, 1, 8192)
            func fused(_ epsilon: Float) -> MLXArray? {
                Qwen4ExpHyperConnectionFusion.normalizeCompiledDecode(
                    input: x, normWeight: weight, epsilon: epsilon)
            }
            XCTAssertNil(fused(1e-6))
            XCTAssertNil(CompiledDecodeTrace.withActive { fused(1e-5) })
            let actual = try XCTUnwrap(CompiledDecodeTrace.withActive { fused(1e-6) })
            XCTAssertTrue(arrayEqual(actual, reference(x)).item(Bool.self), "Input \(i)")
        }
    }
}
