import Foundation
import MLX
import MLXFast
import MLXNN
@testable import MLXLLM
import XCTest
@testable import AFMKitMLX

final class QwenNextGDNNormalizationFusionTests: XCTestCase {
    private let keyHeads = 2
    private let valueHeads = 6
    private let convolutionKernel = 4

    func testReferenceSelectionKeepsOrdinaryFusionForUnqualifiedGeometry() {
        func select(batch: Int = 1, width: Int = 128, key: Int = 128,
                    value: Int = 128, verification: Bool = false, enabled: Bool = true) -> Bool {
            Qwen4ExpGatedDeltaPrework.shouldUseReferencePrefillNormalization(
                enabled: enabled, batchSize: batch, sequenceLength: width,
                keyHeadDimension: key, valueHeadDimension: value, hasVerificationPolicy: verification)
        }
        XCTAssertTrue(select())
        XCTAssertFalse(select(key: 64, value: 64), "Unqualified reference geometry must retain ordinary fusion")
        XCTAssertFalse(select(value: 64))
        XCTAssertFalse(select(batch: 2))
        XCTAssertFalse(select(width: 1))
        XCTAssertFalse(select(width: 15))
        XCTAssertFalse(select(verification: true))
        XCTAssertFalse(select(enabled: false))
    }

    /// Mirror Q/K inputs into V so the oracle observes the kernel's exact
    /// convolution/SiLU result. This isolates normalization, not convolution.
    func testOrdinaryBF16NormalizationMatchesMLXReduction() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let dimension = 128
        let channels = 3 * dimension
        let taps = 2
        let row = (0..<dimension).map { Float($0.isMultiple(of: 4) ? 16 : 1.3125) }
        let projected = MLXArray(row + row + row).asType(.bfloat16).reshaped(1, 1, channels)
        let weight = MLXArray((0..<channels).flatMap { _ in [Float(0), 1] })
            .asType(.bfloat16).reshaped(channels, taps, 1)
        let scalar = MLXArray.zeros([1, 1, 1], dtype: .bfloat16)
        let output = try XCTUnwrap(Qwen4ExpGatedDeltaPrework.call(
            projected: projected, prior: MLXArray.zeros([1, taps - 1, channels], dtype: .bfloat16),
            convolutionWeight: weight, projectedA: scalar, projectedB: scalar,
            aLog: MLXArray.zeros([1], dtype: .bfloat16), dtBias: MLXArray.zeros([1], dtype: .bfloat16),
            keyHeads: 1, valueHeads: 1, keyHeadDimension: dimension,
            valueHeadDimension: dimension, convolutionKernel: taps))
        let activated = output.values
        let expectedKeys = activated * rsqrt((activated * activated).sum(axis: -1, keepDims: true) + 1e-6)
        let expectedQueries = expectedKeys * MLXArray(1 / sqrt(Float(dimension))).asType(.bfloat16)
        assertExact(output.keys, expectedKeys, "Ordinary keys must use the MLX reduction contract")
        assertExact(output.queries, expectedQueries, "Ordinary queries must use the MLX reduction contract")
    }

    private func values(_ shape: [Int], seed: Int, scale: Float, dtype: DType) -> MLXArray {
        MLXArray((0..<shape.reduce(1, *)).map { Float(($0 * 13 + seed) % 47 - 23) / 32 * scale })
            .reshaped(shape).asType(dtype)
    }

    private func assertExact(_ actual: MLXArray, _ expected: MLXArray, _ label: String,
                             file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.shape, expected.shape, label, file: file, line: line)
        XCTAssertEqual(actual.dtype, expected.dtype, label, file: file, line: line)
        let difference = abs(actual.asType(.float32) - expected.asType(.float32))
        XCTAssertEqual(difference.max().item(Float.self), 0, label, file: file, line: line)
    }

    func testFusedReferencePrefillMatchesComposedOracleExactly() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let headDimension = 128
        let channels = (2 * keyHeads + valueHeads) * headDimension
        for dtype: DType in [.bfloat16, .float16] {
            let weight = values([channels, convolutionKernel, 1], seed: 5, scale: 0.25, dtype: dtype)
            let aLog = values([valueHeads], seed: 7, scale: 1, dtype: dtype)
            let dtBias = values([valueHeads], seed: 11, scale: 1, dtype: dtype)
            for width in [16, 31, 97, 128, 129, 257] {
                for scale: Float in [0, 0.003, 1, 8] {
                    let projected = values([1, width, channels], seed: 3, scale: scale, dtype: dtype)
                    let prior = values([1, convolutionKernel - 1, channels], seed: 17, scale: scale, dtype: dtype)
                    let a = values([1, width, valueHeads], seed: 19, scale: 1, dtype: dtype)
                    let b = values([1, width, valueHeads], seed: 23, scale: 1, dtype: dtype)
                    func run(reference: Bool) -> Qwen4ExpGatedDeltaPreworkOutput? {
                        Qwen4ExpGatedDeltaPrework.call(projected: projected, prior: prior,
                            convolutionWeight: weight, projectedA: a, projectedB: b,
                            aLog: aLog, dtBias: dtBias, keyHeads: keyHeads, valueHeads: valueHeads,
                            keyHeadDimension: headDimension, valueHeadDimension: headDimension,
                            convolutionKernel: convolutionKernel, referencePrefillQKNormalization: reference)
                    }
                    let control = try XCTUnwrap(run(reference: false))
                    let actual = try XCTUnwrap(run(reference: true))
                    let input = concatenated([prior, projected], axis: 1)
                    let mixed = silu(MLX.conv1d(input, weight, groups: channels))
                    let pieces = MLX.split(mixed, indices: [keyHeads * headDimension, 2 * keyHeads * headDimension], axis: -1)
                    let q = pieces[0].reshaped(1, width, keyHeads, headDimension)
                    let k = pieces[1].reshaped(1, width, keyHeads, headDimension)
                    let ones = MLXArray.ones([headDimension], dtype: dtype)
                    let expectedQ = MLXFast.rmsNorm(q, weight: ones, eps: 1e-6)
                        * MLXArray(1 / Float(headDimension)).asType(dtype)
                    let expectedK = MLXFast.rmsNorm(k, weight: ones, eps: 1e-6)
                        * MLXArray(sqrt(1 / Float(headDimension))).asType(dtype)
                    let label = "dtype=\(dtype) width=\(width) scale=\(scale)"
                    assertExact(actual.queries, expectedQ, "queries \(label)")
                    assertExact(actual.keys, expectedK, "keys \(label)")
                    assertExact(actual.values, pieces[2].reshaped(1, width, valueHeads, headDimension), "values \(label)")
                    assertExact(actual.convolutionState, input[0..., width..., 0...], "state \(label)")
                    assertExact(actual.values, control.values, "unchanged values \(label)")
                    assertExact(actual.convolutionState, control.convolutionState, "unchanged history \(label)")
                    assertExact(actual.gate, control.gate, "unchanged gate \(label)")
                    assertExact(actual.beta, control.beta, "unchanged beta \(label)")
                }
            }
        }
    }

    func testReferenceVariantRejectsDecodeVerificationBatchAndOtherHeadGeometry() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for (batch, width, headDimension) in [(1, 1, 128), (1, 8, 128), (1, 15, 128), (2, 4, 128), (1, 128, 64)] {
            let channels = (2 * keyHeads + valueHeads) * headDimension
            func run(reference: Bool) -> Qwen4ExpGatedDeltaPreworkOutput? {
                Qwen4ExpGatedDeltaPrework.call(
                    projected: MLXArray.zeros([batch, width, channels], dtype: .bfloat16),
                    prior: MLXArray.zeros([batch, convolutionKernel - 1, channels], dtype: .bfloat16),
                    convolutionWeight: MLXArray.zeros([channels, convolutionKernel, 1], dtype: .bfloat16),
                    projectedA: MLXArray.zeros([batch, width, valueHeads], dtype: .bfloat16),
                    projectedB: MLXArray.zeros([batch, width, valueHeads], dtype: .bfloat16),
                    aLog: MLXArray.zeros([valueHeads], dtype: .bfloat16),
                    dtBias: MLXArray.zeros([valueHeads], dtype: .bfloat16),
                    keyHeads: keyHeads, valueHeads: valueHeads,
                    keyHeadDimension: headDimension, valueHeadDimension: headDimension,
                    convolutionKernel: convolutionKernel, allowBatch: true,
                    referencePrefillQKNormalization: reference)
            }
            XCTAssertNil(run(reference: true))
            XCTAssertNotNil(run(reference: false), "Existing path must remain supported")
        }
    }
}

extension QwenNextGDNNormalizationFusionTests {
    func testCommunityDecodeStepPreservesOutputAndBothCaches() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        func data(_ dims: [Int], _ seed: Int) -> MLXArray {
            values(dims, seed: seed, scale: 0.75, dtype: .bfloat16)
        }
        let weight = data([8192, 4, 1], 7)
        let aLog = data([32], 3), bias = data([32], 4)
        var prior = data([1, 3, 8192], 11)
        var state = values([1, 32, 128, 128], seed: 23, scale: 0.1, dtype: .float32)
        for i in 0..<4 {
            let qkv = data([1, 1, 8192], 5 * i)
            let a = data([1, 1, 32], 17 + i), b = data([1, 1, 32], 29 - i)
            let prepared = try XCTUnwrap(Qwen4ExpGatedDeltaPrework.call(
                projected: qkv, prior: prior, convolutionWeight: weight,
                projectedA: a, projectedB: b, aLog: aLog, dtBias: bias,
                keyHeads: 16, valueHeads: 32, keyHeadDimension: 128,
                valueHeadDimension: 128, convolutionKernel: 4))
            let expected = gatedDeltaKernel(
                q: prepared.queries, k: prepared.keys, v: prepared.values,
                g: prepared.gate, beta: prepared.beta, state: state)
            let actual = try XCTUnwrap(Qwen4ExpGatedDeltaPrework.decodeStep(
                projected: qkv, prior: prior, convolutionWeight: weight,
                projectedA: a, projectedB: b, aLog: aLog, dtBias: bias, state: state))
            assertExact(actual.output, expected.0, "Output at step \(i)")
            assertExact(actual.convolution, prepared.convolutionState, "History at step \(i)")
            assertExact(actual.state, expected.1, "State at step \(i)")
            XCTAssertNil(Qwen4ExpGatedDeltaPrework.decodeStep(
                projected: qkv, prior: prior, convolutionWeight: weight,
                projectedA: a, projectedB: b, aLog: aLog, dtBias: bias,
                state: state.asType(.bfloat16)))
            prior = actual.convolution
            state = actual.state
        }
    }
}
