import MLX
import XCTest
import MLXLLM
@testable import AFMKitMLX

final class DeepseekV41DecodeMetalTests: XCTestCase {
    func testRoutedResidualPreservesBFloat16Boundary() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let d = 5120
        for period in [53, 97, 197] {
            func values(_ n: Int) -> MLXArray {
                (arange(n).asType(.float32) % period - 28) / 39
            }
            let routed = values(6 * d).asType(.bfloat16).reshaped(1, 6, 1, d)
            let shared = (-values(d)).asType(.bfloat16).reshaped(1, d)
            let residual = values(4 * d).asType(.bfloat16).reshaped(1, 4, d)
            let post = values(4).reshaped(1, 4)
            let comb = values(16).reshaped(1, 4, 4)
            let block = V41Weights.combine(routed, shared: shared)
            let expected = DeepseekV4Math.hcExpand4(blockOut: block, residual: residual,
                                                    post: post, comb: comb, hiddenSize: d)
            let actual = V41Weights.combineAndExpand(routed, shared: shared, residual: residual,
                                                     post: post, comb: comb)
            XCTAssertEqual(actual.shape, expected.shape)
            XCTAssertEqual(actual.dtype, expected.dtype)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }
    }

    func testSingleDenseMatchesMLXAcrossFlashWidths() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for k in [1280, 2304, 5120, 6144, 8192] {
            let n = 256
            let base = arange(n / 32).reshaped(-1, 1)
            let tiles = ((base + arange(k / 32)) % 17 + 111).asType(.uint8)
            let scales = contiguous(repeated(tiles, count: 32, axis: 0))
            let raw = arange(n * k / 4).asType(.uint32).reshaped(n, k / 4)
            let w = (raw * MLXArray(UInt32(1597334677))) & MLXArray(UInt32(0xfdfdfdfd))
            for period in [37, 113, 197] {
                let values = (arange(k).asType(.float32) % period - 17) / 17
                let x = V41Weights.fp8(values.reshaped(1, k).asType(.bfloat16))
                let expected = quantizedMM(x, w, scales: scales, biases: nil,
                                           groupSize: 32, bits: 8, mode: .mxfp8)
                let actual = V41DecodeMetal.singleDense(x, weight: w, scale: scales)
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.dtype, expected.dtype)
                XCTAssertTrue((actual .== expected).all().item(Bool.self), "width \(k)")
            }
        }
    }

    func testRoutedDownMatchesMLXWithIndependentInputs() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let k = 2304, n = 5120, experts = 7
        let ids = MLXArray([UInt32(6), 4, 0, 1, 5, 2]).reshaped(1, 6)
        let raw = arange(experts * n * k / 8).asType(.uint32).reshaped(experts, n, k / 8)
        let w = raw * MLXArray(UInt32(2654435761))
        let base = arange(experts * n * k / 32).reshaped(experts, n, k / 32)
        let scales = (base % 17 + 110).asType(.uint8)
        for period in [37, 113, 197] {
            let input = (arange(6 * k).asType(.float32) % period - 17) / 17
            let x = V41Weights.fp8(input.reshaped(1, 6, 1, k).asType(.bfloat16))
            let expected = V41Weights.Projection(weight: w, scales: scales)(x, ids, sorted: false)
            let actual = V41DecodeMetal.routedDown(x, ids: ids, weight: w, scale: scales)
            XCTAssertEqual(actual.shape, expected.shape)
            XCTAssertEqual(actual.dtype, expected.dtype)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }
    }

    func testRoutedPairMatchesMLXFastGather() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let k = 5120, n = 2304, experts = 7
        let ids = MLXArray([UInt32(6), 4, 0, 1, 5, 2]).reshaped(1, 6)
        let raw = arange(experts * n * k / 8).asType(.uint32).reshaped(experts, n, k / 8)
        let gate = raw * MLXArray(UInt32(1597334677))
        let up = raw * MLXArray(UInt32(2654435761))
        let base = arange(experts * n * k / 32).reshaped(experts, n, k / 32)
        let gs = (base % 17 + 110).asType(.uint8), us = (base % 13 + 115).asType(.uint8)
        eval(gate, up, gs, us, ids)
        for period in [37, 113, 197] {
            let input = (arange(k).asType(.float32) % period - 17) / 17
            let x = V41Weights.fp8(input.reshaped(1, 1, 1, k).asType(.bfloat16))
            let expectedGate = V41Weights.Projection(weight: gate, scales: gs)(x, ids, sorted: false)
            let expectedUp = V41Weights.Projection(weight: up, scales: us)(x, ids, sorted: false)
            let expected = concatenated([expectedGate, expectedUp], axis: -1)
            for narrow in [false, true] {
                let actual = V41DecodeMetal.routedPair(
                    x, ids: ids, gate: gate, gateScale: gs, up: up, upScale: us, narrow: narrow)
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.dtype, expected.dtype)
                XCTAssertTrue((actual .== expected).all().item(Bool.self))
            }
        }
    }

    func testDenseBlockMatchesMLXForVerificationAndGroupedAttention() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // The inputs are dyadic fractions so every partial sum is exactly
        // representable. Exercise signed weights and E4M3 subnormal values.
        for groups in [1, 8] {
            let k = 1280, n = 128
            let codes: [UInt32] = [0x01380080, 0xA83DB002, 0xB3841895, 0xB8380204]
            let packed = (0..<(groups * n * k / 4)).map { codes[($0 + $0 / 7) % codes.count] }
            let shape = groups == 1 ? [n] : [groups, n]
            let w = MLXArray(packed, shape + [k / 4])
            let blocks = arange(groups * n / 32).reshaped(-1, 1)
            let scales = ((blocks + arange(k / 32)) % 4 + 122).asType(.uint8)
            let s = contiguous(repeated(scales, count: 32, axis: 0)).reshaped(shape + [k / 32])
            for batch in [2, 3, 4, 5, 6, 7, 8, 10, 12] {
                let values = (arange(batch * groups * k).asType(.float32) % 19 - 9) / 16
                let x = values.reshaped(groups == 1 ? [batch, k] : [batch, groups, k]).asType(.bfloat16)
                let y = quantizedMM(groups == 1 ? x : x.transposed(1, 0, 2), w, scales: s,
                                    biases: nil, groupSize: 32, bits: 8, mode: .mxfp8)
                let expected = groups == 1 ? y : y.transposed(1, 0, 2)
                if batch <= 6 {
                    for columns in [2, 4] {
                        let fused = V41DecodeMetal.project(x, weight: w, scale: s, columns: columns)
                        XCTAssertTrue((fused .== expected).all().item(Bool.self))
                    }
                }
                let actual = V41DecodeMetal.project(x, weight: w, scale: s)
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.dtype, expected.dtype)
                XCTAssertTrue((actual .== expected).all().item(Bool.self))
            }
        }
    }

    func testGroupedOutputMatchesMLXSingleTokenReduction() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let groups = 8, n = 1024, k = 4096
        let row = arange(groups * n / 32).reshaped(-1, 1)
        let scales = ((row + arange(k / 32)) % 11 + 110).asType(.uint8)
        let s = contiguous(repeated(scales, count: 32, axis: 0)).reshaped(groups, n, k / 32)
        // Vary packed bytes within a dot product, including signed subnormals.
        // Exact small-integer dot products alone cannot detect reassociation.
        let index = arange(groups * n * k / 4).asType(.uint32)
        let codes = (index * MLXArray(UInt32(1597334677))) & MLXArray(UInt32(0xfdfdfdfd))
        let w = codes.reshaped(groups, n, k / 4)
        for period in [37, 113, 197] {
            let input = (arange(groups * k).asType(.float32) % period - 17) / 17
            let x = V41Weights.fp8(input.reshaped(1, groups, k).asType(.bfloat16))
            let expected = quantizedMM(
                x.transposed(1, 0, 2), w, scales: s, biases: nil,
                groupSize: 32, bits: 8, mode: .mxfp8).transposed(1, 0, 2)
            let actual = V41DecodeMetal.groupedOutput(x, weight: w, scale: s)
            XCTAssertEqual(actual.shape, expected.shape)
            XCTAssertEqual(actual.dtype, expected.dtype)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }
    }

    func testExpertPairMatchesSeparateGathersWithDifferentRoutesAndScales() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let k = 5120, n = 128, experts = 7
        let gate = MLXArray.full([experts, n, k / 8], values: MLXArray(UInt32(0x76543210)))
        let up = MLXArray.full([experts, n, k / 8], values: MLXArray(UInt32(0x89ABCDEF)))
        let base = arange(experts * n * k / 32).reshaped(experts, n, k / 32)
        let gs = (base % 7 + 121).asType(.uint8), us = (base % 3 + 125).asType(.uint8)
        for (tokens, routes) in [(1, 3), (1, 6), (4, 6), (6, 3)] {
            let ids = ((arange(tokens * routes) * 5 + 1) % experts).reshaped(tokens, routes).asType(.uint32)
            let x = ((arange(tokens * k).asType(.float32) % 17 - 8) / 16)
                .reshaped(tokens, 1, 1, k).asType(.bfloat16)
            let expectedGate = V41Weights.Projection(weight: gate, scales: gs)(x, ids, sorted: false)
            let expectedUp = V41Weights.Projection(weight: up, scales: us)(x, ids, sorted: false)
            let pair = V41DecodeMetal.gateUp(x, ids: ids, gate: gate, gateScale: gs, up: up, upScale: us)
            let expected = concatenated([expectedGate, expectedUp], axis: -1)
            XCTAssertEqual(pair.shape, expected.shape)
            XCTAssertEqual(pair.dtype, expected.dtype)
            XCTAssertTrue((pair .== expected).all().item(Bool.self))
            let scores = MLXArray.ones([tokens, routes, 1, 1]) / 8
            let actual = V41Weights.expertHidden(pair, scores: scores)
            let hidden = V41Weights.expertHidden(expectedGate, expectedUp, scores: scores)
            XCTAssertTrue((actual .== hidden).all().item(Bool.self))
        }
    }
}
