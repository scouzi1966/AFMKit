import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41BatchAttentionTests: XCTestCase {
    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    func testBatchedRotaryUsesAbsolutePositionsAcrossCompiledCalls() throws {
        let x = ((arange(4 * 3 * 512).asType(.float32) % 31 - 15) / 11)
            .reshaped(4, 3, 512).asType(.bfloat16)
        let freqs = (arange(32).asType(.float32) + 1) * 17
        let rotate = MLX.compile { (a: [MLXArray]) -> [MLXArray] in
            [
                V41AttentionMath.rotate(a[0], position: a[1], frequencies: nil),
                V41AttentionMath.rotate(a[0], position: a[1], frequencies: a[2], inverse: true, roundFP8: true)
            ]
        }
        for positions in [[0, 32_766, 101, 101], [1, 32_767, 102, 98]] {
            let actual = rotate([x, MLXArray(positions.map { Int32($0) }), freqs])
            XCTAssertEqual(actual.count, 2)
            for (i, result) in actual.enumerated() {
                let expected = concatenated(positions.enumerated().map { row, offset in
                    V41AttentionMath.rotate(
                        x[row..<(row + 1)], offset: offset, frequencies: i == 0 ? nil : freqs,
                        inverse: i == 1, roundFP8: i == 1)
                })
                XCTAssertTrue((result .== expected).all().item(Bool.self))
            }
        }
    }

    func testFusedIndexReducesSignedGatesAndPartialColumns() {
        for (rows, columns) in [(1, 513), (5, 2_048), (6, 4_097), (17, 32_768)] {
            let q = ((arange(rows * 32 * 128).asType(.float32) % 67 - 31) / 11)
                .reshaped(rows, 32, 128).asType(.bfloat16)
            let keys = ((arange(columns * 128).asType(.float32) % 131 - 71) / 17)
                .reshaped(columns, 128).asType(.bfloat16)
            let gates = ((arange(rows * 32).asType(.float32) % 13 - 6) / 7)
                .reshaped(rows, 32).asType(.bfloat16)
            let regular = V41AttentionMath.indexScores(q, keys: keys, gates: gates)
            let fast = V41AttentionMath.indexScores(q, keys: keys.asType(.float32), gates: gates, fused: true)
            XCTAssertTrue((regular .== fast).all().item(Bool.self), "shape \(rows)x\(columns)")
        }
    }

    func testSingleTokenSplitMatchesFullAttention() {
        func values(_ n: Int, factor: Int) -> MLXArray {
            ((arange(n).asType(.float32) * factor) % 103 - 52) / 41
        }
        let sinks = values(64, factor: 9)
        let local = V41AttentionMath.Memory(
            keys: values(128 * 512, factor: 17).reshaped(128, 512), visible: nil)
        let shared = V41AttentionMath.Memory(
            keys: values(512 * 512, factor: 11).reshaped(1, 512, 512), visible: nil)
        for factor in [1, 5, 33, 75] {
            let q = values(64 * 512, factor: factor).asType(.bfloat16).reshaped(1, 64, 512)
            let expected = V41AttentionMath.attendReference(q, local: local, shared: shared, sinks: sinks)
            let actual = V41AttentionMath.attend(
                q, local: local, shared: shared, sinks: sinks, decodeSplit: true)
            XCTAssertTrue((expected .== actual).all().item(Bool.self))
        }
    }

    func testSplitSoftmaxPreservesPartialMasksPerHeadSinksAndSlidingWindows() {
        let q = ((arange(3 * 64 * 512).asType(.float32) % 59 - 29) / 19)
            .reshaped(3, 64, 512).asType(.bfloat16)
        let sinks = (arange(64).asType(.float32) - 32) / 3
        let keys = ((arange(130 * 512).asType(.float32) % 29 - 13) / 9).reshaped(130, 512)
        let local = V41AttentionMath.Memory(
            keys: asStrided(keys, [3, 128, 512], strides: [512, 512, 1]),
            visible: arange(128) .>= arange(3).reshaped(3, 1))
        let bank = ((arange(3 * 512 * 512).asType(.float32) % 97 - 49) / 17).reshaped(3, 512, 512)
        let visible = arange(512) .< MLXArray([Int32(0), 169, 512]).reshaped(3, 1)
        for masked in [false, true] {
            let shared = V41AttentionMath.Memory(keys: bank, visible: masked ? visible : nil)
            let regular = V41AttentionMath.attendReference(q, local: local, shared: shared, sinks: sinks)
            let fast = V41AttentionMath.attendSplit(q, local: local, shared: shared, sinks: sinks)
            XCTAssertTrue((regular .== fast).all().item(Bool.self))
        }
    }

    func testWideSelectionDoesNotOverflowLaunchDimensions() throws {
        let count = 8192
        let scores = MLXArray.zeros([count, 513], dtype: .float32)
        let bank = MLXArray.zeros([513, 512], dtype: .bfloat16)
        let result = V41AttentionMath.select(bank, scores: scores, lengths: nil, fused: true, direct: true)
        // Construct the fallback graph but do not allocate its 8 GiB output.
        XCTAssertEqual(result.keys.shape, [count, 512, 512])
        XCTAssertEqual(result.positions?.shape, [count, 512])
        XCTAssertNotNil(result.source)
    }

    func testFusedGatherMatchesTiesAndPartiallyVisibleGroups() throws {
        let bank = ((arange(1_025 * 512).asType(.float32) % 251 - 120) / 17)
            .reshaped(1_025, 512).asType(.bfloat16)
        let lengths = MLXArray([Int32(128), 512, 1_025]).reshaped(3, 1)
        let scores = which(arange(1_025) .< lengths, (arange(1_025) % 97).asType(.float32), -Float.infinity)
        let regular = V41AttentionMath.select(bank, scores: scores, lengths: lengths)
        let fast = V41AttentionMath.select(bank, scores: scores, lengths: lengths, fused: true)
        XCTAssertTrue((regular.keys .== fast.keys).all().item(Bool.self))
        let expected = try XCTUnwrap(regular.visible)
        let actual = try XCTUnwrap(fast.visible)
        XCTAssertTrue((expected .== actual).all().item(Bool.self))
    }
}

extension DeepseekV41BatchAttentionTests {
    func testPackedMemoryKeepsMasksAndKeysSeparateAcrossRaggedRequests() throws {
        let a = V41AttentionMath.Memory(keys: MLXArray.ones([128, 512]), visible: nil)
        let b = V41AttentionMath.Memory(
            keys: MLXArray.ones([3, 128, 512]) * Float(3),
            visible: arange(128) .<= arange(3).reshaped(3, 1))
        let packed = try XCTUnwrap(V41PackedAttention.pack([a, b], counts: [1, 3], width: 128))
        XCTAssertEqual(packed.keys.shape, [4, 128, 512])
        let visible = try XCTUnwrap(packed.visible)
        XCTAssertEqual(visible.asType(.int32).sum(axis: 1).asArray(Int.self), [128, 1, 2, 3])
        let q = MLXArray.zeros([4, 64, 512], dtype: .bfloat16)
        let sinks = MLXArray.zeros([64])
        let expected = concatenated([
            V41AttentionMath.attend(q[..<1], local: a, shared: nil, sinks: sinks),
            V41AttentionMath.attend(q[1...], local: b, shared: nil, sinks: sinks)
        ])
        let result = V41AttentionMath.attend(q, local: packed, shared: nil, sinks: sinks)
        XCTAssertTrue((result .== expected).all().item(Bool.self))
        XCTAssertNil(V41PackedAttention.pack([a, b], counts: [1], width: 128))
        XCTAssertNil(V41PackedAttention.pack([a, b], counts: [1, 2], width: 128))
        XCTAssertNil(V41PackedAttention.pack([a, b], counts: [1, 3], width: 512))
    }
}

extension DeepseekV41BatchAttentionTests {
    func testTiledIndexPreservesScoresForRaggedBanksAndPartialTiles() {
        for (rows, width) in [(1, 513), (2, 2_079), (3, 4_096), (4, 4_097), (5, 32_768), (128, 1_027)] {
            let qRaw = ((arange(rows * 32 * 128).asType(.float32) % 101 - 43) / 39)
                .reshaped(rows, 32, 128).asType(.bfloat16)
            let kRaw = ((arange(width * 128).asType(.float32) % 127 - 79) / 47)
                .reshaped(width, 128).asType(.bfloat16)
            let q = V41AttentionMath.fp4(qRaw, e4m3: false)
            let keys = V41AttentionMath.fp4(kRaw, e4m3: false)
            let gates = ((arange(rows * 32).asType(.float32) % 37 - 19) / 21)
                .reshaped(rows, 32).asType(.bfloat16)
            let reference = V41AttentionMath.indexScores(q, keys: keys.asType(.float32), gates: gates)
            let actual = V41AttentionMath.indexScores(q, keys: keys, gates: gates, fused: true, tiled: true)
            XCTAssertTrue((actual .== reference).all().item(Bool.self), "shape \(rows)x\(width)")
        }
    }
}

extension DeepseekV41BatchAttentionTests {
    func testDirectPrefillUsesIndexedAndPaddedRowsWithoutChangingAttention() throws {
        let state = V41AttentionCache()
        let bankRaw = ((arange(521 * 512).asType(.float32) % 109 - 61) / 27).reshaped(521, 512)
        let bank = V41AttentionMath.fp4(bankRaw.asType(.bfloat16), e4m3: true)
        let sinks = (arange(64).asType(.float32) - 30) / 4
        let baseline = V41AttentionCache()
        for count in [128, 129, 128] {
            let localRaw = ((arange(count * 512).asType(.float32) % 97 - 36) / 27).reshaped(count, 512)
            let local = state.appendWindow(localRaw.asType(.bfloat16), layer: 8, direct: true)
            let q = ((arange(count * 64 * 512).asType(.float32) % 239 - 113) / 71)
                .reshaped(count, 64, 512).asType(.bfloat16)
            let lengths = minimum(arange(count) * 5, 521).reshaped(count, 1)
            let raw = ((arange(count * 521) * 17) % 103).asType(.float32).reshaped(count, 521)
            let scores = which(arange(521) .< lengths, raw, -Float.infinity)
            let shared = V41AttentionMath.select(bank, scores: scores, lengths: lengths, fused: true, direct: true)
            if local.keys.ndim == 3 { XCTAssertNotNil(local.source) }
            XCTAssertNotNil(shared.source)
            XCTAssertNotNil(shared.positions)
            let fast = V41AttentionMath.attend(q, local: local, shared: shared, sinks: sinks)
            let original = baseline.appendWindow(localRaw.asType(.bfloat16), layer: 8, direct: false)
            let reference = V41AttentionMath.attendSplit(q, local: original, shared: shared, sinks: sinks)
            XCTAssertTrue((fast .== reference).all().item(Bool.self))
        }
    }
}
