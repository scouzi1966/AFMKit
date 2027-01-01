import XCTest
@testable import AFMKitMLX

final class DeepseekV41ConeTests: XCTestCase {
    func testGroupedSelectionExcludesFutureChunks() {
        for ratio in [2, 4, 8] {
            for end in [512, 1024, 4096, 32768] {
                let completed = end / ratio
                for stored in [completed - 1, completed, completed + 512] {
                    XCTAssertEqual(V41AttentionCache.selectionWidth(stored, end: end, ratio: ratio,
                                                                   grouped: true), min(stored, completed))
                    XCTAssertEqual(V41AttentionCache.selectionWidth(stored, end: end, ratio: ratio,
                                                                   grouped: false), stored)
                }
            }
        }
    }

    func testGroupedFrontierRetainsExactlyTheUnfinishedChunks() {
        for count in 2...8 {
            for tail in [0, 1, 127, 128, 511, 512, 1536, 2541, 8192] {
                let ends = (0..<count).map { index in
                    DeepseekV41Model.decoderEnd(trailing: tail + (count - index - 1) * 512)
                }
                var first = 0
                for layer in 0..<40 {
                    let keep = DeepseekV41Model.groupFrontier(layer: layer, ends: ends, logits: tail == 0)
                    XCTAssertGreaterThanOrEqual(keep, first)
                    for i in ends.indices {
                        let logits = tail == 0 && i == count - 1
                        let needsInput = layer < ends[i] || layer == 20
                        let needsOutput = layer + 1 < ends[i] || layer < 20 || logits
                        XCTAssertEqual(i >= first, needsInput)
                        XCTAssertEqual(i >= keep, needsOutput)
                    }
                    first = keep
                }
            }
        }
    }

    func testOnlyTerminalDecoderWindowsCanSkipAttention() {
        func eligible(_ layer: Int, end: Int = 40, source: Int? = 20,
                      logits: Bool = false, verify: Bool = false, depth: Int = 0) -> Bool {
            DeepseekV41Model.onlyNeedsWindow(layer: layer, decoderEnd: end, compressor: source,
                                             logits: logits, verify: verify, draftDepth: depth)
        }
        XCTAssertTrue(eligible(39))
        XCTAssertTrue(eligible(21, end: 22))
        XCTAssertFalse(eligible(20, end: 21, source: nil))
        XCTAssertFalse(eligible(38))
        XCTAssertFalse(eligible(39, source: 39))
        XCTAssertFalse(eligible(39, logits: true))
        XCTAssertFalse(eligible(39, verify: true))
        XCTAssertFalse(eligible(39, depth: 1))
    }

    func testPerLayerSubmissionIsLimitedToOrdinarySingleTokenDecode() {
        for enabled in [false, true] {
            for count in [1, 2, 5, 128, 512] {
                for logits in [false, true] {
                    for verify in [false, true] {
                        for depth in [0, 3, 5] {
                            let actual = DeepseekV41Model.submitEveryDecodeLayer(
                                enabled: enabled, count: count, logits: logits, verify: verify, draftDepth: depth)
                            XCTAssertEqual(actual, enabled && logits && count == 1 && !verify && depth == 0)
                        }
                    }
                }
            }
        }
    }

    func testAlignedConeOnlyForFreshOrdinaryPrefill() {
        for enabled in [false, true] {
            for offset in [0, 47] {
                for bounded in [false, true] {
                    for depth in [0, 3, 5] {
                        XCTAssertEqual(DeepseekV41Model.useAlignedCone(
                            enabled: enabled, offset: offset, bounded: bounded, draftDepth: depth),
                            enabled && offset == 0 && !bounded && depth == 0)
                    }
                }
            }
        }
    }

    func testAlignedChunksRetainEveryLocalDependencyWithoutSplitting() {
        for length in [1, 127, 128, 129, 511, 512, 513, 2541, 2542, 4096, 4097, 32256, 32768] {
            for step in [63, 128, 512, 4096] {
                let chunks = DeepseekV41Model.prefillChunks(
                    count: length, offset: 0, step: step, bounded: false)
                let width = min(step, 512)
                XCTAssertEqual(chunks.map { $0.range.lowerBound }, Array(stride(from: 0, to: length, by: width)))
                XCTAssertEqual(chunks.last?.range.upperBound, length)
                XCTAssertTrue(chunks.allSatisfy { !$0.encoderOnly && $0.skipDecoderRows == 0 })
                for layer in 20..<40 {
                    let firstNeeded = max(0, length - (128 + (39 - layer) * 127))
                    let actual = chunks.first {
                        DeepseekV41Model.decoderEnd(trailing: length - $0.range.upperBound) > layer
                    }
                    XCTAssertEqual(actual?.range.lowerBound, firstNeeded / width * width)
                }
            }
        }
    }

    func testExhaustedRequestDoesNotMutateHealthyPeer() {
        let a = V41Sequence(), b = V41Sequence()
        a.offset = DeepseekV41Model.contextLimit
        b.offset = DeepseekV41Model.contextLimit - 1
        XCTAssertNotNil(a.decodeError(for: 7))
        XCTAssertNotNil(b.decodeError(for: -1))
        XCTAssertNil(b.decodeError(for: 7))
        XCTAssertEqual(b.offset, DeepseekV41Model.contextLimit - 1)
    }

    func testWidePrefillIsBoundedAndPreservesAllEncoderAndDecoderRows() {
        for count in [129, 513, 4097, 8191, 8192, 8193, 16383, 32256, 32768] {
            for step in [4096, 6144, 8192, 16384] {
                let chunks = DeepseekV41Model.prefillChunks(
                    count: count, offset: 0, step: step, bounded: true, joinTail: true, wide: true)
                XCTAssertTrue(chunks.allSatisfy { $0.range.count <= min(step, 8192) })
                XCTAssertEqual(chunks.flatMap { $0.range }, Array(0..<count))
                let queries = chunks.filter { !$0.encoderOnly }.flatMap { $0.range.dropFirst($0.skipDecoderRows) }
                XCTAssertEqual(queries, Array(count - 128..<count))
                if count < 8192 { XCTAssertTrue(chunks.allSatisfy { $0.range.count <= 4096 }) }
                if count == 32256 && step == 8192 { XCTAssertEqual(chunks.count, 4) }
            }
        }
        let full = DeepseekV41Model.prefillChunks(
            count: 8192, offset: 0, step: 8192, bounded: false, wide: true)
        XCTAssertTrue(full.allSatisfy { $0.range.count <= 512 && !$0.encoderOnly })
    }

    func testBoundedTailJoinsWithoutChangingDecoderPositions() {
        for count in [127, 128, 129, 511, 2048, 4095, 4096, 4097, 8192, 32256, 32768] {
            for step in [63, 128, 512, 4096] {
                let chunks = DeepseekV41Model.prefillChunks(
                    count: count, offset: 0, step: step, bounded: true, joinTail: true)
                XCTAssertTrue(chunks.allSatisfy { $0.range.count <= step })
                XCTAssertEqual(chunks.flatMap { $0.range }, Array(0..<count))
                let queries = chunks.filter { !$0.encoderOnly }.flatMap { $0.range.dropFirst($0.skipDecoderRows) }
                XCTAssertEqual(queries, Array(max(0, count - 128)..<count))
                if count == step && step > 128 { XCTAssertEqual(chunks.count, 1) }
                let resumed = DeepseekV41Model.prefillChunks(
                    count: count, offset: 5, step: step, bounded: true, joinTail: true)
                XCTAssertTrue(resumed.allSatisfy { !$0.encoderOnly && $0.skipDecoderRows == 0 })
            }
        }
    }

    func testEveryRetainedQueryHasItsWholeDependencyWindow() {
        for length in [127, 128, 129, 255, 2048, 2541, 2542, 4097, 32256, 32768] {
            for step in [63, 512, 4096] {
                let chunks = DeepseekV41Model.prefillChunks(count: length, offset: 0, step: step, bounded: true, retained: 2541)
                XCTAssertEqual(chunks.flatMap { $0.range }, Array(0..<length))
                for layer in 20..<40 {
                    let required = min(length, 128 + (39 - layer) * 127)
                    let first = chunks.first { DeepseekV41Model.decoderEnd(trailing: length - $0.range.upperBound) > layer }
                    XCTAssertLessThanOrEqual(first?.range.lowerBound ?? length, length - required)
                }
                XCTAssertEqual(chunks.filter(\.encoderOnly).last?.range.upperBound ?? 0, max(0, length - 2541))
            }
        }
    }
}
