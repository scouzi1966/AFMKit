import MLXLLM
import MLXVLM
import XCTest
@testable import AFMKitMLX

final class MLXSerialVLMReplayTests: XCTestCase {
    func testSerialOverlapIsRestrictedToQualifiedTextChunks() {
        func permits(_ model: Any.Type, _ step: Int, _ setting: String? = nil) -> Bool {
            MLXReplayPrefill.permitsSerialOverlap(modelType: model, step: step, setting: setting)
        }
        XCTAssertTrue(permits(Qwen4ExpModel.self, 1024))
        XCTAssertFalse(permits(Qwen4ExpModel.self, 1024, "0"))
        XCTAssertFalse(permits(Qwen4ExpModel.self, 512))
        XCTAssertFalse(permits(Qwen4ExpModel.self, 2048))
        XCTAssertFalse(permits(Qwen4ExpVL.self, 1024))
        XCTAssertFalse(permits(Gemma4VLM.self, 1024))
    }

    func testOnlySerialMissKeepsOneEarlierCompletedChunk() {
        func anchor(_ checkpoints: [Int], overlap: Bool = true, prefix: Int = 0,
                    step: Int = 1024, setting: String? = nil) -> Int? {
            MLXReplayPrefill.serialChunkBoundary(eligible: overlap, restoredPrefix: prefix,
                checkpoints: checkpoints, step: step, setting: setting)
        }
        XCTAssertNil(anchor([]))
        XCTAssertNil(anchor([1024]))
        XCTAssertNil(anchor([4421], overlap: false))
        XCTAssertNil(anchor([4421], prefix: 1024))
        XCTAssertNil(anchor([4421], step: 0))
        XCTAssertNil(anchor([4421], setting: "0"))
        XCTAssertNil(anchor([4096, 4421]))
        XCTAssertEqual(anchor([4096]), 3072)
        XCTAssertEqual(anchor([4421]), 4096)
    }

    func testSerialChunkRestoresBranchWithoutTrimmingRecurrentState() throws {
        let radix = RadixTreeCache(modelID: "qwen-serial-branch")
        let common = Array(repeating: 7, count: 4400)
        let first = common + Array(repeating: 8, count: 52)
        let branch = common + Array(repeating: 9, count: 53)
        let boundaries = MLXReplayPrefill.boundaries(restoredPrefix: 0,
            finalBoundary: first.count - 1, promptSnapshotBackoffTokens: 31)
        XCTAssertEqual(boundaries, [4421])
        let anchor = try XCTUnwrap(MLXReplayPrefill.serialChunkBoundary(eligible: true,
            restoredPrefix: 0, checkpoints: boundaries, step: 1024, setting: nil))
        for length in [anchor, 4421, first.count] {
            radix.insert(tokens: Array(first.prefix(length)), layerStates: [],
                         statesAreIndependentSnapshots: true)
        }
        let restored = radix.findExactBoundaryMatch(branch)
        XCTAssertEqual(restored.prefixLen, 4096)
        XCTAssertEqual(restored.sourceTokenCount, restored.prefixLen)
        XCTAssertEqual(radix.findExactBoundaryMatch(first).prefixLen, first.count)
        XCTAssertEqual(radix.findExactBoundaryMatch(Array(first.prefix(4095)) + [0]).prefixLen, 0)
    }

    func testTextWrapperSharesSerialBackoffPolicyWithoutEnablingIneligibleInputs() {
        for model in [Qwen4ExpModel.self, Qwen4ExpVL.self] as [Any.Type] {
            XCTAssertTrue(MLXReplayPrefill.supportsSerialTextBackoff(
                modelType: model, eligibleInput: true))
            XCTAssertFalse(MLXReplayPrefill.supportsSerialTextBackoff(
                modelType: model, eligibleInput: false))
        }
        XCTAssertFalse(MLXReplayPrefill.supportsSerialTextBackoff(
            modelType: Gemma4VLM.self, eligibleInput: true))
    }

    func testToolTurnNewlineRetokenizationRestoresEarlierBoundaryNotLaterState() {
        // Captured Codex transition: 6772 -> 7640 tokens; final newline token
        // 198 becomes 271. Synthetic middle IDs keep this test checkpoint-free.
        let shared = Array(repeating: 42, count: 6771)
        let first = shared + [198]
        let next = shared + [271] + Array(repeating: 43, count: 868)
        let radix = RadixTreeCache(modelID: "qwen-vlm-tool-turn")
        radix.insert(tokens: first, layerStates: [], statesAreIndependentSnapshots: true)
        XCTAssertEqual(radix.findExactBoundaryMatch(first).prefixLen, first.count)
        XCTAssertEqual(radix.findExactBoundaryMatch(next).prefixLen, 0)
        let boundaries = MLXReplayPrefill.boundaries(restoredPrefix: 0,
            finalBoundary: first.count - 1, promptSnapshotBackoffTokens: 31)
        XCTAssertEqual(boundaries, [6741])
        for boundary in boundaries {
            radix.insert(tokens: Array(first.prefix(boundary)), layerStates: [],
                         statesAreIndependentSnapshots: true)
        }
        let restored = radix.findExactBoundaryMatch(next)
        XCTAssertEqual(restored.prefixLen, 6741)
        XCTAssertEqual(restored.sourceTokenCount, 6741)
        XCTAssertEqual(radix.findExactBoundaryMatch(first).prefixLen, first.count)
    }
}
