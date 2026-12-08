import Foundation
import MLX
@testable import MLXLLM
import XCTest
@testable import AFMKitMLX

final class Qwen4DFlashTests: XCTestCase {
    func testMatchesReplayBoundaryAndFinalSingleton() {
        func boundaries(_ count: Int, _ backoff: Int) -> [Int] {
            var offsets = [Int]()
            var start = 0
            while start < count {
                let end = Qwen4DFlashWeights.prefillEnd(offset: start, end: min(start + 2048, count),
                    count: count, backoff: backoff)
                guard end > start else { XCTFail("Stalled prefill"); break }
                offsets.append(end)
                start = end
            }
            return offsets
        }
        XCTAssertEqual(boundaries(4448, 31), [2048, 4096, 4417, 4447, 4448])
        XCTAssertEqual(boundaries(4448, 0), [2048, 4096, 4448])
        XCTAssertEqual(boundaries(20, 31), [19, 20])
        XCTAssertEqual(boundaries(1, 31), [1])
    }

    func testCausalWindowMovesWithinSpeculativeBlock() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for past in [1, 2047, 2048] {
            for length in [2, 4, 8] {
                let mask = Qwen4DraftContext.attentionMask(past: past, length: length)
                let actual = mask.asType(.int32).asArray(Int32.self)
                var expected = [Int32]()
                for row in 0..<length {
                    for key in 0..<(past + length) {
                        let distance = past + row - key
                        expected.append((0...2048).contains(distance) ? 1 : 0)
                    }
                }
                XCTAssertEqual(actual, expected)
            }
        }
    }

    func testRejectsIncompatibleDraftGeometry() throws {
        var config: [String: Any] = [
            "architectures": ["DFlash2DraftModel"], "hidden_size": 2048,
            "num_hidden_layers": 5, "intermediate_size": 6144,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "sliding_window": 2048, "rope_theta": 10_000_000, "is_causal": true,
            "dflash_config": ["target_layer_ids": [19, 23, 27, 31, 35], "block_size": 8,
                "mask_token_id": 248077, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16] as [String: Any],
        ]
        try Qwen4DFlashWeights.validate(config)
        config["is_causal"] = false
        XCTAssertThrowsError(try Qwen4DFlashWeights.validate(config))
        config["is_causal"] = true
        config["dflash_config"] = ["target_layer_ids": [19, 23, 27, 31, 36]]
        XCTAssertThrowsError(try Qwen4DFlashWeights.validate(config))
    }
}
