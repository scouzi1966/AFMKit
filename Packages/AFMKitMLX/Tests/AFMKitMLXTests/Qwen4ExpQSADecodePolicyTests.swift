@testable import MLXLLM
import MLX
import MLXNN
@testable import AFMKitMLX
import XCTest

final class Qwen4ExpQSADecodePolicyTests: XCTestCase {
    func testPrefillSubmissionsStaySeparateFromDecodeAndVerification() {
        for width in [128, 352, 1024] {
            XCTAssertEqual(qwen4ExpPrefillDispatchStride(
                shape: [1, width, 8192], layerCount: 40, policy: nil, enabled: true), 4)
        }
        for shape in [[], [1, 128], [1, 1, 8192], [1, 127, 8192], [2, 128, 8192], [1, 128, 4096]] {
            XCTAssertEqual(qwen4ExpPrefillDispatchStride(
                shape: shape, layerCount: 40, policy: nil, enabled: true), 0)
        }
        let prompt = [1, 1024, 8192]
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 40, policy: .batched, enabled: true), 0)
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 40, policy: nil, enabled: false), 0)
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 48, policy: nil, enabled: true), 0)
    }

    func testCommunityByteSelectionPreservesBlockOrderAndTies() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for count in [513, 1112, 1113, 2048] {
            var values = (0..<count).map { Float(($0 * 17) % 73 - 16) }
            values[0] = .nan
            values[1] = -.infinity
            values[2] = -0.0
            let scores = MLXArray(values).reshaped(1, 1, count)
            func select(_ byte: Bool) throws -> [Int32] {
                let ids = try XCTUnwrap(Qwen4ExpQSAVerifyRadixSelection.call(
                    scores: scores, visibleBlockCounts: [count], topK: 512, decodeByteDigits: byte))
                return ids.asArray(Int32.self)
            }
            XCTAssertEqual(try select(true), try select(false))
        }
    }

    func testCommunitySplitAttentionMatchesUnsplitAcrossTails() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let query = sin(MLXArray(0..<(16 * 256)).asType(.float32) * 0.17)
            .asType(.bfloat16).reshaped(1, 16, 1, 256)
        // Slice a larger allocation so the second KV head has a capacity stride.
        let index = MLXArray(0..<(2 * 4608 * 256)).asType(.float32)
        let keys = sin(index * 0.031).asType(.bfloat16).reshaped(1, 2, 4608, 256)
        let values = cos(index * 0.013).asType(.bfloat16).reshaped(keys.shape)
        for length in [2052, 4448, 4449, 4450, 4451] {
            let ids = (0..<512).map { Int32($0 * (length / 4 - 1) / 511) }
            let blocks = MLXArray(ids).reshaped(1, 1, 512)
            func run(_ split: Bool) throws -> MLXArray {
                try XCTUnwrap(Qwen4ExpQSADecodeAttention.call(
                    queries: query, keys: keys[0..., 0..., ..<length, 0...],
                    values: values[0..., 0..., ..<length, 0...], scale: 0.0625,
                    selectedBlocks: blocks, compressionRatio: 4, splitForTesting: split))
            }
            let expected = try run(false)
            let actual = try run(true)
            XCTAssertEqual(actual.shape, query.shape)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "KV length \(length)")
        }
    }

    func testCommunitySharedExpertGateMatchesNativeQMV() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let index = MLXArray(0..<2048).asType(.float32)
        let weight = (sin(index * 0.17) / Float(32)).asType(.bfloat16).reshaped(1, 2048)
        let gate = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        for frequency: Float in [0.01, 0.13, 0.29, 0.79, 1.03, 1.79] {
            let x = cos(index * frequency).asType(.bfloat16).reshaped(1, 1, 2048)
            let actual = try XCTUnwrap(Qwen4ExpSharedExpertGate.call(x, gate))
            XCTAssertEqual(actual.shape, [1, 1, 1])
            XCTAssertTrue(arrayEqual(actual, gate(x)).item(Bool.self))
        }
        XCTAssertNil(Qwen4ExpSharedExpertGate.call(
            MLXArray.zeros([1, 2, 2048], dtype: .bfloat16), gate))
        XCTAssertNil(Qwen4ExpSharedExpertGate.call(
            index.reshaped(1, 1, 2048), gate))
    }

    func testIndexerCoversBoundaryTailThenSelectsBlocksInUniformBatch() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        guard Qwen4ExpQSADecodeAttention.shouldSelectBlocks(
            batch: 1, keyLength: 2_049, dtype: .bfloat16)
        else { throw XCTSkip("Requires enabled GPU QSA decode attention") }
        for batch in [1, 2] {
            let indexer = Qwen4ExpQSAIndexer(try Self.smallConfiguration())
            let cache = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
            _ = cache.updateIndexKeys(
                MLXArray.zeros([batch, 2_048, 8]), positionIDs: nil)
            let prefix = MLXArray.zeros([batch, 1, 2_048, 8])
            _ = cache.update(keys: prefix, values: prefix)
            for visibleTokens in 2_049...2_052 {
                let selection = indexer(
                    MLXArray.zeros([batch, 1, 16], dtype: .bfloat16),
                    positionIDs: nil, cache: cache)
                if visibleTokens < 2_052 {
                    guard case .some(.mask(let mask)) = selection else {
                        return XCTFail("Expected complete visible mask at \(visibleTokens)")
                    }
                    XCTAssertEqual(mask.shape, [1, 1, 1, visibleTokens])
                    XCTAssertTrue(mask.all().item(Bool.self))
                } else {
                    guard case .some(.blocks(let blocks)) = selection else {
                        return XCTFail("Expected optimized blocks at \(visibleTokens)")
                    }
                    XCTAssertEqual(blocks.shape, [batch, 1, 512])
                    let ids = blocks.asArray(Int32.self)
                    for row in 0..<batch {
                        let selected = Array(ids[(row * 512)..<((row + 1) * 512)])
                        XCTAssertEqual(Set(selected).count, 512)
                        XCTAssertTrue(selected.allSatisfy { $0 >= 0 && $0 < 513 })
                    }
                }
                let row = MLXArray.zeros([batch, 1, 1, 8])
                _ = cache.update(keys: row, values: row)
            }
        }
    }

    private static func smallConfiguration() throws -> Qwen4ExpTextConfiguration {
        let config: [String: Any] = [
            "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1,
            "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
            "num_experts_per_tok": 1, "num_experts": 1,
            "layer_types": ["full_attention"], "vocab_size": 32,
            "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 8,
            "indexer_budget": 2_048, "indexer_compress_ratio": 4,
        ]
        return try JSONDecoder().decode(
            Qwen4ExpTextConfiguration.self,
            from: JSONSerialization.data(withJSONObject: config))
    }

    func testIncompleteTailAtBudgetDoesNotRequireBlockSelection() {
        for ratio in [4, 8, 16] {
            let budget = 2_048
            let blockTopK = budget / ratio
            for visibleTokens in (budget - 1)..<(budget + ratio) {
                XCTAssertFalse(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                    previousOffset: visibleTokens - 1,
                    compressionRatio: ratio,
                    blockTopK: blockTopK),
                    "visibleTokens=\(visibleTokens), ratio=\(ratio)")
            }
        }
    }

    func testFirstExcessCompleteBlockKeepsOptimizedSelectionEligible() {
        for ratio in [4, 8, 16] {
            for visibleTokens in [2_048 + ratio, 4_096, 8_192] {
                XCTAssertTrue(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                    previousOffset: visibleTokens - 1,
                    compressionRatio: ratio,
                    blockTopK: 2_048 / ratio))
            }
        }
    }

    func testSelectionUsesConfiguredBudgetAndCurrentQueryVisibility() {
        // A wider allocated key bank must not make a short visible prefix
        // eligible. The decision deliberately accepts only the query offset.
        for budget in [64, 1_024, 2_048] {
            XCTAssertFalse(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                previousOffset: budget,
                compressionRatio: 4,
                blockTopK: budget / 4))
            XCTAssertTrue(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                previousOffset: budget + 3,
                compressionRatio: 4,
                blockTopK: budget / 4))
        }
    }
}
