import Foundation
import MLX
import MLXLMCommon
@testable import MLXLLM
import MLXVLM
import XCTest
@testable import AFMKitMLX

final class Qwen4OQTests: XCTestCase {
    private func configuration() throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model_type": "qwen4_moe",
            "text_config": [
                "model_type": "qwen4_moe_text",
                "hidden_size": 128, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
                "num_experts_per_tok": 1, "num_experts": 2, "vocab_size": 128,
                "layer_types": ["full_attention"], "hc_count": 2, "hc_lowrank": 64,
                "ple_layer_ids": [1], "ngram_size": 3, "heads_per_ngram": 1,
                "ngram_vocab_size_base": 11, "make_ngram_vocab_size_divisible_by": 8,
                "split_ngram_parts": 4, "ple_embed_dim": 128,
                "mtp": ["num_hidden_layers": 1],
            ],
            "vision_config": [
                "model_type": "qwen3_vl", "depth": 1, "hidden_size": 128,
                "intermediate_size": 256, "out_hidden_size": 128, "num_heads": 2,
                "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2,
                "num_position_embeddings": 16,
            ],
            "quantization": [
                "bits": 6, "group_size": 64,
                "mtp.fc_embedding": ["bits": 8, "group_size": 128],
            ],
        ])
    }

    func testLayoutFollowsSerializedTablesInBothFactories() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let data = try configuration()
        let path = "model.layers.0.ple.ple_embedding.ngram_embedding."
        // The same config describes two prime-sized tables or four equal shards.
        let standard = [path + "0.weight": MLXArray.zeros([11, 64]),
                        path + "1.weight": MLXArray.zeros([13, 64])]
        let model = Qwen4ExpModel(try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data))
        try model.prepareCheckpointLayout(weights: standard)
        XCTAssertEqual(model.sanitize(weights: standard)[path + "shards.1.weight"]?.shape, [13, 64])
        let original = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        XCTAssertEqual(original[path + "shards.0.weight"]?.shape, [11, 64])
        XCTAssertEqual(original[path + "shards.1.weight"]?.shape, [13, 64])
        let prefix = "language_model." + path
        var weights = [prefix + "weight_scale": MLXArray([Float(1)])]
        for i in 0..<4 { weights[prefix + "shards.\(i).weight"] = MLXArray.zeros([6, 64]) }
        try model.prepareCheckpointLayout(weights: weights)
        let clean = model.sanitize(weights: weights)
        XCTAssertNil(clean[path + "weight_scale"])
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        XCTAssertEqual(params[path + "shards.3.weight"]?.shape, [6, 64])
        let vlm = Qwen4ExpVL(try JSONDecoder().decode(Qwen4ExpVLConfiguration.self, from: data))
        try vlm.prepareCheckpointLayout(weights: weights)
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: vlm.parameters().flattened())[
            prefix + "shards.3.weight"]?.shape, [6, 64])
        weights[prefix + "shards.2.weight"] = MLXArray.zeros([5, 64])
        XCTAssertThrowsError(try model.prepareCheckpointLayout(weights: weights))
        weights[prefix + "shards.2.weight"] = nil
        XCTAssertThrowsError(try model.prepareCheckpointLayout(weights: weights))
    }

    func testPredictorMetadataUsesModuleOverridesAndRequiresWeights() throws {
        let config = try XCTUnwrap(JSONSerialization.jsonObject(with: configuration()) as? [String: Any])
        let plan = try XCTUnwrap(AFMMLXSpeculativeModelCompatibility.embeddedQwenNextMTPExpectedTensors(config: config))
        XCTAssertEqual(plan.count, 76)
        XCTAssertEqual(plan["fc_embedding.weight"]?.1, [128, 32])
        XCTAssertEqual(plan["fc_embedding.scales"]?.1, [128, 1])
        XCTAssertEqual(plan["fc_hidden.weight"]?.1, [128, 24])
        XCTAssertEqual(plan["layers.0.mlp.gate.weight"]?.1, [2, 128])
        XCTAssertNil(plan["layers.0.mlp.gate.scales"])
        XCTAssertNotNil(plan["layers.0.mlp.shared_expert_gate.scales"])
        XCTAssertFalse(AFMMLXSpeculativeModelCompatibility.evaluate(config: config, hasMTPSidecar: false).mtpCompatible)
    }

    func testCacheBudgetCoversTheWholeStackAndHonorsLimits() {
        let gib = UInt64(1 << 30)
        for (memory, expected) in [(64, false), (128, true)] {
            XCTAssertEqual(Qwen4ExpModel.canCacheExpertProjections(
                modelBytes: 46 * gib, projectionBytes: 16 * gib,
                memory: UInt64(memory) * gib, environment: [:]), expected)
        }
        XCTAssertTrue(Qwen4ExpModel.canCacheExpertProjections(
            modelBytes: 46 * gib, projectionBytes: 16 * gib, memory: 64 * gib,
            environment: ["VMLX_FUSED_GATE_UP_CACHE_LIMIT_MB": "512"]))
    }

    func testLocalTokenizerMatchesTiktoken() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFM_TEST_QWEN4_OQ"] else {
            throw XCTSkip("Set AFM_TEST_QWEN4_OQ to an indexed oQ checkpoint")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true).resolvingSymlinksInPath()
        let tokenizer = try await loadTokenizer(
            configuration: ModelConfiguration(directory: directory), hub: defaultHubApi)
        // Reference IDs from tiktoken with the checkpoint's ranks and regex.
        XCTAssertEqual(tokenizer.encode(text: "ABC 12345 !\n\nMontréal 好呀 3+4=7", addSpecialTokens: false),
            [24606, 220, 16, 17, 18, 19, 20, 729, 271, 10772, 94792, 220, 95887, 102894,
             220, 18, 10, 19, 28, 22])
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "What is the capital of France?"]], tools: nil,
            additionalContext: ["enable_thinking": false])
        XCTAssertEqual(ids, [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
            248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198,
            248045, 74455, 198, 248068, 248069,
        ])
    }

    func testLocalOQGreedyParity() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFM_TEST_QWEN4_OQ"] else {
            throw XCTSkip("Set AFM_TEST_QWEN4_OQ to an indexed oQ checkpoint")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true).resolvingSymlinksInPath()
        XCTAssertTrue(AFMMLXSpeculativeModelCompatibility.hasEmbeddedAssets(modelDirectory: directory))
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        _ = AFMMLXRuntimeMemoryController.applyDefaults(compileEnabled: nil)
        let context = try await LLMModelFactory.shared.load(configuration:
            ModelConfiguration(directory: directory))
        let model = try XCTUnwrap(context.model as? Qwen4ExpModel)
        let ids = try context.tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "What is the capital of France?"]], tools: nil,
            additionalContext: ["enable_thinking": false])
        let cache = model.newCache(parameters: nil)
        var tokens = ids
        var greedy = [Int]()
        for _ in 0..<12 {
            let logits = model(MLXArray(tokens.map(Int32.init)).reshaped(1, -1), cache: cache)
            let token = MLX.argMax(logits[0, -1]).item(Int.self)
            greedy.append(token)
            if context.resolvedEOSTokenIds.contains(token) { break }
            tokens = [token]
        }
        let text = context.tokenizer.decode(tokens: greedy)
        print("Qwen4 oQ greedy:", text)
        XCTAssertTrue(text.contains("Paris"))
        XCTAssertGreaterThan(greedy.count, 1)
        let head = try model.loadEmbeddedMTPHead(modelDirectory: directory)
        let generator = Qwen4ExpMTPGenerator(model: model, head: head, depth: 2)
        let speculative = generator.generate(promptIds: ids, maxTokens: greedy.count)
        XCTAssertEqual(greedy, speculative)
        print("Qwen4 oQ verified tokens:", greedy.count, "peak bytes:", Memory.peakMemory)
    }
}
