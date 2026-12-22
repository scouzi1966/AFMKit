import Foundation
import XCTest
import MLXVLM
@testable import AFMKitMLX

final class AFMMLXModelArchitectureTests: XCTestCase {
    func testMuseM3UltraMetalSchedulingRespectsManualSettings() {
        func limits(_ chip: String, _ environment: [String: String] = [:]) -> AFMMLXMetalSchedulingLimits? {
            AFMMLXMetalSchedulingPolicy.recommendedLimits(
                canonicalModelType: "muse_glimmer", processorBrand: chip, environment: environment)
        }
        XCTAssertEqual(limits("Apple M3 Ultra"), AFMMLXMetalSchedulingLimits(
            maxOperationsPerBuffer: 128, maxMegabytesPerBuffer: 256))
        XCTAssertNil(limits("Apple M3 Max"))
        XCTAssertNil(limits("Apple M2 Ultra"))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_MB_PER_BUFFER": "100"]))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_OPS_PER_BUFFER": "75"]))
    }

    func testQwen4M3UltraCommandBuffersRespectOverrides() {
        func limits(_ chip: String, _ env: [String: String] = [:]) -> AFMMLXMetalSchedulingLimits? {
            AFMMLXMetalSchedulingPolicy.recommendedLimits(
                canonicalModelType: "qwen4_moe", processorBrand: chip, environment: env)
        }
        XCTAssertEqual(limits("Apple M3 Ultra"), AFMMLXMetalSchedulingLimits(
            maxOperationsPerBuffer: 128, maxMegabytesPerBuffer: 512))
        XCTAssertNil(limits("Apple M3 Max"))
        XCTAssertNil(limits("Apple M2 Ultra"))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_MB_PER_BUFFER": "100"]))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_OPS_PER_BUFFER": "75"]))
    }

    func testDeepSeekV41M3UltraBufferLimitsPreserveOverrides() {
        func limits(_ chip: String, _ env: [String: String] = [:]) -> AFMMLXMetalSchedulingLimits? {
            AFMMLXMetalSchedulingPolicy.recommendedLimits(
                canonicalModelType: "deepseek_v41", processorBrand: chip, environment: env)
        }
        XCTAssertEqual(limits("Apple M3 Ultra"), AFMMLXMetalSchedulingLimits(
            maxOperationsPerBuffer: 200, maxMegabytesPerBuffer: 100_000))
        XCTAssertNil(limits("Apple M3 Max"))
        XCTAssertNil(limits("Apple M2 Ultra"))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_MB_PER_BUFFER": "100"]))
        XCTAssertNil(limits("Apple M3 Ultra", ["MLX_MAX_OPS_PER_BUFFER": "75"]))
    }

    func testDeepSeekV4UltraUsesMeasuredMetalSchedulingLimits() {
        XCTAssertEqual(
            AFMMLXMetalSchedulingPolicy.recommendedLimits(
                canonicalModelType: "deepseek_v4",
                processorBrand: "Apple M3 Ultra",
                environment: [:]),
            AFMMLXMetalSchedulingLimits(
                maxOperationsPerBuffer: 200,
                maxMegabytesPerBuffer: 100_000)
        )
    }

    func testMetalSchedulingPolicyDoesNotAffectOtherArchitecturesOrHardware() {
        XCTAssertNil(AFMMLXMetalSchedulingPolicy.recommendedLimits(
            canonicalModelType: "qwen3_5_moe",
            processorBrand: "Apple M3 Ultra",
            environment: [:]))
        XCTAssertNil(AFMMLXMetalSchedulingPolicy.recommendedLimits(
            canonicalModelType: "deepseek_v4",
            processorBrand: "Apple M3 Max",
            environment: [:]))
    }

    func testMetalSchedulingPolicyPreservesExplicitMLXOverrides() {
        XCTAssertNil(AFMMLXMetalSchedulingPolicy.recommendedLimits(
            canonicalModelType: "deepseek_v4",
            processorBrand: "Apple M3 Ultra",
            environment: [AFMMLXMetalSchedulingPolicy.operationsEnvironmentKey: "75"]))
        XCTAssertNil(AFMMLXMetalSchedulingPolicy.recommendedLimits(
            canonicalModelType: "deepseek_v4",
            processorBrand: "Apple M3 Ultra",
            environment: [AFMMLXMetalSchedulingPolicy.megabytesEnvironmentKey: "125"]))
    }

    func testCanonicalModelTypeNormalizesKnownAliases() {
        XCTAssertEqual(AFMMLXModelArchitecture.canonicalModelType("qwen3.5"), "qwen3_5")
        XCTAssertEqual(AFMMLXModelArchitecture.canonicalModelType("qwen3.6_next"), "qwen3_next")
        XCTAssertEqual(AFMMLXModelArchitecture.canonicalModelType("qwen3.5_vl"), "qwen3_vl")
        XCTAssertEqual(AFMMLXModelArchitecture.canonicalModelType("gemma-4-text"), "gemma4_text")
        XCTAssertEqual(AFMMLXModelArchitecture.canonicalModelType("LLaMA"), "llama")
    }

    func testSupportedAndBlockedModelTypes() {
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("qwen3.5"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("qwen4_exp"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("qwen4_moe"))
        XCTAssertTrue(AFMMLXModelArchitecture.isDualModeModelType("qwen4_moe"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("qwen3_vl"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("deepseek_v4"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("glm5_next"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("afmoe"))
        XCTAssertTrue(AFMMLXModelArchitecture.isSupported("muse_glimmer"))
        XCTAssertFalse(AFMMLXModelArchitecture.isSupported("unknown_arch"))

        XCTAssertTrue(AFMMLXModelArchitecture.crashesMetal("afmoe"))
        XCTAssertFalse(AFMMLXModelArchitecture.crashesMetal("qwen3"))
    }

    func testGLM53FlashIsDualModeAndDefaultsToTextFactory() throws {
        let config: [String: Any] = [
            "model_type": "glm5_next",
            "architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": [
                "model_type": "glm5_next_text",
                "num_attention_heads": 64,
            ],
            "vision_config": ["model_type": "glm5_next_vision"],
        ]

        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            config, modelID: "converted/GLM-5.3-Flash-MLX")

        XCTAssertEqual(preflight.canonicalModelType, "glm5_next")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertFalse(preflight.requiresVisionModelFactory)
        XCTAssertEqual(
            AFMMLXModelFactoryPolicy.initialFactory(forceVLM: false, architecture: preflight),
            .llm)
    }

    func testLanguageVisionAndDualModeClassification() {
        XCTAssertTrue(AFMMLXModelArchitecture.isLanguageModelType("llama"))
        XCTAssertTrue(AFMMLXModelArchitecture.isLanguageModelType("deepseek_v4"))
        XCTAssertFalse(AFMMLXModelArchitecture.isVisionModelType("deepseek_v4"))
        XCTAssertFalse(AFMMLXModelArchitecture.isLanguageModelType("qwen3.5"))

        XCTAssertTrue(AFMMLXModelArchitecture.isVisionModelType("qwen3.5"))
        XCTAssertTrue(AFMMLXModelArchitecture.isDualModeModelType("qwen3.5"))
        XCTAssertTrue(AFMMLXModelArchitecture.isVisionModelType("muse_glimmer"))
        XCTAssertFalse(AFMMLXModelArchitecture.isLanguageModelType("muse_glimmer"))
        XCTAssertFalse(AFMMLXModelArchitecture.isDualModeModelType("muse_glimmer"))
        XCTAssertFalse(AFMMLXModelArchitecture.isDualModeModelType("qwen3_vl"))
        XCTAssertTrue(AFMMLXModelArchitecture.isDualModeModelType("qwen4_exp"))
    }

    func testQwen4ExpSupportsTextAndVisionFactories() throws {
        let config: [String: Any] = [
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": [
                "model_type": "qwen4_exp_text",
                "num_attention_heads": 20,
            ],
            "vision_config": ["model_type": "qwen4_exp_vision"],
        ]

        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            config,
            modelID: "Vontra/Qwen3.8-Flash-Next-MLX-4bit"
        )

        XCTAssertEqual(preflight.canonicalModelType, "qwen4_exp")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertFalse(preflight.requiresVisionModelFactory)
        XCTAssertEqual(
            AFMMLXModelFactoryPolicy.initialFactory(forceVLM: false, architecture: preflight),
            .llm
        )
        XCTAssertEqual(
            AFMMLXModelFactoryPolicy.initialFactory(forceVLM: true, architecture: preflight),
            .vlm
        )
        XCTAssertTrue(AFMMLXRequestMediaPolicy.supports(.image, architecture: preflight))
        XCTAssertFalse(AFMMLXRequestMediaPolicy.supports(.video, architecture: preflight))
        XCTAssertEqual(
            AFMMLXLoadedModeSwitchPolicy.make(
                loadedModelRepoID: "Vontra/Qwen3.8-Flash-Next-MLX-4bit",
                loadedModelType: "qwen4_exp",
                isLoadedModelVLM: false,
                loadedModelDirectoryIsVision: true
            ),
            .currentLoadedModel(targetVLM: true)
        )
    }

    func testMuseGlimmerConfigurationUsesVisionFactory() throws {
        let config: [String: Any] = [
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 200092,
            "text_config": [
                "model_type": "muse_glimmer_text",
                "num_attention_heads": 32,
            ],
            "vision_config": ["model_type": "muse_glimmer_vision"],
        ]
        XCTAssertFalse(AFMMLXModelArchitecture.isDualModeConfiguration(config))
        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            config, modelID: "mlx-community/Muse-Glimmer-30B-4bit")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertTrue(preflight.requiresVisionModelFactory)
    }

    func testMuseGlimmerPublishedConfigDecodesArchitectureFieldsWithoutModelIDHeuristics() throws {
        let configData = try JSONSerialization.data(withJSONObject: [
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 200092,
            "video_token_id": 200091,
            "text_config": [
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "layer_types": ["sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 0],
                "qk_scale_factor": 3.87,
            ],
            "vision_config": [
                "model_type": "muse_glimmer_vision",
                "hidden_size": 1536,
                "num_hidden_layers": 50,
            ],
        ])
        let decoded = try JSONSerialization.jsonObject(with: configData) as! [String: Any]

        XCTAssertEqual(decoded["model_type"] as? String, "muse_glimmer")
        XCTAssertEqual((decoded["text_config"] as? [String: Any])?["hidden_size"] as? Int, 6656)
        XCTAssertEqual((decoded["vision_config"] as? [String: Any])?["num_hidden_layers"] as? Int, 50)

        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            decoded, modelID: "arbitrary/local-folder")
        XCTAssertEqual(preflight.canonicalModelType, "muse_glimmer")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertTrue(preflight.requiresVisionModelFactory)
        XCTAssertEqual(
            AFMMLXModelFactoryPolicy.initialFactory(forceVLM: false, architecture: preflight),
            .vlm)
    }

    func testMuseGlimmerFactorySelectionIsArchitectureDriven() throws {
        let config: [String: Any] = [
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": ["hidden_size": 6656],
            "vision_config": ["hidden_size": 1536],
        ]
        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            config, modelID: "some-owner/not-muse-named-directory")
        let plan = AFMMLXRemoteModelLoadPolicy.plan(
            repoID: "some-owner/not-muse-named-directory",
            requestedIsVision: false,
            forceLLMOnly: false,
            preflight: preflight)

        XCTAssertTrue(plan.isVision)
        XCTAssertTrue(plan.correctedVisionFromRequest)
        XCTAssertTrue(plan.forceLLMOnlyApplied == false)
    }

    func testUnsafeHybridArchitecturesForceSerialGeneration() {
        XCTAssertTrue(MLXModelService.requiresSerialGeneration(canonicalModelType: "cohere2_moe"))
        XCTAssertTrue(MLXModelService.requiresSerialGeneration(canonicalModelType: "muse_glimmer"))
        XCTAssertFalse(MLXModelService.requiresSerialGeneration(canonicalModelType: "qwen3"))
        XCTAssertFalse(MLXModelService.requiresSerialGeneration(canonicalModelType: "nemotron_h"))
    }

    func testDualModeConfigurationRequiresVisionConfig() {
        XCTAssertTrue(
            AFMMLXModelArchitecture.isDualModeConfiguration([
                "model_type": "qwen3.5",
                "text_config": ["model_type": "qwen3_5"],
                "vision_config": ["model_type": "qwen3_vl"],
            ])
        )

        XCTAssertFalse(
            AFMMLXModelArchitecture.isDualModeConfiguration([
                "model_type": "qwen3.5",
                "text_config": ["model_type": "qwen3_5"],
            ])
        )
    }

    func testDualModeConfigurationReadsModelDirectory() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let config: [String: Any] = [
            "model_type": "qwen3.5",
            "text_config": ["model_type": "qwen3_5"],
            "vision_config": ["model_type": "qwen3_vl"],
        ]
        let data = try JSONSerialization.data(withJSONObject: config)
        try data.write(to: directory.appendingPathComponent("config.json"))

        XCTAssertTrue(AFMMLXModelArchitecture.isDualModeConfiguration(in: directory))
    }

    func testPreflightConfigurationReturnsSharedLoadPolicy() throws {
        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            [
                "model_type": "qwen3.5",
                "text_config": ["model_type": "qwen3_5"],
                "vision_config": ["model_type": "qwen3_vl"],
            ],
            modelID: "mlx-community/Qwen3.5-35B-A3B-4bit"
        )

        XCTAssertEqual(preflight.modelType, "qwen3.5")
        XCTAssertEqual(preflight.canonicalModelType, "qwen3_5")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertTrue(preflight.requiresVisionModelFactory)
    }

    func testQwen38PublishedConfigurationUsesExistingQwen35MultimodalArchitecture() throws {
        let config = Qwen38PublishedConfigFixture.mxfp8

        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            config,
            modelID: "mlx-community/Qwen3.8-27B-mxfp8"
        )

        XCTAssertEqual(preflight.modelType, "qwen3_5")
        XCTAssertEqual(preflight.canonicalModelType, "qwen3_5")
        XCTAssertTrue(preflight.isVisionConfiguration)
        XCTAssertFalse(preflight.requiresVisionModelFactory)
        XCTAssertEqual(
            AFMMLXModelFactoryPolicy.initialFactory(forceVLM: false, architecture: preflight),
            .llm
        )
        XCTAssertTrue(AFMMLXRequestMediaPolicy.supports(.image, architecture: preflight))
        XCTAssertTrue(AFMMLXRequestMediaPolicy.supports(.video, architecture: preflight))
        XCTAssertTrue(AFMMLXModelArchitecture.isDualModeConfiguration(config))
    }

    func testQwen38PublishedConfigurationDecodesWithQwen35VLMFactoryConfiguration() throws {
        let data = try JSONSerialization.data(withJSONObject: Qwen38PublishedConfigFixture.mxfp8)
        XCTAssertNoThrow(try JSONDecoder().decode(Qwen3_5MoEVLConfiguration.self, from: data))
    }

    func testDeepseekV40731PreflightUsesLanguageModelFactory() throws {
        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            [
                "model_type": "deepseek_v4",
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 43,
                "n_routed_experts": 256,
                "num_nextn_predict_layers": 1,
            ],
            modelID: "Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX"
        )

        XCTAssertEqual(preflight.canonicalModelType, "deepseek_v4")
        XCTAssertFalse(preflight.isVisionConfiguration)
        XCTAssertFalse(preflight.requiresVisionModelFactory)
    }

    func testDirectoryPreflightDetectsArchitectureIndependentOfModelID() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let data = try JSONSerialization.data(withJSONObject: [
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
        ])
        try data.write(to: directory.appendingPathComponent("config.json"))

        let preflight = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: "local/arbitrary-folder-name"
        )

        XCTAssertEqual(preflight.canonicalModelType, "deepseek_v4")
        XCTAssertEqual(preflight.modelID, "local/arbitrary-folder-name")
    }

    func testRemoteModelLoadPlanUsesRequestedVisionWithoutPreflight() {
        let plan = AFMMLXRemoteModelLoadPolicy.plan(
            repoID: "mlx-community/Qwen3-4B-4bit",
            requestedIsVision: false,
            forceLLMOnly: false,
            preflight: nil
        )

        XCTAssertEqual(plan.repoID, "mlx-community/Qwen3-4B-4bit")
        XCTAssertEqual(plan.modelName, "Qwen3-4B-4bit")
        XCTAssertFalse(plan.isVision)
        XCTAssertNil(plan.preflightModelType)
        XCTAssertFalse(plan.correctedVisionFromRequest)
        XCTAssertFalse(plan.forceLLMOnlyApplied)
    }

    func testRemoteModelLoadPlanCorrectsVisionFromPreflight() {
        let preflight = AFMMLXModelArchitecturePreflight(
            modelID: "mlx-community/Qwen3.5-35B-A3B-4bit",
            modelType: "qwen3.5",
            canonicalModelType: "qwen3_5",
            isVisionConfiguration: true,
            requiresVisionModelFactory: true
        )

        let plan = AFMMLXRemoteModelLoadPolicy.plan(
            repoID: preflight.modelID,
            requestedIsVision: false,
            forceLLMOnly: false,
            preflight: preflight
        )

        XCTAssertEqual(plan.modelName, "Qwen3.5-35B-A3B-4bit")
        XCTAssertTrue(plan.isVision)
        XCTAssertEqual(plan.preflightModelType, "qwen3.5")
        XCTAssertTrue(plan.correctedVisionFromRequest)
        XCTAssertFalse(plan.forceLLMOnlyApplied)
    }

    func testRemoteModelLoadPlanForceLLMOnlyOverridesVisionPreflight() {
        let preflight = AFMMLXModelArchitecturePreflight(
            modelID: "mlx-community/Qwen3.5-35B-A3B-4bit",
            modelType: "qwen3.5",
            canonicalModelType: "qwen3_5",
            isVisionConfiguration: true,
            requiresVisionModelFactory: true
        )

        let plan = AFMMLXRemoteModelLoadPolicy.plan(
            repoID: preflight.modelID,
            requestedIsVision: true,
            forceLLMOnly: true,
            preflight: preflight
        )

        XCTAssertFalse(plan.isVision)
        XCTAssertFalse(plan.correctedVisionFromRequest)
        XCTAssertTrue(plan.forceLLMOnlyApplied)
    }

    func testPreflightConfigurationRejectsUnsupportedAndBlockedArchitectures() {
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            ["model_type": "unknown_arch"],
            modelID: "example/Unknown"
        )) { error in
            guard case AFMMLXModelArchitecturePreflightError.unsupportedArchitecture(
                let modelType,
                let modelID
            ) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(modelType, "unknown_arch")
            XCTAssertEqual(modelID, "example/Unknown")
        }

        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            ["model_type": "afmoe"],
            modelID: "apple/AFMoE"
        )) { error in
            guard case AFMMLXModelArchitecturePreflightError.metalCrashArchitecture(
                let modelType,
                let modelID
            ) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(modelType, "afmoe")
            XCTAssertEqual(modelID, "apple/AFMoE")
        }
    }

    func testDeepseekV41HasDedicatedSerialTextRuntime() throws {
        XCTAssertTrue(AFMMLXModelArchitecture.languageModelTypes.contains("deepseek_v41"))
        XCTAssertFalse(AFMMLXModelArchitecture.visionModelTypes.contains("deepseek_v41"))
        XCTAssertTrue(MLXModelService.requiresSerialGeneration(canonicalModelType: "deepseek_v41"))
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            ["model_type": "deepseek_v41"], modelID: "missing-text-config"))
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            ["model_type": "deepseek_v41", "text_config": ["hidden_size": 5120],
             "quantization": ["bits": 4]], modelID: "unsupported-repack"))
    }

    func testDeepseekV41CEDLayoutTracksIndependentKVAndIndexProducers() throws {
        let ratios = [0, 0] + Array(repeating: 2, count: 18)
            + Array(repeating: 1, count: 20) + [0, 0, 0]
        var raw: [String: Any] = [
            "num_hidden_layers": 40,
            "num_nextn_predict_layers": 3,
            "compress_ratios": ratios,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384_006_168, 384_016_682],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 8,
            "engram_vocab_size": 16_000_000,
        ]
        let layout = try JSONDecoder().decode(
            AFMDeepseekV41Layout.self, from: JSONSerialization.data(withJSONObject: raw))
        XCTAssertEqual(layout.layers.count, 40)
        XCTAssertNil(layout.layers[1].compressedKVSource)
        XCTAssertEqual(layout.layers[1].engramRows, 384_006_168)
        XCTAssertEqual(layout.layers[13].compressedKVSource, 8)
        XCTAssertEqual(layout.layers[14].engramRows, 384_016_682)
        let firstBuckets = try XCTUnwrap(layout.layers[1].engram?.buckets)
        let secondBuckets = try XCTUnwrap(layout.layers[14].engram?.buckets)
        XCTAssertEqual(firstBuckets.count, 24)
        XCTAssertEqual(firstBuckets.first, 16_000_057)
        XCTAssertEqual(secondBuckets.count, 24)
        XCTAssertTrue(Set(firstBuckets).isDisjoint(with: secondBuckets))
        let table = try XCTUnwrap(layout.layers[1].engram)
        let multipliers: [Int64] = [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391]
        // Reference values for the first and third tokens of "The moon is bright."
        // using the official 1214 tokenizer and layer one's NumPy seed.
        let firstRows = try table.hashRows(recentTokens: [237], padding: 2, multipliers: multipliers)
        XCTAssertEqual(firstRows, [
            5_184_683, 27_616_858, 44_205_083, 48_930_683, 72_087_340, 90_491_157,
            107_696_542, 122_953_892, 136_968_925, 158_352_751, 173_777_793, 191_876_553,
            204_617_348, 219_018_676, 224_658_863, 246_855_728, 268_680_887, 275_960_878,
            289_515_523, 304_300_680, 324_827_216, 339_620_865, 358_763_618, 376_990_358,
        ])
        XCTAssertEqual(try table.hashRows(recentTokens: [237, nil, 42], padding: 2, multipliers: multipliers), firstRows)
        XCTAssertEqual(try table.hashRows(recentTokens: [242, 12_888, 237], padding: 2, multipliers: multipliers), [
            7_898_842, 26_021_994, 40_768_787, 62_792_213, 79_992_447, 91_103_280,
            104_667_021, 122_677_070, 139_729_273, 144_496_241, 163_346_179, 185_544_945,
            203_028_327, 211_831_890, 233_114_725, 251_510_029, 268_123_631, 274_529_934,
            294_739_600, 304_859_961, 322_279_553, 348_417_575, 354_194_641, 376_120_244,
        ])
        XCTAssertThrowsError(try table.hashRows(recentTokens: [Int64.max], padding: 2, multipliers: multipliers))
        XCTAssertEqual(layout.layers[19].compressionRatio, 2)
        XCTAssertEqual(layout.layers[20].compressionRatio, 1)
        XCTAssertNil(layout.layers[23].candidateSource)
        XCTAssertEqual(layout.layers[24].candidateSource, 20)
        XCTAssertEqual(layout.layers[39].compressedKVSource, 20)
        XCTAssertEqual(layout.layers[39].indexSource, 36)

        raw["index_source_layer_ids"] = [2, 8, 14, 24, 28, 32, 36]
        raw["candidate_source_layer_id"] = -1
        XCTAssertThrowsError(try JSONDecoder().decode(
            AFMDeepseekV41Layout.self, from: JSONSerialization.data(withJSONObject: raw)))
    }

    func testPreflightRejectsDFlashDraftCheckpointBeforeQwenFactorySelection() {
        let config: [String: Any] = [
            "architectures": ["DFlashDraftModel"],
            "auto_map": ["AutoModel": "dflash.DFlashDraftModel"],
            "dflash_config": ["block_size": 16],
            "model_type": "qwen3",
            "num_hidden_layers": 6,
        ]

        XCTAssertEqual(
            AFMMLXModelArchitecture.draftOnlyArchitecture(in: config),
            "DFlashDraftModel"
        )
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            config,
            modelID: "z-lab/Qwen3.6-35B-A3B-DFlash"
        )) { error in
            guard case AFMMLXModelArchitecturePreflightError.draftOnlyArchitecture(
                let architecture,
                let modelID
            ) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(architecture, "DFlashDraftModel")
            XCTAssertEqual(modelID, "z-lab/Qwen3.6-35B-A3B-DFlash")
            XCTAssertTrue(error.localizedDescription.contains("not a standalone language model"))
        }
    }

    func testMuseDFlash2AssistantCannotLoadAsStandaloneQwen3() {
        let config: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
        ]
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            config, modelID: "meta-models/Muse-Glimmer-1.5-30B-assistant"
        )) { error in
            guard case AFMMLXModelArchitecturePreflightError.draftOnlyArchitecture(
                let architecture, _
            ) = error else {
                return XCTFail("Expected a draft-only checkpoint error")
            }
            XCTAssertEqual(architecture, "DFlash2DraftModel")
            XCTAssertTrue(error.localizedDescription.contains("--mtp-model"))
        }
        XCTAssertEqual(AFMMLXModelArchitecture.draftOnlyArchitecture(in: [
            "auto_map": ["AutoModel": "dflash.DFlash2DraftModel"]
        ]), "dflash.DFlash2DraftModel")
    }

    func testPreflightRejectsDFlashDraftCheckpointFromAutoMap() {
        let config: [String: Any] = [
            "architectures": [],
            "auto_map": ["AutoModel": "dflash.DFlashDraftModel"],
            "model_type": "qwen3",
        ]

        XCTAssertEqual(
            AFMMLXModelArchitecture.draftOnlyArchitecture(in: config),
            "dflash.DFlashDraftModel"
        )
        XCTAssertThrowsError(try AFMMLXModelArchitecture.preflightConfiguration(
            config,
            modelID: "local/dflash"
        ))
    }

    func testRepositoryNameHeuristics() {
        XCTAssertTrue(AFMMLXModelArchitecture.matchesSupportedNamePattern("mlx-community/Qwen3-4B-4bit"))
        XCTAssertTrue(AFMMLXModelArchitecture.matchesSupportedNamePattern("mlx-community/FastVLM-1.5B"))
        XCTAssertFalse(AFMMLXModelArchitecture.matchesSupportedNamePattern("example/random-model"))

        XCTAssertTrue(AFMMLXModelArchitecture.looksLikeDualMode("mlx-community/Qwen3.5-35B-A3B-4bit"))
        XCTAssertTrue(AFMMLXModelArchitecture.looksLikeDualMode("Qwen/Qwen3.8-27B-FP8"))
        XCTAssertFalse(AFMMLXModelArchitecture.looksLikeDualMode("mlx-community/Qwen3-VL-4B-Instruct"))

        XCTAssertTrue(AFMMLXModelArchitecture.looksLikeVisionModel("mlx-community/paligemma-3b"))
        XCTAssertFalse(AFMMLXModelArchitecture.looksLikeVisionModel("mlx-community/Llama-3.2-1B-Instruct"))
    }
}
