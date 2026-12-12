import Foundation
import MLX
import MLXVLM
import XCTest
@testable import AFMKitMLX

final class AFMMLXVisionAssetQualificationTests: XCTestCase {
    private var directories: [URL] = []

    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    override func tearDownWithError() throws {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories.removeAll()
    }

    func testPublishedQwenConfigurationWithIndexedVisionWeightsIsUsable() throws {
        let directory = try makeModelDirectory()
        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.isConditionalGeneration)
        XCTAssertTrue(qualification.declaresVision)
        XCTAssertEqual(qualification.processorClass, "Qwen3VLProcessor")
        XCTAssertEqual(qualification.visionTensorCount, 33)
        XCTAssertTrue(qualification.missingAssets.isEmpty)
        XCTAssertTrue(qualification.isUsableQwenConditionalGeneration)
    }

    func testQwen4ExpConditionalGenerationAssetsAreUsable() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        config["model_type"] = "qwen4_exp"
        config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        var text = try XCTUnwrap(config["text_config"] as? [String: Any])
        text["model_type"] = "qwen4_exp_text"
        config["text_config"] = text
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let qualification = try qualify(directory)

        XCTAssertEqual(qualification.canonicalModelType, "qwen4_exp")
        XCTAssertTrue(qualification.isConditionalGeneration)
        XCTAssertEqual(qualification.processorClass, "Qwen3VLProcessor")
        XCTAssertTrue(qualification.missingAssets.isEmpty)
        XCTAssertTrue(qualification.isUsableQwenConditionalGeneration)
    }

    func testGLM5NextUsesNativeTokenAndNestedProcessorContracts() throws {
        let directory = try makeGLMModelDirectory()

        let qualification = try qualify(directory)
        XCTAssertEqual(qualification.canonicalModelType, "glm5_next")
        XCTAssertTrue(qualification.isConditionalGeneration)
        XCTAssertEqual(qualification.processorClass, "Glm5NextProcessor")
        XCTAssertTrue(qualification.missingAssets.isEmpty)
        XCTAssertTrue(qualification.isAssetUsable)

        let tensorNames = Self.glmVisionTensorNames(depth: 2)
            .union(["model.language_model.embed_tokens.weight"])
        let omitted = "model.visual.blocks.1.attn.qkv.weight"
        let incomplete = tensorNames.subtracting([omitted])
        try Self.writeJSON([
            "weight_map": Dictionary(uniqueKeysWithValues: incomplete.map {
                ($0, "model-00001-of-00001.safetensors")
            })
        ], to: directory.appendingPathComponent("model.safetensors.index.json"))
        try Self.writeSafetensorHeader(
            tensorNames: incomplete,
            metadata: Self.glmVisionTensorMetadata(depth: 2),
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors"))
        XCTAssertTrue(
            try qualify(directory).missingAssets.contains(.visionWeights))
    }

    func testGLM5NextConvertedVisionModelNamespaceQualifies() throws {
        let directory = try makeGLMModelDirectory(
            namespace: "vision_model", convertedConvolutions: true)
        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.isAssetUsable)
        XCTAssertEqual(qualification.visionTensorCount, 39)
    }

    func testGLM5NextRejectsUnsupportedVisionNamespaces() throws {
        for namespace in ["vision_tower", "visual"] {
            let directory = try makeGLMModelDirectory(
                namespace: namespace, convertedConvolutions: true)
            let qualification = try qualify(directory)

            XCTAssertTrue(
                qualification.missingAssets.contains(.visionWeights),
                "GLM must reject unsupported \(namespace).* checkpoint tensors")
            XCTAssertFalse(qualification.isAssetUsable)
        }
    }

    func testGLM5NextRequiresAllBoundaryIDsAndVideoProcessor() throws {
        let missingBoundary = try makeGLMModelDirectory()
        var config = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(contentsOf: missingBoundary.appendingPathComponent("config.json")))
                as? [String: Any])
        config.removeValue(forKey: "image_end_token_id")
        try Self.writeJSON(
            config, to: missingBoundary.appendingPathComponent("config.json"))
        XCTAssertTrue(
            try qualify(missingBoundary).missingAssets.contains(.imageTokenIdentifiers))

        let missingVideoProcessor = try makeGLMModelDirectory()
        let processorURL = missingVideoProcessor.appendingPathComponent(
            "preprocessor_config.json")
        var processor = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: processorURL))
                as? [String: Any])
        processor.removeValue(forKey: "video_processor")
        try Self.writeJSON(processor, to: processorURL)
        XCTAssertTrue(
            try qualify(missingVideoProcessor).missingAssets.contains(
                .processorConfiguration))
    }

    func testGLM5NextRejectsOverflowingProcessorMetadata() throws {
        for mutation in ["pixelBudget", "frameRate"] {
            let directory = try makeGLMModelDirectory()
            let processorURL = directory.appendingPathComponent(
                "preprocessor_config.json")
            var processor = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(contentsOf: processorURL))
                    as? [String: Any])
            if mutation == "pixelBudget" {
                var image = try XCTUnwrap(
                    processor["image_processor"] as? [String: Any])
                image["max_image_tokens"] = Int.max
                processor["image_processor"] = image
            } else {
                var video = try XCTUnwrap(
                    processor["video_processor"] as? [String: Any])
                video["fps"] = Double.greatestFiniteMagnitude
                processor["video_processor"] = video
            }
            try Self.writeJSON(processor, to: processorURL)

            let qualification = try qualify(directory)
            XCTAssertNil(qualification.processorClass, mutation)
            XCTAssertTrue(
                qualification.missingAssets.contains(.processorConfiguration),
                mutation)
            XCTAssertFalse(qualification.isAssetUsable, mutation)
        }
    }

    func testGLM5NextRejectsOversizedVideoAllocationBudget() throws {
        let directory = try makeGLMModelDirectory()
        let processorURL = directory.appendingPathComponent(
            "preprocessor_config.json")
        var processor = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: processorURL))
                as? [String: Any])
        var video = try XCTUnwrap(
            processor["video_processor"] as? [String: Any])
        video["fps"] = 1_000_000_000.0
        video["max_frames"] = Int.max
        processor["video_processor"] = video
        try Self.writeJSON(processor, to: processorURL)

        let qualification = try qualify(directory)
        XCTAssertNil(qualification.processorClass)
        XCTAssertTrue(
            qualification.missingAssets.contains(.processorConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testGLM5NextRejectsMalformedVisionShapeAndDType() throws {
        for metadata in [
            ("F16", [1]),
            ("U8", [32, 3, 2, 2, 2]),
        ] {
            let directory = try makeGLMModelDirectory()
            try rewriteGLMShard(
                in: directory,
                metadata: [
                    "model.visual.patch_embed.proj.weight": metadata,
                ])
            XCTAssertFalse(try qualify(directory).isAssetUsable)
        }
    }

    func testGLM5NextRejectsIncoherentVisionConfiguration() throws {
        for mutation in [
            ("out_hidden_size", 32 as Any),
            ("num_heads", 3 as Any),
            ("attention_bias", false as Any),
            ("hidden_act", "gelu" as Any),
        ] {
            let directory = try makeGLMModelDirectory()
            let configURL = directory.appendingPathComponent("config.json")
            var config = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(contentsOf: configURL))
                    as? [String: Any])
            var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
            vision[mutation.0] = mutation.1
            config["vision_config"] = vision
            try Self.writeJSON(config, to: configURL)

            XCTAssertTrue(
                try qualify(directory).missingAssets.contains(.visionConfiguration))
        }
    }

    func testOptionalVisionFailuresDoNotChangeBaseCacheCompleteness() throws {
        let mutations: [(String, (inout [String: Any], URL) throws -> Void)] = [
            ("processor", { _, directory in
                try FileManager.default.removeItem(
                    at: directory.appendingPathComponent("preprocessor_config.json")
                )
            }),
            ("token IDs", { config, _ in
                config.removeValue(forKey: "image_token_id")
            }),
            ("vision config", { config, _ in
                config.removeValue(forKey: "vision_config")
            }),
            ("vision weights", { _, directory in
                try Self.writeJSON([
                    "weight_map": [
                        "language_model.layers.0.weight":
                            "model-00001-of-00001.safetensors"
                    ]
                ], to: directory.appendingPathComponent("model.safetensors.index.json"))
            }),
        ]

        for (label, mutate) in mutations {
            let directory = try makeModelDirectory()
            var config = Self.fixtureConfiguration()
            try mutate(&config, directory)
            try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

            XCTAssertTrue(
                MLXCacheResolver(cacheRoot: nil).hasRequiredFiles(directory),
                "Base cache completeness changed for missing \(label)"
            )
            XCTAssertFalse(
                try qualify(directory).isAssetUsable,
                "Vision unexpectedly remained usable for missing \(label)"
            )
        }
    }

    func testMalformedIndexReportsMissingVisionWeights() throws {
        let directory = try makeModelDirectory()
        try Data("not json".utf8).write(
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
    }

    func testIndexedCheckpointFailsWhenIndexReferencesMissingTensor() throws {
        let directory = try makeModelDirectory()
        var names = Self.requiredVisionTensorNames(depth: 2)
        names.remove("vision_tower.blocks.1.attn.qkv.weight")
        let weightMap = Dictionary(uniqueKeysWithValues: names.map {
            ($0, "model-00001-of-00001.safetensors")
        })
        try Self.writeJSON(
            ["weight_map": weightMap],
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )
        try Self.writeSafetensorHeader(
            tensorNames: names,
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
        )

        let qualification = try qualify(directory)

        XCTAssertEqual(qualification.visionTensorCount, 0)
        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
    }

    func testIndexedCheckpointFailsWhenShardDoesNotContainMappedTensor() throws {
        let directory = try makeModelDirectory()
        let names = Self.requiredVisionTensorNames(depth: 2)
        let omitted = try XCTUnwrap(names.first)
        var shardNames = names
        shardNames.remove(omitted)
        var weightMap = Dictionary(uniqueKeysWithValues: names.map {
            ($0, "model-00001-of-00001.safetensors")
        })
        weightMap["language_model.layers.0.weight"] = "model-00001-of-00001.safetensors"
        try Self.writeJSON(
            ["weight_map": weightMap],
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )
        try Self.writeSafetensorHeader(
            tensorNames: shardNames.union(["language_model.layers.0.weight"]),
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
        )

        XCTAssertTrue(try qualify(directory).missingAssets.contains(.visionWeights))
    }

    func testIndexedCheckpointFailsWhenShardPayloadIsTruncated() throws {
        let directory = try makeModelDirectory()
        let shard = directory.appendingPathComponent("model-00001-of-00001.safetensors")
        var data = try Data(contentsOf: shard)
        data.removeLast()
        try data.write(to: shard)

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testIndexedCheckpointFailsWhenShardContainsUnindexedTensor() throws {
        let directory = try makeModelDirectory()
        let names = Self.requiredVisionTensorNames(depth: 2)
            .union(["language_model.layers.0.weight"])
        try Self.writeSafetensorHeader(
            tensorNames: names.union(["vision_tower.unindexed.weight"]),
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
        )

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testIndexedCheckpointFailsWhenTensorPayloadRangesOverlap() throws {
        let directory = try makeModelDirectory()
        let first = "vision_tower.patch_embed.proj.bias"
        let second = "vision_tower.patch_embed.proj.weight"
        try Self.writeSafetensorHeader(
            tensorNames: Self.requiredVisionTensorNames(depth: 2)
                .union(["language_model.layers.0.weight"]),
            offsetOverrides: [
                first: [0, 2],
                second: [0, 2],
            ],
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
        )

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testMalformedQwenVisionConfigurationFailsQualification() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision.removeValue(forKey: "hidden_size")
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testQwenVisionOutHiddenSizeMustMatchTextHiddenSize() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["out_hidden_size"] = 32
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testQwenVisionHiddenSizeMustBeDivisibleByHeadCount() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["num_heads"] = 3
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testQwenVisionPerHeadWidthMustBeDivisibleByFour() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["hidden_size"] = 24
        vision["num_heads"] = 4
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testQwenProcessorRequiresRuntimeChannelCardinality() throws {
        let invalidChannels: [(String, Any)] = [
            ("image_mean", [0.5, 0.5]),
            ("image_std", [0.5, 0.5, 0.5, 0.5]),
            ("image_std", [0.5, 0.0, 0.5]),
        ]

        for (key, value) in invalidChannels {
            let directory = try makeModelDirectory()
            try mutateProcessor(in: directory) { processor in
                processor[key] = value
            }

            let qualification = try qualify(directory)

            XCTAssertTrue(
                qualification.missingAssets.contains(.processorConfiguration),
                "Expected invalid \(key)=\(value) to fail processor qualification"
            )
            XCTAssertFalse(qualification.isAssetUsable)
        }
    }

    func testQwenProcessorGeometryMustMatchVisionConfiguration() throws {
        let mismatches = [
            ("patch_size", 3),
            ("temporal_patch_size", 3),
            ("merge_size", 1),
        ]

        for (key, value) in mismatches {
            let directory = try makeModelDirectory()
            try mutateProcessor(in: directory) { processor in
                processor[key] = value
            }

            let qualification = try qualify(directory)

            XCTAssertTrue(
                qualification.missingAssets.contains(.processorConfiguration),
                "Expected mismatched \(key)=\(value) to fail processor qualification"
            )
            XCTAssertFalse(qualification.isAssetUsable)
        }
    }

    func testCommunityFlatPatchRequiresExactWidth() throws {
        for width in [24, 23] {
            let directory = try makeModelDirectory()
            var config = Self.fixtureConfiguration()
            config["model_type"] = "qwen4_moe"
            config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
            var text = try XCTUnwrap(config["text_config"] as? [String: Any])
            text["model_type"] = "qwen4_moe_text"
            config["text_config"] = text
            try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))
            try rewriteVisionShard(in: directory, metadata: [
                "vision_tower.patch_embed.proj.weight": ("BF16", [32, width])
            ])
            let assets = try qualify(directory)
            XCTAssertEqual(assets.isAssetUsable, width == 24)
            let architecture = AFMMLXModelArchitecturePreflight(
                modelID: "community", modelType: "qwen4_moe", canonicalModelType: "qwen4_moe",
                isVisionConfiguration: true, requiresVisionModelFactory: false)
            XCTAssertEqual(AFMMLXModelFactoryPolicy.initialFactory(
                forceVLM: false, architecture: architecture, visionQualification: assets), .llm)
            XCTAssertEqual(AFMMLXModelFactoryPolicy.initialFactory(
                forceVLM: true, architecture: architecture, visionQualification: assets),
                width == 24 ? .vlm : .llm)
        }
    }

    func testQwenPatchEmbeddingAcceptsRuntimeAndRawConv3DLayouts() throws {
        let layouts = [
            [32, 2, 2, 2, 3],
            [32, 3, 2, 2, 2],
        ]

        for layout in layouts {
            let directory = try makeModelDirectory()
            try rewriteVisionShard(
                in: directory,
                metadata: [
                    "vision_tower.patch_embed.proj.weight": ("F16", layout)
                ]
            )

            XCTAssertTrue(
                try qualify(directory).isAssetUsable,
                "Expected Conv3D layout \(layout) to qualify"
            )
        }
    }

    func testQwenPatchEmbeddingDisambiguatesRawLayoutWhenPatchMatchesChannels() throws {
        let runtimeShape = [32, 2, 3, 3, 3]
        let rawShape = [32, 3, 2, 3, 3]
        XCTAssertEqual(
            Qwen3_5VisionPatchEmbeddingLayout.classify(
                shape: runtimeShape,
                outputChannels: 32,
                inputChannels: 3,
                temporalPatchSize: 2,
                patchSize: 3
            ),
            .mlx
        )
        let rawLayout = try XCTUnwrap(
            Qwen3_5VisionPatchEmbeddingLayout.classify(
                shape: rawShape,
                outputChannels: 32,
                inputChannels: 3,
                temporalPatchSize: 2,
                patchSize: 3
            )
        )
        XCTAssertEqual(rawLayout, .rawConv3D)
        let rawWeight = MLXArray(
            (0..<rawShape.reduce(1, *)).map(Float.init)
        ).reshaped(rawShape)
        let sanitized = rawLayout.sanitize(rawWeight)
        XCTAssertEqual(sanitized.shape, runtimeShape)

        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["patch_size"] = 3
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))
        try mutateProcessor(in: directory) { processor in
            processor["patch_size"] = 3
        }
        try rewriteVisionShard(
            in: directory,
            metadata: [
                "vision_tower.patch_embed.proj.weight": ("F16", rawShape)
            ]
        )

        XCTAssertTrue(try qualify(directory).isAssetUsable)
    }

    func testQwenPatchEmbeddingRejectsFullyAmbiguousLayoutWithoutProvenance() throws {
        let ambiguousShape = [32, 3, 3, 3, 3]
        XCTAssertNil(
            Qwen3_5VisionPatchEmbeddingLayout.classify(
                shape: ambiguousShape,
                outputChannels: 32,
                inputChannels: 3,
                temporalPatchSize: 3,
                patchSize: 3
            )
        )

        let directory = try makeAmbiguousPatchEmbeddingDirectory()
        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testQwenPatchEmbeddingUsesExplicitTrustedProvenance() throws {
        let ambiguousShape = [32, 3, 3, 3, 3]
        let rawLayout = try XCTUnwrap(
            Qwen3_5VisionPatchEmbeddingLayout.classify(
                shape: ambiguousShape,
                outputChannels: 32,
                inputChannels: 3,
                temporalPatchSize: 3,
                patchSize: 3,
                trustedProvenance: .rawConv3D
            )
        )
        XCTAssertEqual(rawLayout, .rawConv3D)

        let rawWeight = MLXArray(
            (0..<ambiguousShape.reduce(1, *)).map(Float.init)
        ).reshaped(ambiguousShape)
        let sanitized = rawLayout.sanitize(rawWeight)
        XCTAssertEqual(sanitized.shape, ambiguousShape)
        XCTAssertNotEqual(
            sanitized.asArray(Float.self),
            rawWeight.asArray(Float.self),
            "Trusted raw Conv3D provenance must transpose data even when dimensions are equal"
        )

        XCTAssertEqual(
            Qwen3_5VisionPatchEmbeddingLayout.classify(
                shape: ambiguousShape,
                outputChannels: 32,
                inputChannels: 3,
                temporalPatchSize: 3,
                patchSize: 3,
                trustedProvenance: .mlx
            ),
            .mlx
        )

        let directory = try makeAmbiguousPatchEmbeddingDirectory(provenance: .mlx)
        XCTAssertTrue(try qualify(directory).isAssetUsable)
    }

    func testMXFPPackedVisionWeightRequiresScaleTensor() throws {
        let directory = try makeModelDirectory()
        let packedWeight = "vision_tower.blocks.0.attn.proj.weight"
        try rewriteVisionShard(
            in: directory,
            metadata: [packedWeight: ("U32", [1])]
        )

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testMXFPModelRejectsUnquantizedVisionShapeMismatch() throws {
        let directory = try makeModelDirectory()
        let weight = "vision_tower.blocks.0.attn.proj.weight"
        try rewriteVisionShard(
            in: directory,
            metadata: [weight: ("F16", [1])]
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testMXFPPackedVisionWeightWithScaleQualifiesWithoutAffineBiases() throws {
        let directory = try makeModelDirectory()
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [32, 8]),
                "\(base).scales": ("F8_E8M0", [32, 1]),
            ]
        )

        let qualification = try qualify(directory)

        XCTAssertTrue(qualification.isAssetUsable)
        XCTAssertEqual(qualification.visionTensorCount, 34)
    }

    func testMXFPOneElementPackedWeightAndScaleAreRejected() throws {
        let directory = try makeModelDirectory()
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [1]),
                "\(base).scales": ("U8", [1]),
            ]
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testMXFPPackedWeightWithWrongLogicalGeometryIsRejected() throws {
        let directory = try makeModelDirectory()
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [32, 4]),
                "\(base).scales": ("U8", [32, 1]),
            ]
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testMXFPScaleWithWrongGroupGeometryIsRejected() throws {
        let directory = try makeModelDirectory()
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [32, 8]),
                "\(base).scales": ("U8", [32, 2]),
            ]
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testMXFPModeRejectsIncompatibleBits() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        config["quantization"] = ["group_size": 32, "bits": 4, "mode": "mxfp8"]
        config["quantization_config"] = [
            "group_size": 32, "bits": 4, "mode": "mxfp8",
        ]
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [32, 4]),
                "\(base).scales": ("U8", [32, 1]),
            ]
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testAffinePackedVisionWeightRequiresScalesAndBiases() throws {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        config["quantization"] = ["group_size": 32, "bits": 4, "mode": "affine"]
        config["quantization_config"] = [
            "group_size": 32, "bits": 4, "mode": "affine",
        ]
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))
        let base = "vision_tower.blocks.0.attn.proj"
        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales"],
            metadata: [
                "\(base).weight": ("U32", [32, 4]),
                "\(base).scales": ("F16", [32, 1]),
            ]
        )
        XCTAssertFalse(try qualify(directory).isAssetUsable)

        try rewriteVisionShard(
            in: directory,
            additionalNames: ["\(base).scales", "\(base).biases"],
            metadata: [
                "\(base).weight": ("U32", [32, 4]),
                "\(base).scales": ("F16", [32, 1]),
                "\(base).biases": ("F16", [32, 1]),
            ]
        )
        XCTAssertTrue(try qualify(directory).isAssetUsable)
    }

    func testMalformedQwenProcessorMetadataIsNotUsable() throws {
        let directory = try makeModelDirectory()
        try Self.writeJSON(
            ["processor_class": "Qwen3VLProcessor"],
            to: directory.appendingPathComponent("preprocessor_config.json")
        )

        let qualification = try qualify(directory)

        XCTAssertNil(qualification.processorClass)
        XCTAssertTrue(qualification.missingAssets.contains(.processorConfiguration))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testStandaloneSafetensorHeaderQualifiesVisionWeights() throws {
        let directory = try makeModelDirectory(indexed: false)
        try Self.writeSafetensorHeader(
            tensorNames: Self.requiredVisionTensorNames(depth: 2)
                .union(["language_model.embed_tokens.weight"]),
            metadata: Self.requiredVisionTensorMetadata(depth: 2),
            to: directory.appendingPathComponent("weights.safetensors")
        )

        let qualification = try qualify(directory)

        XCTAssertEqual(qualification.visionTensorCount, 33)
        XCTAssertTrue(qualification.isAssetUsable)
    }

    func testStandaloneSafetensorShardsRejectDuplicateNormalizedVisionTensor() throws {
        let directory = try makeModelDirectory(indexed: false)
        try Self.writeSafetensorHeader(
            tensorNames: Self.requiredVisionTensorNames(depth: 2),
            metadata: Self.requiredVisionTensorMetadata(depth: 2),
            to: directory.appendingPathComponent("weights-1.safetensors")
        )
        try Self.writeSafetensorHeader(
            tensorNames: ["model.visual.patch_embed.proj.weight"],
            metadata: ["model.visual.patch_embed.proj.weight": ("F16", [32, 2, 2, 2, 3])],
            to: directory.appendingPathComponent("weights-2.safetensors")
        )

        let qualification = try qualify(directory)

        XCTAssertEqual(qualification.visionTensorCount, 0)
        XCTAssertTrue(qualification.missingAssets.contains(.visionWeights))
        XCTAssertFalse(qualification.isAssetUsable)
    }

    func testIndexedSafetensorRejectsDuplicateNormalizedVisionTensorInSameShard() throws {
        let directory = try makeModelDirectory(indexed: false)
        let required = Self.requiredVisionTensorNames(depth: 2)
        let alias = "model.visual.patch_embed.proj.weight"
        let allNames = required.union([alias])
        let shard = "model-00001-of-00001.safetensors"
        try Self.writeJSON(
            ["weight_map": Dictionary(uniqueKeysWithValues: allNames.map { ($0, shard) })],
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )
        var metadata = Self.requiredVisionTensorMetadata(depth: 2)
        metadata[alias] = ("F16", [32, 2, 2, 2, 3])
        try Self.writeSafetensorHeader(
            tensorNames: allNames,
            metadata: metadata,
            to: directory.appendingPathComponent(shard)
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testIndexedSafetensorRejectsDuplicateNormalizedVisionTensorAcrossShards() throws {
        let directory = try makeModelDirectory(indexed: false)
        let required = Self.requiredVisionTensorNames(depth: 2)
        let alias = "model.visual.patch_embed.proj.weight"
        let firstShard = "model-00001-of-00002.safetensors"
        let secondShard = "model-00002-of-00002.safetensors"
        var weightMap = Dictionary(uniqueKeysWithValues: required.map { ($0, firstShard) })
        weightMap[alias] = secondShard
        try Self.writeJSON(
            ["weight_map": weightMap],
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )
        try Self.writeSafetensorHeader(
            tensorNames: required,
            metadata: Self.requiredVisionTensorMetadata(depth: 2),
            to: directory.appendingPathComponent(firstShard)
        )
        try Self.writeSafetensorHeader(
            tensorNames: [alias],
            metadata: [alias: ("F16", [32, 2, 2, 2, 3])],
            to: directory.appendingPathComponent(secondShard)
        )

        XCTAssertFalse(try qualify(directory).isAssetUsable)
    }

    func testSnapshotFingerprintInvalidatesCachedQualification() throws {
        let directory = try makeModelDirectory()
        let validator = AFMMLXVisionAssetValidator()
        let architecture = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: "fixture"
        )
        let first = validator.qualify(
            modelDirectory: directory,
            architecture: architecture
        )

        try Self.writeJSON([
            "weight_map": [
                "language_model.layers.0.weight": "model-00001-of-00001.safetensors"
            ]
        ], to: directory.appendingPathComponent("model.safetensors.index.json"))
        let second = validator.qualify(
            modelDirectory: directory,
            architecture: architecture
        )

        XCTAssertNotEqual(first.snapshotIdentity, second.snapshotIdentity)
        XCTAssertTrue(first.isAssetUsable)
        XCTAssertFalse(second.isAssetUsable)
    }

    func testSnapshotFingerprintDetectsSameSizeSameTimestampMetadataReplacement() throws {
        let directory = try makeModelDirectory()
        let validator = AFMMLXVisionAssetValidator()
        let architecture = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: "fixture"
        )
        let first = validator.qualify(
            modelDirectory: directory,
            architecture: architecture
        )
        let processorURL = directory.appendingPathComponent("preprocessor_config.json")
        let originalAttributes = try FileManager.default.attributesOfItem(atPath: processorURL.path)
        let originalDate = try XCTUnwrap(originalAttributes[.modificationDate] as? Date)
        let originalData = try Data(contentsOf: processorURL)
        let originalText = try XCTUnwrap(String(data: originalData, encoding: .utf8))
        let replacementText = originalText.replacingOccurrences(of: "0.5", with: "0.0")
        XCTAssertEqual(originalText.utf8.count, replacementText.utf8.count)
        try Data(replacementText.utf8).write(to: processorURL)
        try FileManager.default.setAttributes(
            [.modificationDate: originalDate],
            ofItemAtPath: processorURL.path
        )

        let second = validator.qualify(
            modelDirectory: directory,
            architecture: architecture
        )

        XCTAssertNotEqual(first.snapshotIdentity, second.snapshotIdentity)
        XCTAssertTrue(first.isAssetUsable)
        XCTAssertFalse(second.isAssetUsable)
    }

    func testLargeAcceptedMetadataInvalidatesCacheAtSameSizeAndTimestamp() throws {
        let directory = try makeModelDirectory()
        let processorURL = directory.appendingPathComponent("preprocessor_config.json")
        var processor = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: processorURL))
                as? [String: Any]
        )
        processor["padding"] = String(repeating: "x", count: 5 * 1_024 * 1_024)
        try Self.writeJSON(processor, to: processorURL)
        let originalDate = try XCTUnwrap(
            FileManager.default.attributesOfItem(atPath: processorURL.path)[.modificationDate]
                as? Date
        )
        let validator = AFMMLXVisionAssetValidator()
        let architecture = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: "fixture"
        )
        let first = validator.qualify(modelDirectory: directory, architecture: architecture)
        let originalData = try Data(contentsOf: processorURL)
        let originalText = try XCTUnwrap(String(data: originalData, encoding: .utf8))
        let replacementText = originalText.replacingOccurrences(of: "0.5", with: "0.0")
        XCTAssertEqual(originalText.utf8.count, replacementText.utf8.count)
        try Data(replacementText.utf8).write(to: processorURL)
        try FileManager.default.setAttributes(
            [.modificationDate: originalDate],
            ofItemAtPath: processorURL.path
        )

        let second = validator.qualify(modelDirectory: directory, architecture: architecture)

        XCTAssertTrue(first.isAssetUsable)
        XCTAssertFalse(second.isAssetUsable)
        XCTAssertNotEqual(first.snapshotIdentity, second.snapshotIdentity)
    }

    private func qualify(_ directory: URL) throws -> AFMMLXVisionAssetQualification {
        let architecture = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: "fixture"
        )
        return AFMMLXVisionAssetValidator().qualify(
            modelDirectory: directory,
            architecture: architecture
        )
    }

    private func makeModelDirectory(indexed: Bool = true) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "afm-qwen-vision-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true
        )
        directories.append(directory)
        try Self.writeJSON(
            Self.fixtureConfiguration(),
            to: directory.appendingPathComponent("config.json")
        )
        try Self.writeJSON(
            [
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "merge_size": 2,
                "patch_size": 2,
                "temporal_patch_size": 2,
            ],
            to: directory.appendingPathComponent("preprocessor_config.json")
        )
        if indexed {
            let tensorNames = Self.requiredVisionTensorNames(depth: 2)
                .union(["language_model.layers.0.weight"])
            let weightMap = Dictionary(uniqueKeysWithValues: tensorNames.map {
                ($0, "model-00001-of-00001.safetensors")
            })
            try Self.writeJSON(
                ["weight_map": weightMap],
                to: directory.appendingPathComponent("model.safetensors.index.json")
            )
            try Self.writeSafetensorHeader(
                tensorNames: tensorNames,
                metadata: Self.requiredVisionTensorMetadata(depth: 2),
                to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
            )
        }
        return directory
    }

    private func mutateProcessor(
        in directory: URL,
        _ mutate: (inout [String: Any]) -> Void
    ) throws {
        let url = directory.appendingPathComponent("preprocessor_config.json")
        let data = try Data(contentsOf: url)
        var processor = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        mutate(&processor)
        try Self.writeJSON(processor, to: url)
    }

    private func rewriteVisionShard(
        in directory: URL,
        additionalNames: Set<String> = [],
        metadata: [String: (dtype: String, shape: [Int])]
    ) throws {
        let tensorNames = Self.requiredVisionTensorNames(depth: 2)
            .union(["language_model.layers.0.weight"])
            .union(additionalNames)
        let weightMap = Dictionary(uniqueKeysWithValues: tensorNames.map {
            ($0, "model-00001-of-00001.safetensors")
        })
        try Self.writeJSON(
            ["weight_map": weightMap],
            to: directory.appendingPathComponent("model.safetensors.index.json")
        )
        var completeMetadata = Self.requiredVisionTensorMetadata(depth: 2)
        for (name, value) in metadata {
            completeMetadata[name] = value
        }
        try Self.writeSafetensorHeader(
            tensorNames: tensorNames,
            metadata: completeMetadata,
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors")
        )
    }

    private func makeGLMModelDirectory(
        namespace: String = "model.visual",
        convertedConvolutions: Bool = false
    ) throws -> URL {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        config["model_type"] = "glm5_next"
        config["architectures"] = ["Glm5NextForConditionalGeneration"]
        config["image_start_token_id"] = 154_830
        config["image_end_token_id"] = 154_831
        config["video_start_token_id"] = 154_832
        config["video_end_token_id"] = 154_833
        config["image_token_id"] = 154_854
        config["video_token_id"] = 154_855
        config.removeValue(forKey: "vision_start_token_id")
        config.removeValue(forKey: "vision_end_token_id")
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["model_type"] = "glm5_next_vision"
        vision["projection_intermediate_size"] = 128
        vision["rms_norm_eps"] = 0.00001
        vision["attention_bias"] = true
        vision["hidden_act"] = "silu"
        vision["swiglu_limit"] = 10.0
        config["vision_config"] = vision
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))

        let image: [String: Any] = [
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "merge_size": 2, "patch_size": 2, "temporal_patch_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16, "max_image_tokens": 8_000,
        ]
        let video = image.merging([
            "fps": 2.0, "max_frames": 2_048,
            "max_image_tokens": 240_000,
        ]) { _, new in new }
        try Self.writeJSON([
            "processor_class": "Glm5NextProcessor",
            "image_processor": image,
            "video_processor": video,
        ], to: directory.appendingPathComponent("preprocessor_config.json"))

        let names = Self.glmVisionTensorNames(depth: 2, namespace: namespace)
            .union(["model.language_model.embed_tokens.weight"])
        try Self.writeJSON([
            "weight_map": Dictionary(uniqueKeysWithValues: names.map {
                ($0, "model-00001-of-00001.safetensors")
            })
        ], to: directory.appendingPathComponent("model.safetensors.index.json"))
        try Self.writeSafetensorHeader(
            tensorNames: names,
            metadata: Self.glmVisionTensorMetadata(
                depth: 2,
                namespace: namespace,
                convertedConvolutions: convertedConvolutions),
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors"))
        return directory
    }

    private func rewriteGLMShard(
        in directory: URL,
        metadata overrides: [String: (dtype: String, shape: [Int])]
    ) throws {
        let names = Self.glmVisionTensorNames(depth: 2)
            .union(["model.language_model.embed_tokens.weight"])
        var metadata = Self.glmVisionTensorMetadata(depth: 2)
        for (name, value) in overrides { metadata[name] = value }
        try Self.writeSafetensorHeader(
            tensorNames: names,
            metadata: metadata,
            to: directory.appendingPathComponent("model-00001-of-00001.safetensors"))
    }

    private static func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            .write(to: url)
    }

    private static func writeSafetensorHeader(
        tensorNames: Set<String>,
        metadata: [String: (dtype: String, shape: [Int])] = [:],
        offsetOverrides: [String: [Int]] = [:],
        to url: URL
    ) throws {
        var offset = 0
        let entries = Dictionary(uniqueKeysWithValues: tensorNames.sorted().map { name in
            let tensor = metadata[name] ?? ("F16", [1])
            let byteWidth: Int
            switch tensor.dtype {
            case "U8", "I8", "F8_E8M0": byteWidth = 1
            case "U32", "I32": byteWidth = 4
            default: byteWidth = 2
            }
            let byteCount = tensor.shape.reduce(byteWidth, *)
            defer { offset += byteCount }
            return (
                name,
                [
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "data_offsets": offsetOverrides[name] ?? [offset, offset + byteCount],
                ] as [String: Any]
            )
        })
        let header = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        var length = UInt64(header.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(header)
        data.append(Data(repeating: 0, count: offset))
        try data.write(to: url)
    }

    private static func fixtureConfiguration() -> [String: Any] {
        var config = Qwen38PublishedConfigFixture.mxfp8
        var text = config["text_config"] as! [String: Any]
        text["hidden_size"] = 64
        config["text_config"] = text
        var vision = config["vision_config"] as! [String: Any]
        vision["depth"] = 2
        vision["deepstack_visual_indexes"] = []
        vision["hidden_size"] = 32
        vision["intermediate_size"] = 64
        vision["out_hidden_size"] = 64
        vision["num_heads"] = 4
        vision["num_position_embeddings"] = 16
        vision["patch_size"] = 2
        vision["spatial_merge_size"] = 2
        vision["temporal_patch_size"] = 2
        vision["in_channels"] = 3
        config["vision_config"] = vision
        return config
    }

    private static func requiredVisionTensorMetadata(
        depth: Int
    ) -> [String: (dtype: String, shape: [Int])] {
        var metadata: [String: (dtype: String, shape: [Int])] = [
            "vision_tower.patch_embed.proj.weight": ("F16", [32, 2, 2, 2, 3]),
            "vision_tower.patch_embed.proj.bias": ("F16", [32]),
            "vision_tower.pos_embed.weight": ("F16", [16, 32]),
            "vision_tower.merger.linear_fc1.weight": ("F16", [128, 128]),
            "vision_tower.merger.linear_fc1.bias": ("F16", [128]),
            "vision_tower.merger.linear_fc2.weight": ("F16", [64, 128]),
            "vision_tower.merger.linear_fc2.bias": ("F16", [64]),
            "vision_tower.merger.norm.weight": ("F16", [32]),
            "vision_tower.merger.norm.bias": ("F16", [32]),
        ]
        for block in 0..<depth {
            let prefix = "vision_tower.blocks.\(block)"
            metadata["\(prefix).attn.proj.weight"] = ("F16", [32, 32])
            metadata["\(prefix).attn.proj.bias"] = ("F16", [32])
            metadata["\(prefix).attn.qkv.weight"] = ("F16", [96, 32])
            metadata["\(prefix).attn.qkv.bias"] = ("F16", [96])
            metadata["\(prefix).mlp.linear_fc1.weight"] = ("F16", [64, 32])
            metadata["\(prefix).mlp.linear_fc1.bias"] = ("F16", [64])
            metadata["\(prefix).mlp.linear_fc2.weight"] = ("F16", [32, 64])
            metadata["\(prefix).mlp.linear_fc2.bias"] = ("F16", [32])
            metadata["\(prefix).norm1.weight"] = ("F16", [32])
            metadata["\(prefix).norm1.bias"] = ("F16", [32])
            metadata["\(prefix).norm2.weight"] = ("F16", [32])
            metadata["\(prefix).norm2.bias"] = ("F16", [32])
        }
        return metadata
    }

    private static func glmVisionTensorNames(
        depth: Int,
        namespace: String = "model.visual"
    ) -> Set<String> {
        let leaves = [
            "attn.k_norm.weight", "attn.proj.bias", "attn.proj.weight",
            "attn.q_norm.weight", "attn.qkv.bias", "attn.qkv.weight",
            "mlp.down_proj.bias", "mlp.down_proj.weight", "mlp.gate_proj.bias",
            "mlp.gate_proj.weight", "mlp.up_proj.bias", "mlp.up_proj.weight",
            "norm1.weight", "norm2.weight",
        ]
        var names = Set((0..<depth).flatMap { block in
            leaves.map { "\(namespace).blocks.\(block).\($0)" }
        })
        names.formUnion([
            "\(namespace).downsample.bias", "\(namespace).downsample.weight",
            "\(namespace).merger.down_proj.weight",
            "\(namespace).merger.gate_proj.weight",
            "\(namespace).merger.post_projection_norm.bias",
            "\(namespace).merger.post_projection_norm.weight",
            "\(namespace).merger.proj.weight", "\(namespace).merger.up_proj.weight",
            "\(namespace).patch_embed.proj.bias", "\(namespace).patch_embed.proj.weight",
            "\(namespace).post_layernorm.weight",
        ])
        return names
    }

    private static func glmVisionTensorMetadata(
        depth: Int,
        namespace: String = "model.visual",
        convertedConvolutions: Bool = false
    ) -> [String: (dtype: String, shape: [Int])] {
        var metadata: [String: (dtype: String, shape: [Int])] = [
            "\(namespace).patch_embed.proj.weight": (
                "BF16",
                convertedConvolutions ? [32, 2, 2, 2, 3] : [32, 3, 2, 2, 2]),
            "\(namespace).patch_embed.proj.bias": ("BF16", [32]),
            "\(namespace).downsample.weight": (
                "BF16",
                convertedConvolutions ? [64, 2, 2, 32] : [64, 32, 2, 2]),
            "\(namespace).downsample.bias": ("BF16", [64]),
            "\(namespace).post_layernorm.weight": ("BF16", [32]),
            "\(namespace).merger.proj.weight": ("BF16", [64, 64]),
            "\(namespace).merger.post_projection_norm.weight": ("BF16", [64]),
            "\(namespace).merger.post_projection_norm.bias": ("BF16", [64]),
            "\(namespace).merger.gate_proj.weight": ("BF16", [128, 64]),
            "\(namespace).merger.up_proj.weight": ("BF16", [128, 64]),
            "\(namespace).merger.down_proj.weight": ("BF16", [64, 128]),
        ]
        for block in 0..<depth {
            let prefix = "\(namespace).blocks.\(block)"
            metadata["\(prefix).attn.q_norm.weight"] = ("BF16", [8])
            metadata["\(prefix).attn.k_norm.weight"] = ("BF16", [8])
            metadata["\(prefix).attn.qkv.weight"] = ("BF16", [96, 32])
            metadata["\(prefix).attn.qkv.bias"] = ("BF16", [96])
            metadata["\(prefix).attn.proj.weight"] = ("BF16", [32, 32])
            metadata["\(prefix).attn.proj.bias"] = ("BF16", [32])
            metadata["\(prefix).mlp.gate_proj.weight"] = ("BF16", [64, 32])
            metadata["\(prefix).mlp.gate_proj.bias"] = ("BF16", [64])
            metadata["\(prefix).mlp.up_proj.weight"] = ("BF16", [64, 32])
            metadata["\(prefix).mlp.up_proj.bias"] = ("BF16", [64])
            metadata["\(prefix).mlp.down_proj.weight"] = ("BF16", [32, 64])
            metadata["\(prefix).mlp.down_proj.bias"] = ("BF16", [32])
            metadata["\(prefix).norm1.weight"] = ("BF16", [32])
            metadata["\(prefix).norm2.weight"] = ("BF16", [32])
        }
        return metadata
    }

    private func makeAmbiguousPatchEmbeddingDirectory(
        provenance: Qwen3_5VisionPatchEmbeddingLayout? = nil
    ) throws -> URL {
        let directory = try makeModelDirectory()
        var config = Self.fixtureConfiguration()
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["patch_size"] = 3
        vision["temporal_patch_size"] = 3
        vision["in_channels"] = 3
        config["vision_config"] = vision
        config["vision_patch_embedding_layout"] = provenance?.rawValue
        try Self.writeJSON(config, to: directory.appendingPathComponent("config.json"))
        try mutateProcessor(in: directory) { processor in
            processor["patch_size"] = 3
            processor["temporal_patch_size"] = 3
        }
        try rewriteVisionShard(
            in: directory,
            metadata: [
                "vision_tower.patch_embed.proj.weight": ("F16", [32, 3, 3, 3, 3])
            ]
        )
        return directory
    }

    private static func requiredVisionTensorNames(depth: Int) -> Set<String> {
        var names: Set<String> = [
            "vision_tower.patch_embed.proj.weight",
            "vision_tower.patch_embed.proj.bias",
            "vision_tower.pos_embed.weight",
        ]
        let blockSuffixes = [
            "attn.proj.bias", "attn.proj.weight", "attn.qkv.bias", "attn.qkv.weight",
            "mlp.linear_fc1.bias", "mlp.linear_fc1.weight",
            "mlp.linear_fc2.bias", "mlp.linear_fc2.weight",
            "norm1.bias", "norm1.weight", "norm2.bias", "norm2.weight",
        ]
        for block in 0..<depth {
            for suffix in blockSuffixes {
                names.insert("vision_tower.blocks.\(block).\(suffix)")
            }
        }
        for suffix in [
            "linear_fc1.bias", "linear_fc1.weight",
            "linear_fc2.bias", "linear_fc2.weight", "norm.bias", "norm.weight",
        ] {
            names.insert("vision_tower.merger.\(suffix)")
        }
        return names
    }
}
