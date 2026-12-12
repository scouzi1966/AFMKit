//
//  Qwen4ExpVL.swift
//  mlx-swift-lm
//
//  Vision-language wrapper for Qwen/Qwen3.8-Flash-Next. The checkpoint uses
//  the Qwen3-VL vision tower and processor with the Qwen4 experimental trunk.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct Qwen4ExpVLConfiguration: Decodable, Sendable {
    let modelType: String
    let textConfig: Qwen4ExpTextConfiguration
    let visionConfig: Qwen3VLConfiguration.VisionConfiguration
    let ngramTable: Qwen4ExpNGramTableConfiguration?
    private let configuredImageTokenID: Int?
    private let configuredVideoTokenID: Int?
    private let configuredVisionStartTokenID: Int?

    var imageTokenID: Int { configuredImageTokenID ?? 248_056 }
    var videoTokenID: Int { configuredVideoTokenID ?? 248_057 }
    var visionStartTokenID: Int { configuredVisionStartTokenID ?? 248_053 }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case ngramTable = "ngram_table"
        case configuredImageTokenID = "image_token_id"
        case configuredVideoTokenID = "video_token_id"
        case configuredVisionStartTokenID = "vision_start_token_id"
    }
}

public final class Qwen4ExpVL: Module, VLMModel, CheckpointLayoutPreparing, KVCacheDimensionProvider,
    RetainedRequestOwnedDecodeBatchModel, InteriorPrefillCaptureModel
{
    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: Qwen4ExpModel

    private let config: Qwen4ExpVLConfiguration

    public init(_ config: Qwen4ExpVLConfiguration) {
        self.config = config
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.visionConfig)
        _languageModel.wrappedValue = Qwen4ExpModel(
            Qwen4ExpConfiguration(
                modelType: config.modelType,
                textConfig: config.textConfig,
                ngramTable: config.ngramTable))
    }

    public var vocabularySize: Int { languageModel.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.loraLayers }
    public var consumesHostTokenIDs: Bool { languageModel.consumesHostTokenIDs }

    public func configureMappedNGramTable(url: URL) throws {
        try languageModel.configureMappedNGramTable(url: url)
    }

    public func applyMappedNGramResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws {
        try languageModel.applyMappedNGramResidency(policy)
    }

    /// Loads the text trunk's in-checkpoint native MTP head while preserving
    /// this multimodal container. Text-only requests may use the returned
    /// generator; requests carrying media continue through ordinary VLM
    /// generation.
    public func makeEmbeddedMTPGenerator(
        modelDirectory: URL,
        depth: Int = 3,
        groupSize: Int = 64,
        bits: Int = 4,
        mode: QuantizationMode = .affine,
        verificationPolicy: MTPVerificationPolicy = .strictSingletonEquivalent
    ) throws -> Qwen4ExpMTPGenerator {
        let head = try languageModel.loadEmbeddedMTPHead(
            modelDirectory: modelDirectory,
            groupSize: groupSize,
            bits: bits,
            mode: mode)
        return Qwen4ExpMTPGenerator(
            model: languageModel,
            head: head,
            depth: depth,
            verificationPolicy: verificationPolicy)
    }

    /// Bind the sidecar to this container's text trunk. Media stays on VLM decode.
    public func makeDFlashGenerator(
        directory: URL, depth: Int, promptBackoff: Int = 0, verificationPolicy: MTPVerificationPolicy
    ) throws -> Qwen4ExpMTPGenerator {
        try Qwen4ExpMTPGenerator(model: languageModel, dflashDirectory: directory,
            depth: depth, promptBackoff: promptBackoff, verificationPolicy: verificationPolicy)
    }

    public func makeSidecarMTPGenerator(
        path: String, depth: Int, groupSize: Int, bits: Int, mode: QuantizationMode,
        verificationPolicy: MTPVerificationPolicy
    ) throws -> Qwen4ExpMTPGenerator {
        let head = try languageModel.loadMTPHead(
            sidecarPath: path, groupSize: groupSize, bits: bits, mode: mode)
        return Qwen4ExpMTPGenerator(
            model: languageModel, head: head, depth: depth, verificationPolicy: verificationPolicy)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.newCache(parameters: parameters)
    }

    public func prefillCapturingBoundary(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?,
        restoredPrefix: Int, boundary: Int, hostTokenIDs: [Int]?
    ) throws -> InteriorPrefillCapture? {
        // Prepared media/position deltas are outside this text-only contract.
        try languageModel.prefillCapturingBoundary(input, cache: cache, state: state,
            restoredPrefix: restoredPrefix, boundary: boundary, hostTokenIDs: hostTokenIDs)
    }

    /// Text-only, state-less continuation through the wrapper's existing trunk.
    /// Callers must exclude prepared media and multimodal position state, as for
    /// every RequestOwnedDecodeBatchModel. Cache validation, per-row positions,
    /// ownership and unsupported-shape fallback stay in the text adapter.
    public func decodeRequestBatch(tokens: [Int], caches: [[KVCache]]) -> LMOutput? {
        languageModel.decodeRequestBatch(tokens: tokens, caches: caches)
    }

    public func makeRequestOwnedDecodeBatchState() -> any RequestOwnedDecodeBatchState {
        languageModel.makeRequestOwnedDecodeBatchState()
    }

    public func decodeRequestBatch(
        tokens: [Int], caches: [[KVCache]], state: any RequestOwnedDecodeBatchState
    ) -> LMOutput? {
        languageModel.decodeRequestBatch(tokens: tokens, caches: caches, state: state)
    }

    private func frames(images: [THW]?, videos: [THW]?) -> [THW] {
        (images ?? []) + (videos ?? [])
    }

    private func splitIndices(_ sizes: [Int]) -> [Int] {
        var total = 0
        return sizes.dropLast().map {
            total += $0
            return total
        }
    }

    private func merge(
        features: MLXArray, embeddings: MLXArray, inputIDs: MLXArray
    ) throws -> MLXArray {
        let special = (inputIDs .== MLXArray(config.imageTokenID))
            .|| (inputIDs .== MLXArray(config.videoTokenID))
        let expanded = broadcast(
            expandedDimensions(special, axis: -1), to: embeddings.shape)
        guard expanded.sum().item(Int.self) == features.size else {
            throw VLMError.processing(
                "Visual feature/token mismatch: \(features.dim(0)) features for "
                    + "\(special.sum().item(Int.self)) media tokens")
        }

        let indices = expanded.flattened().asArray(Bool.self).enumerated().compactMap {
            $0.element ? UInt32($0.offset) : nil
        }
        var result = embeddings.flattened()
        result[MLXArray(indices)] = features.flattened()
        return result.reshaped(embeddings.shape)
    }

    private func positionIDs(
        inputIDs: MLXArray,
        imageFrames: [THW]?,
        videoFrames: [THW]?
    ) -> (positions: MLXArray, deltas: MLXArray) {
        Qwen3VLLanguage.getRopeIndex(
            inputIds: inputIDs,
            imageGridTHW: imageFrames,
            videoGridTHW: videoFrames,
            spatialMergeSize: config.visionConfig.spatialMergeSize,
            imageTokenId: config.imageTokenID,
            videoTokenId: config.videoTokenID,
            visionStartTokenId: config.visionStartTokenID,
            attentionMask: nil)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        windowSize: Int?
    ) throws -> PrepareResult {
        // Text requests need no multimodal position deltas. Use the text
        // model's offset-aware/chunked preparation so radix prompt snapshots
        // remain replayable even when this checkpoint also has a vision tower.
        if input.image == nil && input.video == nil,
           input.text.tokens.ndim == 1
            || (input.text.tokens.ndim == 2 && input.text.tokens.dim(0) == 1)
        {
            let textInput = LMInput(
                tokens: input.text.tokens.reshaped(-1),
                mask: input.text.mask?.reshaped(-1))
            return try languageModel.prepare(textInput, cache: cache, windowSize: windowSize)
        }
        let inputIDs = input.text.tokens
        let imageFrames = input.image?.frames
        let videoFrames = input.video?.frames
        var embeddings: MLXArray?
        var pixels = [MLXArray]()
        let dtype = visionModel.patchEmbed.proj.weight.dtype

        if let image = input.image { pixels.append(image.pixels.asType(dtype)) }
        if let video = input.video { pixels.append(video.pixels.asType(dtype)) }

        let allFrames = frames(images: imageFrames, videos: videoFrames)
        if !pixels.isEmpty, !allFrames.isEmpty {
            let textEmbeddings = languageModel.embedTokens(inputIDs)
            let (visionHidden, _) = visionModel(concatenated(pixels), gridTHW: allFrames)
            let mergeSize = config.visionConfig.spatialMergeSize
            let sizes = allFrames.map { $0.product / (mergeSize * mergeSize) }
            let slices = visionHidden.split(indices: splitIndices(sizes))
            let features = concatenated(slices).asType(textEmbeddings.dtype)
            embeddings = try merge(
                features: features, embeddings: textEmbeddings, inputIDs: inputIDs)
        }

        let positionState = positionIDs(
            inputIDs: inputIDs, imageFrames: imageFrames, videoFrames: videoFrames)
        let logits = languageModel.forward(
            inputIDs: inputIDs, inputEmbeddings: embeddings,
            positionIDs: positionState.positions, cache: cache)
        return .logits(LMOutput(
            logits: logits,
            state: .init(positionDeltas: positionState.deltas)))
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        callAsFunction(
            input, cache: cache, state: state, hostTokenIDs: nil)
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [KVCache]?,
        state: LMOutput.State?,
        hostTokenIDs: [Int]?
    ) -> LMOutput {
        let inputs = input.tokens
        var positions: MLXArray?
        if let cache, let ropeDeltas = state?.positionDeltas {
            let offset = cache.map(\.offset).max() ?? 0
            let batch = inputs.dim(0)
            let length = inputs.dim(1)
            var base = MLXArray(0 ..< length).asType(.int32)
            base = broadcast(base[.newAxis, 0...], to: [batch, length])
            var delta = MLXArray(offset).asType(.int32) + ropeDeltas.asType(.int32)
            if delta.dim(0) == 1 && batch > 1 {
                delta = repeated(delta, count: batch, axis: 0)
            }
            positions = broadcast(
                (base + delta)[.newAxis, 0..., 0...], to: [3, batch, length])
        }
        return LMOutput(
            logits: languageModel.forward(
                inputIDs: inputs, positionIDs: positions, cache: cache,
                hostTokenIDs: hostTokenIDs),
            state: state)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        callAsFunction(
            LMInput.Text(tokens: inputs), cache: cache, state: nil).logits
    }

    package func prepareCheckpointLayout(weights: [String: MLXArray]) throws {
        try languageModel.prepareCheckpointLayout(weights: weights)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (key, value) in languageModel.sanitize(weights: weights) {
            result["language_model.\(key)"] = value
        }

        // Native MLX checkpoints use vision_tower.; HF/converted overlays
        // also use model.visual. Preserve those weights rather than silently
        // leaving the vision tower at its randomly initialized parameters.
        let visionPrefixes = ["vision_tower.", "model.vision_tower.", "model.visual.", "visual."]
        var visionWeights = [String: MLXArray]()
        for prefix in visionPrefixes {
            for (key, value) in weights where key.hasPrefix(prefix) {
                let normalizedKey = String(key.dropFirst(prefix.count))
                // Prefer the canonical namespace if a bundle has aliases.
                if visionWeights[normalizedKey] == nil {
                    visionWeights[normalizedKey] = value
                }
            }
        }
        let patch = "patch_embed.proj.weight"
        let v = config.visionConfig
        if let w = visionWeights[patch], w.ndim == 2,
           w.shape == [v.hiddenSize, v.inChannels * v.temporalPatchSize * v.patchSize * v.patchSize] {
            // Restore raw Conv3D axes before the shared sanitizer moves channels last.
            visionWeights[patch] = w.reshaped(
                [v.hiddenSize, v.inChannels, v.temporalPatchSize, v.patchSize, v.patchSize])
        }
        for (key, value) in visionModel.sanitize(weights: visionWeights) {
            result["vision_tower.\(key)"] = value
        }
        return result
    }
}
