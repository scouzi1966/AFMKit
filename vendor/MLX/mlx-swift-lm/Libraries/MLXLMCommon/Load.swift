// Copyright © 2024 Apple Inc.

import Foundation
import Hub
import MLX
import MLXNN
import Tokenizers

private func deepseekV4LoadTrace(_ message: String) {
    guard ProcessInfo.processInfo.environment["VMLX_DSV4_LOAD_TRACE"] == "1" else {
        return
    }
    fputs("[DSV4Load] \(message)\n", stderr)
}

private let checkpointVisionPrefixes = [
    "model.visual.", "vision_model.", "vision_tower.", "visual.",
]

enum ModelWeightLoadError: LocalizedError {
    case noCheckpointWeights(modelDirectory: URL)
    case noCompatibleWeights(modelDirectory: URL, checkpointWeightCount: Int)

    var errorDescription: String? {
        switch self {
        case .noCheckpointWeights(let modelDirectory):
            return """
                Model checkpoint at \(modelDirectory.path) contained no loadable \
                safetensor weights.
                """
        case .noCompatibleWeights(let modelDirectory, let checkpointWeightCount):
            return """
                Model checkpoint at \(modelDirectory.path) contained \
                \(checkpointWeightCount) candidate weights, but the model \
                sanitizer recognized none. Refusing to materialize initialized \
                parameters; verify the model architecture and checkpoint namespace.
                """
        }
    }
}

func validateSanitizedModelWeights(
    checkpointWeightCount: Int,
    sanitizedWeightCount: Int,
    modelDirectory: URL
) throws {
    guard checkpointWeightCount > 0 else {
        throw ModelWeightLoadError.noCheckpointWeights(
            modelDirectory: modelDirectory)
    }
    guard sanitizedWeightCount > 0 else {
        throw ModelWeightLoadError.noCompatibleWeights(
            modelDirectory: modelDirectory,
            checkpointWeightCount: checkpointWeightCount)
    }
}

func languageModelHasVisionParameters(_ keys: Set<String>) -> Bool {
    keys.contains { key in
        key.hasPrefix("vision_model.") || key.hasPrefix("vision_tower.")
    }
}

func isCheckpointVisionWeight(_ key: String) -> Bool {
    checkpointVisionPrefixes.contains { key.hasPrefix($0) }
}

/// Download the model using the `HubApi`.
///
/// This will download `*.safetensors` and `*.json` if the ``ModelConfiguration``
/// represents a Hub id, e.g. `mlx-community/gemma-2-2b-it-4bit`.
///
/// This is typically called via ``ModelFactory/load(hub:configuration:progressHandler:)``
///
/// - Parameters:
///   - hub: HubApi instance
///   - configuration: the model identifier
///   - progressHandler: callback for progress
/// - Returns: URL for the directory containing downloaded files
public func downloadModel(
    hub: HubApi, configuration: ModelConfiguration,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> URL {
    do {
        switch configuration.id {
        case .id(let id, let revision):
            // download the model weights
            let repo = Hub.Repo(id: id)
            let modelFiles = ["*.safetensors", "*.json", "*.jinja", "tiktoken.model"]
            return try await hub.snapshot(
                from: repo,
                revision: revision,
                matching: modelFiles,
                progressHandler: progressHandler
            )
        case .directory(let directory):
            return directory
        }

    } catch Hub.HubClientError.authorizationRequired {
        // an authorizationRequired means (typically) that the named repo doesn't exist on
        // on the server so retry with local only configuration
        return configuration.modelDirectory(hub: hub)

    } catch {
        let nserror = error as NSError
        if nserror.domain == NSURLErrorDomain && nserror.code == NSURLErrorNotConnectedToInternet {
            // Error Domain=NSURLErrorDomain Code=-1009 "The Internet connection appears to be offline."
            // fall back to the local directory
            return configuration.modelDirectory(hub: hub)
        } else {
            throw error
        }
    }
}

/// Some checkpoints share a config but package their embeddings differently.
/// Inspect the original names before sanitizing or quantizing the module tree.
package protocol CheckpointLayoutPreparing {
    func prepareCheckpointLayout(weights: [String: MLXArray]) throws
}

/// Load model weights.
///
/// This is typically called via ``ModelFactory/load(hub:configuration:progressHandler:)``.
/// This function loads all `safetensor` files in the given `modelDirectory`,
/// calls ``LanguageModel/sanitize(weights:)``, applies optional quantization, and
/// updates the model with the weights.
public func loadWeights(
    modelDirectory: URL, model: LanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil
) throws {
    deepseekV4LoadTrace("begin")
    // load the weights
    var weights = [String: MLXArray]()
    let enumerator = FileManager.default.enumerator(
        at: modelDirectory, includingPropertiesForKeys: nil)!

    // Check if the model has vision parameters — if not, skip all recognized
    // vision checkpoint namespaces
    // to avoid loading ~10 GB of unused vision weights for VLM safetensors used as LLM.
    let modelKeys = Set(model.parameters().flattened().map { $0.0 })
    let hasVisionParams = languageModelHasVisionParameters(modelKeys)

    for case let url as URL in enumerator {
        if url.pathExtension == "safetensors" {
            let w = try loadArrays(url: url)
            for (key, value) in w {
                if let filter = model as? LanguageModelWeightFilter,
                    !filter.shouldLoad(weightKey: key)
                {
                    continue
                }
                if !hasVisionParams && isCheckpointVisionWeight(key) {
                    continue
                }
                weights[key] = value
            }
        }
    }

    // Official DeepSeek V4 checkpoints use singular `.scale` sidecars and
    // store the packed bytes as F8_E4M3/I8 plus F8_E8M0 scales. The model's
    // sanitize pass converts those keys and byte views to MLX's ordinary
    // `.weight`/`.scales` representation. Remember the source layout so the
    // loader can instantiate the matching quantized modules without requiring
    // a generated, thousands-entry `quantization` config dictionary.
    let hasOfficialBlockScaledWeights = weights.keys.contains { key in
        guard key.hasSuffix(".scale") else { return false }
        let base = String(key.dropLast(".scale".count))
        return weights["\(base).weight"] != nil
    }

    // Per-model cleanup. Never continue into module quantization or eval(model)
    // when sanitization rejected every checkpoint parameter. The model still
    // owns its lazily initialized parameters at this point; evaluating those
    // can materialize a full-precision model instead of failing the load.
    let checkpointWeightCount = weights.count
    deepseekV4LoadTrace("sanitize begin")
    try (model as? CheckpointLayoutPreparing)?.prepareCheckpointLayout(weights: weights)
    weights = model.sanitize(weights: weights)
    deepseekV4LoadTrace("sanitize complete")
    try validateSanitizedModelWeights(
        checkpointWeightCount: checkpointWeightCount,
        sanitizedWeightCount: weights.count,
        modelDirectory: modelDirectory)
    let usesSymmetricQ8 =
        (model as? DeepseekV4SymmetricQ8Model)?.usesDeepseekV4SymmetricQ8 == true
    let usesQ80 =
        (model as? DeepseekV4SymmetricQ8Model)?.usesDeepseekV4Q80 == true

    // quantize if needed
    if quantization != nil || perLayerQuantization != nil || hasOfficialBlockScaledWeights {
        deepseekV4LoadTrace("module quantization begin")
        quantize(model: model, filter: { path, module in
            if weights["\(path).scales"] != nil {
                if perLayerQuantization != nil || quantization != nil {
                    return resolveCheckpointQuantization(
                        layer: path,
                        weightShape: weights["\(path).weight"]?.shape,
                        scaleShape: weights["\(path).scales"]?.shape,
                        quantization: quantization,
                        perLayerQuantization: perLayerQuantization
                    )?.asTuple
                } else if hasOfficialBlockScaledWeights,
                    let weight = weights["\(path).weight"],
                    let scales = weights["\(path).scales"],
                    let inferred = inferOfficialBlockQuantization(
                        weightShape: weight.shape,
                        scaleShape: scales.shape)
                {
                    return inferred.asTuple
                } else {
                    return nil
                }
            } else {
                return nil
            }
        }, apply: { module, groupSize, bits, mode in
            // Workaround for mlx-swift bug: QuantizedLinear.init calls
            // MLX.quantized() without passing mode, producing non-nil biases
            // for MXFP modes (which require biases=nil). Use the direct init
            // for both MXFP4 and MXFP8 checkpoint layers.
            if (mode == .mxfp4 || mode == .mxfp8 ||
                ((usesSymmetricQ8 || usesQ80) && mode == .affine && bits == 8 && groupSize == 32)),
                let linear = module as? Linear
            {
                let (qw, scales, biases) = MLX.quantized(
                    linear.weight, groupSize: groupSize, bits: bits, mode: mode)
                return DeepseekV4QuantizedLinear(
                    weight: qw, bias: linear.bias, scales: scales,
                    biases: (usesSymmetricQ8 || usesQ80) && mode == .affine ? nil : biases,
                    groupSize: groupSize, bits: bits, mode: mode)
            }
            return quantizeSingle(layer: module, groupSize: groupSize, bits: bits, mode: mode)
        })
        deepseekV4LoadTrace("module quantization complete")
    }

    // Apply the loaded weights in a nested scope, then release the loader's
    // dictionaries before any model-owned fused tensors are materialized.
    // This is material for very large MoE checkpoints whose performance caches
    // replace source projections with views into newly packed storage.
    do {
        let parameters = ModuleParameters.unflattened(weights)
        // Use .noUnusedKeys only (skip .shapeMismatch) to match Python's strict=False.
        // Custom modules like GLM5's MultiLinear have manually quantized weights with
        // packed shapes that differ from the model's logical init shapes.
        deepseekV4LoadTrace("parameter update begin")
        try model.update(parameters: parameters, verify: [.noUnusedKeys])
        deepseekV4LoadTrace("parameter update complete")
    }
    weights.removeAll(keepingCapacity: false)

    deepseekV4LoadTrace("parameter eval begin")
    eval(model)
    deepseekV4LoadTrace("parameter eval complete")
    (model as? LanguageModelPerformanceCachePreparable)?.preparePerformanceCaches()
}

/// Resolve the quantization parameters for one checkpoint layer.
///
/// Explicit per-layer metadata remains authoritative. For an affine layer that
/// only inherits a top-level default, the packed weight and scale geometry may
/// prove that the checkpoint used a different supported bit width. This
/// narrowly handles heterogeneous checkpoints whose top-level metadata omits
/// an otherwise unambiguous per-layer override.
func resolveCheckpointQuantization(
    layer: String,
    weightShape: [Int]?,
    scaleShape: [Int]?,
    quantization: BaseConfiguration.Quantization?,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization?
) -> BaseConfiguration.Quantization? {
    let configured: BaseConfiguration.Quantization?
    if let perLayerQuantization {
        if let explicit = perLayerQuantization.explicitQuantizationOption(layer: layer) {
            switch explicit {
            case .skip:
                return nil
            case .quantize(let quantization):
                return quantization
            }
        }
        configured = perLayerQuantization.quantization ?? quantization
    } else {
        configured = quantization
    }

    guard let configured else { return nil }
    guard configured.mode == .affine,
        let weightShape,
        let scaleShape,
        let inferred = inferAffineQuantization(
            weightShape: weightShape,
            scaleShape: scaleShape,
            groupSize: configured.groupSize)
    else {
        return configured
    }
    return inferred
}

/// Infer an affine bit width from ordinary MLX packed-weight geometry.
///
/// Affine scales contain one value per `groupSize` logical columns, while the
/// packed UInt32 weight contains `bits` per logical value. Matching all leading
/// dimensions prevents an unrelated sidecar from influencing the result.
func inferAffineQuantization(
    weightShape: [Int],
    scaleShape: [Int],
    groupSize: Int
) -> BaseConfiguration.Quantization? {
    guard groupSize > 0,
        weightShape.count == scaleShape.count,
        !weightShape.isEmpty,
        weightShape.dropLast() == scaleShape.dropLast(),
        let packedColumns = weightShape.last,
        let scaleColumns = scaleShape.last,
        packedColumns > 0,
        scaleColumns > 0
    else { return nil }

    let (logicalColumns, logicalOverflow) = scaleColumns.multipliedReportingOverflow(
        by: groupSize)
    let (packedBits, packedOverflow) = packedColumns.multipliedReportingOverflow(by: 32)
    guard !logicalOverflow,
        !packedOverflow,
        logicalColumns > 0,
        packedBits % logicalColumns == 0
    else { return nil }

    let bits = packedBits / logicalColumns
    guard [2, 3, 4, 5, 6, 8].contains(bits) else { return nil }
    return .init(groupSize: groupSize, bits: bits, mode: .affine)
}

/// Infer MLX's floating-point quantization mode from an official packed weight
/// and E8M0 scale shape. MXFP4 stores eight logical values per UInt32 and one
/// scale per 32 values; MXFP8 stores four values per UInt32 with the same scale
/// granularity.
public func inferOfficialBlockQuantization(
    weightShape: [Int],
    scaleShape: [Int]
) -> BaseConfiguration.Quantization? {
    guard let packedColumns = weightShape.last,
        let scaleColumns = scaleShape.last,
        scaleColumns > 0,
        packedColumns % scaleColumns == 0
    else { return nil }

    switch packedColumns / scaleColumns {
    case 4:
        return .init(groupSize: 32, bits: 4, mode: .mxfp4)
    case 8:
        return .init(groupSize: 32, bits: 8, mode: .mxfp8)
    default:
        return nil
    }
}
