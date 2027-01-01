//
//  Qwen4Exp.swift
//  mlx-swift-lm
//
//  Text-generation port for Qwen/Qwen3.8-Flash-Next (model_type=qwen4_exp).
//  The model combines Gated DeltaNet, sparse MoE, hyper-connections, and a
//  sharded hashed n-gram PLE table, and QSA block-indexed attention.
//

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN
#if canImport(Metal)
import Metal
#endif

// Read diagnostic switches once, outside the per-layer decode loop.
private enum QwenDecodeDiagnostics {
    static let attention = ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_ATTN"] == "all"
    static let attentionHost = ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_ATTN_HOST"] == "all"
    static let qsa = ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_QSA"] == "1"
}

// MARK: - Configuration

public struct Qwen4ExpTextConfiguration: Decodable, Sendable {
    var modelType: String = "qwen4_exp_text"
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var attentionHeads: Int
    var kvHeads: Int
    var headDim: Int
    var linearNumValueHeads: Int
    var linearNumKeyHeads: Int
    var linearKeyHeadDim: Int
    var linearValueHeadDim: Int
    var linearConvKernelDim: Int
    var moeIntermediateSize: Int
    var sharedExpertIntermediateSize: Int
    var numExpertsPerToken: Int
    var numExperts: Int
    var layerTypes: [String]
    var rmsNormEps: Float
    var vocabularySize: Int
    var tieWordEmbeddings: Bool
    var attentionBias: Bool
    var hcCount: Int
    var hcLowRank: Int
    var pleLayerIDs: [Int]
    var pleEmbedDim: Int
    var pleConvKernelSize: Int
    var ngramSize: Int
    var headsPerNgram: Int
    var ngramVocabularySizeBase: Int
    var ngramVocabularyDivisor: Int
    var splitNgramParts: Int
    var seed: Int
    var indexerHeads: Int
    var indexerKVHeads: Int
    var indexerHeadDim: Int
    var indexerBudget: Int
    var indexerCompressRatio: Int
    var normTopKProbability: Bool
    var outputGateType: String
    var eosTokenID: Int
    var ropeTheta: Float
    var partialRotaryFactor: Float
    var mropeSection: [Int]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case numExpertsPerToken = "num_experts_per_tok"
        case numExperts = "num_experts"
        case layerTypes = "layer_types"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case hcCount = "hc_count"
        case hcLowRank = "hc_lowrank"
        case pleLayerIDs = "ple_layer_ids"
        case pleEmbedDim = "ple_embed_dim"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabularySizeBase = "ngram_vocab_size_base"
        case ngramVocabularyDivisor = "make_ngram_vocab_size_divisible_by"
        case splitNgramParts = "split_ngram_parts"
        case seed
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case normTopKProbability = "norm_topk_prob"
        case outputGateType = "output_gate_type"
        case eosTokenID = "eos_token_id"
        case ropeParameters = "rope_parameters"
    }

    private struct RopeParameters: Codable {
        var ropeTheta: Float?
        var partialRotaryFactor: Float?
        var mropeSection: [Int]?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
            case mropeSection = "mrope_section"
        }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp_text"
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 0
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? hiddenSize / attentionHeads
        linearNumValueHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 32
        linearNumKeyHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        linearKeyHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
        linearValueHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(Int.self, forKey: .sharedExpertIntermediateSize)
        numExpertsPerToken = try c.decode(Int.self, forKey: .numExpertsPerToken)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        layerTypes = try c.decode([String].self, forKey: .layerTypes)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        hcCount = try c.decodeIfPresent(Int.self, forKey: .hcCount) ?? 4
        hcLowRank = try c.decodeIfPresent(Int.self, forKey: .hcLowRank) ?? 320
        pleLayerIDs = try c.decodeIfPresent([Int].self, forKey: .pleLayerIDs) ?? []
        pleEmbedDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbedDim) ?? hiddenSize
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        ngramSize = try c.decodeIfPresent(Int.self, forKey: .ngramSize) ?? 3
        headsPerNgram = try c.decodeIfPresent(Int.self, forKey: .headsPerNgram) ?? 8
        ngramVocabularySizeBase = try c.decodeIfPresent(Int.self, forKey: .ngramVocabularySizeBase) ?? 20_000_000
        ngramVocabularyDivisor = try c.decodeIfPresent(Int.self, forKey: .ngramVocabularyDivisor) ?? 128
        splitNgramParts = try c.decodeIfPresent(Int.self, forKey: .splitNgramParts) ?? 128
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        indexerHeads = try c.decodeIfPresent(Int.self, forKey: .indexerHeads) ?? 4
        indexerKVHeads = try c.decodeIfPresent(Int.self, forKey: .indexerKVHeads) ?? 1
        indexerHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexerHeadDim) ?? 128
        indexerBudget = try c.decodeIfPresent(Int.self, forKey: .indexerBudget) ?? 2048
        indexerCompressRatio = try c.decodeIfPresent(Int.self, forKey: .indexerCompressRatio) ?? 4
        normTopKProbability = try c.decodeIfPresent(Bool.self, forKey: .normTopKProbability) ?? true
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? "silu"
        eosTokenID = try c.decodeIfPresent(Int.self, forKey: .eosTokenID) ?? 0
        let rope = try c.decodeIfPresent(RopeParameters.self, forKey: .ropeParameters)
        ropeTheta = rope?.ropeTheta ?? 10_000_000
        partialRotaryFactor = rope?.partialRotaryFactor ?? 0.25
        mropeSection = rope?.mropeSection ?? [11, 11, 10]
        // QSA shares main-attention position embeddings. A narrower index
        // head cannot silently clamp that spectrum without changing selection.
        // Validate once at load time rather than trapping in a tensor slice.
        let rotaryWidth = Float(headDim) * partialRotaryFactor
        guard headDim > 0, indexerHeadDim > 0, rotaryWidth.isFinite,
              rotaryWidth >= 0, rotaryWidth < Float(Int.max),
              // RoPE constructs one pair for each entry in stride(0..<width, 2).
              Int(rotaryWidth) + Int(rotaryWidth) % 2 <= min(headDim, indexerHeadDim)
        else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c,
                debugDescription: "Main attention rotary dimensions must fit both attention and QSA index heads")
        }
    }
}

public struct Qwen4ExpNGramTableConfiguration: Decodable, Sendable {
    public let file: String
    public let bits: Int
    public let groupSize: Int

    enum CodingKeys: String, CodingKey {
        case file
        case bits
        case groupSize = "group_size"
    }
}

public struct Qwen4ExpConfiguration: Decodable, Sendable {
    var modelType: String
    var textConfig: Qwen4ExpTextConfiguration
    var ngramTable: Qwen4ExpNGramTableConfiguration?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case ngramTable = "ngram_table"
    }

    public init(
        modelType: String = "qwen4_exp",
        textConfig: Qwen4ExpTextConfiguration,
        ngramTable: Qwen4ExpNGramTableConfiguration? = nil
    ) {
        self.modelType = modelType
        self.textConfig = textConfig
        self.ngramTable = ngramTable
    }
}

// MARK: - Normalization and hyper-connections

final class Qwen4ExpZeroCenteredRMSNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let groupSize: Int
    let eps: Float

    /// Request-isolated checkpoint diagnosis only; no public API or environment
    /// option enables this. Tests restore it before releasing their model.
    /// Keep the production precision contract until whole-model qualification.
    var referenceGroupedPrefillRoundingForTesting = false

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.groupSize = groupSize ?? dimensions
        self.eps = eps
        _weight.wrappedValue = MLXArray.zeros([dimensions])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let originalShape = x.shape
        if originalShape.last == groupSize {
            // Use the canonical optimized RMS kernel for a full-width group.
            // Besides removing the expanded generic reduction graph, this
            // establishes the same BF16 rounding contract used by the fused
            // Q/K norm + RoPE path.
            return MLXFast.rmsNorm(x, weight: weight + 1, eps: eps)
        }
        let grouped = x.reshaped(
            Array(originalShape.dropLast()) + [-1, groupSize])
        if x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 128,
            referenceGroupedPrefillRoundingForTesting
        {
            // Diagnostic equation from ddalcu/mlx-serve (MIT), v26.9.2,
            // transformer.zig hcGroupNorm: round RMS output before gamma.
            // Singleton decode, small verification blocks and batching stay
            // on their existing path even in this test-only experiment.
            let normalized = MLXFast.rmsNorm(grouped,
                weight: MLXArray.ones([groupSize], dtype: x.dtype), eps: eps)
            return (normalized * (weight + 1).reshaped(-1, groupSize))
                .reshaped(originalShape)
        }
        if let fused = Qwen4ExpHyperConnectionFusion.normalizeGroupedPrefill(
            input: x,
            normWeight: weight,
            groupSize: groupSize,
            epsilon: eps)
        {
            return fused
        }
        let groupedFloat = grouped.asType(.float32)
        let normalized = groupedFloat * rsqrt(
            mean(groupedFloat * groupedFloat, axis: -1, keepDims: true) + eps)
        let groupedWeight = (weight + 1).asType(.float32)
            .reshaped(-1, groupSize)
        return (normalized * groupedWeight)
            .reshaped(originalShape)
            .asType(x.dtype)
    }
}

private final class Qwen4ExpGatedNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, eps: Float, gateType: String) {
        self.eps = eps
        self.sigmoidGate = gateType == "sigmoid"
        _weight.wrappedValue = MLXArray.ones([dimensions])
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        if let fused = Qwen4ExpGatedNormFusion.call(
            values: x,
            gate: gate,
            weight: weight,
            epsilon: eps,
            sigmoidGate: sigmoidGate)
        {
            return fused
        }
        let normalized = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        return normalized * (sigmoidGate ? sigmoid(gate) : silu(gate))
    }
}

/// Larger request groups are explicitly requested by the scheduler; the
/// existing 2...4-row geometry keeps its old token budget. The extension is
/// deliberately limited to shallow (at most three-draft) verification.
func qwen4ExpSupportsSharedVerificationGeometry(batchSize: Int, width: Int) -> Bool {
    guard (2...8).contains(batchSize), width > 1,
          width <= VerifyWidthLinear.maximumAcceleratedWidth else { return false }
    return batchSize <= 4 ? batchSize * width <= 16 : width <= 4
}

func qwen4ExpUsesExtendedVerificationHC(_ input: MLXArray, policy: MTPVerificationPolicy?) -> Bool {
    policy == .batched && input.ndim == 3 && input.dim(0) > 4
        && qwen4ExpSupportsSharedVerificationGeometry(batchSize: input.dim(0), width: input.dim(1))
}

func qwen4ExpCanFuseVerificationHC(
    _ input: MLXArray, policy: MTPVerificationPolicy?, enabled: Bool,
    maximumBatchSize: Int? = nil
) -> Bool {
    // Keep row-independent HC and its compound chain for explicitly expanded
    // verifier groups too. AR, prefill and strict verification are unchanged.
    enabled && policy == .batched && input.ndim == 3
        && (maximumBatchSize.map { input.dim(0) <= $0 } ?? true)
        && input.dim(1) > 1
        && input.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth
        && (input.dim(0) == 1 || qwen4ExpSupportsSharedVerificationGeometry(
            batchSize: input.dim(0), width: input.dim(1)))
        && input.dtype == .bfloat16
}

/// Submit groups of complete layers while Swift builds the rest of the prompt.
/// Limit this to the tested 35B stream layout and ordinary single-request prefill.
func qwen4ExpPrefillDispatchStride(
    shape: [Int], layerCount: Int, policy: MTPVerificationPolicy?, enabled: Bool
) -> Int {
    guard enabled, policy == nil, layerCount == 40, shape.count == 3,
          shape[0] == 1, shape[1] >= 128, shape[2] == 8192 else { return 0 }
    return 4
}

/// Scheduling-only selection. Preserve the existing singleton control and
/// bound the separate shared experiment to the owner's qualified geometry.
func qwen4ExpVerificationDispatchStride(
    batchSize: Int, width: Int, policy: MTPVerificationPolicy?,
    singletonStride: Int, sharedStride: Int
) -> Int {
    guard policy == .batched, width > 1,
          width <= VerifyWidthLinear.maximumAcceleratedWidth else { return 0 }
    if batchSize == 1 { return max(0, singletonStride) }
    guard qwen4ExpSupportsSharedVerificationGeometry(batchSize: batchSize, width: width) else { return 0 }
    return max(0, sharedStride)
}

final class Qwen4ExpGatedResidual: Module {
    // The reference uses its row-independent HC read at verify widths too.
    // Keep this an explicit A/B: fused reductions can change batched token
    // trajectories even when they match the single-row kernel exactly.
    private static let fusedVerificationMode =
        QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_FUSED_HC"] ?? ""
    private static let fusedVerificationEnabled =
        fusedVerificationMode == "1" || fusedVerificationMode == "auto"
    private static let fusedVerificationMaximumBatchSize: Int? =
        fusedVerificationMode == "auto" ? 2 : nil
    private static let fusedFinalMixerEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_FUSED_FINAL_MIXER"] == "1"

    let hcCount: Int
    let hiddenSize: Int
    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?

    private static let compiledReadGeometry = (hidden: 2560, streams: 4, rank: 320, group: 32, bits: 4)
    private static let compiledReadHardwareSupported = HardwareInfo.isModelOwnedCompiledDecodeSupported
    private static let reportReadTrace = ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
    private(set) var compiledReadTraceCount = 0

    // Evaluated after checkpoint loading/quantization, like existing compiled
    // tails. Captured model weights must remain immutable after tracing.
    private lazy var compiledReadWeightsSupported: Bool = {
        let geometry = Self.compiledReadGeometry
        let columns = geometry.hidden * geometry.streams
        guard hiddenSize == geometry.hidden, hcCount == geometry.streams,
              hcNorm.weight.shape == [columns], hcNorm.weight.dtype == .bfloat16,
              let down = inputMixWeightDown as? QuantizedLinear,
              let up = inputMixWeightUp as? QuantizedLinear,
              let inject = blockInjectWeight as? QuantizedLinear,
              down.shape == (geometry.rank, columns),
              up.shape == (columns, geometry.rank),
              inject.shape == (geometry.streams, columns) else { return false }
        for projection in [down, up, inject] {
            guard type(of: projection) == QuantizedLinear.self else { return false }
            guard projection.mode == .affine, projection.bits == geometry.bits,
                  projection.groupSize == geometry.group else { return false }
            guard projection.weight.dtype == .uint32, projection.scales.dtype == .bfloat16,
                  projection.biases?.dtype == .bfloat16, projection.bias == nil else { return false }
        }
        return true
    }()

    private lazy var compiledStrictRead: @Sendable ([MLXArray]) -> [MLXArray] = {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            self.compiledReadTraceCount += 1
            if Self.reportReadTrace { print("[QwenHCRead] trace width=\(arguments[0].dim(1))") }
            return CompiledDecodeTrace.withActive {
                let value = self.mix(arguments[0], verificationPolicy: .strictSingletonEquivalent)
                return [value.0, value.1, value.2]
            }
        }
        return compile(shapeless: false, body)
    }()

    func canCompileAttentionRead(_ input: MLXArray, policy: MTPVerificationPolicy?) -> Bool {
        policy == .strictSingletonEquivalent && !CompiledDecodeTrace.isActive
            && Self.compiledReadHardwareSupported
            && Device.defaultDevice().deviceType == .gpu
            && input.ndim == 3 && input.dim(0) == 1
            && (2...VerifyWidthLinear.maximumAcceleratedWidth).contains(input.dim(1))
            && input.dim(2) == hiddenSize * hcCount && input.dtype == .bfloat16
            && Qwen4ExpHyperConnectionFusion.permitsStrictReadCompilation
            && compiledReadWeightsSupported
    }

    /// Select only at the attention-read call site, never inside mix(): existing
    /// compiled MLP/deferred tails must not nest this additional replay.
    func attentionRead(
        _ input: MLXArray, policy: MTPVerificationPolicy?, compiled: Bool
    ) -> (MLXArray, MLXArray, MLXArray) {
        guard compiled && canCompileAttentionRead(input, policy: policy) else {
            return mix(input, verificationPolicy: policy)
        }
        let result = compiledStrictRead([input])
        return (result[0], result[1], result[2])
    }

    func attentionReadTraceForTesting(
        _ input: MLXArray, downPadTo: Int? = nil,
        downForceUnsplit: Bool = false
    ) -> [(String, MLXArray)] {
        let normalized = hcNorm(input)
        let downInput: MLXArray
        if let downPadTo, downPadTo > normalized.dim(1) {
            downInput = concatenated([normalized, MLXArray.zeros(
                [normalized.dim(0), downPadTo - normalized.dim(1), normalized.dim(2)],
                dtype: normalized.dtype)], axis: 1)
        } else {
            downInput = normalized
        }
        let projectedDown: MLXArray
        if downForceUnsplit,
           let quantized = inputMixWeightDown as? QuantizedLinear,
           let biases = quantized.biases,
           quantized.bias == nil, quantized.mode == .affine {
            // Diagnostic only: a size-one batched weight bypasses MLX's
            // non-batched split-K branch without padding hundreds of rows.
            projectedDown = quantizedMM(
                downInput,
                quantized.weight.reshaped([1] + quantized.weight.shape),
                scales: quantized.scales.reshaped([1] + quantized.scales.shape),
                biases: biases.reshaped([1] + biases.shape),
                groupSize: quantized.groupSize, bits: quantized.bits,
                mode: quantized.mode)
        } else {
            projectedDown = qwen4ExpVerificationLinear(inputMixWeightDown, downInput,
                verificationPolicy: nil, role: .hyperConnection)
        }
        let down = projectedDown[0..., ..<normalized.dim(1)]
        let activated = silu(down / Float(hcCount))
        let up = qwen4ExpVerificationLinear(inputMixWeightUp, activated,
            verificationPolicy: nil, role: .hyperConnection)
        let mixed = Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: up, normalized: normalized, groupSize: hiddenSize)
            ?? {
                let shape = Array(normalized.shape.dropLast())
                return (sigmoid(up).reshaped(shape + [hcCount, hiddenSize])
                    * normalized.reshaped(shape + [hcCount, hiddenSize])).mean(axis: -2)
            }()
        let injectionProjection = qwen4ExpVerificationLinear(
            blockInjectWeight!, normalized, verificationPolicy: nil,
            role: .hyperConnection)
        let injection = 2 * sigmoid(injectionProjection / Float(hcCount))
        return [("hc_normalized", normalized), ("hc_down", down),
            ("hc_activated", activated), ("hc_up", up),
            ("hc_mixed", mixed), ("hc_injection", injection)]
    }

    init(_ config: Qwen4ExpTextConfiguration, useCombine: Bool = true) {
        hcCount = config.hcCount
        hiddenSize = config.hiddenSize
        let width = hcCount * hiddenSize
        _hcNorm.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: width, groupSize: hiddenSize, eps: config.rmsNormEps)
        _inputMixWeightDown.wrappedValue = Linear(width, config.hcLowRank, bias: false)
        _inputMixWeightUp.wrappedValue = Linear(config.hcLowRank, width, bias: false)
        if useCombine {
            _blockInjectWeight.wrappedValue = Linear(width, hcCount, bias: false)
        }
    }

    private func mixNormalized(
        _ normalized: MLXArray,
        residual: MLXArray,
        verificationPolicy: MTPVerificationPolicy?
    ) -> (MLXArray, MLXArray, MLXArray) {
        if verificationPolicy == nil, hiddenSize == 2048, hcCount == 4,
           let (mixed, gates) = Qwen4ExpHyperConnectionFusion.decodeProjections(
               normalized, down: inputMixWeightDown, up: inputMixWeightUp, inject: blockInjectWeight)
        {
            return (mixed, residual, gates)
        }
        let down = qwen4ExpVerificationLinear(
            inputMixWeightDown, normalized, verificationPolicy: verificationPolicy,
            role: .hyperConnection)
        let up = qwen4ExpVerificationLinear(
            inputMixWeightUp, silu(down / Float(hcCount)),
            verificationPolicy: verificationPolicy,
            role: .hyperConnection)
        let mixed = Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: up, normalized: normalized, groupSize: hiddenSize)
            ?? {
                let shape = Array(normalized.shape.dropLast())
                return (sigmoid(up).reshaped(shape + [hcCount, hiddenSize])
                    * normalized.reshaped(shape + [hcCount, hiddenSize])).mean(axis: -2)
            }()
        let injection = 2 * sigmoid(qwen4ExpVerificationLinear(
            blockInjectWeight!, normalized, verificationPolicy: verificationPolicy,
            role: .hyperConnection) / Float(hcCount))
        return (mixed, residual, injection)
    }

    private func combineNormalized(
        _ normalized: MLXArray,
        verificationPolicy: MTPVerificationPolicy?
    ) -> MLXArray {
        let down = qwen4ExpVerificationLinear(
            inputMixWeightDown, normalized, verificationPolicy: verificationPolicy,
            role: .hyperConnection)
        let up = qwen4ExpVerificationLinear(
            inputMixWeightUp, silu(down / Float(hcCount)),
            verificationPolicy: verificationPolicy,
            role: .hyperConnection)
        if let fused = Qwen4ExpHyperConnectionFusion.mixGroupedPrefill(
            up: up, normalized: normalized, groupSize: hiddenSize)
        {
            return fused
        }
        let shape = Array(normalized.shape.dropLast())
        return (sigmoid(up).reshaped(shape + [hcCount, hiddenSize])
            * normalized.reshaped(shape + [hcCount, hiddenSize])).mean(axis: -2)
    }

    func mix(
        _ input: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        // The fused kernel treats every token row independently, using the
        // same reductions as its M=1 AR invocation. Strict verification must
        // not fall back to an older unfused HC implementation solely because
        // several independent rows are presented in one window.
        if verificationPolicy != .batched || qwen4ExpCanFuseVerificationHC(
            input, policy: verificationPolicy, enabled: Self.fusedVerificationEnabled,
            maximumBatchSize: Self.fusedVerificationMaximumBatchSize),
           let blockInjectWeight,
           let fused = Qwen4ExpHyperConnectionFusion.call(
               input: input,
               normWeight: hcNorm.weight,
               down: inputMixWeightDown,
               up: inputMixWeightUp,
               inject: blockInjectWeight,
               hcCount: hcCount,
               hiddenSize: hiddenSize,
               epsilon: hcNorm.eps,
               allowExtendedRows: qwen4ExpUsesExtendedVerificationHC(input, policy: verificationPolicy),
               verificationPolicy: verificationPolicy)
        {
            return (fused.mixed, input, fused.injection)
        }
        return mixNormalized(
            hcNorm(input), residual: input, verificationPolicy: verificationPolicy)
    }

    func mixAfterInjection(
        output: MLXArray,
        residual: MLXArray,
        weights: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil,
        matchFusedInjection: Bool = false,
        compiledDecode: Bool = false
    ) -> (MLXArray, MLXArray, MLXArray) {
        if verificationPolicy == nil || qwen4ExpCanFuseVerificationHC(
            residual, policy: verificationPolicy, enabled: Self.fusedVerificationEnabled,
            maximumBatchSize: Self.fusedVerificationMaximumBatchSize),
           let blockInjectWeight,
           let fused = Qwen4ExpHyperConnectionFusion.call(
               input: residual,
               normWeight: hcNorm.weight,
               down: inputMixWeightDown,
               up: inputMixWeightUp,
               inject: blockInjectWeight,
               hcCount: hcCount,
               hiddenSize: hiddenSize,
               epsilon: hcNorm.eps,
               pendingOutput: output,
               pendingWeights: weights,
               matchFusedInjection: matchFusedInjection,
               allowExtendedRows: qwen4ExpUsesExtendedVerificationHC(residual, policy: verificationPolicy),
               verificationPolicy: verificationPolicy)
        {
            return (fused.mixed, fused.stream, fused.injection)
        }
        if verificationPolicy == nil, hiddenSize == 2048, hcCount == 4,
           let fused = Qwen4ExpHyperConnectionFusion.mixPendingDecode(
               input: residual, normWeight: hcNorm.weight, output: output, weights: weights,
               epsilon: hcNorm.eps, compiled: compiledDecode,
               down: inputMixWeightDown, up: inputMixWeightUp, inject: blockInjectWeight) {
            return (fused.mixed, fused.stream, fused.injection)
        }
        if verificationPolicy == nil, hiddenSize == 2048, hcCount == 4,
           let decoded = Qwen4ExpHyperConnectionFusion.normalizePendingDecode(
               input: residual, normWeight: hcNorm.weight, output: output, weights: weights,
               epsilon: hcNorm.eps, compiled: compiledDecode) {
            return mixNormalized(decoded.normalized, residual: decoded.stream, verificationPolicy: nil)
        }
        if verificationPolicy == nil,
           let prefill = Qwen4ExpHyperConnectionFusion.normalizeGroupedPrefillAfterInjection(
               input: residual,
               normWeight: hcNorm.weight,
               output: output,
               weights: weights,
               groupSize: hiddenSize,
               epsilon: hcNorm.eps)
        {
            return mixNormalized(
                prefill.normalized, residual: prefill.stream, verificationPolicy: nil)
        }
        let stream = inject(
            output, residual: residual, weights: weights, verificationPolicy: verificationPolicy)
        if compiledDecode, verificationPolicy == nil, hiddenSize == 2048, hcCount == 4,
           let normalized = Qwen4ExpHyperConnectionFusion.normalizeCompiledDecode(
               input: stream, normWeight: hcNorm.weight, epsilon: hcNorm.eps) {
            return mixNormalized(normalized, residual: stream, verificationPolicy: nil)
        }
        return mix(stream, verificationPolicy: verificationPolicy)
    }

    /// Co-schedule only the fused, row-independent HC path. Unsupported
    /// geometry returns nil instead of selecting a width-dependent GEMM.
    func independentRowsAfterInjection(
        output: MLXArray, residual: MLXArray, weights: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard let blockInjectWeight,
              let fused = Qwen4ExpHyperConnectionFusion.call(
                input: residual, normWeight: hcNorm.weight,
                down: inputMixWeightDown, up: inputMixWeightUp,
                inject: blockInjectWeight, hcCount: hcCount,
                hiddenSize: hiddenSize, epsilon: hcNorm.eps,
                pendingOutput: output, pendingWeights: weights)
        else { return nil }
        return (fused.mixed, fused.stream, fused.injection)
    }

    func combine(
        _ input: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if (Self.fusedFinalMixerEnabled && verificationPolicy == nil)
            || qwen4ExpCanFuseVerificationHC(
                input, policy: verificationPolicy, enabled: Self.fusedVerificationEnabled,
                maximumBatchSize: Self.fusedVerificationMaximumBatchSize),
           blockInjectWeight == nil,
           let fused = Qwen4ExpHyperConnectionFusion.call(
               input: input,
               normWeight: hcNorm.weight,
               down: inputMixWeightDown,
               up: inputMixWeightUp,
               inject: nil,
               hcCount: hcCount,
               hiddenSize: hiddenSize,
               epsilon: hcNorm.eps,
               allowExtendedRows: qwen4ExpUsesExtendedVerificationHC(input, policy: verificationPolicy),
               verificationPolicy: verificationPolicy)
        {
            return fused.mixed
        }
        return combineNormalized(hcNorm(input), verificationPolicy: verificationPolicy)
    }

    func combineAfterInjection(
        output: MLXArray,
        residual: MLXArray,
        weights: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if (Self.fusedFinalMixerEnabled && verificationPolicy == nil)
            || qwen4ExpCanFuseVerificationHC(
                residual, policy: verificationPolicy, enabled: Self.fusedVerificationEnabled,
                maximumBatchSize: Self.fusedVerificationMaximumBatchSize),
           blockInjectWeight == nil,
           let fused = Qwen4ExpHyperConnectionFusion.call(
               input: residual,
               normWeight: hcNorm.weight,
               down: inputMixWeightDown,
               up: inputMixWeightUp,
               inject: nil,
               hcCount: hcCount,
               hiddenSize: hiddenSize,
               epsilon: hcNorm.eps,
               pendingOutput: output,
               pendingWeights: weights,
               allowExtendedRows: qwen4ExpUsesExtendedVerificationHC(residual, policy: verificationPolicy),
               verificationPolicy: verificationPolicy)
        {
            return fused.mixed
        }
        if verificationPolicy == nil,
           let prefill = Qwen4ExpHyperConnectionFusion.normalizeGroupedPrefillAfterInjection(
               input: residual,
               normWeight: hcNorm.weight,
               output: output,
               weights: weights,
               groupSize: hiddenSize,
               epsilon: hcNorm.eps)
        {
            return combineNormalized(prefill.normalized, verificationPolicy: nil)
        }
        return combine(
            inject(output, residual: residual, weights: weights, verificationPolicy: verificationPolicy),
            verificationPolicy: verificationPolicy)
    }

    func inject(
        _ output: MLXArray, residual: MLXArray, weights: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if let fused = Qwen4ExpHyperConnectionFusion.inject(
            output: output,
            residual: residual,
            weights: weights,
            hcCount: hcCount,
            hiddenSize: hiddenSize,
            allowExtendedRows: qwen4ExpUsesExtendedVerificationHC(residual, policy: verificationPolicy))
        {
            return fused
        }
        let shape = Array(output.shape.dropLast())
        let injection = expandedDimensions(output, axis: -2)
            * expandedDimensions(weights, axis: -1)
        return residual + injection.reshaped(shape + [hcCount * hiddenSize])
    }
}

// MARK: - Attention

final class Qwen4ExpMultimodalRoPE {
    private let invFreq: MLXArray
    private let base: Float
    private let fusedAngleProbe: MLXArray
    private let mropeSection: [Int]
    let dimensions: Int

    init(dimensions: Int, base: Float, mropeSection: [Int]) {
        self.dimensions = dimensions
        self.base = base
        let frequency = MLXArray(stride(from: 0, to: dimensions, by: 2)).asType(.float32)
            / Float(dimensions)
        invFreq = 1 / pow(MLXArray(base), frequency)
        fusedAngleProbe = MLXArray(
            (0 ..< dimensions).map { $0 < dimensions / 2 ? Float(1) : Float(0) }
        ).reshaped(1, 1, 1, dimensions)
        self.mropeSection = mropeSection
    }

    func interleave(_ frequencies: MLXArray) -> MLXArray {
        let dimensions = frequencies.dim(-1)
        let indices = MLXArray(0 ..< dimensions)
        let temporal = frequencies[0, 0..., 0..., 0...]
        let height = frequencies[1, 0..., 0..., 0...]
        let width = frequencies[2, 0..., 0..., 0...]
        let heightMask = (indices % 3 .== 1) .&& (indices .< mropeSection[1] * 3)
        let widthMask = (indices % 3 .== 2) .&& (indices .< mropeSection[2] * 3)
        return MLX.where(widthMask, width, MLX.where(heightMask, height, temporal))
    }

    fileprivate func frequencies(positionIDs: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
        var positions = positionIDs
        if positions.ndim == 2 {
            positions = tiled(positions[.newAxis, 0..., 0...], repetitions: [3, 1, 1])
        }
        let frequency = positions.asType(.float32)[0..., 0..., 0..., .newAxis]
            * invFreq[.newAxis, .newAxis, .newAxis, 0...]
        let interleaved = interleave(frequency)
        let embedding = concatenated([interleaved, interleaved], axis: -1)
        return (cos(embedding).asType(dtype), sin(embedding).asType(dtype))
    }

    // Implicit text positions have identical temporal, height and width
    // coordinates. The query kernel only needs the first copy of each angle.
    fileprivate func indexAngles(offset: Int) -> (MLXArray, MLXArray) {
        let angles = invFreq * Float(offset)
        return (cos(angles).asType(.bfloat16), sin(angles).asType(.bfloat16))
    }

    func fusedAngleTable(positionIDs: MLXArray, dtype: DType) -> MLXArray {
        let (cosine, sine) = frequencies(positionIDs: positionIDs, dtype: dtype)
        let half = invFreq.dim(0)
        return concatenated([
            cosine[0, 0..., ..<half],
            sine[0, 0..., ..<half],
        ], axis: -1)
    }

    /// Extract the exact stock-RoPE cosine/sine rows once per text forward.
    /// This follows ddalcu/mlx-serve's MIT-licensed `ropeAngleRows` approach:
    /// rotate a float32 ones|zeros probe and share the resulting rows across
    /// all full-attention layers. The fused kernel narrows each value to the
    /// model dtype at the same boundary as the composed Swift path.
    func fusedAngleRows(offset: Int, sequenceLength: Int) -> MLXArray {
        precondition(sequenceLength > 0)
        let probe = sequenceLength == 1
            ? fusedAngleProbe
            : tiled(fusedAngleProbe, repetitions: [1, 1, sequenceLength, 1])
        return MLXFast.RoPE(
            probe,
            dimensions: dimensions,
            traditional: false,
            base: base,
            scale: 1,
            offset: offset
        ).reshaped(sequenceLength, dimensions)
    }

    fileprivate func hasSameGeometry(as other: Qwen4ExpMultimodalRoPE) -> Bool {
        dimensions == other.dimensions && base == other.base && mropeSection == other.mropeSection
    }

    func apply(
        _ tensor: MLXArray, positionIDs: MLXArray,
        sharedFrequencies: (MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let dimensions = invFreq.dim(0) * 2
        let rotated = tensor[0..., 0..., 0..., ..<dimensions]
        let tail = tensor[0..., 0..., 0..., dimensions...]
        let halves = MLX.split(rotated, parts: 2, axis: -1)
        let rotatedHalf = concatenated([-halves[1], halves[0]], axis: -1)
        let (cosine, sine) = sharedFrequencies
            ?? frequencies(positionIDs: positionIDs, dtype: tensor.dtype)
        let result = rotated * cosine[0..., .newAxis, 0..., 0...]
            + rotatedHalf * sine[0..., .newAxis, 0..., 0...]
        return tail.size == 0 ? result : concatenated([result, tail], axis: -1)
    }
}

/// One forward's immutable position math, not a persistent prompt/KV cache.
/// Inspired by ddalcu/mlx-serve's MIT-licensed qsaPooledCosSin sharing
/// (1745ffe89e4670f1e0c6de22c75a9875b27399de, transformer.zig).
/// Keep AFM's exact frequency calculation and BF16 rounding, rather than
/// substituting the reference's scalar RoPE numerical path.
final class Qwen4ExpQSAPositionTables {
    private struct Key: Hashable {
        let offset: Int
        let count: Int
        let stride: Int
        let batch: Int
        let dtype: DType
    }
    private let rope: Qwen4ExpMultimodalRoPE
    private var tables: [Key: (MLXArray, MLXArray)] = [:]

    private var indexAngles: [Int: (MLXArray, MLXArray)] = [:]
    private var decodeAngles: [Int: MLXArray] = [:]

    // Single-token RoPE is a pure function of this geometry and position.
    // Tables live for one forward pass. No KV or router state is shared.
    func singleTokenAngles(offset: Int) -> MLXArray {
        if let angles = decodeAngles[offset] { return angles }
        let angles = rope.fusedAngleRows(offset: offset, sequenceLength: 1)
        decodeAngles[offset] = angles
        return angles
    }

    init(rope: Qwen4ExpMultimodalRoPE) { self.rope = rope }

    func queryAngles(offset: Int) -> (MLXArray, MLXArray) {
        if let angles = indexAngles[offset] { return angles }
        let angles = rope.indexAngles(offset: offset)
        indexAngles[offset] = angles
        return angles
    }

    func matches(_ other: Qwen4ExpMultimodalRoPE) -> Bool {
        rope.hasSameGeometry(as: other)
    }

    func frequencies(offset: Int, count: Int, stride: Int, batch: Int, dtype: DType)
        -> (MLXArray, MLXArray)
    {
        let key = Key(offset: offset, count: count, stride: stride, batch: batch, dtype: dtype)
        if let table = tables[key] { return table }
        let positions = tiled(MLXArray((0..<count).map { Int32(offset + $0 * stride) })
            .reshaped(1, count), repetitions: [batch, 1])
        let table = rope.frequencies(positionIDs: positions, dtype: dtype)
        tables[key] = table
        return table
    }
}

final class Qwen4ExpAttentionCache: KVCache, UniformBatchKVCache, CopyOnWriteKVCacheState {
    private static let metadataVersion = "qwen4-exp-attention-v1"
    var offset = 0
    var offsetArray: MLXArray? { nil }
    var maxSize: Int? { nil }
    let indexerCompressRatio: Int
    private let usesCapacityStorage: Bool
    private let storageStep = 256
    private(set) var mtpVerificationStartOffset: Int?
    private(set) var mtpVerificationWidth: Int?
    private var keys: MLXArray?
    private var values: MLXArray?
    private var indexKeys: MLXArray?
    private var indexPositionIDs: MLXArray?
    /// False after explicit positions or an imported cache whose provenance
    /// is unknown. Falling back is safe; never infer text positions by shape.
    private(set) var hasOnlyImplicitIndexPositions = true
    private var pooledIndexKeys: MLXArray?
    /// FP32 `[batch, headDimension, blocks]` operand for QSA score matmul.
    /// It is derived incrementally from newly completed pooled blocks so long
    /// prefill does not recast and transpose the entire growing BF16 bank.
    private var pooledScoreKeyBank: MLXArray?
    private var indexKeyCount = 0
    private var pooledIndexKeyCount = 0
    private var pooledScoreKeyCount = 0

    init(indexerCompressRatio: Int, usesCapacityStorage: Bool = true) {
        precondition(indexerCompressRatio > 0)
        self.indexerCompressRatio = indexerCompressRatio
        self.usesCapacityStorage = usesCapacityStorage
    }

    var canDecodeSingleRow: Bool {
        guard mtpVerificationWidth == nil, offset > 0, let keys, let values else { return false }
        return keys.ndim == 4 && values.ndim == 4 && keys.dim(0) == 1 && values.dim(0) == 1
    }

    // Reserve space for a short continuation without doubling every bank
    // just after the prompt. Logical sizes still come from the live offsets.
    private var plannedTokens = 0

    func planInitialPrompt(tokens: Int, continuation: Int? = nil) {
        guard usesCapacityStorage, offset == 0, (2048...262144).contains(tokens) else { return }
        // This is a reservation hint only. Appends can grow past the hint.
        let extra = continuation.flatMap { (1...1024).contains($0) ? $0 : nil } ?? 1024
        plannedTokens = tokens + extra
    }

    func nextCapacity(current: Int, needed: Int, pooled: Bool = false) -> Int {
        if plannedTokens > 0 {
            let divisor = pooled ? indexerCompressRatio : 1
            let target = (plannedTokens + divisor - 1) / divisor
            let growth = max(1, min(max(1024 / divisor, current / 4), 8192 / divisor))
            let requested = max(target, max(needed, current + growth))
            return ((requested + storageStep - 1) / storageStep) * storageStep
        }
        if current == 0 {
            return ((needed + storageStep - 1) / storageStep) * storageStep
        }
        var capacity = current * 2
        while capacity < needed { capacity *= 2 }
        return capacity
    }

    private func appendingRows3D(
        _ rows: MLXArray,
        to storage: MLXArray?,
        count: Int, pooled: Bool = false
    ) -> (storage: MLXArray, count: Int, visible: MLXArray) {
        let previous = count
        let needed = previous + rows.dim(1)
        let currentCapacity = storage?.dim(1) ?? 0
        let expanded: MLXArray
        if storage == nil || needed > currentCapacity {
            let capacity = nextCapacity(
                current: currentCapacity, needed: needed, pooled: pooled)
            let padding = MLXArray.zeros(
                [rows.dim(0), capacity - previous, rows.dim(2)],
                dtype: rows.dtype)
            expanded = storage.map {
                concatenated([$0[0..., ..<previous, 0...], padding], axis: 1)
            } ?? padding
        } else {
            expanded = storage!
        }
        let updated = expanded
        updated[0..., previous ..< needed, 0...] = rows
        return (updated, needed, updated[0..., ..<needed, 0...])
    }

    private func appendingColumns3D(
        _ columns: MLXArray,
        to storage: MLXArray?,
        count: Int
    ) -> (storage: MLXArray, count: Int, visible: MLXArray) {
        let previous = count
        let needed = previous + columns.dim(2)
        let currentCapacity = storage?.dim(2) ?? 0
        let expanded: MLXArray
        if storage == nil || needed > currentCapacity {
            let capacity = nextCapacity(
                current: currentCapacity, needed: needed, pooled: true)
            let padding = MLXArray.zeros(
                [columns.dim(0), columns.dim(1), capacity - previous],
                dtype: columns.dtype)
            expanded = storage.map {
                concatenated([$0[0..., 0..., ..<previous], padding], axis: 2)
            } ?? padding
        } else {
            expanded = storage!
        }
        let updated = expanded
        updated[0..., 0..., previous ..< needed] = columns
        return (updated, needed, updated[0..., 0..., ..<needed])
    }

    private func appendingPositions(
        _ positions: MLXArray,
        to storage: MLXArray?,
        previous: Int
    ) -> (storage: MLXArray, visible: MLXArray) {
        let axis = positions.ndim - 1
        let needed = previous + positions.dim(axis)
        let currentCapacity = storage?.dim(axis) ?? 0
        let expanded: MLXArray
        if storage == nil || needed > currentCapacity {
            let capacity = nextCapacity(
                current: currentCapacity, needed: needed)
            var paddingShape = positions.shape
            paddingShape[axis] = capacity - previous
            let padding = MLXArray.zeros(paddingShape, dtype: positions.dtype)
            if let storage {
                let prefix = storage.ndim == 2
                    ? storage[0..., ..<previous]
                    : storage[0..., 0..., ..<previous]
                expanded = concatenated([prefix, padding], axis: axis)
            } else {
                expanded = padding
            }
        } else {
            expanded = storage!
        }
        let updated = expanded
        if updated.ndim == 2 {
            updated[0..., previous ..< needed] = positions
        } else {
            updated[0..., 0..., previous ..< needed] = positions
        }
        let visible = updated.ndim == 2
            ? updated[0..., ..<needed]
            : updated[0..., 0..., ..<needed]
        return (updated, visible)
    }

    private func tightIndexKeys() -> MLXArray? {
        indexKeys.map { $0[0..., ..<indexKeyCount, 0...] }
    }

    private func tightPositionIDs() -> MLXArray? {
        indexPositionIDs.map {
            $0.ndim == 2
                ? $0[0..., ..<indexKeyCount]
                : $0[0..., 0..., ..<indexKeyCount]
        }
    }

    private func tightPooledIndexKeys() -> MLXArray? {
        pooledIndexKeys.map { $0[0..., ..<pooledIndexKeyCount, 0...] }
    }

    private func tightPooledScoreKeyBank() -> MLXArray? {
        pooledScoreKeyBank.map { $0[0..., 0..., ..<pooledScoreKeyCount] }
    }

    /// Read-only diagnostic view: unlike qsaScoreKeyBank, observing this state
    /// never repairs a stale bank or changes its logical frontier.
    var qsaStateForTesting: (rawCount: Int, pooledCount: Int, scoreCount: Int,
                            scoreCapacity: Int, scoreBank: MLXArray?) {
        (indexKeyCount, pooledIndexKeyCount, pooledScoreKeyCount,
         pooledScoreKeyBank?.dim(2) ?? 0, tightPooledScoreKeyBank())
    }

    var promptReplayArraysForTesting: [MLXArray?] {
        promptReplayArrays.map { $0.map { $0 * 1 } }
    }

    private func tightKeys() -> MLXArray? {
        keys.map { $0[0..., 0..., ..<offset, 0...] }
    }

    private func tightValues() -> MLXArray? {
        values.map { $0[0..., 0..., ..<offset, 0...] }
    }

    func beginMTPVerification(width: Int) {
        mtpVerificationStartOffset = offset
        mtpVerificationWidth = width
    }

    func hasCompleteMTPVerification(width: Int) -> Bool {
        mtpVerificationWidth == width
            && mtpVerificationStartOffset.map { offset == $0 + width } == true
    }

    func clearMTPVerification() {
        mtpVerificationStartOffset = nil
        mtpVerificationWidth = nil
    }

    func updateIndexKeys(
        _ newKeys: MLXArray,
        positionIDs: MLXArray?
    ) -> (keys: MLXArray, positionIDs: MLXArray?) {
        let previous = indexKeyCount
        let visibleKeys: MLXArray
        if usesCapacityStorage {
            let result = appendingRows3D(
                newKeys, to: indexKeys, count: indexKeyCount)
            indexKeys = result.storage
            indexKeyCount = result.count
            visibleKeys = result.visible
        } else {
            indexKeys = indexKeys.map {
                concatenated([$0, newKeys], axis: 1)
            } ?? newKeys
            indexKeyCount = indexKeys!.dim(1)
            visibleKeys = indexKeys!
        }
        if let positionIDs {
            hasOnlyImplicitIndexPositions = false
            if usesCapacityStorage {
                let result = appendingPositions(
                    positionIDs, to: indexPositionIDs, previous: previous)
                indexPositionIDs = result.storage
            } else {
                let axis = positionIDs.ndim - 1
                indexPositionIDs = indexPositionIDs.map {
                    concatenated([$0, positionIDs], axis: axis)
                } ?? positionIDs
            }
        } else if let existing = indexPositionIDs {
            // Once sparse QSA is active, retain a complete serial position
            // history for cache serialization and rollback. Before that
            // threshold no position array is needed for ordinary text.
            let start = previous
            let generated = tiled(
                MLX.arange(start, start + newKeys.dim(1), dtype: .int32)[
                    .newAxis, 0...],
                repetitions: [newKeys.dim(0), 1])
            if usesCapacityStorage {
                let result = appendingPositions(
                    generated, to: indexPositionIDs, previous: previous)
                indexPositionIDs = result.storage
            } else {
                indexPositionIDs = concatenated(
                    [existing, generated], axis: existing.ndim - 1)
            }
        }
        return (visibleKeys, tightPositionIDs())
    }

    /// Materialize the implicit zero-based text positions only when sparse
    /// QSA first needs them. Vision/M-RoPE requests supply and retain explicit
    /// positions from their first token instead.
    func ensureSequentialIndexPositionIDs(batchSize: Int) -> MLXArray {
        if let positions = tightPositionIDs() { return positions }
        let length = indexKeyCount
        let generated = tiled(
            MLX.arange(length, dtype: .int32)[.newAxis, 0...],
            repetitions: [batchSize, 1])
        indexPositionIDs = generated
        return generated
    }

    /// Return the normalized, RoPE-applied QSA block-key bank, truncating a
    /// speculative suffix if the raw cache has already rolled back. Keeping
    /// this derived state beside the raw index keys avoids rebuilding every
    /// historical block on each decode token.
    func pooledIndexKeys(completeBlockCount: Int) -> MLXArray? {
        guard let pooledIndexKeys else { return nil }
        guard pooledIndexKeyCount > completeBlockCount else {
            return pooledIndexKeys[0..., ..<pooledIndexKeyCount, 0...]
        }
        if completeBlockCount == 0 {
            self.pooledIndexKeys = nil
            pooledIndexKeyCount = 0
            pooledScoreKeyBank = nil
            pooledScoreKeyCount = 0
            return nil
        }
        pooledIndexKeyCount = completeBlockCount
        pooledScoreKeyCount = min(pooledScoreKeyCount, completeBlockCount)
        if !usesCapacityStorage {
            self.pooledIndexKeys = pooledIndexKeys[
                0..., ..<completeBlockCount, 0...]
            if let pooledScoreKeyBank {
                self.pooledScoreKeyBank = pooledScoreKeyBank[
                    0..., 0..., ..<pooledScoreKeyCount]
            }
        }
        return self.pooledIndexKeys![0..., ..<completeBlockCount, 0...]
    }

    func appendPooledIndexKeys(_ newKeys: MLXArray) -> MLXArray {
        if usesCapacityStorage {
            let result = appendingRows3D(
                newKeys, to: pooledIndexKeys, count: pooledIndexKeyCount, pooled: true)
            pooledIndexKeys = result.storage
            pooledIndexKeyCount = result.count
            return result.visible
        }
        pooledIndexKeys = pooledIndexKeys.map {
            concatenated([$0, newKeys], axis: 1)
        } ?? newKeys
        pooledIndexKeyCount = pooledIndexKeys!.dim(1)
        return pooledIndexKeys!
    }

    /// Return the score matmul's exact FP32 key operand, appending only columns
    /// for blocks completed since the previous call. This mirrors the
    /// incremental score-bank fallback in ddalcu/mlx-serve (MIT) and preserves
    /// AFM's existing score arithmetic and block choices.
    func qsaScoreKeyBank(completeBlockCount: Int) -> MLXArray? {
        guard completeBlockCount > 0,
              pooledIndexKeyCount >= completeBlockCount,
              let pooledIndexKeys
        else { return nil }

        if pooledScoreKeyCount > completeBlockCount {
            pooledScoreKeyCount = completeBlockCount
            if !usesCapacityStorage, let pooledScoreKeyBank {
                self.pooledScoreKeyBank = pooledScoreKeyBank[
                    0..., 0..., ..<completeBlockCount]
            }
        }
        if pooledScoreKeyCount < completeBlockCount {
            let newColumns = pooledIndexKeys[
                0..., pooledScoreKeyCount ..< completeBlockCount, 0...
            ].asType(.float32).swappedAxes(-1, -2)
            if usesCapacityStorage {
                let result = appendingColumns3D(
                    newColumns,
                    to: pooledScoreKeyBank,
                    count: pooledScoreKeyCount)
                pooledScoreKeyBank = result.storage
                pooledScoreKeyCount = result.count
                return result.visible
            }
            pooledScoreKeyBank = pooledScoreKeyBank.map {
                concatenated([$0, newColumns], axis: 2)
            } ?? newColumns
            pooledScoreKeyCount = completeBlockCount
        }
        return tightPooledScoreKeyBank()
    }

    fileprivate var indexStateForProfiling: [MLXArray] {
        [tightIndexKeys(), tightPositionIDs(), tightPooledIndexKeys(),
         tightPooledScoreKeyBank()]
            .compactMap { $0 }
    }

    /// Borrow an already-warm capacity bank. Never allocate/grow here: the
    /// ordinary path initializes history and handles growth/imported state.
    fileprivate func compiledQSAScoreBank(
        previousBlocks: Int, completeBlocks: Int, totalLength: Int, headDimension: Int
    ) -> MLXArray? {
        guard usesCapacityStorage, previousBlocks > 0,
              indexKeyCount == totalLength,
              pooledIndexKeyCount == previousBlocks,
              pooledScoreKeyCount == previousBlocks,
              let bank = pooledScoreKeyBank,
              bank.dtype == .float32, bank.ndim == 3,
              bank.dim(0) == 1, bank.dim(1) == headDimension,
              completeBlocks >= previousBlocks, completeBlocks <= bank.dim(2),
              // A last partial block also needs room in the fixed mask.
              totalLength <= bank.dim(2) * indexerCompressRatio
        else { return nil }
        return bank
    }

    fileprivate func commitCompiledQSA(
        pooledKeys newKeys: MLXArray, scoreBank: MLXArray, completeBlocks: Int
    ) {
        precondition(pooledIndexKeyCount + newKeys.dim(1) == completeBlocks)
        if newKeys.dim(1) > 0 { _ = appendPooledIndexKeys(newKeys) }
        pooledScoreKeyBank = scoreBank
        pooledScoreKeyCount = completeBlocks
    }

    func update(keys newKeys: MLXArray, values newValues: MLXArray)
        -> (MLXArray, MLXArray)
    {
        if usesCapacityStorage {
            let previous = offset
            let needed = previous + newKeys.dim(2)
            let currentCapacity = keys?.dim(2) ?? 0
            if keys == nil || needed > currentCapacity {
                let capacity = nextCapacity(
                    current: currentCapacity, needed: needed)
                let keyPadding = MLXArray.zeros(
                    [newKeys.dim(0), newKeys.dim(1), capacity - previous,
                     newKeys.dim(3)], dtype: newKeys.dtype)
                let valuePadding = MLXArray.zeros(
                    [newValues.dim(0), newValues.dim(1), capacity - previous,
                     newValues.dim(3)], dtype: newValues.dtype)
                keys = keys.map {
                    concatenated(
                        [$0[0..., 0..., ..<previous, 0...], keyPadding],
                        axis: 2)
                } ?? keyPadding
                values = values.map {
                    concatenated(
                        [$0[0..., 0..., ..<previous, 0...], valuePadding],
                        axis: 2)
                } ?? valuePadding
            }
            let updatedKeys = keys!
            let updatedValues = values!
            updatedKeys[0..., 0..., previous ..< needed, 0...] = newKeys
            updatedValues[0..., 0..., previous ..< needed, 0...] = newValues
            keys = updatedKeys
            values = updatedValues
            offset = needed
            return (
                updatedKeys[0..., 0..., ..<needed, 0...],
                updatedValues[0..., 0..., ..<needed, 0...])
        }
        keys = keys.map { concatenated([$0, newKeys], axis: 2) } ?? newKeys
        values = values.map { concatenated([$0, newValues], axis: 2) } ?? newValues
        offset += newKeys.dim(2)
        return (keys!, values!)
    }

    var state: [MLXArray] {
        get {
            [tightKeys(), tightValues(), tightIndexKeys(), tightPositionIDs(),
             tightPooledIndexKeys()].compactMap { $0 }
        }
        set {
            precondition((2 ... 5).contains(newValue.count))
            keys = newValue[0]
            values = newValue[1]
            indexKeys = newValue.count >= 3 ? newValue[2] : nil
            indexPositionIDs = newValue.count >= 4 ? newValue[3] : nil
            hasOnlyImplicitIndexPositions = indexPositionIDs == nil
            pooledIndexKeys = newValue.count == 5 ? newValue[4] : nil
            offset = newValue[0].dim(2)
            indexKeyCount = indexKeys?.dim(1) ?? 0
            pooledIndexKeyCount = pooledIndexKeys?.dim(1) ?? 0
            pooledScoreKeyBank = nil
            pooledScoreKeyCount = 0
        }
    }

    var metaState: [String] {
        get {
            [Self.metadataVersion, hasOnlyImplicitIndexPositions ? "implicit" : "explicit"]
        }
        set {
            // Older tensor-only snapshots do not establish position provenance.
            // Preserve the conservative inference made by the state setter.
            guard !newValue.isEmpty else { return }
            precondition(newValue.count == 2 && newValue[0] == Self.metadataVersion
                && (newValue[1] == "implicit" || newValue[1] == "explicit"))
            // Materializing ordinary text positions for sparse QSA must not
            // turn a radix restore into an explicit-position/vision execution
            // path. Only model-owned metadata may reestablish this provenance.
            hasOnlyImplicitIndexPositions = newValue[1] == "implicit"
        }
    }

    /// Prompt replay preserves optional-field positions, unlike the compact
    /// public state representation. In particular, a pooled bank is not a
    /// position-ID array when an earlier optional field is absent.
    fileprivate var promptReplayArrays: [MLXArray?] {
        get {
            [tightKeys(), tightValues(), tightIndexKeys(), tightPositionIDs(),
             tightPooledIndexKeys(), tightPooledScoreKeyBank()]
        }
        set {
            precondition(newValue.count == 5 || newValue.count == 6)
            keys = newValue[0]
            values = newValue[1]
            indexKeys = newValue[2]
            indexPositionIDs = newValue[3]
            hasOnlyImplicitIndexPositions = indexPositionIDs == nil
            pooledIndexKeys = newValue[4]
            pooledScoreKeyBank = newValue.count == 6 ? newValue[5] : nil
            offset = keys?.dim(2) ?? 0
            indexKeyCount = indexKeys?.dim(1) ?? 0
            pooledIndexKeyCount = pooledIndexKeys?.dim(1) ?? 0
            pooledScoreKeyCount = pooledScoreKeyBank?.dim(2) ?? 0
            clearMTPVerification()
        }
    }

    /// Only complete model-owned snapshots carry this provenance. Opaque
    /// tensor imports retain the conservative inference in the setter above:
    /// an explicit position array must never be assumed to be ordinary text.
    fileprivate func restorePromptReplayArrays(
        _ arrays: [MLXArray?], hasOnlyImplicitIndexPositions: Bool
    ) {
        promptReplayArrays = arrays
        self.hasOnlyImplicitIndexPositions = hasOnlyImplicitIndexPositions
        // Snapshots deliberately contain only visible columns. Doubling that
        // tight length at the next append creates a compiled signature for
        // almost every restored prompt length (e.g. 532 -> 1064). Reuse the
        // ordinary initial-capacity buckets for the derived score operand.
        // Do this AFTER the setter: padded capacity is not a logical frontier.
        // Primary state, snapshot bytes and cold allocation policy are intact.
        guard usesCapacityStorage, hasOnlyImplicitIndexPositions,
              Qwen4ExpQSAIndexer.normalizesRestoredCompiledScoreCapacity,
              let bank = pooledScoreKeyBank,
              bank.dtype == .float32, bank.ndim == 3,
              bank.dim(0) == 1, bank.dim(2) > 0
        else { return }
        let capacity = nextCapacity(current: 0, needed: bank.dim(2))
        if capacity > bank.dim(2) {
            let padding = MLXArray.zeros(
                [bank.dim(0), bank.dim(1), capacity - bank.dim(2)], dtype: bank.dtype)
            pooledScoreKeyBank = concatenated([bank, padding], axis: 2)
        }
    }

    var isTrimmable: Bool { true }

    @discardableResult
    func trim(_ n: Int) -> Int {
        let amount = min(offset, n)
        offset -= amount
        indexKeyCount = min(indexKeyCount, offset)
        if !usesCapacityStorage {
            if let keys { self.keys = keys[.ellipsis, ..<offset, 0...] }
            if let values { self.values = values[.ellipsis, ..<offset, 0...] }
            if let indexKeys {
                self.indexKeys = indexKeys[0..., ..<indexKeyCount, 0...]
            }
            if let positions = indexPositionIDs {
                indexPositionIDs = positions.ndim == 2
                    ? positions[0..., ..<indexKeyCount]
                    : positions[0..., 0..., ..<indexKeyCount]
            }
        }
        let pooledCount = offset / indexerCompressRatio
        if pooledCount == 0 {
            pooledIndexKeys = nil
            pooledIndexKeyCount = 0
            pooledScoreKeyBank = nil
            pooledScoreKeyCount = 0
        } else if pooledIndexKeyCount > pooledCount {
            pooledIndexKeyCount = pooledCount
            pooledScoreKeyCount = min(pooledScoreKeyCount, pooledCount)
            if !usesCapacityStorage, let pooledIndexKeys {
                self.pooledIndexKeys = pooledIndexKeys[
                    0..., ..<pooledCount, 0...]
                if let pooledScoreKeyBank {
                    self.pooledScoreKeyBank = pooledScoreKeyBank[
                        0..., 0..., ..<pooledScoreKeyCount]
                }
            }
        }
        return amount
    }

    func truncateToOffset() {
        keys = tightKeys()
        values = tightValues()
        indexKeys = tightIndexKeys()
        indexPositionIDs = tightPositionIDs()
        pooledIndexKeys = tightPooledIndexKeys()
        pooledScoreKeyBank = tightPooledScoreKeyBank()
    }

    func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    func innerState() -> [MLXArray] {
        state
    }

    func mergedUniformBatch(_ caches: [KVCache]) -> KVCache {
        let typed = caches.map {
            guard let cache = $0 as? Qwen4ExpAttentionCache else {
                preconditionFailure("Qwen attention cache batch type mismatch")
            }
            return cache
        }
        precondition(!typed.isEmpty)
        precondition(typed.allSatisfy { $0.offset == typed[0].offset })
        let states = typed.map(\.state)
        precondition(states.allSatisfy { $0.count == states[0].count })

        let merged = Qwen4ExpAttentionCache(
            indexerCompressRatio: indexerCompressRatio,
            usesCapacityStorage: usesCapacityStorage)
        merged.state = states[0].indices.map { stateIndex in
            concatenated(states.map { $0[stateIndex] }, axis: 0)
        }
        return merged
    }

    func extendUniformBatch(with cache: KVCache) {
        guard let cache = cache as? Qwen4ExpAttentionCache else {
            preconditionFailure("Qwen attention cache batch type mismatch")
        }
        precondition(offset == cache.offset)
        let existingState = state
        let newState = cache.state
        precondition(existingState.count == newState.count)
        state = zip(existingState, newState).map {
            concatenated([$0.0, $0.1], axis: 0)
        }
        clearMTPVerification()
    }

    func filterUniformBatch(_ indices: [Int]) {
        let indexArray = MLXArray(indices.map(Int32.init))
        state = state.map { $0[indexArray] }
        clearMTPVerification()
    }

    /// Preserve sparse optional fields AND verification metadata when splitting
    /// a genuine target batch. The ordinary compact state API is insufficient.
    fileprivate func adoptVerificationRow(from batch: Qwen4ExpAttentionCache, row: Int) {
        let range = row..<(row + 1)
        promptReplayArrays = batch.promptReplayArrays.map { $0.map { $0[range] } }
        mtpVerificationStartOffset = batch.mtpVerificationStartOffset
        mtpVerificationWidth = batch.mtpVerificationWidth
    }
}

/// Per-layer recurrent cache metadata used to commit a partially accepted
/// MTP verification window without replaying the complete transformer.
///
/// The arrays are lazy, zero-copy references to the pre-verification state
/// and already-computed projection inputs. A rejected suffix therefore only
/// reruns the small Gated Delta state transition and PLE rolling buffers.
final class Qwen4ExpLayerCache: ArraysCache, UniformBatchKVCache, MTPCacheRestoreObserver {
    /// A single ordinary-prefill boundary owned by this request. This is not
    /// a verification journal: enabling it must not select verifier arithmetic.
    fileprivate final class PrefillCapture {
        let keep: Int
        var arrays: [MLXArray?] = Array(repeating: nil, count: 4)
        init(keep: Int) { self.keep = keep }
    }

    fileprivate var prefillCapture: PrefillCapture?
    struct GatedDeltaRollback {
        let convolutionState: MLXArray
        let recurrentState: MLXArray
        let projectedQKV: MLXArray
        let queries: MLXArray
        let keys: MLXArray
        let values: MLXArray
        let projectedA: MLXArray
        let projectedB: MLXArray
        let explicitGating: Bool
        var gate: MLXArray? = nil
        var beta: MLXArray? = nil
        var recurrentHistory: MLXArray? = nil
    }

    struct PLERollback {
        let convolutionState: MLXArray
        let tokenHistory: MLXArray
        let convolutionInputs: MLXArray
        let inputIDs: MLXArray
    }

    var gatedDeltaRollback: GatedDeltaRollback?
    var pleRollback: PLERollback?
    /// CPU mirror for the tiny rolling PLE token history. Keeping this beside
    /// the request-owned cache avoids `MLXArray.asArray()` synchronizing the
    /// whole device stream once per decode token.
    var hostNGramHistory: [Int64]?
    private(set) var mtpVerificationWidth: Int?

    init() {
        super.init(size: 4)
    }

    func didRestoreMTPCacheSnapshot() {
        // The generic snapshot restores tensor history. The CPU mirror and
        // speculative journals still describe the rejected history. Invalidate
        // them before re-forwarding; ordinary per-token updates never enter here.
        hostNGramHistory = nil
        clearMTPRollback()
    }

    func beginMTPVerification(width: Int) {
        clearMTPRollback()
        mtpVerificationWidth = width
    }

    func clearMTPRollback() {
        gatedDeltaRollback = nil
        pleRollback = nil
        mtpVerificationWidth = nil
    }

    func mergedUniformBatch(_ caches: [KVCache]) -> KVCache {
        let typed = caches.map {
            guard let cache = $0 as? Qwen4ExpLayerCache else {
                preconditionFailure("Qwen recurrent cache batch type mismatch")
            }
            return cache
        }
        precondition(!typed.isEmpty)
        let states = typed.map(\.state)
        precondition(states.allSatisfy { $0.count == states[0].count })

        let merged = Qwen4ExpLayerCache()
        merged.state = states[0].indices.map { stateIndex in
            concatenated(states.map { $0[stateIndex] }, axis: 0)
        }
        return merged
    }

    func extendUniformBatch(with cache: KVCache) {
        guard let cache = cache as? Qwen4ExpLayerCache else {
            preconditionFailure("Qwen recurrent cache batch type mismatch")
        }
        let existingState = state
        let newState = cache.state
        precondition(existingState.count == newState.count)
        state = zip(existingState, newState).map {
            concatenated([$0.0, $0.1], axis: 0)
        }
        hostNGramHistory = nil
        clearMTPRollback()
    }

    func filterUniformBatch(_ indices: [Int]) {
        let indexArray = MLXArray(indices.map(Int32.init))
        state = state.map { $0[indexArray] }
        hostNGramHistory = nil
        clearMTPRollback()
    }

    fileprivate func adoptVerificationRow(from batch: Qwen4ExpLayerCache, row: Int, batchSize: Int) {
        func slice(_ array: MLXArray) -> MLXArray { array[row..<(row + 1)] }
        for index in 0..<4 { self[index] = batch[index].map(slice) }
        offset = batch.offset
        mtpVerificationWidth = batch.mtpVerificationWidth
        if let history = batch.hostNGramHistory {
            precondition(history.count.isMultiple(of: batchSize))
            let width = history.count / batchSize
            hostNGramHistory = Array(history[(row * width)..<((row + 1) * width)])
        } else {
            hostNGramHistory = nil
        }
        gatedDeltaRollback = batch.gatedDeltaRollback.map { value in
            GatedDeltaRollback(
                convolutionState: slice(value.convolutionState),
                recurrentState: slice(value.recurrentState),
                projectedQKV: slice(value.projectedQKV),
                queries: slice(value.queries), keys: slice(value.keys), values: slice(value.values),
                projectedA: slice(value.projectedA), projectedB: slice(value.projectedB),
                explicitGating: value.explicitGating,
                gate: value.gate.map(slice), beta: value.beta.map(slice),
                // State history uses [time, batch, ...], unlike other fields.
                recurrentHistory: value.recurrentHistory.map { $0[0..., row..<(row + 1)] })
        }
        pleRollback = batch.pleRollback.map { value in
            PLERollback(convolutionState: slice(value.convolutionState),
                tokenHistory: slice(value.tokenHistory),
                convolutionInputs: slice(value.convolutionInputs), inputIDs: slice(value.inputIDs))
        }
    }
}

func qwen4ExpTargetVerifyAttention(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    prefixLength: Int,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    chunkSize requestedChunkSize: Int = VerifyWidthLinear.exactAttentionChunkSize,
    coDispatchIndependentRows: Bool = Qwen4ExpVerificationAttention.enabled,
    contiguousFeatures: Bool = false
) -> MLXArray {
    let width = queries.dim(2)
    precondition(width > 1)

    // Co-dispatch only the singleton policy. Chunk-2 has its own reduction
    // geometry and must not silently select this independent-row experiment.
    if coDispatchIndependentRows, requestedChunkSize == 1,
       case .array(let explicitMask) = mask,
       let output = Qwen4ExpVerificationAttention.call(
           queries: queries, keys: keys, values: values,
           prefixLength: prefixLength, scale: scale, mask: explicitMask,
           contiguousFeatures: contiguousFeatures)
    {
        return output
    }

    func rowMask(_ row: Int, end: Int, visibleLength: Int)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        let array: MLXArray?
        switch mask {
        case .array(let value):
            array = value
        case .arrays(let values):
            array = values.first
        case .none, .causal:
            array = nil
        }
        guard let array else { return .none }
        switch array.ndim {
        case 4:
            return .array(array[0..., 0..., row ..< end, ..<visibleLength])
        case 3:
            return .array(array[0..., row ..< end, ..<visibleLength])
        case 2:
            return .array(array[row ..< end, ..<visibleLength])
        default:
            return .array(array)
        }
    }

    let hasExplicitMask: Bool
    switch mask {
    case .array, .arrays:
        hasExplicitMask = true
    case .none, .causal:
        hasExplicitMask = false
    }
    // mlx-serve's MIT-licensed splitMaskedSdpa256 keeps qL * GQA <= 32
    // to stay on MLX's vector kernel. Preserve each row's explicit mask;
    // replacing it with a causal mask would silently discard QSA selection.
    let gqa = max(1, queries.dim(1) / keys.dim(1))
    let maskedLimit = max(1, 32 / gqa)
    let chunkSize = max(1, min(2, requestedChunkSize, hasExplicitMask ? maskedLimit : 2))
    var outputs = [MLXArray]()
    var row = 0
    while row < width {
        let end = min(width, row + chunkSize)
        let visibleLength = prefixLength + end
        let chunkMask: MLXFast.ScaledDotProductAttentionMaskMode = hasExplicitMask
            ? rowMask(row, end: end, visibleLength: visibleLength)
            : (end - row > 1 ? .causal : .none)
        outputs.append(MLXFast.scaledDotProductAttention(
            queries: queries[0..., 0..., row ..< end, 0...],
            keys: keys[0..., 0..., ..<visibleLength, 0...],
            values: values[0..., 0..., ..<visibleLength, 0...],
            scale: scale,
            mask: chunkMask))
        row = end
    }
    return concatenated(outputs, axis: 2)
}

enum Qwen4ExpQSASelection {
    case mask(MLXArray)
    case blocks(MLXArray)
    case decodeScores(MLXArray)
}

/// Opt-in synchronization profiler for the full-attention graph. This is
/// intentionally separate from the whole-forward profiler so an attention
/// regression can be attributed to projection, QK preparation, cache/SDPA,
/// or the gated output tail. It has no normal-path effect.
private final class Qwen4ExpAttentionProfiler {
    static func make(sequenceLength: Int) -> Qwen4ExpAttentionProfiler? {
        guard sequenceLength == 1,
              QwenDecodeDiagnostics.attention
        else { return nil }
        _ = Stream.gpu.commandBufferProfileSinceReport()
        return Qwen4ExpAttentionProfiler()
    }

    func lap(_ arrays: [MLXArray], stage: String) {
        guard !arrays.isEmpty else { return }
        eval(arrays)
        let profile = Stream.gpu.commandBufferProfileSinceReport()
        print(
            "[qwen4-attn-prof] \(stage) buffers=\(profile.buffers) "
                + "ops=\(profile.operations) bytes=\(profile.bytes)")
    }
}

/// Host-only decode profiler for the Swift graph-construction path. Unlike
/// `Qwen4ExpAttentionProfiler`, this never evaluates arrays or synchronizes the
/// GPU; it only attributes CPU time spent constructing each lazy subgraph.
private final class Qwen4ExpAttentionHostProfiler {
    private enum Stage: Int, CaseIterable {
        case indexer
        case projections
        case attention
        case output

        var label: String {
            switch self {
            case .indexer: "indexer"
            case .projections: "projections"
            case .attention: "attention"
            case .output: "output"
            }
        }
    }

    private static let reportInterval = 384
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var totals = Array(
        repeating: UInt64(0), count: Stage.allCases.count)

    private var mark = DispatchTime.now().uptimeNanoseconds

    static func make(sequenceLength: Int) -> Qwen4ExpAttentionHostProfiler? {
        guard sequenceLength == 1,
              QwenDecodeDiagnostics.attentionHost
        else { return nil }
        return Qwen4ExpAttentionHostProfiler()
    }

    private func lap(_ stage: Stage) {
        let now = DispatchTime.now().uptimeNanoseconds
        let elapsed = now - mark
        mark = now
        Self.lock.withLock {
            Self.totals[stage.rawValue] += elapsed
        }
    }

    func indexer() { lap(.indexer) }
    func projections() { lap(.projections) }
    func attention() { lap(.attention) }

    func finish() {
        lap(.output)
        Self.lock.withLock {
            Self.calls += 1
            guard Self.calls.isMultiple(of: Self.reportInterval) else { return }
            let divisor = Double(Self.reportInterval) * 1_000_000
            let fields = Stage.allCases.map {
                "\($0.label) "
                    + String(format: "%.3f", Double(Self.totals[$0.rawValue]) / divisor)
            }.joined(separator: " ")
            print("[qwen4-attn-host-prof] avg-ms/call \(fields)")
            Self.totals = Array(repeating: 0, count: Stage.allCases.count)
        }
    }
}

private enum Qwen4ExpPerformanceControls {
    /// Ordinary text positions are implicit in the cache offset until sparse
    /// QSA engages. This mirrors ddalcu/mlx-serve's MIT-licensed qwen4_exp
    /// path, which appends raw index keys and returns at the dense-budget gate
    /// without constructing a QSA position history. Keep this opt-in while its
    /// performance and cache behavior are qualified against the legacy path.
    static let deferDenseQSAPositionHistory =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_DEFER_DENSE_QSA_POSITIONS"
        ] != "0"

}

/// Decode-width QSA block scoring for Qwen3.8 Flash Next.
///
/// The score definition follows ddalcu/mlx-serve's MIT-licensed qwen4_exp
/// implementation: for each pooled block key, compute one FP32 dot product per
/// indexer head, apply ReLU to each head score, then sum the heads. Keeping this
/// in one bounded dispatch avoids constructing the broadcast
/// `[B, heads, blocks, headDimension]` intermediate on every generated token.
enum Qwen4ExpQSADecodeScores {
    private static let supportedHeads = 4
    private static let supportedHeadDimension = 128

    static let enabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_QSA_DECODE_SCORE_FUSION"
        ] != "0"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_decode_scores",
        inputNames: ["queries", "block_keys"],
        outputNames: ["scores"],
        source: """
            constexpr int dimension = 128;

            const int block = int(threadgroup_position_in_grid.x);
            const int batch = int(threadgroup_position_in_grid.y);
            const ushort lane = ushort(thread_index_in_simdgroup);

            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            for (int column = int(lane); column < dimension; column += 32) {
                const float key = float(block_keys[
                    (long)batch * block_keys_strides[0]
                    + (long)block * block_keys_strides[1]
                    + (long)column * block_keys_strides[2]]);
                const long queryBase = (long)batch * queries_strides[0]
                    + (long)column * queries_strides[3];
                accum0 += float(queries[
                    queryBase + 0L * queries_strides[1]]) * key;
                accum1 += float(queries[
                    queryBase + 1L * queries_strides[1]]) * key;
                accum2 += float(queries[
                    queryBase + 2L * queries_strides[1]]) * key;
                accum3 += float(queries[
                    queryBase + 3L * queries_strides[1]]) * key;
            }

            accum0 = metal::simd_sum(accum0);
            accum1 = metal::simd_sum(accum1);
            accum2 = metal::simd_sum(accum2);
            accum3 = metal::simd_sum(accum3);
            if (lane == 0) {
                scores[(long)batch * block_keys_shape[1] + (long)block]
                    = metal::max(accum0, 0.0f)
                    + metal::max(accum1, 0.0f)
                    + metal::max(accum2, 0.0f)
                    + metal::max(accum3, 0.0f);
            }
        """,
        ensureRowContiguous: false)

    static func call(
        queries: MLXArray,
        blockKeys: MLXArray
    ) -> MLXArray? {
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              queries.ndim == 4,
              blockKeys.ndim == 3,
              queries.dtype == .bfloat16,
              blockKeys.dtype == .bfloat16,
              queries.dim(0) == blockKeys.dim(0),
              queries.dim(1) == supportedHeads,
              queries.dim(2) == 1,
              queries.dim(3) == supportedHeadDimension,
              blockKeys.dim(2) == supportedHeadDimension,
              blockKeys.dim(1) > 0
        else { return nil }

        let batch = queries.dim(0)
        let blocks = blockKeys.dim(1)
        return kernel(
            [queries, blockKeys],
            template: [("T", DType.bfloat16)],
            grid: (blocks * 32, batch, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, blocks]],
            outputDTypes: [.float32],
            cacheConfiguration: true)[0]
    }
}

/// Select QSA blocks and materialize the one-token visibility mask directly
/// from the decode score row. This preserves the reference's lower-index tie
/// preference and incomplete-tail semantics while avoiding both MLX's generic
/// arg-partition graph and the K-by-token equality tensor on every token.
///
/// The rank kernel is intentionally limited to decode: each thread owns one
/// compressed block, ranks that block against the score row, and writes its
/// four token-mask entries. This is bounded work for the Qwen Next decode
/// envelope and leaves the scalable row-batched prefill selector unchanged.
enum Qwen4ExpQSADecodeMask {
    static let enabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_QSA_DECODE_MASK_FUSION"
        ] != "0"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_decode_mask",
        inputNames: ["scores", "limits"],
        outputNames: ["mask"],
        source: """
            const uint block = thread_position_in_grid.x;
            const uint batch = thread_position_in_grid.y;
            const int visible_count = limits[0];
            const int key_length = limits[1];
            const int ratio = limits[2];
            const int top_k = limits[3];
            const int visible_blocks = limits[4];
            const int total_blocks = (key_length + ratio - 1) / ratio;
            if (block >= uint(total_blocks)) return;

            bool picked = false;
            if (int(block) < visible_blocks) {
                const long score_base = (long)batch * scores_strides[0];
                const float current = float(scores[
                    score_base + (long)block * scores_strides[1]
                ]) - float(block) * 1.0e-7f;
                int higher = 0;
                for (int index = 0; index < visible_blocks; ++index) {
                    const float candidate = float(scores[
                        score_base + (long)index * scores_strides[1]
                    ]) - float(index) * 1.0e-7f;
                    higher += candidate > current
                        || (candidate == current && index < int(block));
                }
                picked = higher < top_k;
            }

            const int tail_start = (visible_count / ratio) * ratio;
            for (int offset = 0; offset < ratio; ++offset) {
                const int token = int(block) * ratio + offset;
                if (token >= key_length) break;
                const bool in_tail = token >= tail_start
                    && token < visible_count;
                mask[(long)batch * key_length + (long)token]
                    = picked || in_tail;
            }
        """,
        ensureRowContiguous: false)

    static func call(
        scores: MLXArray,
        visibleCount: Int,
        keyLength: Int,
        compressionRatio: Int,
        blockTopK: Int
    ) -> MLXArray? {
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              scores.ndim == 2,
              scores.dtype == .float32,
              scores.dim(0) > 0,
              scores.dim(1) > blockTopK,
              visibleCount > 0,
              keyLength >= visibleCount,
              compressionRatio > 0,
              blockTopK > 0
        else { return nil }

        let batch = scores.dim(0)
        let visibleBlocks = scores.dim(1)
        let limits = MLXArray([
            Int32(visibleCount), Int32(keyLength), Int32(compressionRatio),
            Int32(blockTopK), Int32(visibleBlocks),
        ])
        let threadCount = 256
        let totalBlocks = (keyLength + compressionRatio - 1) / compressionRatio
        let gridWidth = ((totalBlocks + threadCount - 1) / threadCount) * threadCount
        return kernel(
            [scores, limits],
            grid: (gridWidth, batch, 1),
            threadGroup: (threadCount, 1, 1),
            outputShapes: [[batch, 1, 1, keyLength]],
            outputDTypes: [.bool],
            cacheConfiguration: true)[0]
    }
}

/// Select the decode-width QSA block set in one bounded GPU dispatch.
///
/// The generic MLX `argPartition` followed by `sorted` expands into dozens of
/// command-buffer operations for every full-attention layer and generated
/// token.  At the short block rows used by Qwen3.8 Flash Next decode, ranking
/// one block per thread is both cheaper and exact.  The first pass applies the
/// same score/index tie break as the reference selector; the second pass emits
/// selected block IDs in ascending cache order, preserving sparse-attention
/// accumulation order and numerical behavior.
enum Qwen4ExpQSADecodeBlocks {
    private static let maximumVisibleBlocks = 256

    static let enabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_QSA_DECODE_BLOCK_FUSION"
        ] == "1"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_decode_blocks",
        inputNames: ["scores"],
        outputNames: ["blocks"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint batch = threadgroup_position_in_grid.y;
            const int visible_blocks = scores_shape[1];
            threadgroup float ranked_scores[256];
            threadgroup int ranked_ids[256];
            threadgroup int selected_ids[256];

            float score = -3.0e38f;
            int block_id = 0x7fffffff;
            if (tid < uint(visible_blocks)) {
                const long score_base = (long)batch * scores_strides[0];
                score = float(scores[
                    score_base + (long)tid * scores_strides[1]
                ]) - float(tid) * 1.0e-7f;
                block_id = int(tid);
            }
            ranked_scores[tid] = score;
            ranked_ids[tid] = block_id;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Ascending bitonic order by score, with the lower block ID ranked
            // higher for exact ties. The selected score suffix is therefore
            // identical to the reference top-k rule.
            for (uint span = 2; span <= 256; span <<= 1) {
                for (uint stride = span >> 1; stride > 0; stride >>= 1) {
                    const uint partner = tid ^ stride;
                    if (partner > tid) {
                        const float left_score = ranked_scores[tid];
                        const float right_score = ranked_scores[partner];
                        const int left_id = ranked_ids[tid];
                        const int right_id = ranked_ids[partner];
                        const bool left_higher = left_score > right_score
                            || (left_score == right_score && left_id < right_id);
                        const bool right_higher = right_score > left_score
                            || (right_score == left_score && right_id < left_id);
                        const bool ascending = (tid & span) == 0;
                        const bool swap = ascending ? left_higher : right_higher;
                        if (swap) {
                            ranked_scores[tid] = right_score;
                            ranked_scores[partner] = left_score;
                            ranked_ids[tid] = right_id;
                            ranked_ids[partner] = left_id;
                        }
                    }
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            selected_ids[tid] = tid < TOP_K
                ? ranked_ids[256 - TOP_K + tid]
                : 0x7fffffff;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Sparse attention consumes blocks in cache order, so sort only
            // the selected IDs ascending before publishing them.
            for (uint span = 2; span <= 256; span <<= 1) {
                for (uint stride = span >> 1; stride > 0; stride >>= 1) {
                    const uint partner = tid ^ stride;
                    if (partner > tid) {
                        const int left = selected_ids[tid];
                        const int right = selected_ids[partner];
                        const bool ascending = (tid & span) == 0;
                        const bool swap = ascending ? left > right : right > left;
                        if (swap) {
                            selected_ids[tid] = right;
                            selected_ids[partner] = left;
                        }
                    }
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (tid < TOP_K) {
                blocks[(long)batch * TOP_K + (long)tid]
                    = selected_ids[tid];
            }
        """,
        ensureRowContiguous: false)

    static func call(
        scores: MLXArray,
        blockTopK: Int,
        forceEnabledForTesting: Bool = false
    ) -> MLXArray? {
        guard (enabled || forceEnabledForTesting),
              Device.defaultDevice().deviceType == .gpu,
              scores.ndim == 2,
              scores.dtype == .float32,
              scores.dim(0) > 0,
              scores.dim(1) > blockTopK,
              scores.dim(1) <= maximumVisibleBlocks,
              blockTopK > 0
        else { return nil }

        let batch = scores.dim(0)
        return kernel(
            [scores],
            template: [("TOP_K", blockTopK)],
            grid: (maximumVisibleBlocks, batch, 1),
            threadGroup: (maximumVisibleBlocks, 1, 1),
            outputShapes: [[batch, 1, blockTopK]],
            outputDTypes: [.int32],
            cacheConfiguration: true)[0]
    }
}

final class Qwen4ExpQSAIndexer: Module {
    private static let compileDecode =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_COMPILE_QSA_INDEXER"
        ] != "0"
            && HardwareInfo.isModelOwnedCompiledDecodeSupported

    /// The index query is irrelevant while every historical block fits inside
    /// the dense-attention budget. Defer its norm and RoPE until sparse QSA is
    /// actually needed. This follows the early budget gate in ddalcu/mlx-serve
    /// (MIT); `0` is retained solely as a same-binary performance control.
    private static let deferQueryPreparationUntilSparse =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_DEFER_DENSE_QSA_QUERY"
        ] != "0"
    // Keep the FP32 matmul, then read each of the four score planes once.
    // Reuse the precomputed tie-break vector to preserve rounding at ties.
    private static let fusePrefillScores =
        ProcessInfo.processInfo.environment["AFM_QWEN4_FUSED_SCORES"] == "1"
    private static let foldScores = MLXFast.metalKernel(
        name: "afm_qwen4_fold_scores",
        inputNames: ["raw", "bias"], outputNames: ["scores"],
        source: """
            const uint pos = thread_position_in_grid.x;
            const uint columns = raw_shape[3];
            const uint plane = raw_shape[2] * columns;
            float sum = max(raw[pos], 0.0f);
            sum += max(raw[pos + plane], 0.0f);
            sum += max(raw[pos + 2 * plane], 0.0f);
            sum += max(raw[pos + 3 * plane], 0.0f);
            scores[pos] = sum - bias[pos % columns];
            """)

    static func foldedScores(_ raw: MLXArray, bias: MLXArray) -> MLXArray {
        let rows = raw.dim(2), columns = raw.dim(3)
        precondition(raw.shape == [1, 4, rows, columns] && raw.dtype == .float32)
        precondition(bias.shape == [1, 1, columns] && bias.dtype == .float32)
        return foldScores([raw, bias], grid: (rows * columns, 1, 1),
                          threadGroup: (256, 1, 1), outputShapes: [[1, rows, columns]],
                          outputDTypes: [.float32], cacheConfiguration: true)[0]
    }

    private static let scoreSheetBudgetBytes = 256 * 1_024 * 1_024
    private static let scoreBytes = MemoryLayout<Float>.size
    private static let minimumScoreRows = 16
    private static let tieBreakScale: Float = 1e-7
    private static let profileQSA =
        ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_QSA"] == "1"
    private static let compileVerificationPreparation =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_COMPILED_QSA_PREPARATION"] == "1"
    private static let compileVerificationPipeline =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_COMPILED_QSA_PIPELINE"] == "1"
    fileprivate static var normalizesRestoredCompiledScoreCapacity: Bool {
        compileVerificationPipeline && compileDecode && Qwen4ExpQSAVerifyRadixSelection.enabled
    }
    private static let reportCompiledPipelineTrace =
        ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"

    /// Internal A/B control. Never capture request-owned index or score banks
    /// inside a compiled closure; only the current rows and positions enter it.
    var compiledVerificationPreparationForTesting: Bool?
    var compiledVerificationPipelineForTesting: Bool?
    private(set) var compiledVerificationPipelineCalls = 0
    private(set) var compiledVerificationPipelineTraces = 0

    private let useDecodeByteDigits: Bool
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int
    let rope: Qwen4ExpMultimodalRoPE
    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpZeroCenteredRMSNorm

    /// The decode-width index projection and split are stateless. Capturing
    /// them once removes repeated Swift graph construction from every QSA
    /// layer while leaving the request-owned index cache explicit.
    private lazy var compiledProjectionDecode:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let hidden = arguments[0]
                let qk = qwen4ExpVerificationLinear(
                    self.indexQKProj, hidden, verificationPolicy: nil,
                    role: .indexer)
                let splitPoint = self.heads * self.headDim
                let parts = MLX.split(qk, indices: [splitPoint], axis: -1)
                let currentKeys = parts[1]
                    .reshaped(
                        hidden.dim(0), hidden.dim(1),
                        self.kvHeads, self.headDim)
                    .mean(axis: 2)
                return [parts[0], currentKeys]
            }
        }
        return compile(shapeless: false, body)
    }()

    /// Query normalization and RoPE are needed only after the QSA budget is
    /// exceeded. Keeping this as a second closure preserves the reference
    /// engine's early dense-budget gate instead of paying sparse-query work at
    /// short contexts.
    private lazy var compiledQueryDecode:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.prepareQueries(
                    arguments[0], batch: arguments[0].dim(0), length: arguments[0].dim(1),
                    positionIDs: arguments[1])]
            }
        }
        return compile(shapeless: false, body)
    }()

    private lazy var compiledBlockPreparation:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.prepareBlockKeys(arguments[0], positionIDs: arguments[1])]
            }
        }
        return compile(shapeless: false, body)
    }()

    /// All request-owned tensors enter and leave explicitly. Only model
    /// parameters/geometry are captured; valid context length is a runtime
    /// scalar, never a captured specialization key. First use and capacity
    /// growth retain the ordinary path. This is a default-off experiment.
    private lazy var compiledSparsePipeline: @Sendable ([MLXArray]) -> [MLXArray] = {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] a in
            self.compiledVerificationPipelineTraces += 1
            let width = a[0].dim(1), capacity = a[2].dim(2)
            if Self.reportCompiledPipelineTrace {
                print("[QwenCombinedQSA] trace width=\(width) capacity=\(capacity) added=\(a[1].dim(1) / self.compressRatio)")
            }
            let query = self.prepareQueries(a[0], batch: 1, length: width, positionIDs: a[3])
            let added = a[1].dim(1) / self.compressRatio
            let newKeys: MLXArray
            let bank: MLXArray
            if added > 0 {
                newKeys = self.prepareBlockKeys(a[1], positionIDs: a[4])
                let columns = broadcast(a[5].reshaped(1, 1, added), to: [1, self.headDim, added])
                bank = putAlong(a[2], columns,
                    values: newKeys.asType(.float32).swappedAxes(-1, -2), axis: -1)
            } else {
                newKeys = MLXArray.zeros([1, 0, self.headDim], dtype: a[1].dtype)
                bank = a[2]
            }
            let scores = maximum(matmul(query.asType(.float32), bank), MLXArray(0)).sum(axis: 1)
            let blockIDs = MLX.arange(capacity, dtype: .int32)
            let biased = scores - blockIDs.asType(.float32) * Self.tieBreakScale
            // Shapes and eligibility are checked before entering this graph.
            let selected = Qwen4ExpQSAVerifyRadixSelection.callWithRuntimeBounds(
                scores: biased, visibleBlockCounts: a[6], topK: self.blockTopK)!
            let valid = selected .< capacity
            let safe = MLX.where(valid, selected, MLXArray(Int32(capacity)))
            var blockMask = MLXArray.zeros([1, width, capacity + 1], dtype: .bool)
            blockMask = putAlong(blockMask, safe, values: MLXArray(true), axis: -1)
            let tokens = repeated(blockMask[.ellipsis, ..<capacity], count: self.compressRatio, axis: -1)
            let ends = a[7] - width + MLX.arange(1, width + 1, dtype: .int32)
            let rowEnds = ends.reshaped(1, width, 1)
            let tails = rowEnds.floorDivide(self.compressRatio) * self.compressRatio
            let positions = MLX.arange(capacity * self.compressRatio, dtype: .int32).reshaped(1, 1, -1)
            let tail = (positions .>= tails) .&& (positions .< rowEnds)
            let mask = ((tokens .|| tail) .&& (positions .< rowEnds)).expandedDimensions(axis: 1)
            return [mask, newKeys, bank]
        }
        return compile(shapeless: false, body)
    }()

    init(_ config: Qwen4ExpTextConfiguration) {
        useDecodeByteDigits = config.hiddenSize == 2048 && config.indexerBudget == 2048
            && config.indexerCompressRatio == 4
        heads = config.indexerHeads
        kvHeads = config.indexerKVHeads
        headDim = config.indexerHeadDim
        tokenBudget = config.indexerBudget
        compressRatio = config.indexerCompressRatio
        blockTopK = config.indexerBudget / config.indexerCompressRatio
        _indexQKProj.wrappedValue = Linear(
            config.hiddenSize,
            (config.indexerHeads + config.indexerKVHeads) * config.indexerHeadDim,
            bias: false)
        _qLayerNorm.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: config.indexerHeadDim, eps: config.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: config.indexerHeadDim, eps: config.rmsNormEps)
        // Qwen supplies the main attention cos/sin table to the QSA indexer.
        // Its narrower index head must not redefine the rotary spectrum:
        // production headDim=256 and factor=0.25 rotate 64 of the 128 index
        // channels, not 32. See Qwen/Transformers Qwen4ExpTextQSAIndexer and
        // Qwen4ExpTextRotaryEmbedding (f324707307757d9c0b8dac1c4462eceff911fa2f).
        let rotaryDimensions = Int(Float(config.headDim) * config.partialRotaryFactor)
        rope = Qwen4ExpMultimodalRoPE(
            dimensions: rotaryDimensions, base: config.ropeTheta,
            mropeSection: config.mropeSection)
    }

    private func prepareQueries(
        _ queryRows: MLXArray,
        batch: Int,
        length: Int,
        positionIDs: MLXArray,
        sharedTables: Qwen4ExpQSAPositionTables? = nil,
        offset: Int = 0
    ) -> MLXArray {
        if let sharedTables, batch == 1, length == 1,
           heads == 4, headDim == 128, qLayerNorm.groupSize == headDim,
           rope.dimensions == 64, sharedTables.matches(rope),
           Qwen4ExpQKNormRoPEFusion.fusedIndexEnabled {
            let (cosine, sine) = sharedTables.queryAngles(offset: offset)
            if let fused = Qwen4ExpQKNormRoPEFusion.indexQueries(
                queryRows, weight: qLayerNorm.weight, eps: qLayerNorm.eps,
                cosine: cosine, sine: sine) {
                return fused
            }
        }
        let normalized = qLayerNorm(
            queryRows.reshaped(batch, length, heads, headDim)
        ).transposed(0, 2, 1, 3)
        return rope.apply(normalized, positionIDs: positionIDs,
            sharedFrequencies: sharedTables?.frequencies(offset: offset, count: length,
                stride: 1, batch: batch, dtype: normalized.dtype))
    }

    private func prepareBlockKeys(
        _ rawKeys: MLXArray, positionIDs: MLXArray,
        sharedTables: Qwen4ExpQSAPositionTables? = nil,
        offset: Int = 0
    ) -> MLXArray {
        let pooled = rawKeys
            .reshaped(rawKeys.dim(0), rawKeys.dim(1) / compressRatio, compressRatio, headDim)
            .asType(.float32).mean(axis: 2).asType(rawKeys.dtype)
        let normalized = expandedDimensions(kLayerNorm(pooled), axis: 1)
        return rope.apply(
            normalized, positionIDs: positionIDs,
            sharedFrequencies: sharedTables?.frequencies(offset: offset, count: pooled.dim(1),
                stride: compressRatio, batch: rawKeys.dim(0), dtype: normalized.dtype)
        ).squeezed(axis: 1)
    }

    func sparsePreparationForTesting(
        queryRows: MLXArray, rawKeys: MLXArray,
        queryPositions: MLXArray, blockPositions: MLXArray, compiled: Bool,
        sharedTables: Qwen4ExpQSAPositionTables? = nil,
        queryOffset: Int = 0, blockOffset: Int = 0
    ) -> [MLXArray] {
        if compiled {
            return [compiledQueryDecode([queryRows, queryPositions])[0],
                    compiledBlockPreparation([rawKeys, blockPositions])[0]]
        }
        return [prepareQueries(queryRows, batch: queryRows.dim(0), length: queryRows.dim(1),
                               positionIDs: queryPositions, sharedTables: sharedTables, offset: queryOffset),
                prepareBlockKeys(rawKeys, positionIDs: blockPositions,
                    sharedTables: sharedTables, offset: blockOffset)]
    }

    func callAsFunction(
        _ hidden: MLXArray,
        positionIDs providedPositionIDs: MLXArray?,
        cache: Qwen4ExpAttentionCache?,
        verificationPolicy: MTPVerificationPolicy? = nil,
        projectedQK: MLXArray? = nil,
        positionTables: Qwen4ExpQSAPositionTables? = nil
    ) -> Qwen4ExpQSASelection? {
        let (batch, length) = (hidden.dim(0), hidden.dim(1))
        let previousOffset = cache?.offset ?? 0
        var generatedPositionIDs: MLXArray?
        func resolvedPositionIDs() -> MLXArray {
            if let providedPositionIDs { return providedPositionIDs }
            if let generatedPositionIDs { return generatedPositionIDs }
            let generated = tiled(
                MLXArray(
                    Int32(previousOffset) ..< Int32(previousOffset + length)
                )[.newAxis, 0...],
                repetitions: [batch, 1])
            generatedPositionIDs = generated
            return generated
        }
        let queryRows: MLXArray
        let currentKeys: MLXArray
        // Compile only fixed-width stateless work. Do not capture the growing
        // pooled key bank or selection graph: that would create traces at each
        // context length and retain request-sized graphs during long decode.
        let compiledBatchedProjection = verificationPolicy == .batched
            && batch == 1 && length > 1
            && length <= VerifyWidthLinear.maximumAcceleratedWidth
            && hidden.dtype == .bfloat16
        let compiledStrictPreparation = Self.compileDecode
            && (compiledVerificationPreparationForTesting ?? Self.compileVerificationPreparation)
            && verificationPolicy == .strictSingletonEquivalent
            && batch == 1 && length > 1
            && length <= VerifyWidthLinear.maximumAcceleratedWidth
            && hidden.dtype == .bfloat16
        if projectedQK == nil, Self.compileDecode,
           (verificationPolicy == nil && length == 1) || compiledBatchedProjection
        {
            let projected = compiledProjectionDecode([hidden])
            queryRows = projected[0]
            currentKeys = projected[1]
        } else {
            let qk = projectedQK ?? qwen4ExpVerificationLinear(
                indexQKProj, hidden, verificationPolicy: verificationPolicy,
                role: .indexer)
            let splitPoint = heads * headDim
            let parts = MLX.split(qk, indices: [splitPoint], axis: -1)
            queryRows = parts[0]
            let keyHeads = parts[1].reshaped(
                batch, length, kvHeads, headDim)
            if kvHeads == 1 {
                // A mean over a unit axis is mathematically an identity but
                // can still select a width-dependent reduction kernel. Avoid
                // it so strict target verification retains decode-identical
                // cached index keys.
                currentKeys = keyHeads.squeezed(axis: 2)
            } else if verificationPolicy == .strictSingletonEquivalent,
                      length > 1
            {
                currentKeys = concatenated(
                    (0 ..< length).map { position in
                        keyHeads[0..., position ..< (position + 1), 0..., 0...]
                            .mean(axis: 2)
                    },
                    axis: 1)
            } else {
                currentKeys = keyHeads.mean(axis: 2)
            }
        }
        let eagerQueries = Self.deferQueryPreparationUntilSparse
            ? nil
            : prepareQueries(
                queryRows, batch: batch, length: length,
                positionIDs: resolvedPositionIDs())
        let updatedIndex = cache?.updateIndexKeys(
            currentKeys, positionIDs: providedPositionIDs)
        let allKeys = updatedIndex?.keys ?? currentKeys
        let totalLength = allKeys.dim(1)

        guard totalLength > tokenBudget else { return nil }
        if (compiledVerificationPipelineForTesting ?? Self.compileVerificationPipeline),
           Self.compileDecode, verificationPolicy == .strictSingletonEquivalent,
           batch == 1, (2...VerifyWidthLinear.maximumAcceleratedWidth).contains(length),
           hidden.dtype == .bfloat16, queryRows.dtype == .bfloat16,
           heads == 4, kvHeads == 1, headDim == 128, compressRatio == 4, blockTopK == 512,
           providedPositionIDs == nil, positionTables == nil,
           Qwen4ExpQSAVerifyRadixSelection.enabled,
           Device.defaultDevice().deviceType == .gpu,
           let cache, cache.hasOnlyImplicitIndexPositions,
           cache.indexerCompressRatio == compressRatio,
           let mask = combinedSparsePipeline(
                queryRows: queryRows, allKeys: allKeys, cache: cache,
                previousOffset: previousOffset, totalLength: totalLength,
                queryPositions: resolvedPositionIDs())
        {
            return .mask(mask)
        }
        let sharedTables = providedPositionIDs == nil && positionTables?.matches(rope) == true
            ? positionTables : nil
        let queries: MLXArray
        if let eagerQueries {
            queries = eagerQueries
        } else if let sharedTables {
            queries = prepareQueries(queryRows, batch: batch, length: length,
                positionIDs: resolvedPositionIDs(), sharedTables: sharedTables, offset: previousOffset)
        } else if Self.compileDecode,
                  (verificationPolicy == nil && length == 1) || compiledBatchedProjection
                    || compiledStrictPreparation
        {
            queries = compiledQueryDecode([
                queryRows, resolvedPositionIDs(),
            ])[0]
        } else {
            queries = prepareQueries(
                queryRows, batch: batch, length: length,
                positionIDs: resolvedPositionIDs())
        }
        let allPositionIDs = updatedIndex?.positionIDs
            ?? cache?.ensureSequentialIndexPositionIDs(batchSize: batch)
            ?? tiled(
                MLX.arange(totalLength, dtype: .int32)[.newAxis, 0...],
                repetitions: [batch, 1])

        let completeBlocks = totalLength / compressRatio
        let cachedBlockKeys = cache?.pooledIndexKeys(
            completeBlockCount: completeBlocks)
        let cachedBlocks = cachedBlockKeys?.dim(1) ?? 0
        let blockKeys: MLXArray
        if cachedBlocks < completeBlocks {
            let rawStart = cachedBlocks * compressRatio
            let rawEnd = completeBlocks * compressRatio
            let rawKeys = allKeys[0..., rawStart ..< rawEnd, 0...]
            let blockIndices = MLXArray(
                stride(from: rawStart, to: rawEnd, by: compressRatio).map(Int32.init))
            let positionAxis = allPositionIDs.ndim - 1
            let blockPositionIDs = take(
                allPositionIDs, blockIndices, axis: positionAxis)
            // The first sparse call can initialize the full historical bank.
            // Compile only bounded newly completed blocks, never that history.
            let sharedBlockTables = cache?.hasOnlyImplicitIndexPositions == true ? sharedTables : nil
            let newBlockKeys = sharedBlockTables != nil
                ? prepareBlockKeys(rawKeys, positionIDs: blockPositionIDs,
                    sharedTables: sharedBlockTables, offset: rawStart)
                : compiledStrictPreparation
                && rawKeys.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth + compressRatio
                ? compiledBlockPreparation([rawKeys, blockPositionIDs])[0]
                : prepareBlockKeys(rawKeys, positionIDs: blockPositionIDs)
            blockKeys = cache?.appendPooledIndexKeys(newBlockKeys)
                ?? (cachedBlockKeys.map {
                    concatenated([$0, newBlockKeys], axis: 1)
                } ?? newBlockKeys)
        } else {
            blockKeys = cachedBlockKeys!
        }
        // A one-token decode does not benefit from the row-batched selector;
        // its score-sheet setup is measurable on every generated token. Keep
        // the original single-row graph for decode and reserve vectorization
        // for multi-token prefill.
        if length == 1 {
            let needsBlockSelection = Self.needsDecodeBlockSelection(
                previousOffset: previousOffset,
                compressionRatio: compressRatio,
                blockTopK: blockTopK)
            if needsBlockSelection,
               Qwen4ExpQSAFusedDecodeAttention.shouldSelectScores(
                batch: batch,
                keyLength: totalLength,
                compressionRatio: compressRatio,
                dtype: hidden.dtype)
            {
                return .decodeScores(selectDecodeScores(
                    queries: queries,
                    blockKeys: blockKeys,
                    previousOffset: previousOffset))
            }
            if needsBlockSelection,
               Qwen4ExpQSADecodeAttention.shouldSelectBlocks(
                batch: batch,
                keyLength: totalLength,
                dtype: hidden.dtype)
            {
                return .blocks(selectDecodeBlocks(
                    queries: queries,
                    blockKeys: blockKeys,
                    previousOffset: previousOffset))
            }
            return .mask(selectDecodeMask(
                queries: queries,
                blockKeys: blockKeys,
                previousOffset: previousOffset,
                totalLength: totalLength))
        }

        // Build the block selection as one row-batched MLX graph for both
        // attention arms.  The former dense-mask path constructed one
        // argPartition subgraph per Swift query-row (thousands at 4K), while
        // mlx-serve and the direct-gather path select the same blocks in
        // bounded row chunks.  Below the gather crossover we expand these
        // indices back to the exact bool mask expected by masked SDPA.
        let scoreKeyBank = cache?.qsaScoreKeyBank(
            completeBlockCount: completeBlocks)
        let selectedBlocks = selectBlocks(
            queries: queries,
            blockKeys: blockKeys,
            scoreKeyBank: scoreKeyBank,
            ordinaryPrefill: verificationPolicy == nil,
            previousOffset: previousOffset,
            totalLength: totalLength)

        if QwenDecodeDiagnostics.qsa {
            print(
                "[qwen4-qsa-prof] route-candidate "
                    + "batch=\(batch) S=\(length) kv=\(totalLength) "
                    + "hidden=\(hidden.dtype) queries=\(queries.dtype) "
                    + "blockKeys=\(blockKeys.dtype) heads=\(heads)/\(kvHeads) "
                    + "headDim=\(headDim)")
        }
        if verificationPolicy == .batched,
           Qwen4ExpQSAVerificationSparseAttention.shouldSelectBlocks(
            batch: batch, queryLength: length, keyLength: totalLength, dtype: hidden.dtype)
        {
            return .blocks(selectedBlocks)
        }
        if Qwen4ExpQSAGather.shouldSelectBlocks(
            batch: batch,
            queryLength: length,
            keyLength: totalLength,
            dtype: hidden.dtype)
        {
            return .blocks(selectedBlocks)
        }
        if verificationPolicy == .batched,
           let mask = Qwen4ExpQSAVerifyMask.call(
            sortedBlocks: selectedBlocks, keyLength: totalLength,
            compressionRatio: compressRatio)
        {
            return .mask(mask)
        }
        return .mask(Qwen4ExpQSAGather.maskFromBlocks(
            selectedBlocks,
            keyLength: totalLength,
            compressionRatio: compressRatio))
    }

    private func combinedSparsePipeline(
        queryRows: MLXArray, allKeys: MLXArray, cache: Qwen4ExpAttentionCache,
        previousOffset: Int, totalLength: Int, queryPositions: MLXArray
    ) -> MLXArray? {
        let width = queryRows.dim(1), complete = totalLength / compressRatio
        guard complete > blockTopK else { return nil }
        // Admission must not trim or repair cache state. The bank helper
        // checks both derived frontiers, including an AR-to-verify transition
        // where the pooled bank may have advanced without its FP32 bank.
        let previousBlocks = previousOffset / compressRatio
        let added = complete - previousBlocks
        guard
              added >= 0, added <= (width + compressRatio - 1) / compressRatio,
              let bank = cache.compiledQSAScoreBank(
                previousBlocks: previousBlocks, completeBlocks: complete,
                totalLength: totalLength, headDimension: headDim)
        else { return nil }
        let start = previousBlocks * compressRatio, end = complete * compressRatio
        let raw = allKeys[0..., start..<end, 0...]
        let blockPositions = MLXArray(stride(from: start, to: end, by: compressRatio).map(Int32.init))
            .reshaped(1, added)
        let columns = MLXArray((previousBlocks..<complete).map(Int32.init))
        let bounds = MLXArray((0..<width).map { Int32(min(complete, (previousOffset + $0 + 1) / compressRatio)) })
        let result = compiledSparsePipeline([queryRows, raw, bank, queryPositions, blockPositions,
            columns, bounds, MLXArray(Int32(totalLength))])
        cache.commitCompiledQSA(pooledKeys: result[1], scoreBank: result[2], completeBlocks: complete)
        compiledVerificationPipelineCalls += 1
        return result[0][.ellipsis, ..<totalLength]
    }

    /// Kernel key-length eligibility alone does not imply there are excess
    /// complete blocks. At a 2,048-token budget and ratio four, 2,049–2,051
    /// visible tokens still have only 512 blocks plus an incomplete tail.
    /// Use the query's visibility, not a potentially wider key buffer.
    static func needsDecodeBlockSelection(
        previousOffset: Int,
        compressionRatio: Int,
        blockTopK: Int
    ) -> Bool {
        (previousOffset + 1) / compressionRatio > blockTopK
    }

    private func selectDecodeMask(
        queries: MLXArray,
        blockKeys: MLXArray,
        previousOffset: Int,
        totalLength: Int
    ) -> MLXArray {
        let visibleCount = previousOffset + 1
        let visibleBlocks = visibleCount / compressRatio
        let tokenPositions = MLX.arange(totalLength, dtype: .int32)
        if visibleBlocks <= blockTopK {
            return expandedDimensions(
                tokenPositions .< visibleCount, axes: [0, 1, 2])
        }

        let scores = selectDecodeScores(
            queries: queries,
            blockKeys: blockKeys,
            previousOffset: previousOffset)
        if let fusedMask = Qwen4ExpQSADecodeMask.call(
            scores: scores,
            visibleCount: visibleCount,
            keyLength: totalLength,
            compressionRatio: compressRatio,
            blockTopK: blockTopK)
        {
            return fusedMask
        }
        let selectedBlocks = MLX.argPartition(
            -scores, kth: blockTopK - 1, axis: -1)[0..., ..<blockTopK]
        let tokenBlockIDs = tokenPositions.floorDivide(compressRatio)
        let selectedTokens = (
            expandedDimensions(tokenBlockIDs, axes: [0, 1])
                .== expandedDimensions(selectedBlocks, axis: -1)
        ).asType(.int32).sum(axis: 1) .> 0
        let tailStart = visibleBlocks * compressRatio
        let tail = (tokenPositions .>= tailStart)
            .&& (tokenPositions .< visibleCount)
        return expandedDimensions(
            selectedTokens .|| tail[.newAxis, 0...], axes: [1, 2])
    }

    private func selectDecodeBlocks(
        queries: MLXArray,
        blockKeys: MLXArray,
        previousOffset: Int
    ) -> MLXArray {
        let visibleBlocks = (previousOffset + 1) / compressRatio
        precondition(visibleBlocks > blockTopK)
        let scores = selectDecodeScores(
            queries: queries,
            blockKeys: blockKeys,
            previousOffset: previousOffset)
        if useDecodeByteDigits, blockTopK == 512, scores.dim(1) == visibleBlocks,
           let ids = Qwen4CompactSelection.call(scores) {
            return ids
        }
        let blockIDs = MLX.arange(visibleBlocks, dtype: .int32)
        let biasedScores = scores
            - blockIDs.asType(.float32) * Self.tieBreakScale
        // Reuse the exact radix selector qualified for bounded MTP
        // verification. A decode request is the same selection problem with
        // one row: scores are runtime-width data, ties prefer the lower block
        // index, and the result is emitted in cache order.
        if let fused = Qwen4ExpQSAVerifyRadixSelection.call(
            scores: biasedScores.expandedDimensions(axis: 0),
            visibleBlockCounts: Array(
                repeating: visibleBlocks,
                count: biasedScores.dim(0)),
            topK: blockTopK,
            decodeByteDigits: useDecodeByteDigits && visibleBlocks <= 2048)
        {
            return fused.reshaped(biasedScores.dim(0), 1, blockTopK)
        }
        let selected = MLX.argPartition(
            -biasedScores, kth: blockTopK - 1, axis: -1
        )[0..., ..<blockTopK].asType(.int32)
        return sorted(selected, axis: -1).expandedDimensions(axis: 1)
    }

    private func selectDecodeScores(
        queries: MLXArray,
        blockKeys: MLXArray,
        previousOffset: Int
    ) -> MLXArray {
        let visibleBlocks = (previousOffset + 1) / compressRatio
        precondition(visibleBlocks > blockTopK)
        let query = queries[0..., 0..., 0, 0...]
        let visibleBlockKeys = blockKeys[0..., ..<visibleBlocks, 0...]
        return Qwen4ExpQSADecodeScores.call(
            queries: queries,
            blockKeys: visibleBlockKeys
        ) ?? maximum(
            // Match the fused scorer and multi-row QSA's FP32 score contract.
            // Casting after multiplication would retain BF16 product rounding,
            // which can reverse block ranks even for exactly represented inputs.
            (expandedDimensions(query.asType(.float32), axis: -2)
                * expandedDimensions(visibleBlockKeys.asType(.float32), axis: 1))
                .sum(axis: -1),
            0
        ).sum(axis: 1)
    }

    func projectionForTesting(
        _ input: MLXArray, positions: MLXArray, compiled: Bool
    ) -> [MLXArray] {
        if compiled {
            let projected = compiledProjectionDecode([input])
            return [compiledQueryDecode([projected[0], positions])[0], projected[1]]
        }
        let parts = MLX.split(indexQKProj(input), indices: [heads * headDim], axis: -1)
        let keys = parts[1].reshaped(input.dim(0), input.dim(1), kvHeads, headDim)
            .mean(axis: 2)
        return [prepareQueries(parts[0], batch: input.dim(0), length: input.dim(1),
                               positionIDs: positions), keys]
    }

    private func selectBlocks(
        queries: MLXArray,
        blockKeys: MLXArray,
        scoreKeyBank: MLXArray?,
        ordinaryPrefill: Bool,
        previousOffset: Int,
        totalLength: Int
    ) -> MLXArray {
        let batch = queries.dim(0)
        let length = queries.dim(2)
        let completeBlocks = totalLength / compressRatio
        let selectedCapacity = min(completeBlocks, blockTopK)
        let bytesPerRow = max(
            1,
            batch * heads * completeBlocks * Self.scoreBytes)
        let rowsPerChunk = max(
            Self.minimumScoreRows,
            min(length, Self.scoreSheetBudgetBytes / bytesPerRow))
        var composedKeyBank = scoreKeyBank.map {
            // Keep the same explicit batch/head broadcast contract as the
            // composed fallback below.  A singleton batch aligns naturally;
            // multi-slot prefill needs the head axis so each request scores
            // against its own incremental bank.
            batch == 1 ? $0 : expandedDimensions($0, axis: 1)
        }
        let fused = Self.fusePrefillScores && ordinaryPrefill && batch == 1 && heads == 4
            && length >= 128 && Device.defaultDevice().deviceType == .gpu
        func composedScoreSheet(_ queryChunk: MLXArray, bias: MLXArray) -> MLXArray {
            if composedKeyBank == nil {
                let keyBank = blockKeys.asType(.float32).swappedAxes(-1, -2)
                // Queries are [B,H,Q,D], while the bank is [B,D,K]. For B>1
                // insert the head broadcast axis explicitly; otherwise matmul
                // aligns the bank's batch dimension with H.
                composedKeyBank = batch == 1
                    ? keyBank
                    : expandedDimensions(keyBank, axis: 1)
            }
            let dots = matmul(queryChunk.asType(.float32), composedKeyBank!)
            if fused { return Self.foldedScores(dots, bias: bias) }
            return maximum(dots, MLXArray(0)).sum(axis: 1) - bias
        }
        let blockIDs = MLX.arange(completeBlocks, dtype: .int32)[
            .newAxis, .newAxis, 0...]
        let tieBreak = blockIDs.asType(.float32) * Self.tieBreakScale
        var chunks = [MLXArray]()
        chunks.reserveCapacity((length + rowsPerChunk - 1) / rowsPerChunk)

        for start in stride(from: 0, to: length, by: rowsPerChunk) {
            let end = min(length, start + rowsPerChunk)
            let rows = end - start
            let absolutePositions = MLX.arange(
                previousOffset + start + 1, previousOffset + end + 1, dtype: .int32)
                .reshaped(1, rows, 1)
            let visibleBlockCounts = absolutePositions.floorDivide(compressRatio)
            let visible = blockIDs .< visibleBlockCounts
            let selected: MLXArray

            if completeBlocks <= blockTopK {
                selected = broadcast(
                    blockIDs,
                    to: [batch, rows, selectedCapacity])
            } else {
                let queryChunk = queries[0..., 0..., start ..< end, 0...]
                let biasedScores = composedScoreSheet(queryChunk, bias: tieBreak)
                if let fused = Qwen4ExpQSAVerifyRadixSelection.call(
                    scores: biasedScores,
                    visibleBlockCounts: (start..<end).map {
                        min(completeBlocks, (previousOffset + $0 + 1) / compressRatio)
                    },
                    topK: selectedCapacity)
                {
                    chunks.append(fused)
                    continue
                }
                let maskedScores = MLX.where(
                    visible,
                    biasedScores,
                    MLXArray(-Float.greatestFiniteMagnitude))
                selected = argPartition(
                    -maskedScores,
                    kth: selectedCapacity - 1,
                    axis: -1)[0..., 0..., ..<selectedCapacity]
                    .asType(.int32)
            }

            let selectedVisible = takeAlong(visible, selected, axis: -1)
            let withSentinel = MLX.where(
                selectedVisible,
                selected,
                MLXArray(Int32.max))
            chunks.append(sorted(withSentinel, axis: -1))
        }

        let result = chunks.count == 1
            ? chunks[0]
            : concatenated(chunks, axis: 1)
        if Self.profileQSA {
            let started = Date.timeIntervalSinceReferenceDate
            eval(result)
            let elapsed = (Date.timeIntervalSinceReferenceDate - started) * 1_000
            let formattedElapsed = String(format: "%.2f", elapsed)
            print(
                "[qwen4-qsa-prof] select S=\(length) kv=\(totalLength) "
                    + "blocks=\(completeBlocks) chunks=\(chunks.count) "
                    + "ms=\(formattedElapsed)")
        }
        return result
    }
}

private final class Qwen4ExpAttention: Module {
    private let communityDecode: Bool
    static let sharedRequestProjections =
        ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_ATTENTION_PROJECTIONS"] == "1"

    /// Only stateless projection rows cross request boundaries. Cache updates,
    /// rotary positions and sparse selection stay in the ordinary row body.
    struct ProjectionRows {
        let query: MLXArray
        let key: MLXArray
        let value: MLXArray
        let index: MLXArray
        let normalizedQuery: MLXArray?
        let normalizedKey: MLXArray?

        func row(_ index: Int) -> Self {
            let range = index..<(index + 1)
            return Self(query: query[range], key: key[range], value: value[range], index: self.index[range],
                normalizedQuery: normalizedQuery?[range], normalizedKey: normalizedKey?[range])
        }
    }

    private static let compileDecode =
        ProcessInfo.processInfo.environment["AFM_QWEN_COMPILE_ATTN_DECODE"] != "0"
            && HardwareInfo.isModelOwnedCompiledDecodeSupported

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: Qwen4ExpMultimodalRoPE
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo var indexer: Qwen4ExpQSAIndexer

    /// Compile only the stateless sides of decode attention. QSA selection,
    /// pooled index keys, and KV growth stay explicit between these closures,
    /// so request cache ownership and rollback behavior are unchanged.
    private lazy var compiledProjectionDecode:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                self.projectionForCompilation(arguments)
            }
        }
        return compile(shapeless: false, body)
    }()

    private func projectionForCompilation(_ arguments: [MLXArray]) -> [MLXArray] {
        let x = arguments[0]
        let angles = arguments[1]
        let b = x.dim(0)
        let l = x.dim(1)
        let qProjection = qwen4ExpVerificationLinear(
            self.qProj, x, verificationPolicy: nil,
            role: .attention, communityDecode: self.communityDecode)
        let kProjection = qwen4ExpVerificationLinear(
            self.kProj, x, verificationPolicy: nil,
            role: .attention, communityDecode: self.communityDecode)
        let vProjection = qwen4ExpVerificationLinear(
            self.vProj, x, verificationPolicy: nil,
            role: .attention, communityDecode: self.communityDecode)
        let qParts = MLX.split(
            qProjection.reshaped(b, l, self.heads, self.headDim * 2),
            parts: 2,
            axis: -1)
        let qInput = qParts[0]
        let gate = qParts[1].reshaped(b, l, -1)
        let kInput = kProjection.reshaped(
            b, l, self.kvHeads, self.headDim)
        let value = vProjection.reshaped(
            b, l, self.kvHeads, self.headDim)
            .transposed(0, 2, 1, 3)
        let fusedQK = Qwen4ExpQKNormRoPEFusion.call(
            q: qInput,
            k: kInput,
            qWeight: self.qNorm.weight,
            kWeight: self.kNorm.weight,
            angles: angles,
            epsilon: self.qNorm.eps,
            qHeads: self.heads,
            kvHeads: self.kvHeads,
            rotaryDimensions: self.rope.dimensions)
        precondition(
            fusedQK != nil,
            "compiled Qwen attention decode requires fused QK norm/RoPE")
        return [fusedQK!.q, fusedQK!.k, value, gate]
    }

    func projectionForTesting(_ input: MLXArray, offset: Int, compiled: Bool) -> [MLXArray] {
        let angles = rope.fusedAngleRows(offset: offset, sequenceLength: input.dim(1))
        return compiled ? compiledProjectionDecode([input, angles])
            : projectionForCompilation([input, angles])
    }

    private lazy var compiledOutputDecode:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let outputHeads = arguments[0]
                let gate = arguments[1]
                let output = outputHeads
                    .transposed(0, 2, 1, 3)
                    .reshaped(outputHeads.dim(0), outputHeads.dim(2), -1)
                    * sigmoid(gate)
                return [qwen4ExpVerificationLinear(
                    self.oProj, output, verificationPolicy: nil,
                    role: .attention, communityDecode: self.communityDecode)]
            }
        }
        return compile(shapeless: false, body)
    }()

    init(_ config: Qwen4ExpTextConfiguration) {
        communityDecode = config.modelType == "qwen4_moe_text"
        heads = config.attentionHeads
        kvHeads = config.kvHeads
        headDim = config.headDim
        scale = pow(Float(headDim), -0.5)
        _qProj.wrappedValue = Linear(config.hiddenSize, heads * headDim * 2, bias: config.attentionBias)
        _kProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
        _vProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
        _oProj.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: config.attentionBias)
        _qNorm.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(config)
        rope = Qwen4ExpMultimodalRoPE(
            dimensions: Int(Float(headDim) * config.partialRotaryFactor),
            base: config.ropeTheta, mropeSection: config.mropeSection)
    }

    /// Repair only an MTP head's request-owned KV/QSA history. Eligibility is
    /// checked before cache mutation; the caller uses the ordinary head on
    /// decline. Keep the existing indexer so pooled keys, explicit positions,
    /// and derived-cache frontiers remain identical to a normal forward.
    func repairCacheOnly(
        _ x: MLXArray, positionIDs: MLXArray, cache: Qwen4ExpAttentionCache
    ) -> Bool {
        guard x.ndim == 3, x.dim(0) == 1,
              (1...VerifyWidthLinear.maximumAcceleratedWidth).contains(x.dim(1)),
              x.dtype == .bfloat16, headDim == 256,
              positionIDs.shape == [1, x.dim(1)],
              Qwen4ExpQKNormRoPEFusion.enabled
        else { return false }
        let length = x.dim(1)
        // Match the ordinary fused route's eligibility, including mixed
        // projection/norm dtypes. This descriptor remains lazy and is NOT an
        // input of the K-only kernel, so the 60-MiB native head query matrix
        // is not evaluated merely to append a cache row.
        let projectedQuery = qwen4ExpVerificationLinear(
            qProj, x, verificationPolicy: nil, role: .attention)
        guard projectedQuery.dtype == .bfloat16,
              projectedQuery.shape == [1, length, heads * headDim * 2],
              qNorm.weight.dtype == .bfloat16, qNorm.weight.shape == [256]
        else { return false }
        let projectedKey = qwen4ExpVerificationLinear(
            kProj, x, verificationPolicy: nil, role: .attention)
            .reshaped(1, length, kvHeads, headDim)
        guard let keys = Qwen4ExpQKNormRoPEFusion.callKeys(
            k: projectedKey, kWeight: kNorm.weight,
            angles: rope.fusedAngleTable(positionIDs: positionIDs, dtype: projectedKey.dtype),
            epsilon: qNorm.eps, kvHeads: kvHeads, rotaryDimensions: rope.dimensions)
        else { return false }
        let values = qwen4ExpVerificationLinear(
            vProj, x, verificationPolicy: nil, role: .attention)
            .reshaped(1, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        _ = indexer(x, positionIDs: positionIDs, cache: cache)
        _ = cache.update(keys: keys, values: values)
        return true
    }

    /// Shared projections followed by native request-owned attention. Informed
    /// by David Dalcu's MIT-licensed mlx-serve, transformer.zig:
    /// forwardMoeBatchedDecode / qsaMaskBatched. Unlike its padded mask path,
    /// retain AFM's native per-row QSA/KV execution and concatenate only the
    /// fixed-size attention outputs. No request state is captured or retained.
    func callRequestBatch(
        _ x: MLXArray, caches: [KVCache], angles: [MLXArray]?,
        banked: Bool = Qwen4ExpRequestAttentionBatch.enabled
    ) -> MLXArray {
        precondition(x.dim(0) == caches.count && x.dim(1) == 1)
        let query = qwen4ExpVerificationLinear(qProj, x, verificationPolicy: nil, role: .attention)
        let key = qwen4ExpVerificationLinear(kProj, x, verificationPolicy: nil, role: .attention)
        var normalized: (q: MLXArray, k: MLXArray)?
        if Qwen4ExpQKNormRoPEFusion.enabled, x.dtype == .bfloat16,
           headDim == 256, [32, 64, 128].contains(rope.dimensions) {
            let queryInput = MLX.split(query.reshaped(caches.count, 1, heads, headDim * 2),
                parts: 2, axis: -1)[0]
            let perRowAngles = angles ?? caches.map { rope.fusedAngleRows(offset: $0.offset, sequenceLength: 1) }
            normalized = Qwen4ExpQKNormRoPEFusion.callIndependentRows(
                q: queryInput, k: key.reshaped(caches.count, 1, kvHeads, headDim),
                qWeight: qNorm.weight, kWeight: kNorm.weight,
                angles: concatenated(perRowAngles, axis: 0), epsilon: qNorm.eps,
                qHeads: heads, kvHeads: kvHeads, rotaryDimensions: rope.dimensions)
        }
        let projections = ProjectionRows(
            query: query, key: key,
            value: qwen4ExpVerificationLinear(vProj, x, verificationPolicy: nil, role: .attention),
            index: qwen4ExpVerificationLinear(indexer.indexQKProj, x, verificationPolicy: nil, role: .indexer),
            normalizedQuery: normalized?.q, normalizedKey: normalized?.k)
        // Validate the alternate path before the first index/KV mutation.
        // Fused score selection keeps its existing independent execution.
        if banked, let normalized, !Qwen4ExpQSAFusedDecodeAttention.enabled,
           caches.allSatisfy({ $0 is Qwen4ExpAttentionCache }) {
            let rows: [Qwen4ExpRequestAttentionBatch.Row] = caches.indices.map { row in
                let range = row..<(row + 1)
                let positions = Qwen4ExpPerformanceControls.deferDenseQSAPositionHistory
                    ? nil : MLXArray([Int32(caches[row].offset)]).reshaped(1, 1)
                let selection = indexer(x[range], positionIDs: positions,
                    cache: caches[row] as? Qwen4ExpAttentionCache, projectedQK: projections.index[range])
                let value = projections.value[range].reshaped(1, 1, kvHeads, headDim).transposed(0, 2, 1, 3)
                let cached = caches[row].update(keys: normalized.k[range], values: value)
                let blocks: MLXArray?
                let mask: MLXArray?
                switch selection {
                case .none:
                    blocks = nil; mask = nil
                case .some(.blocks(let selected)):
                    blocks = selected; mask = nil
                case .some(.mask(let selected)):
                    blocks = nil; mask = selected
                case .some(.decodeScores(let scores)):
                    // Defensive equivalent of the existing score fallback;
                    // the pre-mutation feature guard excludes this mode.
                    let ids = MLX.arange(scores.dim(1), dtype: .int32)
                    blocks = sorted(MLX.argPartition(-(scores - ids.asType(.float32) * 1e-7),
                        kth: indexer.blockTopK - 1, axis: -1)[0..., ..<indexer.blockTopK]
                        .asType(.int32), axis: -1).expandedDimensions(axis: 1)
                    mask = nil
                }
                return .init(query: normalized.q[range], keys: cached.0, values: cached.1,
                    selectedBlocks: blocks, mask: mask)
            }
            let outputs = Qwen4ExpRequestAttentionBatch.outputs(
                rows, scale: scale, compressionRatio: indexer.compressRatio)
            let gated = outputs.indices.map { row in
                let gate = MLX.split(query[row..<(row + 1)].reshaped(1, 1, heads, headDim * 2),
                    parts: 2, axis: -1)[1].reshaped(1, 1, -1)
                return outputs[row].transposed(0, 2, 1, 3).reshaped(1, 1, -1) * sigmoid(gate)
            }
            return qwen4ExpVerificationLinear(oProj, concatenated(gated, axis: 0),
                verificationPolicy: nil, role: .attention)
        }
        let attended = caches.indices.map { row in
            callAsFunction(x[row..<(row + 1)], mask: .none, positionIDs: nil, cache: caches[row],
                fusedQKAngles: angles?[row], projected: projections.row(row), deferOutputProjection: true)
        }
        return qwen4ExpVerificationLinear(oProj, concatenated(attended, axis: 0),
            verificationPolicy: nil, role: .attention)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionIDs providedPositionIDs: MLXArray?,
        cache: KVCache?,
        verificationPolicy: MTPVerificationPolicy? = nil,
        fusedQKAngles sharedFusedQKAngles: MLXArray? = nil,
        projected: ProjectionRows? = nil,
        deferOutputProjection: Bool = false,
        qsaPositionTables: Qwen4ExpQSAPositionTables? = nil
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let attentionProfiler = Qwen4ExpAttentionProfiler.make(sequenceLength: l)
        let attentionHostProfiler = Qwen4ExpAttentionHostProfiler.make(
            sequenceLength: l)
        let offset = cache?.offset ?? 0
        var generatedPositionIDs: MLXArray?
        func resolvedPositionIDs() -> MLXArray {
            if let providedPositionIDs { return providedPositionIDs }
            if let generatedPositionIDs { return generatedPositionIDs }
            let generated = tiled(
                MLXArray(Int32(offset) ..< Int32(offset + l))[.newAxis, 0...],
                repetitions: [b, 1])
            generatedPositionIDs = generated
            return generated
        }
        // Establish an explicit boundary before the QSA indexer. Without this
        // profiler-only synchronization, the first attention lap also owns the
        // lazy work accumulated by the preceding linear-attention layers and
        // substantially overstates indexer cost.
        attentionProfiler?.lap([x], stage: "entry")
        let qsaPositionIDs = Qwen4ExpPerformanceControls
            .deferDenseQSAPositionHistory
            ? providedPositionIDs
            : resolvedPositionIDs()
        let qsaSelection = indexer(
            x, positionIDs: qsaPositionIDs,
            cache: cache as? Qwen4ExpAttentionCache,
            verificationPolicy: verificationPolicy, projectedQK: projected?.index,
            positionTables: qsaPositionTables)
        attentionHostProfiler?.indexer()
        if let indexState = (cache as? Qwen4ExpAttentionCache)?.indexStateForProfiling {
            attentionProfiler?.lap(indexState, stage: "indexer")
        }
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        let gate: MLXArray
        let compiledBatchedProjection = verificationPolicy == .batched
            && b == 1 && l > 1 && l <= VerifyWidthLinear.maximumAcceleratedWidth
            && x.dtype == .bfloat16
            && headDim == 256 && [32, 64, 128].contains(rope.dimensions)
        if let projected, let normalizedQuery = projected.normalizedQuery, let normalizedKey = projected.normalizedKey {
            q = normalizedQuery
            k = normalizedKey
            v = projected.value.reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
            gate = MLX.split(projected.query.reshaped(b, l, heads, headDim * 2), parts: 2, axis: -1)[1]
                .reshaped(b, l, -1)
        } else if projected == nil, Self.compileDecode,
           b == 1 && x.dtype == .bfloat16 && headDim == 256
               && [32, 64, 128].contains(rope.dimensions),
           (verificationPolicy == nil && l == 1) || compiledBatchedProjection,
           let sharedFusedQKAngles
        {
            let projected = compiledProjectionDecode([x, sharedFusedQKAngles])
            q = projected[0]
            k = projected[1]
            v = projected[2]
            gate = projected[3]
        } else {
            let qProjection = projected?.query ?? qwen4ExpVerificationLinear(
                qProj, x, verificationPolicy: verificationPolicy,
                role: .attention)
            let kProjection = projected?.key ?? qwen4ExpVerificationLinear(
                kProj, x, verificationPolicy: verificationPolicy,
                role: .attention)
            let vProjection = projected?.value ?? qwen4ExpVerificationLinear(
                vProj, x, verificationPolicy: verificationPolicy,
                role: .attention)
            let qParts = MLX.split(
                qProjection.reshaped(b, l, heads, headDim * 2),
                parts: 2,
                axis: -1)
            let qInput = qParts[0]
            gate = qParts[1].reshaped(b, l, -1)
            let kInput = kProjection.reshaped(b, l, kvHeads, headDim)
            v = vProjection.reshaped(b, l, kvHeads, headDim)
                .transposed(0, 2, 1, 3)
            attentionProfiler?.lap([qInput, gate, kInput, v], stage: "projections")
            // This kernel normalizes and rotates each row independently with
            // the same BF16 rounding as AR. Strict verification can therefore
            // reuse it without selecting a width-dependent reduction.
            let fusedQK: (q: MLXArray, k: MLXArray)?
            if verificationPolicy != .batched,
                      Qwen4ExpQKNormRoPEFusion.enabled {
                fusedQK = Qwen4ExpQKNormRoPEFusion.call(
                    q: qInput,
                    k: kInput,
                    qWeight: qNorm.weight,
                    kWeight: kNorm.weight,
                    angles: sharedFusedQKAngles ?? rope.fusedAngleTable(
                        positionIDs: resolvedPositionIDs(), dtype: qInput.dtype),
                    epsilon: qNorm.eps,
                    qHeads: heads,
                    kvHeads: kvHeads,
                    rotaryDimensions: rope.dimensions)
            } else {
                fusedQK = nil
            }
            if let fusedQK {
                q = fusedQK.q
                k = fusedQK.k
            } else {
                q = rope.apply(
                    qNorm(qInput).transposed(0, 2, 1, 3),
                    positionIDs: resolvedPositionIDs())
                k = rope.apply(
                    kNorm(kInput).transposed(0, 2, 1, 3),
                    positionIDs: resolvedPositionIDs())
            }
        }
        attentionHostProfiler?.projections()
        attentionProfiler?.lap([q, k, v], stage: "qk-rope")
        let effectiveMask: MLXFast.ScaledDotProductAttentionMaskMode
        if case let .some(.mask(qsaMask)) = qsaSelection {
            effectiveMask = .array(qsaMask)
        } else {
            effectiveMask = mask
        }
        let outputHeads: MLXArray
        // The reference groups masked verification by the SDPA vector limit
        // (query rows * GQA <= 32). Let the existing explicit chunk-2 control
        // test that scheduling in batched mode too; keep its default intact.
        // Source: David Dalcu, mlx-serve, MIT, splitMaskedSdpa256.
        let groupedBatchedVerification = verificationPolicy == .batched
            && VerifyWidthLinear.exactAttentionEnabled
            && VerifyWidthLinear.exactAttentionChunkSize == 2
        if verificationPolicy == .batched,
           case let .some(.blocks(selectedBlocks)) = qsaSelection,
           Qwen4ExpQSAVerificationSparseAttention.shouldSelectBlocks(
            batch: b, queryLength: l, keyLength: (cache?.offset ?? 0) + l, dtype: q.dtype)
        {
            let cached = cache?.update(keys: k, values: v) ?? (k, v)
            if let sparse = Qwen4ExpQSAVerificationSparseAttention.call(
                queries: q, keys: cached.0, values: cached.1, scale: scale,
                selectedBlocks: selectedBlocks, compressionRatio: indexer.compressRatio)
            {
                outputHeads = sparse
            } else {
                // A declined geometry must retain QSA selection and append KV
                // only once, even though the fast arm requested block IDs.
                let fallbackMask = Qwen4ExpQSAGather.maskFromBlocks(
                    selectedBlocks, keyLength: cached.0.dim(2),
                    compressionRatio: indexer.compressRatio)
                outputHeads = qwen4ExpTargetVerifyAttention(
                    queries: q, keys: cached.0, values: cached.1,
                    prefixLength: cached.0.dim(2) - l, scale: scale,
                    mask: .array(fallbackMask),
                    chunkSize: VerifyWidthLinear.exactAttentionChunkSize,
                    coDispatchIndependentRows: false)
            }
        } else if l > 1,
           verificationPolicy == .strictSingletonEquivalent || groupedBatchedVerification
        {
            let prefixLength = cache?.offset ?? 0
            let cached: (MLXArray, MLXArray)
            if let cache {
                cached = cache.update(keys: k, values: v)
            } else {
                cached = (k, v)
            }
            outputHeads = qwen4ExpTargetVerifyAttention(
                queries: q,
                keys: cached.0,
                values: cached.1,
                prefixLength: prefixLength,
                scale: scale,
                mask: effectiveMask,
                chunkSize: VerifyWidthLinear.exactAttentionEnabled
                    ? VerifyWidthLinear.exactAttentionChunkSize
                    : 1,
                coDispatchIndependentRows: verificationPolicy == .strictSingletonEquivalent
                    && VerifyWidthLinear.exactAttentionEnabled
                    && Qwen4ExpVerificationAttention.enabled,
                // Q norm/RoPE preserves unit feature stride. This cache owns
                // capacity-backed KV storage and slices only the token axis.
                // Other cache implementations keep the generic strided path.
                contiguousFeatures: cache is Qwen4ExpAttentionCache)
        } else if case let .some(.mask(qsaMask)) = qsaSelection {
            let cached = cache?.update(keys: k, values: v) ?? (k, v)
            if let fused = Qwen4ExpQSAMaskedAttention.call(
                queries: q,
                keys: cached.0,
                values: cached.1,
                scale: scale,
                mask: qsaMask)
            {
                outputHeads = fused
            } else {
                outputHeads = MLXFast.scaledDotProductAttention(
                    queries: q,
                    keys: cached.0,
                    values: cached.1,
                    scale: scale,
                    mask: .array(qsaMask))
            }
        } else if case let .some(.decodeScores(scores)) = qsaSelection {
            let cached = cache?.update(keys: k, values: v) ?? (k, v)
            if let decoded = Qwen4ExpQSAFusedDecodeAttention.call(
                queries: q,
                keys: cached.0,
                values: cached.1,
                scale: scale,
                scores: scores,
                blockTopK: indexer.blockTopK,
                compressionRatio: indexer.compressRatio)
            {
                outputHeads = decoded
            } else {
                let visibleBlocks = scores.dim(1)
                let blockIDs = MLX.arange(visibleBlocks, dtype: .int32)
                let biasedScores = scores
                    - blockIDs.asType(.float32) * 1e-7
                let selectedBlocks = sorted(
                    MLX.argPartition(
                        -biasedScores,
                        kth: indexer.blockTopK - 1,
                        axis: -1
                    )[0..., ..<indexer.blockTopK].asType(.int32),
                    axis: -1
                ).expandedDimensions(axis: 1)
                let fallbackMask = Qwen4ExpQSAGather.maskFromBlocks(
                    selectedBlocks,
                    keyLength: cached.0.dim(2),
                    compressionRatio: indexer.compressRatio)
                outputHeads = MLXFast.scaledDotProductAttention(
                    queries: q,
                    keys: cached.0,
                    values: cached.1,
                    scale: scale,
                    mask: .array(fallbackMask))
            }
        } else if case let .some(.blocks(selectedBlocks)) = qsaSelection {
            let cached = cache?.update(keys: k, values: v) ?? (k, v)
            if let decoded = Qwen4ExpQSADecodeAttention.call(
                queries: q,
                keys: cached.0,
                values: cached.1,
                scale: scale,
                selectedBlocks: selectedBlocks,
                compressionRatio: indexer.compressRatio)
            {
                outputHeads = decoded
            } else if let gathered = Qwen4ExpQSAGather.call(
                queries: q,
                keys: cached.0,
                values: cached.1,
                scale: scale,
                selectedBlocks: selectedBlocks,
                compressionRatio: indexer.compressRatio,
                direct: communityDecode && verificationPolicy == nil && Qwen4ExpQSAGather.directPrefill)
            {
                outputHeads = gathered
            } else {
                let fallbackMask = Qwen4ExpQSAGather.maskFromBlocks(
                    selectedBlocks,
                    keyLength: cached.0.dim(2),
                    compressionRatio: indexer.compressRatio)
                outputHeads = MLXFast.scaledDotProductAttention(
                    queries: q,
                    keys: cached.0,
                    values: cached.1,
                    scale: scale,
                    mask: .array(fallbackMask))
            }
        } else {
            let cached = cache?.update(keys: k, values: v) ?? (k, v)
            let usesCausalMask: Bool
            if case .causal = effectiveMask {
                usesCausalMask = true
            } else {
                usesCausalMask = false
            }
            let forceStockNAXAttention = usesCausalMask
                && Qwen4ExpQSAMaskedAttention.shouldForceStockNAXAttention(
                    queries: q, keys: cached.0)
            if usesCausalMask,
               let fused = Qwen4ExpQSAMaskedAttention.callCausal(
                   queries: q,
                   keys: cached.0,
                   values: cached.1,
                   scale: scale,
                   forceStockNAXAttention: forceStockNAXAttention)
            {
                outputHeads = fused
            } else {
                outputHeads = MLXFast.scaledDotProductAttention(
                    queries: q,
                    keys: cached.0,
                    values: cached.1,
                    scale: scale,
                    mask: effectiveMask,
                    forceFused: forceStockNAXAttention)
            }
        }
        attentionHostProfiler?.attention()
        attentionProfiler?.lap([outputHeads], stage: "cache-sdpa")
        let result: MLXArray
        if deferOutputProjection {
            result = outputHeads.transposed(0, 2, 1, 3).reshaped(b, l, -1) * sigmoid(gate)
        } else if Self.compileDecode,
           (verificationPolicy == nil && l == 1) || compiledBatchedProjection
        {
            result = compiledOutputDecode([outputHeads, gate])[0]
        } else {
            var output = outputHeads
                .transposed(0, 2, 1, 3).reshaped(b, l, -1)
            output = output * sigmoid(gate)
            result = qwen4ExpVerificationLinear(
                oProj, output, verificationPolicy: verificationPolicy,
                role: .attention)
        }
        attentionHostProfiler?.finish()
        attentionProfiler?.lap([result], stage: "gated-output")
        return result
    }
}

// MARK: - Gated DeltaNet

@inline(__always)
func qwen4ExpShouldUseCompiledGDNDecode(
    compileEnabled: Bool,
    batchSize: Int,
    sequenceLength: Int,
    hasVerificationPolicy: Bool,
    batchCompileEnabled: Bool = false
) -> Bool {
    compileEnabled
        && (batchSize == 1 || (batchCompileEnabled && batchSize > 1
            && batchSize <= Qwen4ExpGatedDeltaPrework.maximumBatchSize))
        && sequenceLength == 1
        && !hasVerificationPolicy
}

@inline(__always)
func qwen4ExpSupportsCompiledGDNPrework(
    inputDType: DType,
    convolutionWeightDType: DType,
    convolutionWeightShape: [Int],
    qkvProjectionWeightDType: DType,
    aProjectionWeightDType: DType,
    bProjectionWeightDType: DType,
    aLogDType: DType,
    dtBiasDType: DType,
    channels: Int,
    keyHeadDimension: Int,
    valueHeadDimension: Int,
    convolutionKernel: Int
) -> Bool {
    let supportedInput = inputDType == .bfloat16 || inputDType == .float16
    // Ordinary Linear weights follow the activation type. QuantizedLinear
    // stores packed 4-bit weights as UInt32 and dequantizes through the
    // existing VerifyWidthLinear path before fused prework begins. Keep these
    // checks scalar: this predicate runs in every one-token GDN layer and must
    // not allocate an array in the decode hot path.
    let supportedQKVProjection = qkvProjectionWeightDType == inputDType
        || qkvProjectionWeightDType == .uint32
    let supportedAProjection = aProjectionWeightDType == inputDType
        || aProjectionWeightDType == .uint32
    let supportedBProjection = bProjectionWeightDType == inputDType
        || bProjectionWeightDType == .uint32
    return supportedInput
        && keyHeadDimension == valueHeadDimension
        && keyHeadDimension.isMultiple(of: 32)
        && convolutionKernel > 1
        && convolutionWeightShape == [channels, convolutionKernel, 1]
        && convolutionWeightDType == inputDType
        && supportedQKVProjection
        && supportedAProjection
        && supportedBProjection
        && aLogDType == inputDType
        && dtBiasDType == inputDType
}

private final class Qwen4ExpGatedDeltaNet: Module {
    private let communityDecode: Bool
    let captureRecurrentStates: Bool
    // Match MLX RMSNorm's FP32 prefill reduction and BF16 scaling boundaries.
    // Decode and verifier widths retain their existing arithmetic.
    var useReferencePrefillQKNormalization = true
    private static let compileDecode =
        ProcessInfo.processInfo.environment["AFM_QWEN_COMPILE_GDN_DECODE"] != "0"
            && HardwareInfo.isModelOwnedCompiledDecodeSupported
    private static let compileBatchDecode =
        ProcessInfo.processInfo.environment["AFM_QWEN_COMPILE_BATCH_GDN_DECODE"] == "1"
            && Qwen4ExpGatedDeltaPrework.batchEnabled
    private static let explicitGating =
        ProcessInfo.processInfo.environment["AFM_QWEN_EXPLICIT_GATING"] == "1"
    private static let verifyExplicitGating =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_EXPLICIT_GATING"] == "1"
    private static let verifyLinearSequential =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_LINEAR_SEQUENTIAL"] == "1"
    private static let verifyConvolutionSequential =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_CONV_SEQUENTIAL"] == "1"
    private static let verifyDeltaSequential =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_DELTA_SEQUENTIAL"] == "1"

    let keyDim: Int
    let valueDim: Int
    let keyHeads: Int
    let valueHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let convKernel: Int
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo var norm: Qwen4ExpGatedNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear

    /// Compile the complete functional one-token recurrent block with both
    /// mutable states supplied as inputs and returned as outputs. Keeping the
    /// states explicit prevents a compiled closure from retaining request
    /// cache objects and leaves verification/rollback on the eager path.
    private lazy var compiledDecode = makeCompiledDecode()
    // Batch traces never reuse the singleton compiled-function identity. The
    // bounded model-owned table retains functions, not request cache objects.
    private var compiledBatchDecodes: [Int: @Sendable ([MLXArray]) -> [MLXArray]] = [:]

    // Check immutable checkpoint geometry once, after model loading. Every
    // mutable state is still supplied separately for the current set of rows.
    lazy var supportsGroupedDecode: Bool = {
        guard Self.compileDecode, communityDecode, Qwen4ExpGatedDeltaPrework.enabled,
              Qwen4ExpGatedDeltaPrework.fusedStepEnabled, Qwen4ExpGatedNormFusion.enabled,
              keyHeads == 16, valueHeads == 32, keyHeadDim == 128, valueHeadDim == 128,
              convKernel == 4, conv1d.weight.shape == [8192, 4, 1],
              aLog.shape == [32], dtBias.shape == [32], norm.weight.shape == [128],
              [aLog, dtBias, norm.weight, conv1d.weight].allSatisfy({ $0.dtype == .bfloat16 })
        else { return false }
        return Qwen4ExpModel.supportsColumns(inProjQKV, 2048, 8192)
            && Qwen4ExpModel.supportsColumns(inProjZ, 2048, 4096)
            && Qwen4ExpModel.supportsColumns(inProjA, 2048, 32)
            && Qwen4ExpModel.supportsColumns(inProjB, 2048, 32)
            && Qwen4ExpModel.supportsColumns(outProj, 4096, 2048)
    }()

    // The middle dimension holds independent requests, never a time axis.
    // Only the projections and normalization consume the packed tensor.
    func groupedDecode(_ x: MLXArray, args: [MLXArray]) -> (MLXArray, [MLXArray])? {
        let count = x.dim(1)
        guard let qkv = Qwen4ExpModel.projectColumns(x, layer: inProjQKV, columns: 8192),
              let z = Qwen4ExpModel.projectColumns(x, layer: inProjZ, columns: 4096),
              let a = Qwen4ExpModel.projectColumns(x, layer: inProjA, columns: 32),
              let b = Qwen4ExpModel.projectColumns(x, layer: inProjB, columns: 32)
        else { return nil }
        var updates = [MLXArray]()
        var outputs = [MLXArray]()
        for i in 0..<count {
            let range = i..<(i + 1)
            guard let step = Qwen4ExpGatedDeltaPrework.decodeStep(
                projected: qkv[0..., range], prior: args[2 * i + 3],
                convolutionWeight: conv1d.weight,
                projectedA: a[0..., range], projectedB: b[0..., range],
                aLog: aLog, dtBias: dtBias, state: args[2 * i + 4])
            else { return nil }
            updates.append(step.convolution)
            updates.append(step.state)
            outputs.append(step.output)
        }
        let gate = z.reshaped(1, count, 32, 128)
        let normalized = norm(concatenated(outputs, axis: 1), gate: gate)
        guard let result = Qwen4ExpModel.projectColumns(
            normalized.reshaped(1, count, 4096), layer: outProj, columns: 2048)
        else { return nil }
        return (result, updates)
    }

    private func makeCompiledDecode() -> @Sendable ([MLXArray]) -> [MLXArray] {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let x = arguments[0]
                let prior = arguments[1]
                let recurrentState = arguments[2]
                let b = x.dim(0)
                let l = x.dim(1)
                let projected = qwen4ExpVerificationLinear(
                    self.inProjQKV, x, verificationPolicy: nil,
                    role: .gatedDelta, communityDecode: self.communityDecode)
                let projectedA = qwen4ExpVerificationLinear(
                    self.inProjA, x, verificationPolicy: nil,
                    role: .gatedDelta)
                let projectedB = qwen4ExpVerificationLinear(
                    self.inProjB, x, verificationPolicy: nil,
                    role: .gatedDelta)
                let step: (output: MLXArray, convolution: MLXArray, state: MLXArray)
                if self.keyHeads == 16, self.valueHeads == 32,
                   self.keyHeadDim == 128, self.valueHeadDim == 128, self.convKernel == 4,
                   let fused = Qwen4ExpGatedDeltaPrework.decodeStep(
                       projected: projected, prior: prior, convolutionWeight: self.conv1d.weight,
                       projectedA: projectedA, projectedB: projectedB, aLog: self.aLog,
                       dtBias: self.dtBias, state: recurrentState) {
                    step = fused
                } else {
                    let prework = Qwen4ExpGatedDeltaPrework.call(
                        projected: projected,
                        prior: prior,
                        convolutionWeight: self.conv1d.weight,
                        projectedA: projectedA,
                        projectedB: projectedB,
                        aLog: self.aLog,
                        dtBias: self.dtBias,
                        keyHeads: self.keyHeads,
                        valueHeads: self.valueHeads,
                        keyHeadDimension: self.keyHeadDim,
                        valueHeadDimension: self.valueHeadDim,
                        convolutionKernel: self.convKernel)
                    precondition(
                        prework != nil,
                        "compiled Qwen GDN decode requires the fused one-token prework")
                    let prepared = prework!
                    let delta = gatedDeltaKernel(
                        q: prepared.queries,
                        k: prepared.keys,
                        v: prepared.values,
                        g: prepared.gate,
                        beta: prepared.beta,
                        state: recurrentState)
                    step = (delta.0, prepared.convolutionState, delta.1)
                }
                let z = qwen4ExpVerificationLinear(
                    self.inProjZ, x, verificationPolicy: nil,
                    role: .gatedDelta, communityDecode: self.communityDecode)
                    .reshaped(b, l, self.valueHeads, self.valueHeadDim)
                if self.communityDecode,
                   let output = Qwen4SingletonProjection.gatedProjection(
                       self.outProj, values: step.output, gate: z, weight: self.norm.weight,
                       epsilon: self.norm.eps, sigmoidGate: self.norm.sigmoidGate) {
                    return [output, step.convolution, step.state]
                }
                let output = qwen4ExpVerificationLinear(
                    self.outProj,
                    self.norm(step.output, gate: z).reshaped(b, l, self.valueDim),
                    verificationPolicy: nil,
                    role: .gatedDelta, communityDecode: self.communityDecode)
                return [output, step.convolution, step.state]
            }
        }
        return compile(shapeless: false, body)
    }

    /// Functional verifier capture: the temporary cache exists only while
    /// tracing. Request states and rollback intermediates cross the compiled
    /// boundary explicitly, so no live request cache is retained by the model.
    private lazy var compiledVerification = makeCompiledVerification(.strictSingletonEquivalent)
    private lazy var compiledBatchedVerification = makeCompiledVerification(.batched)

    private func makeCompiledVerification(
        _ policy: MTPVerificationPolicy
    ) -> @Sendable ([MLXArray]) -> [MLXArray] {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let scratch = Qwen4ExpLayerCache()
                scratch[0] = arguments[1]
                scratch[1] = arguments[2]
                let output = self.callSingle(
                    arguments[0], cache: scratch,
                    verificationPolicy: policy)
                let rollback = scratch.gatedDeltaRollback!
                var result = [output, scratch[0]!, scratch[1]!,
                        rollback.projectedQKV, rollback.queries, rollback.keys,
                        rollback.values, rollback.projectedA, rollback.projectedB]
                // Fixed output slots keep the functional boundary independent
                // of whether an optional snapshot was produced.
                result.append(rollback.gate ?? MLXArray.zeros([0]))
                result.append(rollback.beta ?? MLXArray.zeros([0]))
                result.append(rollback.recurrentHistory ?? MLXArray.zeros([0]))
                return result
            }
        }
        return compile(shapeless: false, body)
    }

    init(_ config: Qwen4ExpTextConfiguration, captureRecurrentStates: Bool? = nil) {
        communityDecode = config.modelType == "qwen4_moe_text"
        self.captureRecurrentStates = captureRecurrentStates
            ?? (ProcessInfo.processInfo.environment["AFM_QWEN_MTP_STATE_SNAPSHOTS"] == "1")
        keyHeads = config.linearNumKeyHeads
        valueHeads = config.linearNumValueHeads
        keyHeadDim = config.linearKeyHeadDim
        valueHeadDim = config.linearValueHeadDim
        keyDim = keyHeads * keyHeadDim
        valueDim = valueHeads * valueHeadDim
        convKernel = config.linearConvKernelDim
        let convDim = keyDim * 2 + valueDim
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim,
            kernelSize: convKernel, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(config.hiddenSize, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(config.hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(config.hiddenSize, valueHeads, bias: false)
        _inProjA.wrappedValue = Linear(config.hiddenSize, valueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([valueHeads])
        _aLog.wrappedValue = MLX.log(MLXArray.ones([valueHeads]) * 8)
        _norm.wrappedValue = Qwen4ExpGatedNorm(
            dimensions: valueHeadDim, eps: config.rmsNormEps, gateType: config.outputGateType)
        _outProj.wrappedValue = Linear(valueDim, config.hiddenSize, bias: false)
    }

    func callAsFunction(
        _ x: MLXArray,
        cache: ArraysCache?,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if verificationPolicy != nil,
           x.dim(1) > 1,
           Self.verifyLinearSequential
        {
            return concatenated(
                (0 ..< x.dim(1)).map { position in
                    callSingle(
                        x[0..., position ..< (position + 1), 0...],
                        cache: cache,
                        verificationPolicy: verificationPolicy)
                },
                axis: 1)
        }
        if Self.compileDecode,
           let verificationPolicy,
           x.dim(0) == 1, x.dim(1) > 1,
           x.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth,
           x.dtype == .bfloat16,
           let layerCache = cache as? Qwen4ExpLayerCache,
           supportsCompiledPrework(input: x)
        {
            let convolution = cache?[0] ?? MLXArray.zeros(
                [1, convKernel - 1, keyDim * 2 + valueDim], dtype: x.dtype)
            let recurrent = cache?[1] ?? MLXArray.zeros(
                [1, valueHeads, valueHeadDim, keyHeadDim], dtype: .float32)
            if recurrent.dtype == .float32 {
                let function = verificationPolicy == .strictSingletonEquivalent
                    ? compiledVerification : compiledBatchedVerification
                let verified = function([x, convolution, recurrent])
                layerCache[0] = verified[1]
                layerCache[1] = verified[2]
                layerCache.gatedDeltaRollback = .init(
                    convolutionState: convolution, recurrentState: recurrent,
                    projectedQKV: verified[3], queries: verified[4],
                    keys: verified[5], values: verified[6],
                    projectedA: verified[7], projectedB: verified[8],
                    explicitGating: !Self.verifyDeltaSequential
                        && (Self.explicitGating || Self.verifyExplicitGating))
                if verified[9].size > 0 { layerCache.gatedDeltaRollback?.gate = verified[9] }
                if verified[10].size > 0 { layerCache.gatedDeltaRollback?.beta = verified[10] }
                if verified[11].size > 0 { layerCache.gatedDeltaRollback?.recurrentHistory = verified[11] }
                return verified[0]
            }
        }
        return callSingle(
            x, cache: cache, verificationPolicy: verificationPolicy)
    }

    func uncompiledVerificationForTesting(
        _ input: MLXArray, cache: Qwen4ExpLayerCache,
        policy: MTPVerificationPolicy = .strictSingletonEquivalent
    ) -> MLXArray {
        callSingle(input, cache: cache, verificationPolicy: policy)
    }

    private func callSingle(
        _ x: MLXArray,
        cache: ArraysCache?,
        verificationPolicy: MTPVerificationPolicy?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        // Keep the proven B=1 compiled-function identity unchanged. Opt-in
        // batches have their own shape-specific traces and truly batch-indexed
        // prework. Unknown shapes/verification still use the eager path.
        if qwen4ExpShouldUseCompiledGDNDecode(
            compileEnabled: Self.compileDecode,
            batchSize: b,
            sequenceLength: l,
            hasVerificationPolicy: verificationPolicy != nil,
            batchCompileEnabled: Self.compileBatchDecode),
           supportsCompiledPrework(input: x)
        {
            let convolutionState = cache?[0] ?? MLXArray.zeros(
                [b, convKernel - 1, keyDim * 2 + valueDim], dtype: x.dtype)
            let recurrentState = cache?[1] ?? MLXArray.zeros(
                [b, valueHeads, valueHeadDim, keyHeadDim], dtype: .float32)
            let function: @Sendable ([MLXArray]) -> [MLXArray]
            if b == 1 {
                function = compiledDecode
            } else if let existing = compiledBatchDecodes[b] {
                function = existing
            } else {
                let created = makeCompiledDecode()
                compiledBatchDecodes[b] = created
                function = created
            }
            let decoded = function([x, convolutionState, recurrentState])
            cache?[0] = decoded[1]
            cache?[1] = decoded[2]
            return decoded[0]
        }
        let projected = qwen4ExpVerificationLinear(
            inProjQKV, x, verificationPolicy: verificationPolicy,
            role: .gatedDelta)
        let a = qwen4ExpVerificationLinear(
            inProjA, x, verificationPolicy: verificationPolicy,
            role: .gatedDelta)
        let rawB = qwen4ExpVerificationLinear(
            inProjB, x, verificationPolicy: verificationPolicy,
            role: .gatedDelta)
        let initialConvolutionState = cache?[0] ?? MLXArray.zeros(
            [b, convKernel - 1, keyDim * 2 + valueDim], dtype: x.dtype)
        var prior = initialConvolutionState
        let forceSequentialConvolution = verificationPolicy != nil && l > 1
            && Self.verifyConvolutionSequential
        let fusedPrework = !forceSequentialConvolution
            ? Qwen4ExpGatedDeltaPrework.call(
                projected: projected,
                prior: prior,
                convolutionWeight: conv1d.weight,
                projectedA: a,
                projectedB: rawB,
                aLog: aLog,
                dtBias: dtBias,
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                keyHeadDimension: keyHeadDim,
                valueHeadDimension: valueHeadDim,
                convolutionKernel: convKernel,
                referencePrefillQKNormalization: Qwen4ExpGatedDeltaPrework.shouldUseReferencePrefillNormalization(
                    enabled: useReferencePrefillQKNormalization, batchSize: b,
                    sequenceLength: l, keyHeadDimension: keyHeadDim,
                    valueHeadDimension: valueHeadDim, hasVerificationPolicy: verificationPolicy != nil))
            : nil

        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        if let fusedPrework {
            q = fusedPrework.queries
            k = fusedPrework.keys
            v = fusedPrework.values
            prior = fusedPrework.convolutionState
            cache?[0] = prior
        } else {
            let mixed: MLXArray
            if l > 1,
               forceSequentialConvolution
                    || verificationPolicy == .strictSingletonEquivalent
            {
                var rows = [MLXArray]()
                rows.reserveCapacity(l)
                for position in 0 ..< l {
                    let convInput = concatenated([
                        prior,
                        projected[0..., position ..< (position + 1), 0...],
                    ], axis: 1)
                    prior = convInput[
                        0..., (convInput.dim(1) - convKernel + 1)...]
                    rows.append(silu(conv1d(convInput)))
                }
                cache?[0] = prior
                mixed = concatenated(rows, axis: 1)
            } else {
                let convInput = concatenated([prior, projected], axis: 1)
                cache?[0] = convInput[0..., (convInput.dim(1) - convKernel + 1)...]
                mixed = silu(conv1d(convInput))
            }
            let pieces = MLX.split(mixed, indices: [keyDim, keyDim * 2], axis: -1)
            var normalizedQueries = pieces[0].reshaped(b, l, keyHeads, keyHeadDim)
            var normalizedKeys = pieces[1].reshaped(b, l, keyHeads, keyHeadDim)
            v = pieces[2].reshaped(b, l, valueHeads, valueHeadDim)
            normalizedQueries = normalizedQueries
                * rsqrt((normalizedQueries * normalizedQueries).sum(
                    axis: -1, keepDims: true) + 1e-6)
                * pow(Float(keyHeadDim), -0.5)
            normalizedKeys = normalizedKeys
                * rsqrt((normalizedKeys * normalizedKeys).sum(
                    axis: -1, keepDims: true) + 1e-6)
            q = normalizedQueries
            k = normalizedKeys
        }
        // Keep the recurrent state in FP32. Decode updates one token at a time,
        // while target verification updates several candidate positions in one
        // kernel. A low-precision state would be rounded between decode calls
        // but only after the whole verifier block, changing greedy decisions.
        // FP32 makes the two schedules numerically equivalent without forcing
        // the verifier back to one backbone invocation per token.
        let recurrentState = cache?[1] ?? MLXArray.zeros(
            [b, valueHeads, valueHeadDim, keyHeadDim],
            dtype: .float32)
        let useExplicitGating = Self.explicitGating || (
            verificationPolicy != nil && l > 1
                && Self.verifyExplicitGating
        )
        let useSequentialDelta = verificationPolicy != nil && l > 1 && Self.verifyDeltaSequential
        if verificationPolicy != nil,
           l > 1,
           let layerCache = cache as? Qwen4ExpLayerCache
        {
            layerCache.gatedDeltaRollback = .init(
                convolutionState: initialConvolutionState,
                recurrentState: recurrentState,
                projectedQKV: projected,
                queries: q,
                keys: k,
                values: v,
                projectedA: a,
                projectedB: rawB,
                explicitGating: useExplicitGating && !useSequentialDelta)
            // Preserve the exact gates consumed by forward verification.
            // Recomputing through gatedDeltaUpdate's fused-gating kernel does
            // not preserve the prework kernel's model-dtype rounding points.
            if let fusedPrework, !useSequentialDelta {
                layerCache.gatedDeltaRollback?.gate = fusedPrework.gate
                layerCache.gatedDeltaRollback?.beta = fusedPrework.beta
            } else if useExplicitGating, !useSequentialDelta {
                layerCache.gatedDeltaRollback?.gate = computeGFloat32(aLog, a, dtBias)
                layerCache.gatedDeltaRollback?.beta = sigmoid(rawB)
            }
        }
        let output: MLXArray
        let state: MLXArray
        if verificationPolicy == nil,
           let capture = (cache as? Qwen4ExpLayerCache)?.prefillCapture,
           fusedPrework != nil || useExplicitGating,
           let captured = gatedDeltaKernelWithBoundary(
                q: q, k: k, v: v,
                g: fusedPrework?.gate ?? computeGFloat32(aLog, a, dtBias),
                beta: fusedPrework?.beta ?? sigmoid(rawB),
                state: recurrentState, boundary: capture.keep)
        {
            let history = concatenated([
                initialConvolutionState, projected[0..., ..<capture.keep, 0...],
            ], axis: 1)
            capture.arrays[0] = history[0..., (history.dim(1) - convKernel + 1)...]
            capture.arrays[1] = captured.boundary
            output = captured.output
            state = captured.state
        } else if useSequentialDelta
        {
            var currentState = recurrentState
            var rows = [MLXArray]()
            rows.reserveCapacity(l)
            for position in 0 ..< l {
                let result = gatedDeltaUpdate(
                    q: q[0..., position ..< (position + 1), 0..., 0...],
                    k: k[0..., position ..< (position + 1), 0..., 0...],
                    v: v[0..., position ..< (position + 1), 0..., 0...],
                    a: a[0..., position ..< (position + 1), 0...],
                    b: rawB[0..., position ..< (position + 1), 0...],
                    ALog: aLog, dtBias: dtBias,
                    state: currentState, useKernel: true)
                rows.append(result.0)
                currentState = result.1
            }
            output = concatenated(rows, axis: 1)
            state = currentState
        } else if captureRecurrentStates,
                  verificationPolicy != nil, b == 1, l > 1,
                  l <= VerifyWidthLinear.maximumAcceleratedWidth,
                  recurrentState.dtype == .float32,
                  keyHeadDim.isMultiple(of: 32),
                  (fusedPrework != nil || useExplicitGating),
                  let layerCache = cache as? Qwen4ExpLayerCache
        {
            let captured = gatedDeltaKernelWithStateHistory(
                q: q, k: k, v: v,
                g: fusedPrework?.gate ?? computeGFloat32(aLog, a, dtBias),
                beta: fusedPrework?.beta ?? sigmoid(rawB), state: recurrentState)
            output = captured.output
            state = captured.state
            layerCache.gatedDeltaRollback?.recurrentHistory = captured.history
        } else if let fusedPrework {
            (output, state) = gatedDeltaKernel(
                q: q, k: k, v: v,
                g: fusedPrework.gate,
                beta: fusedPrework.beta,
                state: recurrentState)
        } else if useExplicitGating {
            (output, state) = gatedDeltaKernel(
                q: q, k: k, v: v,
                g: computeGFloat32(aLog, a, dtBias),
                beta: sigmoid(rawB),
                state: recurrentState)
        } else {
            (output, state) = gatedDeltaUpdate(
                q: q, k: k, v: v,
                a: a, b: rawB,
                ALog: aLog, dtBias: dtBias,
                state: recurrentState, useKernel: true)
        }
        cache?[1] = state
        let z = qwen4ExpVerificationLinear(
            inProjZ, x, verificationPolicy: verificationPolicy,
            role: .gatedDelta)
            .reshaped(b, l, valueHeads, valueHeadDim)
        return qwen4ExpVerificationLinear(
            outProj,
            norm(output, gate: z).reshaped(b, l, valueDim),
            verificationPolicy: verificationPolicy,
            role: .gatedDelta)
    }

    /// The compiled closure contains the narrow fused prework kernel, so its
    /// eligibility must be established before MLX traces that closure. A
    /// precondition inside the trace turns otherwise-supported tiny/FP32
    /// models into a process trap instead of taking the ordinary eager path.
    private func supportsCompiledPrework(input: MLXArray) -> Bool {
        let channels = keyDim * 2 + valueDim
        return qwen4ExpSupportsCompiledGDNPrework(
            inputDType: input.dtype,
            convolutionWeightDType: conv1d.weight.dtype,
            convolutionWeightShape: conv1d.weight.shape,
            qkvProjectionWeightDType: inProjQKV.weight.dtype,
            aProjectionWeightDType: inProjA.weight.dtype,
            bProjectionWeightDType: inProjB.weight.dtype,
            aLogDType: aLog.dtype,
            dtBiasDType: dtBias.dtype,
            channels: channels,
            keyHeadDimension: keyHeadDim,
            valueHeadDimension: valueHeadDim,
            convolutionKernel: convKernel)
    }

    /// Conservative preflight for ordinary one-row boundary capture. Keep
    /// unsupported dtype/geometry on split prefill, before touching any cache.
    func supportsPrefillCapture(width: Int, dtype: DType, cache: Qwen4ExpLayerCache) -> Bool {
        let channels = keyDim * 2 + valueDim
        guard Qwen4ExpGatedDeltaPrework.enabled,
              supportsGatedDeltaBoundaryCapture(width: width, keyDimension: keyHeadDim,
                  valueDimension: valueHeadDim, stateType: cache[1]?.dtype ?? .float32),
              qwen4ExpSupportsCompiledGDNPrework(inputDType: dtype,
                  convolutionWeightDType: conv1d.weight.dtype,
                  convolutionWeightShape: conv1d.weight.shape,
                  qkvProjectionWeightDType: inProjQKV.weight.dtype,
                  aProjectionWeightDType: inProjA.weight.dtype,
                  bProjectionWeightDType: inProjB.weight.dtype,
                  aLogDType: aLog.dtype, dtBiasDType: dtBias.dtype,
                  channels: channels, keyHeadDimension: keyHeadDim,
                  valueHeadDimension: valueHeadDim, convolutionKernel: convKernel),
              aLog.shape == [valueHeads], dtBias.shape == [valueHeads]
        else { return false }
        if let prior = cache[0], prior.shape != [1, convKernel - 1, channels]
            || prior.dtype != dtype { return false }
        if let recurrent = cache[1],
           recurrent.shape != [1, valueHeads, valueHeadDim, keyHeadDim] { return false }
        return true
    }

    /// Restore the recurrent cache to the committed prefix of a target
    /// verification window. All large affine projections were already
    /// computed by the verifier; only convolution normalization and the
    /// recurrent state transition are replayed.
    func rollbackTargetVerification(
        cache: Qwen4ExpLayerCache,
        keeping keep: Int
    ) {
        precondition(canRollbackTargetVerification(cache: cache, keeping: keep))
        let rollback = cache.gatedDeltaRollback!

        let convolutionHistory = concatenated([
            rollback.convolutionState,
            rollback.projectedQKV[0..., ..<keep, 0...],
        ], axis: 1)
        let convolutionState = convolutionHistory[
            0..., (convolutionHistory.dim(1) - convKernel + 1)..., 0...]
        if let history = rollback.recurrentHistory, keep <= history.dim(0) {
            cache[0] = convolutionState
            // Array-index take is a Gather, not a slice view: the next cache
            // owns only one state, not the whole speculative history buffer.
            cache[1] = take(history, MLXArray(Int32(keep - 1)), axis: 0)
            cache.gatedDeltaRollback = nil
            return
        }
        let projectedA = rollback.projectedA[0..., ..<keep, 0...]
        let projectedB = rollback.projectedB[0..., ..<keep, 0...]
        let queries = rollback.queries[0..., ..<keep, 0..., 0...]
        let keys = rollback.keys[0..., ..<keep, 0..., 0...]
        let values = rollback.values[0..., ..<keep, 0..., 0...]
        let state: MLXArray
        if let gate = rollback.gate, let beta = rollback.beta {
            state = gatedDeltaKernel(
                q: queries, k: keys, v: values,
                g: gate[0..., ..<keep, 0...], beta: beta[0..., ..<keep, 0...],
                state: rollback.recurrentState).1
        } else if rollback.explicitGating {
            state = gatedDeltaKernel(
                q: queries,
                k: keys,
                v: values,
                g: computeGFloat32(aLog, projectedA, dtBias),
                beta: sigmoid(projectedB),
                state: rollback.recurrentState).1
        } else {
            state = gatedDeltaUpdate(
                q: queries,
                k: keys,
                v: values,
                a: projectedA,
                b: projectedB,
                ALog: aLog,
                dtBias: dtBias,
                state: rollback.recurrentState,
                useKernel: true).1
        }
        cache[0] = convolutionState
        cache[1] = state
        cache.gatedDeltaRollback = nil
    }

    func canRollbackTargetVerification(
        cache: Qwen4ExpLayerCache,
        keeping keep: Int
    ) -> Bool {
        guard let rollback = cache.gatedDeltaRollback, keep > 0 else { return false }
        return keep <= rollback.projectedQKV.dim(1)
            && keep <= rollback.queries.dim(1)
            && keep <= rollback.keys.dim(1)
            && keep <= rollback.values.dim(1)
            && keep <= rollback.projectedA.dim(1)
            && keep <= rollback.projectedB.dim(1)
    }
}

// MARK: - MoE

private final class Qwen4ExpMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, verificationPolicy: nil)
    }

    func callAsFunction(
        _ x: MLXArray,
        verificationPolicy: MTPVerificationPolicy?
    ) -> MLXArray {
        let gate = qwen4ExpVerificationLinear(
            gateProj, x, verificationPolicy: verificationPolicy, role: .expert)
        let up = qwen4ExpVerificationLinear(
            upProj, x, verificationPolicy: verificationPolicy, role: .expert)
        return qwen4ExpVerificationLinear(
            downProj, silu(gate) * up,
            verificationPolicy: verificationPolicy, role: .expert)
    }
}

enum Qwen4SharedDecode {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SHARED_DECODE"] != "0"
        && ProcessInfo.processInfo.environment["AFM_QWEN4_SHARED_GATE"] != "0"

    private static let header = Qwen4SharedDown.projectionHeader
    private static let gateUp = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub", "sw", "ss", "sb", "table"],
        outputNames: ["active"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint group = thread_position_in_grid.x / 32;
            if (group == 0) {
                const T z = shared_projection<T,2048,8,SHARED_BITS>(x, sw, ss, sb, 0, lane);
                if (!lane) active[512] = table[as_type<ushort>(z)];
            } else {
                const uint row = group - 1;
                const T a = shared_projection<T,2048,16,SHARED_BITS>(x, gw, gs, gb, row, lane);
                const T b = shared_projection<T,2048,16,SHARED_BITS>(x, uw, us, ub, row, lane);
                if (!lane) {
                    const T s = a * table[as_type<ushort>(a)];
                    active[row] = s * b;
                }
            }
        """, header: header)
    private static let parallelEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PARALLEL_SHARED"] != "0"

    // Two SIMD groups own the same row. Keep each dot product's original
    // traversal, then join the BF16 values once before the down projection.
    private static let parallelGateUp = MLXFast.metalKernel(
        name: "qwen4_shared_pair",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub", "sw", "ss", "sb", "table"],
        outputNames: ["active"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            if (GROUPED) {
                x += thread_position_in_grid.y * 2048;
                active += thread_position_in_grid.y * 513;
            }
            const uint sg = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.x;
            threadgroup T pair[2];
            if (row == 512) {
                if (sg == 0) {
                    const T z = shared_projection<T,2048,8,SHARED_BITS>(x, sw, ss, sb, 0, lane);
                    if (!lane) active[512] = table[as_type<ushort>(z)];
                }
                return;
            }
            const T value = shared_projection<T,2048,16,SHARED_BITS>(
                x, sg ? uw : gw, sg ? us : gs, sg ? ub : gb, row, lane);
            if (!lane) pair[sg] = value;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!sg && !lane) {
                const T gate = pair[0];
                const T silu = gate * table[as_type<ushort>(gate)];
                active[row] = silu * pair[1];
            }
        """, header: header)

    private static let downKernel = MLXFast.metalKernel(
        name: "qwen4_shared_down",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            const T a = shared_projection<T,512,16,SHARED_BITS>(x, w, scales, biases, row, lane);
            if (!lane) result[row] = x[512] * a;
        """, header: header)

    static func call(_ x: MLXArray, routed: MLXArray, gate: Linear, up: Linear,
                     down: Linear, score: Linear, parallelForTesting: Bool? = nil) -> MLXArray? {
        guard routed.shape == x.shape, routed.dtype == x.dtype,
              let shared = prepare(x, gate: gate, up: up, down: down, score: score,
                                   parallelForTesting: parallelForTesting) else { return nil }
        let d = shared.projection
        let b = downKernel([shared.activation, d.weight, d.scales, d.biases!],
            template: [("T", x.dtype), ("SHARED_BITS", d.bits)],
            grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
        return routed + b
    }

    static func prepare(_ x: MLXArray, gate: Linear, up: Linear, down: Linear, score: Linear,
                        parallelForTesting: Bool? = nil, rows: Int = 1) -> Qwen4SharedDown? {
        guard enabled, (1...8).contains(rows), x.shape == [1, rows, 2048], x.dtype == .bfloat16,
              Device.defaultDevice().deviceType == .gpu,
              let g = gate as? QuantizedLinear, let u = up as? QuantizedLinear,
              let d = down as? QuantizedLinear, let s = score as? QuantizedLinear
        else { return nil }
        let bits = g.bits
        guard bits == 4 || bits == 8 else { return nil }
        for (layer, n, k) in [(g, 512, 2048), (u, 512, 2048), (d, 2048, 512), (s, 1, 2048)] {
            let group = bits == 8 && n != 1 ? 128 : 64
            guard type(of: layer) == QuantizedLinear.self, layer.mode == .affine,
                  layer.bits == bits, layer.groupSize == group, layer.bias == nil,
                  layer.weight.dtype == .uint32, layer.weight.shape == [n, k / (32 / bits)],
                  layer.scales.dtype == x.dtype, layer.scales.shape == [n, k / group],
                  layer.biases?.dtype == x.dtype, layer.biases?.shape == layer.scales.shape
            else { return nil }
        }
        // The last element holds the scalar sigmoid gate. Leave the
        // routed sum independent until both branches have finished.
        let parallel = parallelForTesting ?? parallelEnabled
        guard parallel || rows == 1 else { return nil }
        let threads = parallel ? 64 : 32
        let a = (parallel ? parallelGateUp : gateUp)(
            [x, g.weight, g.scales, g.biases!, u.weight, u.scales, u.biases!,
             s.weight, s.scales, s.biases!, Qwen4ExpHyperConnectionFusion.sigmoidTableBF16],
            template: [("T", x.dtype), ("SHARED_BITS", d.bits), ("GROUPED", rows > 1)],
            grid: (513 * threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[513 * rows]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
        return Qwen4SharedDown(activation: a, projection: d)
    }
}

enum Qwen4ExpSharedExpertGate {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SHARED_GATE"] != "0"

    // Affine Q4 qmv arithmetic from Apple's MLX quantized.h (MIT).
    private static let singleGate = MLXFast.metalKernel(
        name: "qwen4_shared_gate",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["gateOut"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const device ushort* packed = (const device ushort*)w;
            float result = 0.0f;
            for (uint k = lane * 8; k < 2048; k += 256) {
                float sum = 0.0f, dot = 0.0f;
                for (uint j = 0; j < 8; j += 4) {
                    const uint p = k + j;
                    const ushort code = packed[p / 4];
                    sum += x[p] + x[p+1] + x[p+2] + x[p+3];
                    dot += float(x[p]) * (code & 15) + (float(x[p+1]) / 16.0f) * (code & 240)
                        + (float(x[p+2]) / 256.0f) * (code & 3840)
                        + (float(x[p+3]) / 4096.0f) * (code & 61440);
                }
                result += float(scales[k / 64]) * dot + sum * float(biases[k / 64]);
            }
            result = simd_sum(result);
            if (lane == 0) gateOut[0] = T(result);
        """)

    static func call(_ x: MLXArray, _ sharedExpertGate: Linear) -> MLXArray? {
        guard enabled, x.shape == [1, 1, 2048], x.dtype == .bfloat16,
              Device.defaultDevice().deviceType == .gpu,
              let layer = sharedExpertGate as? QuantizedLinear,
              type(of: layer) == QuantizedLinear.self, layer.mode == .affine,
              layer.bits == 4, layer.groupSize == 64, layer.bias == nil,
              layer.weight.dtype == .uint32, layer.weight.shape == [1, 256],
              layer.scales.dtype == x.dtype, layer.scales.shape == [1, 32],
              let biases = layer.biases, biases.dtype == x.dtype, biases.shape == [1, 32]
        else { return nil }
        return Self.singleGate(
            [x, layer.weight, layer.scales, biases], template: [("T", x.dtype)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, 1, 1]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }
}

// The oMLX qwen35_moe_router schedule spreads rows across the GPU.
// Keep MLX gemv's lane traversal and shuffle tree for each expert.
enum Qwen4RouterProjection {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_ROUTER_PROJECTION"] != "0"

    private static let projection = MLXFast.metalKernel(
        name: "qwen4_router_gemv", inputNames: ["input", "matrix"], outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            float acc = 0.0f;
            for (uint column = 4 * lane; column < 2048; column += 128) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    acc += float(input[column + j]) * float(matrix[2048 * row + column + j]);
            }
            #pragma unroll
            for (ushort k = 16; k > 0; k >>= 1) acc += simd_shuffle_down(acc, k);
            if (lane == 0) result[row] = T(acc);
        """)
    private static let vectorEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_VECTOR_ROUTER"] != "0"

    // Each load is four adjacent BF16 values. Retain the exact lane
    // traversal and ordered 64-term dot before the shuffle reduction.
    private static let vectorProjection = MLXFast.metalKernel(
        name: "qwen4_router_vec", inputNames: ["input", "matrix"], outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            if (GROUPED) {
                input += thread_position_in_grid.y * 2048;
                result += thread_position_in_grid.y * 256;
            }
            using Vec = metal::vec<T, 4>;
            const device Vec* x = (const device Vec*)input;
            const device Vec* w = (const device Vec*)matrix + 512 * row;
            float acc = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                const float4 a = float4(x[32 * i + lane]);
                const float4 b = float4(w[32 * i + lane]);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) acc += a[j] * b[j];
            }
            #pragma unroll
            for (ushort k = 16; k > 0; k >>= 1) acc += simd_shuffle_down(acc, k);
            if (lane == 0) result[row] = T(acc);
        """)

    static func call(
        _ x: MLXArray, _ gate: Linear, vectorForTesting: Bool? = nil, rows: Int = 1
    ) -> MLXArray? {
        guard enabled, (1...8).contains(rows), rows == 1 || (vectorForTesting ?? vectorEnabled),
              x.shape == [1, rows, 2048], x.dtype == .bfloat16,
              type(of: gate) == Linear.self, gate.bias == nil,
              gate.weight.dtype == .bfloat16, gate.weight.shape == [256, 2048],
              Device.defaultDevice().deviceType == .gpu else { return nil }
        let kernel = (vectorForTesting ?? vectorEnabled) ? vectorProjection : projection
        return kernel([x, gate.weight], template: [("T", x.dtype), ("GROUPED", rows > 1)],
            grid: (256 * 32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, rows, 256]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }
}

enum Qwen4RegisterRouter {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_REGISTER_ROUTER"] != "0"
        && ProcessInfo.processInfo.environment["AFM_QWEN_FUSED_MOE_ROUTER"] != "0"

    private static let registerRouter = MLXFast.metalKernel(
        name: "qwen4_register_router", inputNames: ["logits"], outputNames: ["indices", "scores"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            if (GROUPED) {
                logits += thread_position_in_grid.y * 256;
                indices += thread_position_in_grid.y * 8;
                scores += thread_position_in_grid.y * 8;
            }
            float values[8];
            uint keys[8];
            float best = -INFINITY;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const uint index = (j / 4) * 128 + lane * 4 + j % 4;
                const float v = float(logits[index]);
                values[j] = v;
                best = max(best, v);
                // Encode the BF16 ordinal and reverse expert index as
                // a single key. The smallest index wins equal logits.
                const uint raw = as_type<uint>(v) >> 16;
                const uint ord = v == 0.0f ? 32768u : ((raw & 32768u) ? 65535u - raw : raw | 32768u);
                keys[j] = v > -INFINITY ? (ord << 8) | (255u - index) : 0u;
            }
            const float peak = simd_max(best);
            // Match the two 128-value reductions of the precise softmax.
            float subtotal = 0.0f;
            #pragma unroll
            for (uint g = 0; g < 2; ++g) {
                float acc = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) acc += fast::exp(values[4 * g + j] - peak);
                const float group_sum = simd_sum(acc);
                if (lane == g) subtotal = group_sum;
            }
            const float norm = 1.0f / simd_sum(subtotal);
            uint index = 0u;
            #pragma unroll
            for (uint rank = 0; rank < 8; ++rank) {
                uint candidate = keys[0];
                #pragma unroll
                for (uint j = 1; j < 8; ++j) candidate = max(candidate, keys[j]);
                const uint winner = simd_max(candidate);
                if (lane == rank) index = 255u - (winner & 255u);
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    if (keys[j] == winner) keys[j] = 0u;
                }
            }
            float w = float(T(fast::exp(float(logits[index]) - peak) * norm));
            float total = 0.0f;
            #pragma unroll
            for (ushort i = 0; i < 8; ++i) total = float(T(simd_shuffle(w,i) + total));
            if (lane < 8) {
                indices[lane] = index;
                scores[lane] = T(w / float(T(total)));
            }
        """)

    static func call(logits: MLXArray, topK: Int, rows: Int = 1) -> (indices: MLXArray, scores: MLXArray)? {
        guard enabled, topK == 8, (1...8).contains(rows), logits.shape == [1, rows, 256],
              logits.dtype == .bfloat16, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let out = registerRouter([logits], template: [("T", logits.dtype), ("GROUPED", rows > 1)],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, rows, 8], [1, rows, 8]], outputDTypes: [.uint32, logits.dtype],
            cacheConfiguration: true)
        return (out[0], out[1])
    }
}

private final class Qwen4ExpSparseMoE: Module, UnaryLayer {
    private static let confirmCombined: Void = {
        if ProcessInfo.processInfo.environment["AFM_QWEN4_TRACE_EXPERTS"] == "1" {
            print("Qwen4 combined expert down active")
        }
    }()
    private static let combinedDownEnabled: Bool = {
        if let override = ProcessInfo.processInfo.environment["AFM_QWEN4_COMBINED_DOWN"] {
            return override == "1"
        }
        #if canImport(Metal)
        return MTLCreateSystemDefaultDevice()?.name == "Apple M3 Ultra"
        #else
        return false
        #endif
    }()

    private static let fusedSharedExpert =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_FUSED_SHARED_EXPERT"] == "1"
    private static let reportSharedExpertTrace =
        ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
    private static let fusedVerifyRouter =
        QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_FUSED_ROUTER"] == "1"
    private static let group64FusedVerifyExperts =
        QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_GROUP64_EXPERT_ROWS"] == "1"
    let topK: Int
    let normalize: Bool
    @ModuleInfo var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4ExpMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ config: Qwen4ExpTextConfiguration) {
        topK = config.numExpertsPerToken
        normalize = config.normTopKProbability
        _gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts)
        _sharedExpert.wrappedValue = Qwen4ExpMLP(
            dimensions: config.hiddenSize,
            hiddenDimensions: config.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
    }

    /// Recording-only prefill trace. Keep the router and expert dispatch
    /// decisions identical to ordinary generation; never use this in serving.
    func prefillStageTraceForTesting(
        _ x: MLXArray, routerPadTo: Int? = nil
    ) -> [(String, MLXArray)] {
        let routerInput: MLXArray
        if let routerPadTo, routerPadTo > x.dim(1) {
            routerInput = concatenated([x, MLXArray.zeros(
                [x.dim(0), routerPadTo - x.dim(1), x.dim(2)], dtype: x.dtype)], axis: 1)
        } else {
            routerInput = x
        }
        let projected = qwen4ExpVerificationLinear(gate, routerInput,
            verificationPolicy: nil, role: .expert)
        let logits = projected[0..., ..<x.dim(1)]
        let indices: MLXArray
        let scores: MLXArray
        if normalize, let fused = qwenFusedSoftmaxTopK(logits: logits, topK: topK) {
            indices = fused.indices
            scores = fused.scores
        } else {
            let probabilities = MLX.softmax(logits, axis: -1, precise: true)
            indices = MLX.argPartition(-probabilities,
                kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
            var stockScores = MLX.takeAlong(probabilities, indices, axis: -1)
            if normalize {
                stockScores = stockScores / stockScores.sum(axis: -1, keepDims: true)
            }
            scores = stockScores
        }
        let routed: MLXArray
        if let fused = switchMLP.qwenAffineDecode(x, indices: indices, scores: scores) {
            routed = fused
        } else {
            routed = (switchMLP(x, indices) * scores[.ellipsis, .newAxis]).sum(axis: -2)
        }
        let sharedGate = qwen4ExpVerificationLinear(sharedExpertGate, x,
            verificationPolicy: nil, role: .expert)
        let sharedBody = sharedExpert(x, verificationPolicy: nil)
        let shared = sigmoid(sharedGate) * sharedBody
        return [("router_logits", logits), ("route_indices", indices),
            ("route_scores", scores), ("routed_output", routed),
            ("shared_gate", sharedGate), ("shared_body", sharedBody),
            ("shared_output", shared), ("moe_output", routed + shared)]
    }

    func groupedExperts(_ x: MLXArray) -> MLXArray? {
        let rows = x.dim(1)
        guard normalize, Self.combinedDownEnabled,
              let logits = Qwen4RouterProjection.call(x, gate, rows: rows),
              let route = Qwen4RegisterRouter.call(logits: logits, topK: topK, rows: rows),
              let shared = Qwen4SharedDecode.prepare(x, gate: sharedExpert.gateProj,
                up: sharedExpert.upProj, down: sharedExpert.downProj, score: sharedExpertGate, rows: rows)
        else { return nil }
        return switchMLP.qwenAffineDecode(x, indices: route.indices, scores: route.scores,
            communityDecode: true, communityShared: shared)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, verificationPolicy: nil)
    }

    /// Keep AR projections/shared experts independent; co-schedule only the
    /// routed expert stages. The router uses the same row-local softmax/top-k
    /// kernel and order as AR, not the generic argPartition verification path.
    func independentAffineRows(_ x: MLXArray, coalescedShared: Bool = false) -> MLXArray? {
        guard normalize, x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16,
              (2...VerifyWidthLinear.maximumAcceleratedWidth).contains(x.dim(1))
        else { return nil }
        let rows = (0..<x.dim(1)).map { x[0..., $0..<($0 + 1), 0...] }
        let logits = VerifyWidthLinear.independentAffineQ8Rows(gate, x) ?? concatenated(rows.map {
            qwen4ExpVerificationLinear(gate, $0, verificationPolicy: nil, role: .expert)
        }, axis: 1)
        guard let routes = qwenFusedVerifySoftmaxTopK(logits: logits, topK: topK) else { return nil }
        if coalescedShared, Self.fusedSharedExpert,
           let gate = sharedExpert.gateProj as? QuantizedLinear,
           let up = sharedExpert.upProj as? QuantizedLinear,
           let down = sharedExpert.downProj as? QuantizedLinear {
            let sharedGate = qwen4ExpVerificationLinear(
                sharedExpertGate, x, verificationPolicy: .strictSingletonEquivalent,
                role: .expert)
            if let result = switchMLP.qwenIndependentAffineRows(
                x, indices: routes.indices, scores: routes.scores,
                sharedExpertDown: .init(projection: down, score: sigmoid(sharedGate)),
                sharedExpertGateUp: .init(gate: gate, up: up)) {
                if Self.reportSharedExpertTrace {
                    print("[QwenSharedExpertFusion] trace selected width=\(x.dim(1))")
                }
                return result
            }
        }
        guard let routed = switchMLP.qwenIndependentAffineRows(
                x, indices: routes.indices, scores: routes.scores)
        else { return nil }
        let shared: MLXArray
        if coalescedShared {
            // Strict projection helpers retain singleton reductions and fall
            // back to independent rows where the exact kernel is unavailable.
            let sharedGate = qwen4ExpVerificationLinear(
                sharedExpertGate, x, verificationPolicy: .strictSingletonEquivalent,
                role: .expert)
            shared = sigmoid(sharedGate)
                * sharedExpert(x, verificationPolicy: .strictSingletonEquivalent)
        } else {
            shared = concatenated(rows.map { row in
                let sharedGate = qwen4ExpVerificationLinear(
                    sharedExpertGate, row, verificationPolicy: nil, role: .expert)
                return sigmoid(sharedGate) * sharedExpert(row, verificationPolicy: nil)
            }, axis: 1)
        }
        return routed + shared
    }

    func callAsFunction(
        _ x: MLXArray,
        verificationPolicy: MTPVerificationPolicy?
    ) -> MLXArray {
        let projectedGate = verificationPolicy == nil ? Qwen4RouterProjection.call(x, gate) : nil
        let logits = projectedGate ?? qwen4ExpVerificationLinear(
            gate, x, verificationPolicy: verificationPolicy, role: .expert)
        let fusedRouting: (indices: MLXArray, scores: MLXArray)?
        if normalize && verificationPolicy == nil {
            fusedRouting = Qwen4RegisterRouter.call(logits: logits, topK: topK)
                ?? qwenFusedSoftmaxTopK(logits: logits, topK: topK)
        } else if normalize && verificationPolicy == .batched && Self.fusedVerifyRouter {
            fusedRouting = qwenFusedVerifySoftmaxTopK(logits: logits, topK: topK)
        } else {
            fusedRouting = nil
        }
        let indices: MLXArray
        let scores: MLXArray
        if let fusedRouting {
            indices = fusedRouting.indices
            scores = fusedRouting.scores
        } else {
            let probabilities = MLX.softmax(logits, axis: -1, precise: true)
            indices = MLX.argPartition(
                -probabilities, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
            var stockScores = MLX.takeAlong(probabilities, indices, axis: -1)
            if normalize {
                stockScores = stockScores
                    / stockScores.sum(axis: -1, keepDims: true)
            }
            scores = stockScores
        }
        if Self.combinedDownEnabled, verificationPolicy == nil,
           let shared = Qwen4SharedDecode.prepare(x, gate: sharedExpert.gateProj,
               up: sharedExpert.upProj, down: sharedExpert.downProj, score: sharedExpertGate),
           let output = switchMLP.qwenAffineDecode(x, indices: indices, scores: scores,
               communityDecode: true, communityShared: shared) {
            _ = Self.confirmCombined
            return output
        }

        let fusedRouted: MLXArray?
        if verificationPolicy == nil {
            fusedRouted = switchMLP.qwenAffineDecode(
                x, indices: indices, scores: scores, communityDecode: true)
                ?? switchMLP.qwen4Prefill(x, indices: indices, scores: scores)
        } else if verificationPolicy == .batched && Self.group64FusedVerifyExperts {
            fusedRouted = switchMLP.qwenIndependentAffineRows(
                x, indices: indices, scores: scores, allowGroup64: true)
        } else {
            fusedRouted = nil
        }
        let routed: MLXArray
        if let fusedRouted {
            routed = fusedRouted
        } else {
            let routedExperts = verificationPolicy == .strictSingletonEquivalent
                ? switchMLP.targetVerifyPreservingSingletonRows(x, indices)
                : (verificationPolicy == .batched
                    ? switchMLP.sortedVerificationRows(x, indices)
                    : switchMLP(x, indices))
            routed = (routedExperts * scores[.ellipsis, .newAxis]).sum(axis: -2)
        }
        if verificationPolicy == nil, let output = Qwen4SharedDecode.call(
            x, routed: routed, gate: sharedExpert.gateProj, up: sharedExpert.upProj,
            down: sharedExpert.downProj, score: sharedExpertGate) {
            return output
        }
        let sharedGate = (verificationPolicy == nil
            ? Qwen4ExpSharedExpertGate.call(x, sharedExpertGate) : nil)
            ?? qwen4ExpVerificationLinear(sharedExpertGate, x,
                verificationPolicy: verificationPolicy, role: .expert)
        let shared = sharedExpert(x, verificationPolicy: verificationPolicy)
        return routed + sigmoid(sharedGate) * shared
    }
}

// MARK: - PLE n-gram embedding

/// Request-local graph-construction barrier. Adapted from David Dalcu's
/// MIT-licensed mlx-serve `flushDeferredPle` (1ec580a8, transformer.zig).
/// A leaf is privately allocated, then filled exactly once BEFORE any graph
/// consuming it is dispatched. It is never shared across forwards or requests.
/// This lets CPU graph construction overlap the already-dispatched MTP drafts.
final class Qwen4ExpDeferredPLE {
    private var fills: [() -> Void] = []

    func embedding(shape: [Int], load: @escaping () -> MLXArray) -> MLXArray {
        // Construct a realized leaf, not lazy zeros that an evaluator could
        // overwrite. Keep it alive in both the downstream graph and the fill.
        let count = shape.reduce(1, *)
        let leaf = MLXArray(Data(count: count * 2), shape, dtype: .bfloat16)
        fills.append {
            let gathered = load()
            precondition(gathered.shape == shape && gathered.dtype == .bfloat16)
            let source = gathered.asData(access: .noCopy)
            let destination = leaf.asData(access: .noCopy)
            source.data.withUnsafeBytes { src in
                destination.data.withUnsafeBytes { dst in
                    // MLX owns this private mutable storage. No consumer has
                    // been evaluated yet; do not use Data's copy-on-write API.
                    UnsafeMutableRawPointer(mutating: dst.baseAddress!).copyMemory(
                        from: src.baseAddress!, byteCount: count * 2)
                }
            }
        }
        return leaf
    }

    func flush() {
        let pending = fills
        fills.removeAll(keepingCapacity: true)
        for fill in pending { fill() }
    }
}

private let qwen4SplitMixGamma: UInt64 = 0x9E3779B97F4A7C15
private let qwen4SplitMixM1: UInt64 = 0xBF58476D1CE4E5B9
private let qwen4SplitMixM2: UInt64 = 0x94D049BB133111EB

private func qwen4SplitMix64(_ input: UInt64) -> UInt64 {
    var value = input &+ qwen4SplitMixGamma
    value = (value ^ (value >> 30)) &* qwen4SplitMixM1
    value = (value ^ (value >> 27)) &* qwen4SplitMixM2
    return value ^ (value >> 31)
}

private func qwen4IsPrime(_ value: Int) -> Bool {
    if value < 2 { return false }
    if value % 2 == 0 { return value == 2 }
    var divisor = 3
    while divisor * divisor <= value {
        if value % divisor == 0 { return false }
        divisor += 2
    }
    return true
}

private func qwen4NthPrime(after start: Int, count: Int) -> Int {
    var result = start
    for _ in 0 ..< count {
        result += 1
        while !qwen4IsPrime(result) { result += 1 }
    }
    return result
}

/// Compute mapped-table row IDs on the host without constructing an MLX graph
/// that must immediately synchronize back to the CPU for disk I/O.
///
/// `previous` and `input` are row-major `[batch, sequence]` buffers. The
/// returned row IDs are `[batch, inputLength, heads]`, also row-major.
func qwen4MappedNGramRowIDs(
    previous: [Int64],
    input: [Int64],
    batchSize: Int,
    inputLength: Int,
    contextLength: Int,
    ngramSize: Int,
    headsPerNgram: Int,
    eosTokenID: Int64,
    headSizes: [Int64],
    headOffsets: [Int64],
    multipliers: [Int64]
) -> (rowIDs: [Int64], nextHistory: [Int64]) {
    let headCount = contextLength * headsPerNgram
    precondition(previous.count == batchSize * contextLength)
    precondition(input.count == batchSize * inputLength)
    precondition(headSizes.count == headCount)
    precondition(headOffsets.count == headCount)
    precondition(multipliers.count == ngramSize)

    var rowIDs = [Int64]()
    rowIDs.reserveCapacity(batchSize * inputLength * headCount)
    var nextHistory = [Int64]()
    nextHistory.reserveCapacity(batchSize * contextLength)

    for batch in 0 ..< batchSize {
        let previousStart = batch * contextLength
        let inputStart = batch * inputLength
        var sequence = Array(previous[previousStart ..< previousStart + contextLength])
        sequence.append(contentsOf: input[inputStart ..< inputStart + inputLength])

        var lastEOS = -1
        for position in sequence.indices {
            let token = sequence[position]
            if position >= contextLength {
                let segmentPosition = position - (lastEOS + 1)
                for order in 2 ... ngramSize {
                    var mixed = token &* multipliers[0]
                    for shift in 1 ..< order {
                        let shifted = segmentPosition >= shift && position >= shift
                            ? sequence[position - shift]
                            : eosTokenID
                        mixed ^= shifted &* multipliers[shift]
                    }

                    let headStart = (order - 2) * headsPerNgram
                    for head in headStart ..< headStart + headsPerNgram {
                        let modulus = headSizes[head]
                        let remainder = mixed % modulus
                        let positive = remainder >= 0 ? remainder : remainder + modulus
                        rowIDs.append(positive + headOffsets[head])
                    }
                }
            }
            if token == eosTokenID {
                lastEOS = position
            }
        }

        nextHistory.append(contentsOf: sequence.suffix(contextLength))
    }
    return (rowIDs, nextHistory)
}

// Each of the community checkpoint's 16 hash heads owns its own affine
// embedding. Eight heads per kernel fit under Metal's buffer argument limit.
// Keep the hash, addressing and 128-value unpack on device during decode.
enum Qwen4HeadLookup {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_HEAD_LOOKUP"] != "0"

    private static let gather: MLXFast.MLXFastKernel = {
        let bindings = (0..<8).flatMap { ["wt\($0)", "sc\($0)", "bi\($0)"] }
        let cases = (0..<8).map { i in
            """
            case \(i): {
                const long modulus = long(ROWS\(i));
                const long rem = as_type<long>(hash) % modulus;
                const uint row = uint(rem < 0 ? rem + modulus : rem);
                const uint g = row * (128 / GS) + col / GS;
                const uint packed = wt\(i)[row * 16 + col / 8];
                const uchar code = uchar((packed >> (4 * (col % 8))) & 15u);
                output[h * 128 + col] = sc\(i)[g] * code + bi\(i)[g];
                break;
            }
            """
        }.joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "qwen4_head_lookup", inputNames: ["history", "multipliers"] + bindings,
            outputNames: ["output"], source: """
                const uint h = threadgroup_position_in_grid.x;
                const uint col = thread_position_in_threadgroup.x;
                const ulong last = ulong(history[1]);
                const ulong before = last == EOS ? ulong(EOS) : ulong(history[0]);
                // Match wrapping Int64 multiplication and positive remainder.
                ulong hash = ulong(history[2]) * ulong(multipliers[0]);
                hash ^= last * ulong(multipliers[1]);
                if constexpr (BASE == 8) hash ^= before * ulong(multipliers[2]);
                switch (h) {
                    \(cases)
                }
                """)
    }()

    static func call(
        history: MLXArray, multipliers: MLXArray, eos: Int,
        rows: [Int64], shards: [Embedding]
    ) -> MLXArray? {
        guard enabled, history.shape == [1, 3], history.dtype == .int64,
              multipliers.shape == [3], multipliers.dtype == .int64,
              rows.count == 16, shards.count == 16,
              Device.defaultDevice().deviceType == .gpu
        else { return nil }
        var inputs = [MLXArray]()
        inputs.reserveCapacity(48)
        for (shard, count) in zip(shards, rows) {
            guard let q = shard as? QuantizedEmbedding, type(of: q) == QuantizedEmbedding.self,
                  q.mode == .affine, q.bits == 4, q.groupSize == 64,
                  count > 0, count <= Int64(Int32.max) / 16,
                  q.weight.dtype == .uint32, q.weight.shape == [Int(count), 16],
                  q.scales.dtype == .bfloat16, q.scales.shape == [Int(count), 2],
                  let bias = q.biases, bias.dtype == q.scales.dtype, bias.shape == q.scales.shape
            else { return nil }
            inputs.append(q.weight)
            inputs.append(q.scales)
            inputs.append(bias)
        }
        let groups = [0, 8].map { base in
            // Derive the modulus directly from the validated weight shapes.
            var arguments: [(String, any KernelTemplateArg)] = [
                ("BASE", base), ("GS", 64), ("EOS", eos),
            ]
            for i in 0..<8 {
                arguments.append(("ROWS\(i)", Int(rows[base + i])))
            }
            return gather([history, multipliers] + inputs[(base * 3)..<(base * 3 + 24)],
                template: arguments,
                grid: (8 * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, 1024]], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
        }
        return concatenated(groups, axis: -1)
    }
}

// oQ partitions one padded table into 128 equal shards. Each hash head
// spans at most nine of them, including partial shards at both ends.
// Bind that window so decode never resolves device indices on the CPU.
enum Qwen4ShardedHeadLookup {
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SHARDED_LOOKUP"] != "0"

    // Three inputs per shard, three for the hash and one output use all
    // 31 Metal buffer slots. Only the selected row is read.
    private static let gather: MLXFast.MLXFastKernel = {
        let bindings = (0..<9).flatMap { ["wt\($0)", "sc\($0)", "bi\($0)"] }
        let cases = (0..<9).map { i in
            """
            case \(i): {
                const uint bit = col * BITS;
                const uint word = row * (4 * BITS) + bit / 32;
                const uint shift = bit % 32;
                uint code = wt\(i)[word] >> shift;
                if constexpr (BITS == 6) {
                    if (shift > 26) code |= wt\(i)[word + 1] << (32 - shift);
                }
                code &= (1u << BITS) - 1;
                output[col] = sc\(i)[g] * uchar(code) + bi\(i)[g];
                break;
            }
            """
        }.joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "qwen4_sharded_head_lookup",
            inputNames: ["history", "multipliers", "params"] + bindings,
            outputNames: ["output"], source: """
                const uint col = thread_position_in_threadgroup.x;
                const ulong last = ulong(history[1]);
                const ulong before = last == EOS ? ulong(EOS) : ulong(history[0]);
                ulong hash = ulong(history[2]) * ulong(multipliers[0]);
                hash ^= last * ulong(multipliers[1]);
                if (params[2]) hash ^= before * ulong(multipliers[2]);
                const long modulus = long(params[0]);
                const long rem = as_type<long>(hash) % modulus;
                const uint index = uint(rem < 0 ? rem + modulus : rem) + params[1];
                const uint row = index % STRIDE;
                const uint g = row * 4 + col / 32;
                switch (index / STRIDE) {
                    \(cases)
                }
                """)
    }()

    static func call(
        history: MLXArray, multipliers: MLXArray, eos: Int, rows: [Int64],
        stride: Int, shards: [Embedding]
    ) -> MLXArray? {
        guard enabled, history.shape == [1, 3], history.dtype == .int64,
              multipliers.shape == [3], multipliers.dtype == .int64,
              rows.count == 16, shards.count == 128,
              stride > 0, stride <= Int(Int32.max) / 128,
              let bits = (shards.first as? QuantizedEmbedding)?.bits, bits == 4 || bits == 6,
              Device.defaultDevice().deviceType == .gpu
        else { return nil }

        var inputs = [MLXArray]()
        inputs.reserveCapacity(3 * shards.count)
        for shard in shards {
            guard let q = shard as? QuantizedEmbedding, type(of: q) == QuantizedEmbedding.self,
                  q.mode == .affine, q.bits == bits, q.groupSize == 32,
                  q.weight.dtype == .uint32, q.weight.shape == [stride, 4 * bits],
                  q.scales.dtype == .bfloat16, q.scales.shape == [stride, 4],
                  let bias = q.biases, bias.dtype == q.scales.dtype, bias.shape == q.scales.shape
            else { return nil }
            inputs.append(q.weight)
            inputs.append(q.scales)
            inputs.append(bias)
        }

        var heads = [MLXArray]()
        var offset = 0
        for (head, count) in rows.enumerated() {
            guard count > 0, count <= Int64(shards.count * stride - offset) else { return nil }
            // Back up the final window if fewer than nine shards remain.
            let first = min(offset / stride, shards.count - 9)
            let start = offset - first * stride
            guard start + Int(count) <= 9 * stride else { return nil }
            let params = MLXArray([UInt32(count), UInt32(start), head < 8 ? 0 : 1])
            let bindings = inputs[(first * 3)..<(first * 3 + 27)]
            heads.append(gather([history, multipliers, params] + bindings,
                template: [("BITS", bits), ("STRIDE", stride), ("EOS", eos)],
                grid: (128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, 128]], outputDTypes: [.bfloat16], cacheConfiguration: true)[0])
            offset += Int(count)
        }
        return concatenated(heads, axis: -1)
    }
}

final class Qwen4ExpNGramEmbedding: Module {
    static let residentCPULookupEnabled =
        QwenMTPExecutionProfile.environment["AFM_QWEN_RESIDENT_CPU_NGRAM"] == "1"
    static let sharedRequestGather =
        ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_NGRAM_GATHER"] == "1"
    let ngramSize: Int
    let headsPerNgram: Int
    let eosTokenID: Int
    let contextLength: Int
    let headSizes: MLXArray
    let headOffsets: MLXArray
    let perHeadTables: Bool
    let hostHeadSizes: [Int64]
    let hostHeadOffsets: [Int64]
    private(set) var hostMultipliers: [Int64]
    @ParameterInfo(key: "layer_multipliers") var layerMultipliers: MLXArray
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: SelectiveShardedEmbedding?
    private var mappedNGramTable: Qwen4ExpMappedNGramTable?

    init(_ config: Qwen4ExpTextConfiguration, pleLayerIndex: Int, perHeadTables: Bool? = nil) {
        ngramSize = config.ngramSize
        headsPerNgram = config.headsPerNgram
        eosTokenID = config.eosTokenID
        contextLength = ngramSize - 1
        let heads = contextLength * headsPerNgram
        var sizes = [Int]()
        var offsets = [Int]()
        var total = 0
        for head in 0 ..< heads {
            let globalHead = pleLayerIndex * heads + head
            let size = qwen4NthPrime(after: config.ngramVocabularySizeBase - 1, count: globalHead + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        }
        let padded = ((total + config.ngramVocabularyDivisor - 1) / config.ngramVocabularyDivisor)
            * config.ngramVocabularyDivisor
        // mlx-community serializes one unpadded table per hash head. Give
        // each a virtual address range of equal width so the existing gather
        // can select a shard by division. Hashing still uses each prime size.
        let perHead = perHeadTables ?? (config.modelType == "qwen4_moe_text")
        self.perHeadTables = perHead
        let stride = sizes.max() ?? 0
        if perHead {
            offsets = sizes.indices.map { $0 * stride }
        }
        hostHeadSizes = sizes.map(Int64.init)
        hostHeadOffsets = offsets.map(Int64.init)
        headSizes = MLXArray(sizes)
        headOffsets = MLXArray(offsets)
        let maxMultiplier = Int64.max / Int64(max(config.vocabularySize, 1))
        let bound = UInt64(max(1, maxMultiplier / 2))
        let base = UInt64(config.seed + 10_007 * pleLayerIndex)
        let multipliers: [Int64] = (0 ..< ngramSize).map { index in
            let value = base &+ qwen4SplitMixGamma &* UInt64(index + 1)
            return Int64(2 * (qwen4SplitMix64(value) % bound) + 1)
        }
        hostMultipliers = multipliers
        _layerMultipliers.wrappedValue = MLXArray(multipliers)
        _ngramEmbedding.wrappedValue = SelectiveShardedEmbedding(
            rows: perHead ? stride * heads : padded,
            dimensions: config.pleEmbedDim / heads,
            parts: perHead ? heads : config.splitNgramParts,
            shardSizes: perHead ? sizes : nil)
    }

    func applyCheckpointMultipliers(_ multipliers: MLXArray) {
        let values = multipliers.asType(.int64).asArray(Int64.self)
        precondition(
            values.count == ngramSize,
            "Qwen PLE multiplier count \(values.count) does not match ngram_size \(ngramSize)")
        hostMultipliers = values
    }

    func configureMappedTable(
        url: URL,
        bits: Int,
        groupSize: Int
    ) throws {
        guard let resident = ngramEmbedding else {
            throw Qwen4ExpMappedNGramTableError.invalidHeader(
                "n-gram table was already configured")
        }
        let table = try Qwen4ExpMappedNGramTable(
            url: url,
            expectedRows: resident.rowsPerShard * resident.shards.count,
            expectedDimensions: resident.dimensions,
            expectedBits: bits,
            expectedGroupSize: groupSize)
        mappedNGramTable = table
        var replacements = ModuleChildren()
        replacements["ngram_embedding"] = NestedItem<String, Module>.none
        update(modules: replacements)
    }

    func applyMappedTableResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws {
        try mappedNGramTable?.applyResidency(policy)
    }

    private func shifted(_ ids: MLXArray, by shift: Int) -> MLXArray {
        if shift == 0 { return ids }
        let length = ids.dim(1)
        let positions = MLXArray(0 ..< length)
        let eosPositions = which(ids .== eosTokenID, positions[.newAxis, 0...], -1)
        let inclusive = eosPositions.cummax(axis: 1)
        let priorEOS = concatenated([
            MLXArray.full([ids.dim(0), 1], values: MLXArray(-1), dtype: ids.dtype),
            inclusive[0..., ..<(length - 1)],
        ], axis: 1)
        let source = positions - shift
        let gather = maximum(source, 0)[.newAxis, 0...]
        let candidate = MLX.takeAlong(ids, gather, axis: 1)
        let valid = (positions[.newAxis, 0...] - (priorEOS + 1) .>= shift)
            .&& (source[.newAxis, 0...] .>= 0)
        return which(valid, candidate, eosTokenID)
    }

    /// Compute each request's rolling hash against its own token history, then
    /// gather the fixed-size rows once for the whole decode cohort. Histories
    /// are published only after the gather succeeds; no request borrows another
    /// request's PLE state.
    func callRequestBatch(
        caches: [Qwen4ExpLayerCache], hostTokenIDs: [Int]
    ) -> MLXArray? {
        guard Self.sharedRequestGather, let mappedNGramTable,
              caches.count > 1, caches.count == hostTokenIDs.count,
              caches.allSatisfy({ $0[3] != nil }) else { return nil }
        var rowIDs = [Int64]()
        rowIDs.reserveCapacity(caches.count * contextLength * headsPerNgram)
        var nextHistories = [[Int64]]()
        nextHistories.reserveCapacity(caches.count)
        for row in caches.indices {
            let cache = caches[row]
            let previous = cache.hostNGramHistory?.count == contextLength
                ? cache.hostNGramHistory!
                : cache[3]!.reshaped(-1).asArray(Int64.self)
            let computed = qwen4MappedNGramRowIDs(
                previous: previous,
                input: [Int64(hostTokenIDs[row])],
                batchSize: 1,
                inputLength: 1,
                contextLength: contextLength,
                ngramSize: ngramSize,
                headsPerNgram: headsPerNgram,
                eosTokenID: Int64(eosTokenID),
                headSizes: hostHeadSizes,
                headOffsets: hostHeadOffsets,
                multipliers: hostMultipliers)
            rowIDs.append(contentsOf: computed.rowIDs)
            nextHistories.append(computed.nextHistory)
        }
        let embedding = try! mappedNGramTable.gather(rowIDs, shape: [
            caches.count, 1, contextLength * headsPerNgram,
        ]).flattened(start: -2)
        for row in caches.indices {
            caches[row].hostNGramHistory = nextHistories[row]
            caches[row][3] = MLXArray(nextHistories[row]).reshaped(1, contextLength)
        }
        return embedding
    }

    func callAsFunction(
        _ inputIDs: MLXArray,
        cache: ArraysCache?,
        hostTokenIDs: [Int]? = nil,
        deferredPLE: Qwen4ExpDeferredPLE? = nil
    ) -> MLXArray {
        let residentHostLookup = Self.residentCPULookupEnabled && (ngramEmbedding.map {
            $0.selectiveLookupEnabled && inputIDs.size * contextLength * headsPerNgram
                <= SelectiveShardedEmbedding.maximumCPULookupRows
                && $0.shards.allSatisfy { shard in
                    guard let q = shard as? QuantizedEmbedding else { return false }
                    return q.mode == .affine && q.bits == 4 && q.groupSize == 32
                        && q.scales.dtype == .bfloat16 && q.biases?.dtype == .bfloat16
                }
        } ?? false)
        if mappedNGramTable != nil || residentHostLookup, let deferredPLE {
            return deferredPLE.embedding(shape: [
                inputIDs.dim(0), inputIDs.dim(1),
                contextLength * headsPerNgram
                    * (mappedNGramTable?.dimensions ?? ngramEmbedding!.dimensions),
            ]) { [self] in
                callAsFunction(inputIDs, cache: cache, hostTokenIDs: hostTokenIDs)
            }
        }
        let ids = inputIDs.asType(.int64)
        let previous = cache?[3] ?? MLXArray.full(
            [ids.dim(0), contextLength], values: MLXArray(eosTokenID), dtype: .int64)

        if mappedNGramTable != nil || residentHostLookup {
            let batchSize = ids.dim(0)
            let inputLength = ids.dim(1)
            let layerCache = cache as? Qwen4ExpLayerCache
            let expectedHistoryCount = batchSize * contextLength
            let expectedInputCount = batchSize * inputLength
            let previousHost = layerCache?.hostNGramHistory
            let previousValues = previousHost?.count == expectedHistoryCount
                ? previousHost!
                : previous.reshaped(-1).asArray(Int64.self)
            let inputValues: [Int64]
            if let hostTokenIDs, hostTokenIDs.count == expectedInputCount {
                inputValues = hostTokenIDs.map(Int64.init)
            } else if expectedInputCount == 1 {
                // A decode token is already scalar. This path supports the
                // reference-style schedule that resolves the pending sample at
                // the PLE boundary without allocating a temporary Swift Array.
                inputValues = [Int64(inputIDs.item(Int.self))]
            } else {
                inputValues = ids.reshaped(-1).asArray(Int64.self)
            }
            let computed = qwen4MappedNGramRowIDs(
                previous: previousValues,
                input: inputValues,
                batchSize: batchSize,
                inputLength: inputLength,
                contextLength: contextLength,
                ngramSize: ngramSize,
                headsPerNgram: headsPerNgram,
                eosTokenID: Int64(eosTokenID),
                headSizes: hostHeadSizes,
                headOffsets: hostHeadOffsets,
                multipliers: hostMultipliers)
            layerCache?.hostNGramHistory = computed.nextHistory
            cache?[3] = MLXArray(computed.nextHistory).reshaped(batchSize, contextLength)
            let shape = [batchSize, inputLength, contextLength * headsPerNgram]
            if let mappedNGramTable {
                return try! mappedNGramTable.gather(computed.rowIDs, shape: shape).flattened(start: -2)
            }
            let resident = ngramEmbedding!
            return (resident.lookupOnCPU(hostIDs: computed.rowIDs, shape: shape)
                ?? resident.lookup(hostIDs: computed.rowIDs, shape: shape)).flattened(start: -2)
        }

        // Device history becomes authoritative after a larger prefill/chunk.
        // Do not reuse a stale CPU mirror on the following small lookup.
        (cache as? Qwen4ExpLayerCache)?.hostNGramHistory = nil
        let history = concatenated([previous, ids], axis: 1)
        cache?[3] = history[0..., (history.dim(1) - contextLength)...]
        if perHeadTables, ngramSize == 3, headsPerNgram == 8, ids.shape == [1, 1],
           let table = ngramEmbedding, table.selectiveLookupEnabled,
           let result = Qwen4HeadLookup.call(
               history: history, multipliers: layerMultipliers, eos: eosTokenID,
               rows: hostHeadSizes, shards: table.shards) {
            return result
        }
        if !perHeadTables, ngramSize == 3, headsPerNgram == 8, ids.shape == [1, 1],
           let table = ngramEmbedding, table.selectiveLookupEnabled,
           let result = Qwen4ShardedHeadLookup.call(
               history: history, multipliers: layerMultipliers, eos: eosTokenID,
               rows: hostHeadSizes, stride: table.rowsPerShard, shards: table.shards) {
            return result
        }
        let shiftedIDs = (0 ..< ngramSize).map { shifted(history, by: $0) }
        var blocks = [MLXArray]()
        for order in 2 ... ngramSize {
            let start = (order - 2) * headsPerNgram
            let end = start + headsPerNgram
            var mixed = shiftedIDs[0] * layerMultipliers[0]
            for position in 1 ..< order {
                mixed = MLX.bitwiseXOr(mixed, shiftedIDs[position] * layerMultipliers[position])
            }
            let sizes = headSizes[start ..< end]
            let offsets = headOffsets[start ..< end]
            blocks.append((mixed[.ellipsis, .newAxis] % sizes) + offsets)
        }
        let allNgramIDs = concatenated(blocks, axis: -1)
        let outputStart = allNgramIDs.dim(1) - ids.dim(1)
        let ngramIDs = allNgramIDs[0..., outputStart...]
        if perHeadTables, let table = ngramEmbedding, table.selectiveLookupEnabled {
            // Head h always addresses shard h. Remove its virtual base on device,
            // preserving batch and sequence axes without a host read or scatter.
            let local = (ngramIDs - headOffsets).asType(.int32)
            let rows = table.shards.enumerated().map { index, shard in
                shard(local[.ellipsis, index])
            }
            return concatenated(rows, axis: -1)
        }
        return ngramEmbedding!(ngramIDs).flattened(start: -2)
    }

    func rowIDsForTesting(_ inputIDs: MLXArray) -> MLXArray {
        let ids = inputIDs.asType(.int64)
        let computed = qwen4MappedNGramRowIDs(
            previous: Array(
                repeating: Int64(eosTokenID),
                count: ids.dim(0) * contextLength),
            input: ids.reshaped(-1).asArray(Int64.self),
            batchSize: ids.dim(0),
            inputLength: ids.dim(1),
            contextLength: contextLength,
            ngramSize: ngramSize,
            headsPerNgram: headsPerNgram,
            eosTokenID: Int64(eosTokenID),
            headSizes: hostHeadSizes,
            headOffsets: hostHeadOffsets,
            multipliers: hostMultipliers)
        return MLXArray(computed.rowIDs).reshaped(
            ids.dim(0), ids.dim(1), contextLength * headsPerNgram)
    }
}

/// Diagnostic-only PLE profiler. `host` records Swift lazy-graph construction;
/// `all` additionally materializes each boundary to attribute execution time.
/// The synchronized mode deliberately changes scheduling and must never be
/// used for throughput reporting.
private final class Qwen4ExpPLEProfiler {
    enum Stage: Int, CaseIterable {
        case embedding
        case keyProjection
        case valueProjection
        case keyQueryNorm
        case gateAndValue
        case convolutionNorm
        case shortConvolution
        case residual

        var label: String {
            switch self {
            case .embedding: "embedding"
            case .keyProjection: "keyProj"
            case .valueProjection: "valueProj"
            case .keyQueryNorm: "keyQueryNorm"
            case .gateAndValue: "gateValue"
            case .convolutionNorm: "convNorm"
            case .shortConvolution: "shortConv"
            case .residual: "residual"
            }
        }
    }

    private static let reportInterval = 32
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var accumulatedHost = Array(
        repeating: UInt64(0), count: Stage.allCases.count)
    nonisolated(unsafe) private static var accumulatedExecution = Array(
        repeating: UInt64(0), count: Stage.allCases.count)

    private let synchronize: Bool
    private var mark = DispatchTime.now().uptimeNanoseconds
    private var hostNanoseconds = Array(
        repeating: UInt64(0), count: Stage.allCases.count)
    private var executionNanoseconds = Array(
        repeating: UInt64(0), count: Stage.allCases.count)

    static func make(sequenceLength: Int) -> Qwen4ExpPLEProfiler? {
        guard sequenceLength == 1,
              let mode = ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_PLE"],
              mode == "host" || mode == "all"
        else { return nil }
        return Qwen4ExpPLEProfiler(synchronize: mode == "all")
    }

    private init(synchronize: Bool) {
        self.synchronize = synchronize
    }

    func lap(_ array: MLXArray, stage: Stage) {
        lap([array], stage: stage)
    }

    func lap(_ arrays: [MLXArray], stage: Stage) {
        let constructed = DispatchTime.now().uptimeNanoseconds
        hostNanoseconds[stage.rawValue] += constructed - mark
        if synchronize {
            eval(arrays)
            let executed = DispatchTime.now().uptimeNanoseconds
            executionNanoseconds[stage.rawValue] += executed - constructed
            mark = executed
        } else {
            mark = constructed
        }
    }

    func report() {
        Self.lock.withLock {
            Self.calls += 1
            for stage in Stage.allCases {
                Self.accumulatedHost[stage.rawValue] += hostNanoseconds[stage.rawValue]
                Self.accumulatedExecution[stage.rawValue] += executionNanoseconds[stage.rawValue]
            }
            guard Self.calls.isMultiple(of: Self.reportInterval) else { return }

            let divisor = Double(Self.reportInterval) * 1_000_000
            func milliseconds(_ nanoseconds: UInt64) -> String {
                String(format: "%.3f", Double(nanoseconds) / divisor)
            }
            let host = Stage.allCases.map { stage in
                "\(stage.label) \(milliseconds(Self.accumulatedHost[stage.rawValue]))"
            }.joined(separator: " ")
            print("[qwen4-ple-host-prof] avg-ms/call \(host)")
            if synchronize {
                let execution = Stage.allCases.map { stage in
                    "\(stage.label) \(milliseconds(Self.accumulatedExecution[stage.rawValue]))"
                }.joined(separator: " ")
                print("[qwen4-ple-exec-prof] avg-ms/call \(execution)")
            }
            Self.accumulatedHost = Array(
                repeating: 0, count: Stage.allCases.count)
            Self.accumulatedExecution = Array(
                repeating: 0, count: Stage.allCases.count)
        }
    }
}

private final class Qwen4ExpPLE: Module {
    /// Experimental request-owned PLE projection/convolution batching. Token
    /// histories and mapped n-gram lookups remain separate for every request.
    static let sharedRequestBatch = ProcessInfo.processInfo.environment[
        "AFM_QWEN_BATCH_PLE_SHARED"] == "1"
    let hiddenSize: Int
    let hcCount: Int
    let shortStateLength: Int
    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpNGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpZeroCenteredRMSNorm
    @ModuleInfo var conv1d: Conv1d

    init(_ config: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        hiddenSize = config.hiddenSize
        hcCount = config.hcCount
        let width = hiddenSize * hcCount
        shortStateLength = (config.pleConvKernelSize - 1) * config.ngramSize
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(config, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(config.pleEmbedDim, width, bias: false)
        _valueProj.wrappedValue = Linear(config.pleEmbedDim, hiddenSize, bias: false)
        _normKey.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: width, groupSize: hiddenSize, eps: config.rmsNormEps)
        _normQuery.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: width, groupSize: hiddenSize, eps: config.rmsNormEps)
        _normConv.wrappedValue = Qwen4ExpZeroCenteredRMSNorm(
            dimensions: width, groupSize: hiddenSize, eps: config.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: width, outputChannels: width,
            kernelSize: config.pleConvKernelSize,
            dilation: config.ngramSize, groups: width, bias: false)
    }

    func configureMappedNGramTable(
        url: URL,
        bits: Int,
        groupSize: Int
    ) throws {
        try pleEmbedding.configureMappedTable(
            url: url,
            bits: bits,
            groupSize: groupSize)
    }

    func applyMappedNGramResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws {
        try pleEmbedding.applyMappedTableResidency(policy)
    }

    func applyCheckpointMultipliers(_ multipliers: MLXArray) {
        pleEmbedding.applyCheckpointMultipliers(multipliers)
    }

    var hostMultipliers: [Int64] { pleEmbedding.hostMultipliers }

    func rowIDsForTesting(_ inputIDs: MLXArray) -> MLXArray {
        pleEmbedding.rowIDsForTesting(inputIDs)
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let prior = cache?[2] ?? MLXArray.zeros(
            [x.dim(0), shortStateLength, x.dim(2)], dtype: x.dtype)
        let input = concatenated([prior, x], axis: 1)
        cache?[2] = input[0..., (input.dim(1) - shortStateLength)...]
        return silu(conv1d(input))
    }

    /// Share fixed-size PLE math without sharing the request's n-gram history.
    /// Validate all cache rows before the first history mutation; nil permits
    /// the existing independent path to run with every row untouched.
    func callRequestBatch(
        _ hidden: MLXArray, inputIDs: MLXArray,
        caches: [KVCache], hostTokenIDs: [Int]
    ) -> MLXArray? {
        guard hidden.ndim == 3, hidden.dim(1) == 1,
              inputIDs.ndim == 2, inputIDs.dim(1) == 1,
              hidden.dim(0) == caches.count, caches.count == hostTokenIDs.count,
              caches.count > 1 else { return nil }
        let rows = caches.compactMap { $0 as? Qwen4ExpLayerCache }
        guard rows.count == caches.count,
              let firstConv = rows[0][2], let firstTokens = rows[0][3],
              firstConv.ndim == 3, firstConv.dim(0) == 1,
              firstConv.dim(1) == shortStateLength,
              firstTokens.ndim == 2, firstTokens.dim(0) == 1,
              rows.allSatisfy({ row in
                  guard let conv = row[2], let tokens = row[3] else { return false }
                  return conv.shape == firstConv.shape && conv.dtype == firstConv.dtype
                      && tokens.shape == firstTokens.shape && tokens.dtype == firstTokens.dtype
              }) else { return nil }

        let embedding: MLXArray
        if let shared = pleEmbedding.callRequestBatch(
            caches: rows, hostTokenIDs: hostTokenIDs) {
            embedding = shared
        } else {
            let embeddings = rows.indices.map { row in
                pleEmbedding(inputIDs[row..<(row + 1)], cache: rows[row],
                    hostTokenIDs: [hostTokenIDs[row]])
            }
            embedding = concatenated(embeddings, axis: 0)
        }
        let shape = Array(hidden.shape.dropLast())
        let keyProjection = qwen4ExpVerificationLinear(
            keyProj, embedding, verificationPolicy: nil, role: .positionalEmbedding)
        let valueProjection = qwen4ExpVerificationLinear(
            valueProj, embedding, verificationPolicy: nil, role: .positionalEmbedding)
        let key = normKey(keyProjection).reshaped(shape + [hcCount, hiddenSize])
        let query = normQuery(hidden).reshaped(shape + [hcCount, hiddenSize])
        var gate = (key * query).sum(axis: -1, keepDims: true) / sqrt(Float(hiddenSize))
        gate = sign(gate) * sqrt(maximum(abs(gate), 1e-6))
        let value = expandedDimensions(valueProjection, axis: -2)
        let gated = (sigmoid(gate) * value).reshaped(shape + [hcCount * hiddenSize])
        let convolutionInputs = normConv(gated)
        let prior = concatenated(rows.map { $0[2]! }, axis: 0)
        let convolutionHistory = concatenated([prior, convolutionInputs], axis: 1)
        let nextState = convolutionHistory[
            0..., (convolutionHistory.dim(1) - shortStateLength)..., 0...]
        for row in rows.indices { rows[row][2] = nextState[row..<(row + 1)] }
        return gated + silu(conv1d(convolutionHistory))
    }

    func callAsFunction(
        _ hidden: MLXArray,
        inputIDs: MLXArray,
        cache: ArraysCache?,
        hostTokenIDs: [Int]? = nil,
        verificationPolicy: MTPVerificationPolicy? = nil,
        deferredPLE: Qwen4ExpDeferredPLE? = nil
    ) -> MLXArray {
        let profiler = Qwen4ExpPLEProfiler.make(sequenceLength: hidden.dim(1))
        let initialTokenHistory = cache?[3] ?? MLXArray.full(
            [inputIDs.dim(0), pleEmbedding.contextLength],
            values: MLXArray(pleEmbedding.eosTokenID),
            dtype: .int64)
        let embedding = pleEmbedding(
            inputIDs, cache: cache, hostTokenIDs: hostTokenIDs,
            deferredPLE: deferredPLE)
        profiler?.lap(embedding, stage: .embedding)
        let shape = Array(hidden.shape.dropLast())
        let keyProjection = qwen4ExpVerificationLinear(
            keyProj, embedding, verificationPolicy: verificationPolicy,
            role: .positionalEmbedding)
        profiler?.lap(keyProjection, stage: .keyProjection)
        let valueProjection = qwen4ExpVerificationLinear(
            valueProj, embedding, verificationPolicy: verificationPolicy,
            role: .positionalEmbedding)
        profiler?.lap(valueProjection, stage: .valueProjection)
        let key = normKey(keyProjection)
            .reshaped(shape + [hcCount, hiddenSize])
        let query = normQuery(hidden).reshaped(shape + [hcCount, hiddenSize])
        profiler?.lap([key, query], stage: .keyQueryNorm)
        var gate = (key * query).sum(axis: -1, keepDims: true) / sqrt(Float(hiddenSize))
        gate = sign(gate) * sqrt(maximum(abs(gate), 1e-6))
        let value = expandedDimensions(
            valueProjection,
            axis: -2)
        let gated = (sigmoid(gate) * value).reshaped(shape + [hcCount * hiddenSize])
        profiler?.lap(gated, stage: .gateAndValue)
        let convolutionInputs = normConv(gated)
        profiler?.lap(convolutionInputs, stage: .convolutionNorm)
        if verificationPolicy == nil,
           let capture = (cache as? Qwen4ExpLayerCache)?.prefillCapture,
           capture.keep > 0, capture.keep <= inputIDs.dim(1)
        {
            let prior = cache?[2] ?? MLXArray.zeros(
                [hidden.dim(0), shortStateLength, convolutionInputs.dim(2)],
                dtype: convolutionInputs.dtype)
            let convolutionHistory = concatenated([
                prior, convolutionInputs[0..., ..<capture.keep, 0...],
            ], axis: 1)
            capture.arrays[2] = convolutionHistory[
                0..., (convolutionHistory.dim(1) - shortStateLength)...]
            let tokenHistory = concatenated([
                initialTokenHistory, inputIDs[0..., ..<capture.keep].asType(.int64),
            ], axis: 1)
            capture.arrays[3] = tokenHistory[
                0..., (tokenHistory.dim(1) - pleEmbedding.contextLength)...]
        }
        if verificationPolicy != nil,
           hidden.dim(1) > 1,
           let layerCache = cache as? Qwen4ExpLayerCache
        {
            let initialConvolutionState = cache?[2] ?? MLXArray.zeros(
                [hidden.dim(0), shortStateLength, convolutionInputs.dim(2)],
                dtype: convolutionInputs.dtype)
            layerCache.pleRollback = .init(
                convolutionState: initialConvolutionState,
                tokenHistory: initialTokenHistory,
                convolutionInputs: convolutionInputs,
                inputIDs: inputIDs.asType(.int64))
        }
        let convolved = shortConv(convolutionInputs, cache: cache)
        profiler?.lap(convolved, stage: .shortConvolution)
        let output = gated + convolved
        profiler?.lap(output, stage: .residual)
        profiler?.report()
        return output
    }

    func traceForTesting(
        hidden: MLXArray,
        inputIDs: MLXArray
    ) -> (embedding: MLXArray, output: MLXArray) {
        let embedding = pleEmbedding(inputIDs, cache: nil)
        let output = callAsFunction(hidden, inputIDs: inputIDs, cache: nil)
        return (embedding, output)
    }

    func rollbackTargetVerification(
        cache: Qwen4ExpLayerCache,
        keeping keep: Int
    ) {
        precondition(canRollbackTargetVerification(cache: cache, keeping: keep))
        let rollback = cache.pleRollback!

        let convolutionHistory = concatenated([
            rollback.convolutionState,
            rollback.convolutionInputs[0..., ..<keep, 0...],
        ], axis: 1)
        cache[2] = convolutionHistory[
            0..., (convolutionHistory.dim(1) - shortStateLength)..., 0...]

        let tokenHistory = concatenated([
            rollback.tokenHistory,
            rollback.inputIDs[0..., ..<keep],
        ], axis: 1)
        cache[3] = tokenHistory[
            0..., (tokenHistory.dim(1) - pleEmbedding.contextLength)...]
        // The accepted prefix is represented authoritatively by cache[3].
        // Rebuild its optional CPU mirror on the next decode instead of
        // risking stale host state after a partial MTP acceptance.
        cache.hostNGramHistory = nil
        cache.pleRollback = nil
    }

    func canRollbackTargetVerification(
        cache: Qwen4ExpLayerCache,
        keeping keep: Int
    ) -> Bool {
        guard let rollback = cache.pleRollback, keep > 0 else { return false }
        return keep <= rollback.convolutionInputs.dim(1)
            && keep <= rollback.inputIDs.dim(1)
    }
}

// MARK: - Decoder and model

/// Opt-in, synchronization-heavy Qwen Next forward profiler used to compare
/// block costs with the reference implementation. It is deliberately absent
/// from normal execution because every `lap` materializes the current block.
/// Enable only for diagnostics with `AFM_QWEN_PROFILE_FWD=all`.
final class Qwen4ExpForwardProfiler {
    enum Block: Int, CaseIterable {
        case ple
        case hyperConnectionRead
        case gatedDelta
        case attention
        case hyperConnectionWrite
        case mlp

        var label: String {
            switch self {
            case .ple: "ple"
            case .hyperConnectionRead: "hcRead"
            case .gatedDelta: "gdn"
            case .attention: "attn"
            case .hyperConnectionWrite: "hcWrite"
            case .mlp: "mlp"
            }
        }
    }

    private var mark = DispatchTime.now().uptimeNanoseconds
    private var blockNanoseconds = Array(repeating: UInt64(0), count: Block.allCases.count)
    private var layerNanoseconds: UInt64 = 0
    private var pleLayerNanoseconds: UInt64 = 0
    private var gatedDeltaNanoseconds: UInt64 = 0
    private var attentionNanoseconds: UInt64 = 0
    private var gatedDeltaLayers = 0
    private var attentionLayers = 0
    private let sequenceLength: Int
    private var blockCommandBuffers = Array(repeating: UInt64(0), count: Block.allCases.count)
    private var blockOperations = Array(repeating: UInt64(0), count: Block.allCases.count)

    static func make(sequenceLength: Int) -> Qwen4ExpForwardProfiler? {
        guard ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_FWD"] == "all"
        else { return nil }
        return Qwen4ExpForwardProfiler(sequenceLength: sequenceLength)
    }

    private init(sequenceLength: Int) {
        self.sequenceLength = sequenceLength
    }

    func start(_ array: MLXArray) {
        eval(array)
        _ = Stream.gpu.commandBufferProfileSinceReport()
        mark = DispatchTime.now().uptimeNanoseconds
    }

    func lap(_ array: MLXArray, block: Block) {
        eval(array)
        let profile = Stream.gpu.commandBufferProfileSinceReport()
        blockCommandBuffers[block.rawValue] += profile.buffers
        blockOperations[block.rawValue] += profile.operations
        let now = DispatchTime.now().uptimeNanoseconds
        let elapsed = now - mark
        mark = now
        blockNanoseconds[block.rawValue] += elapsed
        layerNanoseconds += elapsed
    }

    func endLayer(hasPLE: Bool, isLinear: Bool) {
        if hasPLE {
            pleLayerNanoseconds += layerNanoseconds
        } else if isLinear {
            gatedDeltaNanoseconds += layerNanoseconds
        } else {
            attentionNanoseconds += layerNanoseconds
        }
        if isLinear { gatedDeltaLayers += 1 } else { attentionLayers += 1 }
        layerNanoseconds = 0
    }

    func report() {
        func milliseconds(_ nanoseconds: UInt64) -> Double {
            Double(nanoseconds) / 1_000_000
        }
        let blocks = Block.allCases.map {
            "\($0.label) \(String(format: "%.2f", milliseconds(blockNanoseconds[$0.rawValue])))"
        }.joined(separator: " ")
        print(
            "[qwen4-prof] S=\(sequenceLength) gdn \(String(format: "%.2f", milliseconds(gatedDeltaNanoseconds))) ms "
                + "(\(gatedDeltaLayers) layers) attn \(String(format: "%.2f", milliseconds(attentionNanoseconds))) ms "
                + "(\(attentionLayers) layers) ple-layer \(String(format: "%.2f", milliseconds(pleLayerNanoseconds))) ms")
        print("[qwen4-prof] blocks (ms, whole forward): \(blocks)")
        let commandBuffers = Block.allCases.map {
            "\($0.label) \(blockCommandBuffers[$0.rawValue])"
        }.joined(separator: " ")
        let operations = Block.allCases.map {
            "\($0.label) \(blockOperations[$0.rawValue])"
        }.joined(separator: " ")
        print("[qwen4-prof] command buffers: \(commandBuffers)")
        print("[qwen4-prof] GPU ops: \(operations)")
    }
}

/// Opt-in profiler for Swift-side lazy-graph construction. Unlike
/// ``Qwen4ExpForwardProfiler``, this never evaluates an array or synchronizes
/// the GPU explicitly. It measures host construction and the time spent in
/// `asyncEval` submission, which can itself wait inside the runtime. Totals
/// are reported every 32 selected forwards (decode or verification), keeping
/// diagnostic I/O infrequent; this is disabled in timed comparisons.
final class Qwen4ExpHostProfiler {
    enum Block: Int, CaseIterable {
        case ple
        case hyperConnectionRead
        case gatedDelta
        case attention
        case mlp
        case finalWrite
        case submission
        case pleFill

        var label: String {
            switch self {
            case .ple: "ple"
            case .hyperConnectionRead: "hcRead"
            case .gatedDelta: "gdn"
            case .attention: "attn"
            case .mlp: "mlp"
            case .finalWrite: "finalWrite"
            case .submission: "submission"
            case .pleFill: "pleFill"
            }
        }
    }

    private static let reportInterval = 32
    private static let lock = NSLock()
    nonisolated(unsafe) private static var forwards = 0
    nonisolated(unsafe) private static var accumulated = Array(
        repeating: UInt64(0), count: Block.allCases.count)
    nonisolated(unsafe) private static var accumulatedTotal: UInt64 = 0

    private var mark = DispatchTime.now().uptimeNanoseconds
    private let start = DispatchTime.now().uptimeNanoseconds
    private var blockNanoseconds = Array(
        repeating: UInt64(0), count: Block.allCases.count)

    static func make(sequenceLength: Int) -> Qwen4ExpHostProfiler? {
        let mode = ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_HOST"]
        let decode = sequenceLength == 1 && mode == "all"
        let verify = sequenceLength > 1
            && sequenceLength <= VerifyWidthLinear.maximumAcceleratedWidth && mode == "verify"
        guard decode || verify else { return nil }
        return Qwen4ExpHostProfiler()
    }

    func lap(_ block: Block) {
        let now = DispatchTime.now().uptimeNanoseconds
        blockNanoseconds[block.rawValue] += now - mark
        mark = now
    }

    func report() {
        let total = DispatchTime.now().uptimeNanoseconds - start
        Self.lock.withLock {
            Self.forwards += 1
            Self.accumulatedTotal += total
            for block in Block.allCases {
                Self.accumulated[block.rawValue] += blockNanoseconds[block.rawValue]
            }
            guard Self.forwards.isMultiple(of: Self.reportInterval) else { return }

            let divisor = Double(Self.reportInterval) * 1_000_000
            func milliseconds(_ nanoseconds: UInt64) -> String {
                String(format: "%.3f", Double(nanoseconds) / divisor)
            }
            let stages = Block.allCases.map { block in
                "\(block.label) \(milliseconds(Self.accumulated[block.rawValue]))"
            }.joined(separator: " ")
            let stageTotal = Self.accumulated.reduce(0, +)
            let unclassified = Self.accumulatedTotal > stageTotal
                ? Self.accumulatedTotal - stageTotal : 0
            print(
                "[qwen4-host-prof] avg-ms/forward \(stages) "
                    + "other \(milliseconds(unclassified)) "
                    + "total \(milliseconds(Self.accumulatedTotal))")
            Self.accumulated = Array(repeating: 0, count: Block.allCases.count)
            Self.accumulatedTotal = 0
        }
    }
}

/// A final hyper-connection write whose stream update can be folded into the
/// next layer's fused read. This mirrors mlx-serve's `HcPending` scheduling;
/// the arrays remain request-owned and are never retained by the model.
struct Qwen4ExpPendingHyperConnectionWrite {
    let output: MLXArray
    let residual: MLXArray
    let weights: MLXArray
}

final class Qwen4ExpDecoderLayer: Module {
    private static let compileStrictAttentionRead =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_COMPILED_HC_READ"] == "1"
    var compiledHCReadOverrideForTesting: Bool?
    var compiledHCReadTraceCountForTesting: Int { attentionHyperConnection.compiledReadTraceCount }
    private static let compileLayerTailDecode =
        ProcessInfo.processInfo.environment["AFM_QWEN_COMPILE_LAYER_TAIL"] != "0"
            && HardwareInfo.isModelOwnedCompiledDecodeSupported
    private static let compileSharedVerificationTail =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_SHARED_COMPILED_TAIL"] == "1"
    private static let independentExpertVerification =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_INDEPENDENT_EXPERTS"] == "1"
    private static let coalescedIndependentTail =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_COALESCED_TAIL"] == "1"
    private static let reportIndependentExpertTrace =
        ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"

    let isLinear: Bool
    @ModuleInfo(key: "linear_attn") fileprivate var linearAttention: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") fileprivate var selfAttention: Qwen4ExpAttention?
    @ModuleInfo fileprivate var mlp: Qwen4ExpSparseMoE
    @ModuleInfo fileprivate var ple: Qwen4ExpPLE?
    @ModuleInfo(key: "attn_hyper_connection")
    fileprivate var attentionHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection")
    fileprivate var mlpHyperConnection: Qwen4ExpGatedResidual

    /// The post-attention hyper-connection + sparse-MoE tail has no mutable
    /// cache state. Compiling this region removes repeated Swift lazy-graph
    /// construction while leaving attention, PLE, radix/prefix caches, and
    /// recurrent state updates on their existing paths.
    private lazy var compiledLayerTailDecode: @Sendable ([MLXArray]) -> [MLXArray] = {
        // The fused affine expert path uses an exact BF16 sigmoid lookup.
        // Materialize it before MLX begins tracing the compiled layer tail;
        // evaluating an array from inside a trace breaks graph capture.
        mlp.switchMLP.prepareQwenAffineDecode()
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.layerTail(
                    attended: arguments[0],
                    residual: arguments[1],
                    injection: arguments[2],
                    verificationPolicy: nil)]
            }
        }
        return compile(shapeless: false, body)
    }()

    /// Compiled counterpart of the deferred inter-layer schedule. It traces
    /// the post-attention hyper-connection read and sparse-MoE work, but leaves
    /// the final stream injection pending so the next layer can consume it in
    /// its fused read. This preserves the dispatch reduction of the deferred
    /// schedule while avoiding repeated Swift graph construction for its tail.
    private lazy var compiledDeferredLayerTailDecode:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        mlp.switchMLP.prepareQwenAffineDecode()
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let mlpRead = self.mlpHyperConnection.mixAfterInjection(
                    output: arguments[0],
                    residual: arguments[1],
                    weights: arguments[2],
                    verificationPolicy: nil, compiledDecode: true)
                return [
                    self.mlp(mlpRead.0, verificationPolicy: nil),
                    mlpRead.1,
                    mlpRead.2,
                ]
            }
        }
        return compile(shapeless: false, body)
    }()

    private lazy var compiledDeferredBatchedVerificationTail:
        @Sendable ([MLXArray]) -> [MLXArray] =
    {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                let read = self.mlpHyperConnection.mixAfterInjection(
                    output: arguments[0], residual: arguments[1], weights: arguments[2])
                return [self.mlp(read.0, verificationPolicy: .batched), read.1, read.2]
            }
        }
        return compile(shapeless: false, body)
    }()

    init(
        _ config: Qwen4ExpTextConfiguration,
        layerIndex: Int,
        forceFullAttention: Bool = false,
        disablePLE: Bool = false,
        captureRecurrentStates: Bool? = nil
    ) {
        isLinear = !forceFullAttention && config.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttention.wrappedValue = Qwen4ExpGatedDeltaNet(
                config, captureRecurrentStates: captureRecurrentStates)
        }
        else { _selfAttention.wrappedValue = Qwen4ExpAttention(config) }
        _mlp.wrappedValue = Qwen4ExpSparseMoE(config)
        if !disablePLE, let pleIndex = config.pleLayerIDs.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4ExpPLE(config, pleLayerIndex: pleIndex)
        }
        _attentionHyperConnection.wrappedValue = Qwen4ExpGatedResidual(config)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(config)
    }

    func configureMappedNGramTable(
        url: URL,
        bits: Int,
        groupSize: Int
    ) throws -> Bool {
        guard let ple else { return false }
        try ple.configureMappedNGramTable(
            url: url,
            bits: bits,
            groupSize: groupSize)
        return true
    }

    func applyMappedNGramResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws -> Bool {
        guard let ple else { return false }
        try ple.applyMappedNGramResidency(policy)
        return true
    }

    func applyCheckpointMultipliers(_ multipliers: MLXArray) {
        ple?.applyCheckpointMultipliers(multipliers)
    }

    var hostNGramMultipliers: [Int64]? { ple?.hostMultipliers }

    func gatedDeltaCacheForTesting(width: Int) -> ArraysCache {
        let cache = Qwen4ExpLayerCache()
        cache.beginMTPVerification(width: width)
        return cache
    }

    func gatedDeltaHistoryForTesting(_ cache: ArraysCache) -> MLXArray? {
        (cache as? Qwen4ExpLayerCache)?.gatedDeltaRollback?.recurrentHistory
    }

    func gatedDeltaRollbackArraysForTesting(_ cache: ArraysCache) -> [MLXArray]? {
        guard let rollback = (cache as? Qwen4ExpLayerCache)?.gatedDeltaRollback else {
            return nil
        }
        return [rollback.queries, rollback.keys, rollback.values, rollback.projectedQKV]
    }

    func indexProjectionForTesting(
        _ input: MLXArray, positions: MLXArray, compiled: Bool
    ) -> [MLXArray] {
        precondition(!isLinear)
        return selfAttention!.indexer.projectionForTesting(input, positions: positions, compiled: compiled)
    }

    func attentionProjectionForTesting(
        _ input: MLXArray, offset: Int, compiled: Bool
    ) -> [MLXArray] {
        precondition(!isLinear)
        return selfAttention!.projectionForTesting(input, offset: offset, compiled: compiled)
    }

    func attentionRequestBatchForTesting(
        _ input: MLXArray, caches: [KVCache], shared: Bool, banked: Bool? = nil
    ) -> MLXArray {
        precondition(!isLinear)
        if shared { return selfAttention!.callRequestBatch(input, caches: caches, angles: nil,
            banked: banked ?? Qwen4ExpRequestAttentionBatch.enabled) }
        return concatenated(caches.indices.map { row in
            selfAttention!(input[row..<(row + 1)], mask: .none, positionIDs: nil, cache: caches[row])
        }, axis: 0)
    }

    func attentionPrefillForTesting(_ input: MLXArray, cache: KVCache) -> MLXArray {
        precondition(!isLinear)
        return selfAttention!(input, mask: .causal, positionIDs: nil, cache: cache)
    }

    func gatedDeltaVerificationForTesting(
        _ input: MLXArray, cache: ArraysCache, compiled: Bool,
        policy: MTPVerificationPolicy = .strictSingletonEquivalent
    ) -> MLXArray {
        precondition(isLinear)
        let cache = cache as! Qwen4ExpLayerCache
        return compiled
            ? linearAttention!(input, cache: cache, verificationPolicy: policy)
            : linearAttention!.uncompiledVerificationForTesting(input, cache: cache, policy: policy)
    }

    func gatedDeltaDecodeForTesting(_ input: MLXArray, cache: ArraysCache) -> MLXArray {
        precondition(isLinear)
        return linearAttention!(input, cache: cache, verificationPolicy: nil)
    }

    var referenceGatedDeltaPrefillNormalizationForTesting: Bool {
        get { linearAttention?.useReferencePrefillQKNormalization ?? false }
        set {
            precondition(isLinear)
            linearAttention!.useReferencePrefillQKNormalization = newValue
        }
    }

    func rollbackGatedDeltaForTesting(_ cache: ArraysCache, keeping count: Int) {
        linearAttention!.rollbackTargetVerification(
            cache: cache as! Qwen4ExpLayerCache, keeping: count)
    }

    /// Only the single full-attention, PLE-free MTP layer may use this route.
    /// The trunk and batched head paths retain their existing execution.
    func repairHeadCacheOnly(
        _ input: MLXArray, positionIDs: MLXArray, cache: Qwen4ExpAttentionCache
    ) -> Bool {
        guard !isLinear, ple == nil else { return false }
        let mixed = attentionHyperConnection.mix(input, verificationPolicy: nil).0
        return selfAttention!.repairCacheOnly(mixed, positionIDs: positionIDs, cache: cache)
    }

    func pleTraceForTesting(
        hidden: MLXArray,
        inputIDs: MLXArray
    ) -> (embedding: MLXArray, output: MLXArray)? {
        ple?.traceForTesting(hidden: hidden, inputIDs: inputIDs)
    }

    /// Diagnostic-only stage trace for the first linear decoder. It executes
    /// the ordinary uncompiled prefill arithmetic, but never runs in serving.
    func linearStageTraceForTesting(
        input: MLXArray,
        cache: KVCache?,
        routerPadTo: Int? = nil,
        hcDownPadTo: Int? = nil,
        hcDownForceUnsplit: Bool = false
    ) -> [(String, MLXArray)] {
        precondition(isLinear && ple == nil)
        let hcStages = attentionHyperConnection.attentionReadTraceForTesting(
            input, downPadTo: hcDownPadTo,
            downForceUnsplit: hcDownForceUnsplit)
        let (attentionRead, attentionResidual, attentionInjection) =
            attentionHyperConnection.attentionRead(
                input, policy: nil,
                compiled: compiledHCReadOverrideForTesting ?? Self.compileStrictAttentionRead)
        let attended = linearAttention!(attentionRead, cache: cache as? ArraysCache,
            verificationPolicy: nil)
        let (mlpRead, mlpResidual, mlpInjection) =
            mlpHyperConnection.mixAfterInjection(
                output: attended, residual: attentionResidual,
                weights: attentionInjection, verificationPolicy: nil)
        let mlpOutput = mlp(mlpRead, verificationPolicy: nil)
        let moeStages = mlp.prefillStageTraceForTesting(mlpRead,
            routerPadTo: routerPadTo)
        let output = mlpHyperConnection.inject(
            mlpOutput, residual: mlpResidual, weights: mlpInjection,
            verificationPolicy: nil)
        return hcStages + [("hc_read", attentionRead), ("gdn_output", attended),
            ("mlp_read", mlpRead)] + moeStages
            + [("moe_output_normal", mlpOutput), ("decoder_output", output)]
    }

    func pleRowIDsForTesting(_ inputIDs: MLXArray) -> MLXArray? {
        ple?.rowIDsForTesting(inputIDs)
    }

    func callAsFunction(
        _ input: MLXArray,
        inputIDs: MLXArray,
        hostTokenIDs: [Int]? = nil,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionIDs: MLXArray?,
        cache: KVCache?,
        fusedQKAngles: MLXArray? = nil,
        verificationPolicy: MTPVerificationPolicy? = nil,
        profiler: Qwen4ExpForwardProfiler? = nil,
        hostProfiler: Qwen4ExpHostProfiler? = nil,
        deferredPLE: Qwen4ExpDeferredPLE? = nil,
        verificationAttentionRows: [KVCache]? = nil,
        verificationAngles: [MLXArray]? = nil,
        headAttentionRows: [KVCache]? = nil,
        draftCapture: Qwen4DraftContext? = nil,
        qsaPositionTables: Qwen4ExpQSAPositionTables? = nil
    ) -> MLXArray {
        let arrayCache = cache as? ArraysCache
        var hidden = input
        if let ple {
            hidden = hidden + ple(
                hidden, inputIDs: inputIDs, cache: arrayCache,
                hostTokenIDs: hostTokenIDs,
                verificationPolicy: verificationPolicy,
                deferredPLE: deferredPLE)
            profiler?.lap(hidden, block: .ple)
        }
        hostProfiler?.lap(.ple)
        var mixed: MLXArray
        var residual: MLXArray
        var injection: MLXArray
        (mixed, residual, injection) = attentionHyperConnection.attentionRead(
            hidden, policy: verificationPolicy,
            compiled: compiledHCReadOverrideForTesting ?? Self.compileStrictAttentionRead)
        profiler?.lap(mixed, block: .hyperConnectionRead)
        draftCapture?.record(mixed)
        hostProfiler?.lap(.hyperConnectionRead)
        let attended: MLXArray
        if let headAttentionRows {
            // Shared head HC/MoE, private QSA histories and real RoPE positions.
            // Unlike the target verifier, keep ordinary head arithmetic here.
            precondition(!isLinear && ple == nil && verificationPolicy == nil)
            attended = concatenated(headAttentionRows.indices.map { row in
                selfAttention!(mixed[row..<(row + 1)],
                    mask: input.dim(1) == 1 ? .none : .causal,
                    positionIDs: positionIDs.map { $0[row..<(row + 1)] },
                    cache: headAttentionRows[row])
            }, axis: 0)
        } else if let verificationAttentionRows {
            precondition(!isLinear && verificationPolicy == .batched)
            attended = concatenated(verificationAttentionRows.indices.map { row in
                selfAttention!(mixed[row..<(row + 1)], mask: .causal, positionIDs: nil,
                    cache: verificationAttentionRows[row], verificationPolicy: .batched,
                    fusedQKAngles: verificationAngles?[row])
            }, axis: 0)
        } else if isLinear {
            attended = linearAttention!(
                mixed, cache: arrayCache,
                verificationPolicy: verificationPolicy)
        } else {
            attended = selfAttention!(
                mixed, mask: attentionMask, positionIDs: positionIDs, cache: cache,
                verificationPolicy: verificationPolicy,
                fusedQKAngles: fusedQKAngles,
                qsaPositionTables: qsaPositionTables)
        }
        profiler?.lap(attended, block: isLinear ? .gatedDelta : .attention)
        hostProfiler?.lap(isLinear ? .gatedDelta : .attention)
        defer { hostProfiler?.lap(.mlp) }
        if let profiler {
            let injected = attentionHyperConnection.inject(
                attended, residual: residual, weights: injection, verificationPolicy: verificationPolicy)
            profiler.lap(injected, block: .hyperConnectionWrite)
            (mixed, residual, injection) = mlpHyperConnection.mix(
                injected, verificationPolicy: verificationPolicy)
            profiler.lap(mixed, block: .hyperConnectionRead)
            let mlpOutput = mlp(mixed, verificationPolicy: verificationPolicy)
            profiler.lap(mlpOutput, block: .mlp)
            let output = mlpHyperConnection.inject(
                mlpOutput, residual: residual, weights: injection, verificationPolicy: verificationPolicy)
            profiler.lap(output, block: .hyperConnectionWrite)
            profiler.endLayer(hasPLE: ple != nil, isLinear: isLinear)
            return output
        }
        if Self.compileLayerTailDecode,
           verificationPolicy == nil,
           input.dim(1) == 1
        {
            return compiledLayerTailDecode([attended, residual, injection])[0]
        }
        if Self.compileLayerTailDecode,
           verificationPolicy == .strictSingletonEquivalent,
           input.dtype == .bfloat16,
           input.dim(0) == 1,
           input.dim(1) > 1,
           input.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth
        {
            if Self.independentExpertVerification {
                return independentExpertVerificationTail(
                    attended: attended, residual: residual, injection: injection, compiled: true,
                    coalesced: Self.coalescedIndependentTail)
            }
            return singletonCompiledVerificationTail(
                attended: attended, residual: residual, injection: injection)
        }
        if Self.compileLayerTailDecode,
           verificationPolicy == .batched,
           input.dtype == .bfloat16, input.dim(0) == 1,
           input.dim(1) > 1,
           input.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth
        {
            return batchedVerificationTail(
                attended: attended, residual: residual, injection: injection,
                compiled: true)
        }
        if Self.compileLayerTailDecode, Self.compileSharedVerificationTail,
           verificationPolicy == .batched, input.dtype == .bfloat16,
           qwen4ExpSupportsSharedVerificationGeometry(batchSize: input.dim(0), width: input.dim(1))
        {
            return sharedVerificationTail(
                attended: attended, residual: residual, injection: injection, compiled: true)
        }
        return layerTail(
            attended: attended,
            residual: residual,
            injection: injection,
            verificationPolicy: verificationPolicy)
    }

    /// Reuse the AR tail's model-owned graph and its exact M=1 kernel choices
    /// for each speculative row. No request cache is captured here: attention
    /// and recurrent-state verification/rollback remain outside this closure.
    /// This avoids both repeated Swift graph construction and the older
    /// unfused MoE/HC path, without switching to width-dependent batched GEMMs.
    func singletonCompiledVerificationTail(
        attended: MLXArray, residual: MLXArray, injection: MLXArray
    ) -> MLXArray {
        precondition(attended.dim(0) == 1 && attended.dim(1) > 0)
        return concatenated((0 ..< attended.dim(1)).map { row in
            compiledLayerTailDecode([
                attended[0..., row ..< (row + 1), 0...],
                residual[0..., row ..< (row + 1), 0...],
                injection[0..., row ..< (row + 1), 0...],
            ])[0]
        }, axis: 1)
    }

    private lazy var compiledIndependentExpertTail = makeIndependentExpertTail(coalesced: false)
    private lazy var compiledCoalescedExpertTail = makeIndependentExpertTail(coalesced: true)

    private func makeIndependentExpertTail(
        coalesced: Bool
    ) -> @Sendable ([MLXArray]) -> [MLXArray] {
        mlp.switchMLP.prepareQwenAffineDecode()
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.independentExpertVerificationTail(attended: arguments[0],
                    residual: arguments[1], injection: arguments[2], compiled: false,
                    coalesced: coalesced)]
            }
        }
        return compile(shapeless: false, body)
    }

    /// Model-owned pure graph: no attention, PLE, KV, recurrent, or request
    /// cache state is captured. Unsupported geometry keeps independent AR
    /// arithmetic. This entry is internal so tests can qualify it with the
    /// production switch still off.
    func independentExpertVerificationTail(
        attended: MLXArray, residual: MLXArray, injection: MLXArray, compiled: Bool,
        coalesced: Bool = false
    ) -> MLXArray {
        if compiled {
            let function = coalesced ? compiledCoalescedExpertTail : compiledIndependentExpertTail
            return function([attended, residual, injection])[0]
        }
        let traceStart = Self.reportIndependentExpertTrace ? DispatchTime.now().uptimeNanoseconds : 0
        precondition(attended.dim(0) == 1 && attended.dim(1) > 0)
        let width = attended.dim(1)
        let coalescedRead = coalesced ? mlpHyperConnection.independentRowsAfterInjection(
            output: attended, residual: residual, weights: injection) : nil
        let reads: [(MLXArray, MLXArray, MLXArray)]
        if let coalescedRead {
            reads = [coalescedRead]
        } else {
            reads = (0..<width).map { row in
                mlpHyperConnection.mixAfterInjection(
                    output: attended[0..., row..<(row + 1), 0...],
                    residual: residual[0..., row..<(row + 1), 0...],
                    weights: injection[0..., row..<(row + 1), 0...], verificationPolicy: nil)
            }
        }
        let mixed = coalescedRead?.0 ?? concatenated(reads.map { $0.0 }, axis: 1)
        guard let outputs = mlp.independentAffineRows(mixed, coalescedShared: coalesced) else {
            if Self.reportIndependentExpertTrace {
                print("[QwenIndependentExperts] trace fallback width=\(width)")
            }
            return concatenated((0..<width).map { row in
                layerTail(attended: attended[0..., row..<(row + 1), 0...],
                    residual: residual[0..., row..<(row + 1), 0...],
                    injection: injection[0..., row..<(row + 1), 0...], verificationPolicy: nil)
            }, axis: 1)
        }
        if Self.reportIndependentExpertTrace {
            let arguments = [attended, residual, injection].map { "\($0.shape):\($0.dtype)" }
                .joined(separator: ";")
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - traceStart) / 1e6
            let diagnostic = "[QwenIndependentExperts] trace active width=\(width) "
                + "coalesced=\(coalesced) "
                + "owner=\(ObjectIdentifier(self)) bridge_stream=\(MLX.Stream()) "
                + "swift_stream=\(StreamOrDevice.default) args=\(arguments) "
                + "graph_ms=\(elapsed) wall=\(Date().timeIntervalSince1970)\n"
            FileHandle.standardError.write(Data(diagnostic.utf8))
        }
        if let coalescedRead {
            return mlpHyperConnection.inject(outputs,
                residual: coalescedRead.1, weights: coalescedRead.2,
                verificationPolicy: .strictSingletonEquivalent)
        }
        return concatenated((0..<width).map { row in
            mlpHyperConnection.inject(outputs[0..., row..<(row + 1), 0...],
                residual: reads[row].1, weights: reads[row].2, verificationPolicy: nil)
        }, axis: 1)
    }

    private lazy var compiledBatchedVerificationTail: @Sendable ([MLXArray]) -> [MLXArray] = {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.batchedVerificationTail(
                    attended: arguments[0], residual: arguments[1], injection: arguments[2],
                    compiled: false)]
            }
        }
        return compile(shapeless: false, body)
    }()

    // Model-owned pure region: no cache, PLE leaf, sampler or request state
    // enters this closure. In particular keep .batched on the HC read too;
    // the older singleton batched tail intentionally uses a different read.
    private lazy var compiledSharedVerificationTail: @Sendable ([MLXArray]) -> [MLXArray] = {
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] arguments in
            CompiledDecodeTrace.withActive {
                [self.sharedVerificationTail(
                    attended: arguments[0], residual: arguments[1], injection: arguments[2],
                    compiled: false)]
            }
        }
        return compile(shapeless: false, body)
    }()

    func sharedVerificationTail(
        attended: MLXArray, residual: MLXArray, injection: MLXArray, compiled: Bool
    ) -> MLXArray {
        if compiled { return compiledSharedVerificationTail([attended, residual, injection])[0] }
        return layerTail(attended: attended, residual: residual, injection: injection,
                         verificationPolicy: .batched)
    }

    /// Experimental batched verifier: retain row-independent HC kernels but
    /// schedule the sorted expert rows together. All inputs are functional;
    /// no KV, recurrent state, or request-owned arrays are captured.
    func batchedVerificationTail(
        attended: MLXArray, residual: MLXArray, injection: MLXArray, compiled: Bool
    ) -> MLXArray {
        if compiled { return compiledBatchedVerificationTail([attended, residual, injection])[0] }
        let read = mlpHyperConnection.mixAfterInjection(
            output: attended, residual: residual, weights: injection)
        let output = mlp(read.0, verificationPolicy: .batched)
        return mlpHyperConnection.inject(output, residual: read.1, weights: read.2)
    }

    private func layerTail(
        attended: MLXArray,
        residual initialResidual: MLXArray,
        injection initialInjection: MLXArray,
        verificationPolicy: MTPVerificationPolicy?
    ) -> MLXArray {
        var mixed: MLXArray
        var residual = initialResidual
        var injection = initialInjection
        (mixed, residual, injection) = mlpHyperConnection.mixAfterInjection(
            output: attended,
            residual: residual,
            weights: injection,
            verificationPolicy: verificationPolicy)
        return mlpHyperConnection.inject(
            mlp(mixed, verificationPolicy: verificationPolicy),
            residual: residual,
            weights: injection,
            verificationPolicy: verificationPolicy)
    }

    /// Scheduling variant that leaves the final MLP stream write
    /// pending. A following non-PLE layer consumes it in the fused attention
    /// hyper-connection read, removing one Metal dispatch at the layer boundary.
    func callDeferringFinalInjection(
        _ input: MLXArray,
        precedingPending: Qwen4ExpPendingHyperConnectionWrite?,
        inputIDs: MLXArray,
        hostTokenIDs: [Int]?,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionIDs: MLXArray?,
        cache: KVCache?,
        fusedQKAngles: MLXArray? = nil,
        hostProfiler: Qwen4ExpHostProfiler? = nil,
        verificationPolicy: MTPVerificationPolicy? = nil,
        deferredPLE: Qwen4ExpDeferredPLE? = nil,
        requestCaches: [KVCache]? = nil,
        requestAngles: [MLXArray]? = nil,
        retainedBatchState: Qwen4ExpRetainedBatchState? = nil,
        retainedLayerIndex: Int = 0,
        verificationAttentionRows: [KVCache]? = nil,
        verificationAngles: [MLXArray]? = nil,
        draftCapture: Qwen4DraftContext? = nil,
        qsaPositionTables: Qwen4ExpQSAPositionTables? = nil
    ) -> (stream: MLXArray, pending: Qwen4ExpPendingHyperConnectionWrite) {
        let arrayCache = cache as? ArraysCache
        var hidden = input
        var pending = precedingPending

        // PLE reads the fully updated stream, so materialize the previous
        // layer's write at this one exceptional boundary before adding PLE.
        if ple != nil, let preceding = pending {
            hidden = attentionHyperConnection.inject(
                preceding.output,
                residual: preceding.residual,
                weights: preceding.weights,
                verificationPolicy: verificationPolicy)
            pending = nil
        }
        if let ple {
            if let requestCaches {
                // Keep each PLE CPU mirror and rolling token/convolution history
                // request-owned. Shared HC/GDN/MLP math follows this row-local
                // lookup; no artificial padding or shared-history key is used.
                if Qwen4ExpPLE.sharedRequestBatch, let hostTokenIDs,
                   let additions = ple.callRequestBatch(hidden,
                       inputIDs: inputIDs, caches: requestCaches, hostTokenIDs: hostTokenIDs) {
                    hidden = hidden + additions
                } else {
                    let additions = requestCaches.indices.map { row in
                        ple(hidden[row..<(row + 1)], inputIDs: inputIDs[row..<(row + 1)],
                            cache: requestCaches[row] as? ArraysCache,
                            hostTokenIDs: hostTokenIDs.map { [$0[row]] }, verificationPolicy: nil)
                    }
                    hidden = hidden + concatenated(additions, axis: 0)
                }
            } else {
                hidden = hidden + ple(
                    hidden, inputIDs: inputIDs, cache: arrayCache,
                    hostTokenIDs: hostTokenIDs,
                    verificationPolicy: verificationPolicy,
                    deferredPLE: deferredPLE)
            }
            hostProfiler?.lap(.ple)
        }

        let attentionRead: (MLXArray, MLXArray, MLXArray)
        if let pending {
            attentionRead = attentionHyperConnection.mixAfterInjection(
                output: pending.output,
                residual: pending.residual,
                weights: pending.weights,
                verificationPolicy: nil,
                matchFusedInjection: verificationPolicy == .batched)
        } else {
            attentionRead = attentionHyperConnection.mix(
                hidden, verificationPolicy: nil)
        }
        draftCapture?.record(attentionRead.0)
        hostProfiler?.lap(.hyperConnectionRead)

        let attended: MLXArray
        if let verificationAttentionRows {
            precondition(!isLinear && verificationPolicy == .batched)
            attended = concatenated(verificationAttentionRows.indices.map { row in
                selfAttention!(attentionRead.0[row..<(row + 1)], mask: .causal, positionIDs: nil,
                    cache: verificationAttentionRows[row], verificationPolicy: .batched,
                    fusedQKAngles: verificationAngles?[row])
            }, axis: 0)
        } else if let requestCaches {
            if isLinear {
                let rows = requestCaches.map { $0 as! Qwen4ExpLayerCache }
                let merged = Qwen4ExpLayerCache()
                if let retained = retainedBatchState?.restore(layer: retainedLayerIndex, rows: rows) {
                    for state in 0..<2 { merged[state] = retained[state] }
                } else {
                    for state in 0..<2 {
                        merged[state] = concatenated(rows.map { $0[state]! }, axis: 0)
                    }
                }
                attended = linearAttention!(attentionRead.0, cache: merged, verificationPolicy: nil)
                for row in rows.indices {
                    for state in 0..<2 { rows[row][state] = merged[state]![row..<(row + 1)] }
                }
                retainedBatchState?.store(layer: retainedLayerIndex, merged: merged, rows: rows)
            } else if Qwen4ExpAttention.sharedRequestProjections {
                attended = selfAttention!.callRequestBatch(
                    attentionRead.0, caches: requestCaches, angles: requestAngles)
            } else {
                // Deliberately retain each row's native QSA/attention path.
                // No full-KV padding: memory remains proportional to actual
                // histories, not B * longestHistory. Retain this measured
                // control when the shared projection experiment is disabled.
                attended = concatenated(requestCaches.indices.map { row in
                    selfAttention!(attentionRead.0[row..<(row + 1)], mask: .none,
                        positionIDs: nil, cache: requestCaches[row],
                        fusedQKAngles: requestAngles?[row])
                }, axis: 0)
            }
        } else {
            attended = isLinear
                ? linearAttention!(attentionRead.0, cache: arrayCache, verificationPolicy: verificationPolicy)
                : selfAttention!(
                    attentionRead.0, mask: attentionMask, positionIDs: positionIDs,
                    cache: cache, verificationPolicy: verificationPolicy,
                    fusedQKAngles: fusedQKAngles,
                    qsaPositionTables: qsaPositionTables)
        }
        hostProfiler?.lap(isLinear ? .gatedDelta : .attention)
        let compiledTail: [MLXArray]?
        if Self.compileLayerTailDecode, input.dim(1) == 1 {
            compiledTail = compiledDeferredLayerTailDecode([
                attended, attentionRead.1, attentionRead.2,
            ])
        } else if Self.compileLayerTailDecode,
                  qwen4ExpCanFuseVerificationHC(input, policy: verificationPolicy, enabled: true)
        {
            compiledTail = compiledDeferredBatchedVerificationTail([
                attended, attentionRead.1, attentionRead.2,
            ])
        } else {
            compiledTail = nil
        }
        let mlpRead: (MLXArray, MLXArray, MLXArray)
        let mlpOutput: MLXArray
        if let compiledTail {
            mlpRead = (compiledTail[0], compiledTail[1], compiledTail[2])
            mlpOutput = compiledTail[0]
        } else {
            mlpRead = mlpHyperConnection.mixAfterInjection(
                output: attended,
                residual: attentionRead.1,
                weights: attentionRead.2,
                verificationPolicy: nil)
            mlpOutput = mlp(mlpRead.0, verificationPolicy: verificationPolicy)
        }
        hostProfiler?.lap(.hyperConnectionRead)
        hostProfiler?.lap(.mlp)
        return (
            mlpRead.1,
            Qwen4ExpPendingHyperConnectionWrite(
                output: mlpOutput,
                residual: mlpRead.1,
                weights: mlpRead.2)
        )
    }

    // The first layer and PLE run independently. Only ordinary community
    // Q4 blocks with the measured shapes may enter a shared trace.
    fileprivate lazy var supportsGroupedRows: Bool = {
        guard Self.compileLayerTailDecode, ple == nil else { return false }
        if let linearAttention { return linearAttention.supportsGroupedDecode }
        guard let a = selfAttention, a.heads == 16, a.kvHeads == 2, a.headDim == 256
        else { return false }
        return Qwen4ExpModel.supportsColumns(a.qProj, 2048, 8192)
            && Qwen4ExpModel.supportsColumns(a.kProj, 2048, 512)
            && Qwen4ExpModel.supportsColumns(a.vProj, 2048, 512)
            && Qwen4ExpModel.supportsColumns(a.indexer.indexQKProj, 2048, 640)
            && Qwen4ExpModel.supportsColumns(a.oProj, 4096, 2048)
    }()

    private func mixRows(_ block: Qwen4ExpGatedResidual, _ output: MLXArray, _ residual: MLXArray,
                         _ weights: MLXArray, compiled: Bool) -> [MLXArray] {
        let count = output.dim(1)
        if let fused = Qwen4ExpHyperConnectionFusion.mixPendingDecode(
            input: residual, normWeight: block.hcNorm.weight, output: output, weights: weights,
            epsilon: block.hcNorm.eps, compiled: compiled, down: block.inputMixWeightDown,
            up: block.inputMixWeightUp, inject: block.blockInjectWeight, rows: count) {
            return [fused.mixed, fused.stream, fused.injection]
        }
        let reads = (0..<count).map { i in
            let range = i..<(i + 1)
            return block.mixAfterInjection(output: output[0..., range],
                residual: residual[0..., range], weights: weights[0..., range], compiledDecode: compiled)
        }
        return [concatenated(reads.map { $0.0 }, axis: 1), concatenated(reads.map { $0.1 }, axis: 1),
                concatenated(reads.map { $0.2 }, axis: 1)]
    }

    private func sharedTail(_ attended: MLXArray, _ residual: MLXArray, _ weights: MLXArray) -> [MLXArray] {
        let mixed = mixRows(mlpHyperConnection, attended, residual, weights, compiled: true)
        let experts = mlp.groupedExperts(mixed[0]) ?? concatenated((0..<attended.dim(1)).map { i in
            mlp(mixed[0][0..., i..<(i + 1)], verificationPolicy: nil)
        }, axis: 1)
        return [experts, mixed[1], mixed[2]]
    }

    // Trace inputs and results use the same order. The first three arrays
    // contain the pending output, residual and injection for all rows. The
    // remaining pairs contain one convolution and one recurrent state per row.
    // Returning just the input signals an unsupported graph before any cache
    // has changed. Neither compiled function captures a request or a cache.
    private lazy var sharedTrace: @Sendable ([MLXArray]) -> [MLXArray] = {
        mlp.switchMLP.prepareQwenAffineDecode()
        _ = Qwen4ExpHyperConnectionFusion.sigmoidTableBF16
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] args in
            let reads = self.mixRows(self.attentionHyperConnection, args[0], args[1], args[2], compiled: false)
            return CompiledDecodeTrace.withActive {
                guard let (output, updates) = self.linearAttention?.groupedDecode(reads[0], args: args)
                else { return [args[0]] }
                return self.sharedTail(output, reads[1], reads[2]) + updates
            }
        }
        return compile(shapeless: false, body)
    }()

    private lazy var sharedAttentionStart: @Sendable ([MLXArray]) -> [MLXArray] = {
        _ = Qwen4ExpHyperConnectionFusion.sigmoidTableBF16
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] args in
            let reads = self.mixRows(self.attentionHyperConnection, args[0], args[1], args[2], compiled: false)
            let x = reads[0]
            guard let a = self.selfAttention,
                  let q = Qwen4ExpModel.projectColumns(x, layer: a.qProj, columns: 8192),
                  let k = Qwen4ExpModel.projectColumns(x, layer: a.kProj, columns: 512),
                  let v = Qwen4ExpModel.projectColumns(x, layer: a.vProj, columns: 512),
                  let index = Qwen4ExpModel.projectColumns(x, layer: a.indexer.indexQKProj, columns: 640)
            else { return [args[0]] }
            return reads + [q, k, v, index]
        }
        return compile(shapeless: false, body)
    }()

    private lazy var sharedAttentionEnd: @Sendable ([MLXArray]) -> [MLXArray] = {
        mlp.switchMLP.prepareQwenAffineDecode()
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] args in
            CompiledDecodeTrace.withActive {
                // Attention has already updated each row's KV. A fallback here
                // must finish the projection without running attention again.
                let layer = self.selfAttention!.oProj
                let projected = Qwen4ExpModel.projectColumns(args[0], layer: layer, columns: 2048)
                    ?? concatenated((0..<args[0].dim(1)).map { i in
                        layer(args[0][0..., i..<(i + 1)])
                    }, axis: 1)
                return self.sharedTail(projected, args[1], args[2])
            }
        }
        return compile(shapeless: false, body)
    }()

    fileprivate func sharedRows(_ args: [MLXArray], caches: [KVCache], angles: [MLXArray?],
                    positions: [Qwen4ExpQSAPositionTables?]) -> [MLXArray]? {
        guard args[0].dtype == .bfloat16, args[0].shape == [1, caches.count, 2048],
              args[1].shape == [1, caches.count, 8192], args[2].shape == [1, caches.count, 4],
              args[1].dtype == .bfloat16, args[2].dtype == .bfloat16 else { return nil }
        if let attention = selfAttention {
            let v = sharedAttentionStart(args)
            guard v.count == 7 else { return nil }
            let attended = caches.indices.map { i in
                let range = i..<(i + 1)
                let projections = Qwen4ExpAttention.ProjectionRows(
                    query: v[3][0..., range], key: v[4][0..., range],
                    value: v[5][0..., range], index: v[6][0..., range],
                    normalizedQuery: nil, normalizedKey: nil)
                return attention(v[0][0..., range], mask: .none, positionIDs: nil, cache: caches[i],
                    fusedQKAngles: angles[i], projected: projections, deferOutputProjection: true,
                    qsaPositionTables: positions[i])
            }
            return sharedAttentionEnd([concatenated(attended, axis: 1), v[1], v[2]])
        }
        var inputs = args
        let rows = caches.compactMap { $0 as? Qwen4ExpLayerCache }
        guard rows.count == caches.count else { return nil }
        for row in rows {
            guard let c = row[0], let h = row[1], c.shape == [1, 3, 8192], c.dtype == .bfloat16,
                  h.shape == [1, 32, 128, 128], h.dtype == .float32 else { return nil }
            inputs += [c, h]
        }
        let outputs = sharedTrace(inputs)
        guard outputs.count == inputs.count else { return nil }
        for i in rows.indices {
            rows[i][0] = outputs[2 * i + 3]
            rows[i][1] = outputs[2 * i + 4]
        }
        return Array(outputs.prefix(3))
    }

    func materializeFinalInjection(
        _ pending: Qwen4ExpPendingHyperConnectionWrite,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        mlpHyperConnection.inject(
            pending.output,
            residual: pending.residual,
            weights: pending.weights,
            verificationPolicy: verificationPolicy)
    }
}

private final class Qwen4ExpModelInner: Module {
    private static let verificationAsyncLadderStride = max(0, Int(
        QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_ASYNC_LADDER"] ?? "0") ?? 0)
    // Separate opt-in for shared request verification. Every submission uses
    // the same deferred-PLE flush barrier as singleton verification below.
    private static let sharedVerificationAsyncLadderStride = max(0, Int(
        QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_SHARED_ASYNC_LADDER"] ?? "0") ?? 0)
    private static let deferVerificationHC =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_DEFER_HC"] == "1"
    private static let shareDecodeQSAPositions: Bool = {
        if let override = ProcessInfo.processInfo.environment["AFM_QWEN4_DECODE_QSA_POSITIONS"] {
            return override == "1"
        }
        #if canImport(Metal)
        return MTLCreateSystemDefaultDevice()?.name == "Apple M3 Ultra"
        #else
        return false
        #endif
    }()
    private static let shareVerificationQSAPositions =
        ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_SHARED_QSA_POSITIONS"] == "1"
    private static let deferInterLayerHyperConnectionWriteDecode =
        ProcessInfo.processInfo.environment["AFM_QWEN_DEFER_HC_WRITE"] != "0"
    /// Carry a completed layer's final HC write into the next layer, whose
    /// grouped normalization can consume it in one Metal pass. Graph-equivalence
    /// and live prefix-cache/API qualification cover the default; retain `0`
    /// only as a diagnostic and recovery escape hatch.
    private static let deferInterLayerHyperConnectionWritePrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN_PREFILL_DEFER_HC"] != "0"

    // Hold one small completion dependency rather than retaining the hidden
    // stream. Limit queued prefill work without changing the chunk shapes.
    private static let tightPrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN4_TIGHT_PREFILL"] == "1"
    private static let compactPrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN4_COMPACT_PREFILL"] == "1"
    private static let boundPrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN4_BOUND_PREFILL"] == "1"

    private static let prefillAsyncLadderEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PREFILL_ASYNC_LADDER"] != "0"

    /// Decode-side submission ladder. A completed layer prefix is
    /// handed to MLX while Swift continues constructing the rest of the token
    /// graph, allowing CPU graph construction and GPU execution to overlap.
    ///
    /// The scheduling technique is described by ddalcu/mlx-serve's
    /// `Transformer.ladderStep` (MIT). Exact-checkpoint A/B on Qwen3.8 Flash
    /// Next established eight layers as the default Swift graph boundary.
    /// Setting `AFM_QWEN_DECODE_ASYNC_LADDER=0` disables the optimization;
    /// `auto` or an invalid value retains the measured default, while a
    /// positive integer selects an explicit diagnostic stride. No model
    /// operation, cache update, or numerical value changes.
    private static let decodeAsyncLadderStride: Int = {
        guard let raw = ProcessInfo.processInfo.environment[
            "AFM_QWEN_DECODE_ASYNC_LADDER"
        ] else { return 8 }
        if raw == "auto" { return 8 }
        return max(Int(raw) ?? 8, 0)
    }()

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual
    private let fusedQKRoPE: Qwen4ExpMultimodalRoPE

    init(_ config: Qwen4ExpTextConfiguration) {
        fusedQKRoPE = Qwen4ExpMultimodalRoPE(
            dimensions: Int(Float(config.headDim) * config.partialRotaryFactor),
            base: config.ropeTheta,
            mropeSection: config.mropeSection)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            Qwen4ExpDecoderLayer(config, layerIndex: $0)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(config, useCombine: false)
    }

    func configureMappedNGramTable(
        url: URL,
        bits: Int,
        groupSize: Int
    ) throws -> Int {
        var configured = 0
        for layer in layers {
            if try layer.configureMappedNGramTable(
                url: url,
                bits: bits,
                groupSize: groupSize)
            {
                configured += 1
            }
        }
        return configured
    }

    func applyMappedNGramResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws {
        for layer in layers where try layer.applyMappedNGramResidency(policy) {
            return
        }
    }

    func applyCheckpointMultipliers(_ weights: [String: MLXArray]) {
        for (index, layer) in layers.enumerated() {
            guard let multipliers = weights[
                "model.layers.\(index).ple.ple_embedding.layer_multipliers"
            ] else { continue }
            layer.applyCheckpointMultipliers(multipliers)
        }
    }

    var hostNGramMultipliers: [[Int64]] {
        layers.compactMap(\.hostNGramMultipliers)
    }

    func forwardStream(
        _ inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]?,
        hostTokenIDs: [Int]? = nil,
        verificationPolicy: MTPVerificationPolicy? = nil,
        combineWithFinalMixer: Bool = false,
        verificationLadderOverride: Int? = nil,
        draftContext: Qwen4DraftContext? = nil,
        verificationAttentionRows: [[KVCache]]? = nil
    ) -> MLXArray {
        var hidden = MLX.tiled(
            inputEmbeddings ?? embedTokens(inputIDs),
            repetitions: [1, 1, hyperConnectionMixer.hcCount])
        let layerCaches: [KVCache?] = cache ?? Array(repeating: nil, count: layers.count)
        let attentionIndex = layers.firstIndex { !$0.isLinear }
        let mask = attentionIndex.map { createAttentionMask(h: hidden, cache: layerCaches[$0]) } ?? .none
        let sharedFusedQKAngles: MLXArray?
        if Qwen4ExpQKNormRoPEFusion.shouldPrepareSharedAngles(
               batchSize: hidden.dim(0),
               sequenceLength: hidden.dim(1),
               dtype: hidden.dtype),
           let attentionIndex
        {
            let offset = layerCaches[attentionIndex]?.offset ?? 0
            // Explicit position IDs may carry multimodal t/h/w coordinates;
            // those must stay on the authoritative per-layer M-RoPE path.
            sharedFusedQKAngles = positionIDs == nil
                ? fusedQKRoPE.fusedAngleRows(
                    offset: offset, sequenceLength: hidden.dim(1))
                : nil
        } else {
            sharedFusedQKAngles = nil
        }
        // Each request retains its real position and sparse index history.
        // Reuse per-row angle tables across attention layers; no KV padding or
        // offset normalization is allowed in this speculative adapter.
        let verificationAngles: [MLXArray]? = verificationAttentionRows.flatMap { rows in
            guard let attentionIndex,
                  Qwen4ExpQKNormRoPEFusion.shouldPrepareSharedAngles(
                    batchSize: 1, sequenceLength: hidden.dim(1), dtype: hidden.dtype)
            else { return nil }
            return rows.map { fusedQKRoPE.fusedAngleRows(
                offset: $0[attentionIndex].offset, sequenceLength: hidden.dim(1)) }
        }
        let deferInterLayerWrite = (Self.deferInterLayerHyperConnectionWriteDecode
            && verificationPolicy == nil && hidden.dim(1) == 1)
            || (Self.deferInterLayerHyperConnectionWritePrefill
                && verificationPolicy == nil && hidden.dim(1) >= 128)
            || qwen4ExpCanFuseVerificationHC(
                hidden, policy: verificationPolicy, enabled: Self.deferVerificationHC)
        let decodeAsyncLadderStride = Self.decodeAsyncLadderStride
        let useDecodeAsyncLadder = decodeAsyncLadderStride > 0
            && verificationPolicy == nil
            && hidden.dim(1) == 1
        let prefillStride = hidden.dim(1) >= 128 ? qwen4ExpPrefillDispatchStride(
            shape: hidden.shape, layerCount: layers.count, policy: verificationPolicy,
            enabled: Self.prefillAsyncLadderEnabled && hidden.dtype == .bfloat16
                && !CompiledDecodeTrace.isActive) : 0
        // Both bounded queues keep three completion dependencies. Compact
        // submits layer pairs and waits at layer eight. Tight submits single
        // layers and waits at layer four. Neither changes prompt chunk widths.
        let compact = prefillStride > 0 && Self.boundPrefill && (Self.compactPrefill || Self.tightPrefill)
        let submissionStride = compact ? (Self.tightPrefill ? 1 : 2) : prefillStride
        var prefillFences: [MLXArray] = []
        var lastPrefillFence: MLXArray?
        let verifyStride = qwen4ExpVerificationDispatchStride(
            batchSize: hidden.dim(0), width: hidden.dim(1), policy: verificationPolicy,
            singletonStride: verificationLadderOverride ?? Self.verificationAsyncLadderStride,
            sharedStride: verificationLadderOverride ?? Self.sharedVerificationAsyncLadderStride)
        let useVerifyAsyncLadder = verifyStride > 0
        let profiler = Qwen4ExpForwardProfiler.make(sequenceLength: hidden.dim(1))
        let hostProfiler = Qwen4ExpHostProfiler.make(sequenceLength: hidden.dim(1))
        // Verification has a separate, off-by-default dispatch experiment.
        // Every boundary MUST flush private PLE leaves before evaluating any
        // graph that can read them. Synchronizing profilers retain eager PLE.
        let deferredPLE = verificationPolicy != nil && hidden.dim(1) > 1
            && profiler == nil
            && ProcessInfo.processInfo.environment["VMLX_DSV4_STAGE_PROFILE"] != "1"
            ? Qwen4ExpDeferredPLE() : nil
        // Share only the per-forward trigonometric tables. Each sparse layer
        // still selects its own offset and validates its stored key positions.
        let shareDecode = verificationPolicy == nil && hidden.dim(1) == 1
            && Self.shareDecodeQSAPositions && hidden.dtype == .bfloat16
            && Device.defaultDevice().deviceType == .gpu
        let shareVerify = Self.shareVerificationQSAPositions
            && verificationPolicy == .strictSingletonEquivalent && hidden.dim(1) > 1
            && hidden.dim(1) <= VerifyWidthLinear.maximumAcceleratedWidth
        let qsaPositionTables = positionIDs == nil && hidden.dim(0) == 1 && (shareDecode || shareVerify)
            ? Qwen4ExpQSAPositionTables(rope: fusedQKRoPE) : nil
        profiler?.start(hidden)
        var pending: Qwen4ExpPendingHyperConnectionWrite?
        for (index, layer) in layers.enumerated() {
            if deferInterLayerWrite, profiler == nil {
                let result = layer.callDeferringFinalInjection(
                    hidden,
                    precedingPending: pending,
                    inputIDs: inputIDs,
                    hostTokenIDs: hostTokenIDs,
                    attentionMask: mask,
                    positionIDs: positionIDs,
                    cache: layerCaches[index],
                    fusedQKAngles: sharedFusedQKAngles,
                    hostProfiler: hostProfiler,
                    verificationPolicy: verificationPolicy,
                    deferredPLE: deferredPLE,
                    verificationAttentionRows: layer.isLinear ? nil : verificationAttentionRows?.map { $0[index] },
                    verificationAngles: verificationAngles,
                    draftCapture: draftContext?.capture(at: index),
                    qsaPositionTables: qsaPositionTables)
                hidden = result.stream
                pending = result.pending
            } else {
                hidden = layer(
                    hidden, inputIDs: inputIDs,
                    hostTokenIDs: hostTokenIDs,
                    attentionMask: mask, positionIDs: positionIDs, cache: layerCaches[index],
                    fusedQKAngles: sharedFusedQKAngles,
                    verificationPolicy: verificationPolicy,
                    profiler: profiler,
                    hostProfiler: hostProfiler,
                    deferredPLE: deferredPLE,
                    verificationAttentionRows: layer.isLinear ? nil : verificationAttentionRows?.map { $0[index] },
                    verificationAngles: verificationAngles,
                    draftCapture: draftContext?.capture(at: index),
                    qsaPositionTables: qsaPositionTables)
            }
            let dispatchDecode = useDecodeAsyncLadder
                && (index + 1).isMultiple(of: decodeAsyncLadderStride)
            let dispatchVerify = useVerifyAsyncLadder
                && (index + 1).isMultiple(of: verifyStride)
            let dispatchPrefill = prefillStride > 0 && (index + 1).isMultiple(of: submissionStride)
            if index + 1 < layers.count, dispatchDecode || dispatchVerify || dispatchPrefill {
                if dispatchVerify {
                    deferredPLE?.flush()
                    hostProfiler?.lap(.pleFill)
                }
                if let pending {
                    asyncEval([
                        pending.output,
                        pending.residual,
                        pending.weights,
                    ])
                } else {
                    asyncEval(hidden)
                }
                if dispatchPrefill, compact, let pending {
                    if prefillFences.count == 3 { eval(prefillFences.removeFirst()) }
                    prefillFences.append(pending.weights)
                } else if dispatchPrefill, Self.boundPrefill, (index + 1).isMultiple(of: 8),
                   let pending {
                    if let lastPrefillFence { eval(lastPrefillFence) }
                    lastPrefillFence = pending.weights
                }
                hostProfiler?.lap(.submission)
            }
        }
        if combineWithFinalMixer, let pending {
            hidden = hyperConnectionMixer.combineAfterInjection(
                output: pending.output,
                residual: pending.residual,
                weights: pending.weights,
                verificationPolicy: verificationPolicy)
            hostProfiler?.lap(.finalWrite)
        } else {
            if let pending, let finalLayer = layers.last {
                hidden = finalLayer.materializeFinalInjection(pending, verificationPolicy: verificationPolicy)
                hostProfiler?.lap(.finalWrite)
            }
            if combineWithFinalMixer {
                hidden = hyperConnectionMixer.combine(
                    hidden, verificationPolicy: verificationPolicy)
            }
        }
        profiler?.report()
        hostProfiler?.report()
        // Complete host history and leaf contents before returning any lazy
        // graph to callers that may evaluate it or perform cache rollback.
        deferredPLE?.flush()
        return hidden
    }

    private static let submitEachGroupedLayer =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SUBMIT_EACH"] == "1"
    private static let groupRows =
        ProcessInfo.processInfo.environment["AFM_QWEN4_GROUPED_ROWS"] == "1"

    private static let batchPositions =
        ProcessInfo.processInfo.environment["AFM_QWEN4_BATCH_POSITIONS"] == "1"

    /// The optional packed path carries the pending
    /// stream between compatible layers, retaining singleton reduction order.
    /// Recurrent updates, sparse selection and attention histories stay local.
    func interleavedDecode(_ tokens: [Int], caches: [[KVCache]]) -> [MLXArray]? {
        guard Self.deferInterLayerHyperConnectionWriteDecode, (2...8).contains(tokens.count),
              let attentionIndex = layers.firstIndex(where: { !$0.isLinear }),
              caches.count == tokens.count, caches.allSatisfy({ $0.count == layers.count })
        else { return nil }

        // Reject invalid/aliased rows before advancing any cache. Inspect
        // metadata directly to avoid creating snapshot slices on every token.
        var owners = Set<ObjectIdentifier>()
        owners.reserveCapacity(tokens.count * layers.count)
        for bank in caches {
            for (index, layer) in layers.enumerated() {
                if layer.isLinear {
                    guard let cache = bank[index] as? Qwen4ExpLayerCache,
                          owners.insert(ObjectIdentifier(cache)).inserted,
                          cache.mtpVerificationWidth == nil,
                          let conv = cache[0], let recurrent = cache[1],
                          conv.ndim > 0, conv.dim(0) == 1,
                          recurrent.ndim > 0, recurrent.dim(0) == 1
                    else { return nil }
                } else {
                    guard let cache = bank[index] as? Qwen4ExpAttentionCache,
                          owners.insert(ObjectIdentifier(cache)).inserted,
                          cache.canDecodeSingleRow else { return nil }
                }
            }
        }
        let ids = tokens.map { MLXArray(Int32($0)).reshaped(1, 1) }
        var hidden = ids.map {
            tiled(embedTokens($0), repetitions: [1, 1, hyperConnectionMixer.hcCount])
        }
        let sharedAngles = Qwen4ExpQKNormRoPEFusion.shouldPrepareSharedAngles(
            batchSize: 1, sequenceLength: 1, dtype: hidden[0].dtype)
        // All rows run serially through the same layer geometry. Reuse only
        // position-dependent values, keyed by each row's own absolute offset.
        let batchTables = Self.groupRows && Self.batchPositions && Self.shareDecodeQSAPositions
            ? Qwen4ExpQSAPositionTables(rope: fusedQKRoPE) : nil
        let angles = caches.map { row -> MLXArray? in
            guard sharedAngles else { return nil }
            let offset = row[attentionIndex].offset
            return batchTables?.singleTokenAngles(offset: offset)
                ?? fusedQKRoPE.fusedAngleRows(offset: offset, sequenceLength: 1)
        }
        let positions = ids.map { _ -> Qwen4ExpQSAPositionTables? in
            guard Self.shareDecodeQSAPositions else { return nil }
            return batchTables ?? Qwen4ExpQSAPositionTables(rope: fusedQKRoPE)
        }
        var pending = [Qwen4ExpPendingHyperConnectionWrite]()
        var grouped: [MLXArray]?
        func unpack(_ values: [MLXArray]) -> [Qwen4ExpPendingHyperConnectionWrite] {
            tokens.indices.map { row in
                let range = row..<(row + 1)
                return .init(output: values[0][0..., range], residual: values[1][0..., range],
                             weights: values[2][0..., range])
            }
        }
        for (index, layer) in layers.enumerated() {
            let submit = index + 1 < layers.count
                && ((Self.groupRows && Self.submitEachGroupedLayer) || (index + 1).isMultiple(of: 2))
            if Self.groupRows, index > 0, layer.supportsGroupedRows {
                let inputs = grouped ?? [concatenated(pending.map { $0.output }, axis: 1),
                    concatenated(pending.map { $0.residual }, axis: 1),
                    concatenated(pending.map { $0.weights }, axis: 1)]
                if let next = layer.sharedRows(inputs, caches: caches.map({ $0[index] }),
                                               angles: angles, positions: positions) {
                    grouped = next
                    if submit { asyncEval(next) }
                    continue
                }
            }
            if let values = grouped {
                pending = unpack(values)
                hidden = pending.map { $0.residual }
                grouped = nil
            }
            var next = [Qwen4ExpPendingHyperConnectionWrite]()
            next.reserveCapacity(tokens.count)
            for row in tokens.indices {
                let step = layer.callDeferringFinalInjection(
                    hidden[row], precedingPending: pending.isEmpty ? nil : pending[row],
                    inputIDs: ids[row], hostTokenIDs: nil, attentionMask: .none, positionIDs: nil,
                    cache: caches[row][index], fusedQKAngles: angles[row],
                    qsaPositionTables: positions[row])
                hidden[row] = step.stream
                next.append(step.pending)
            }
            pending = next
            if submit { asyncEval(pending.flatMap { [$0.output, $0.residual, $0.weights] }) }
        }
        if let grouped { pending = unpack(grouped) }
        return pending.map {
            hyperConnectionMixer.combineAfterInjection(
                output: $0.output, residual: $0.residual, weights: $0.weights)
        }
    }

    /// Mixed-position AR adapter. Like mlx-serve's MIT-licensed
    /// forwardMoeBatchedDecode, share fixed-size state/math while retaining each
    /// request's attention history. Projection sharing is separately opt-in;
    /// QSA selection stays per row. Speculative rollback is not supported here.
    func forwardRequestBatch(
        tokens: [Int], caches: [[KVCache]], retainedState: Qwen4ExpRetainedBatchState? = nil
    ) -> MLXArray? {
        guard tokens.count > 1, tokens.count <= Qwen4ExpGatedDeltaPrework.maximumBatchSize,
              caches.count == tokens.count,
              caches.allSatisfy({ $0.count == layers.count }) else { return nil }
        // Complete all validation BEFORE mutating any row. An unsupported row
        // returns nil for scheduler fallback, never a half-advanced batch.
        for index in layers.indices {
            if layers[index].isLinear {
                let rows = caches.compactMap { $0[index] as? Qwen4ExpLayerCache }
                guard rows.count == caches.count,
                      Set(rows.map(ObjectIdentifier.init)).count == rows.count,
                      rows.allSatisfy({ $0.mtpVerificationWidth == nil && $0[0] != nil && $0[1] != nil })
                else { return nil }
                for state in 0..<2 {
                    let first = rows[0][state]!
                    guard first.ndim > 0, first.dim(0) == 1,
                          rows.allSatisfy({ $0[state]!.shape == first.shape && $0[state]!.dtype == first.dtype })
                    else { return nil }
                }
            } else {
                // A full-attention PLE layer needs its own combined cache
                // contract; do not fabricate that state in this adapter.
                guard layers[index].ple == nil else { return nil }
                let rows = caches.compactMap { $0[index] as? Qwen4ExpAttentionCache }
                guard rows.count == caches.count,
                      Set(rows.map(ObjectIdentifier.init)).count == rows.count,
                      rows.allSatisfy({ $0.mtpVerificationWidth == nil && $0.offset > 0 && !$0.state.isEmpty
                          && $0.state.allSatisfy({ $0.ndim > 0 && $0.dim(0) == 1 }) })
                else { return nil }
            }
        }
        let ids = MLXArray(tokens).reshaped(tokens.count, 1)
        var hidden = tiled(embedTokens(ids), repetitions: [1, 1, hyperConnectionMixer.hcCount])
        let attentionIndex = layers.firstIndex { !$0.isLinear }
        let sharedAngles = Qwen4ExpQKNormRoPEFusion.shouldPrepareSharedAngles(
            batchSize: 1, sequenceLength: 1, dtype: hidden.dtype)
        let angles = (sharedAngles ? attentionIndex : nil).map { index in
            caches.map { fusedQKRoPE.fusedAngleRows(offset: $0[index].offset, sequenceLength: 1) }
        }
        var pending: Qwen4ExpPendingHyperConnectionWrite?
        for (index, layer) in layers.enumerated() {
            let result = layer.callDeferringFinalInjection(hidden, precedingPending: pending,
                inputIDs: ids, hostTokenIDs: tokens, attentionMask: .none, positionIDs: nil,
                cache: nil, requestCaches: caches.map { $0[index] }, requestAngles: angles,
                retainedBatchState: retainedState, retainedLayerIndex: index)
            hidden = result.stream
            pending = result.pending
            if Self.decodeAsyncLadderStride > 0, index + 1 < layers.count,
               (index + 1).isMultiple(of: Self.decodeAsyncLadderStride) {
                asyncEval(result.pending.output, result.pending.residual, result.pending.weights)
            }
        }
        if let pending {
            return hyperConnectionMixer.combineAfterInjection(output: pending.output,
                residual: pending.residual, weights: pending.weights)
        }
        return hyperConnectionMixer.combine(hidden)
    }

    func layerStreams(
        _ inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]? = nil,
        lastRowOnly: Bool = false
    ) -> [MLXArray] {
        var hidden = MLX.tiled(
            inputEmbeddings ?? embedTokens(inputIDs),
            repetitions: [1, 1, hyperConnectionMixer.hcCount])
        func captured(_ value: MLXArray) -> MLXArray {
            guard lastRowOnly else { return value }
            let row = value[0..., (value.dim(1) - 1)..., 0...]
            eval(row)
            return row
        }
        var streams = [captured(hidden)]
        let layerCaches: [KVCache?] = cache ?? Array(repeating: nil, count: layers.count)
        let attentionIndex = layers.firstIndex { !$0.isLinear }
        let mask = attentionIndex.map { createAttentionMask(h: hidden, cache: layerCaches[$0]) } ?? .none
        for (index, layer) in layers.enumerated() {
            hidden = layer(
                hidden, inputIDs: inputIDs,
                attentionMask: mask, positionIDs: positionIDs, cache: layerCaches[index])
            streams.append(captured(hidden))
        }
        streams.append(captured(hyperConnectionMixer.combine(hidden)))
        return streams
    }

    func firstLinearLayerStageTraceForTesting(
        inputIDs: MLXArray, cache: KVCache?, routerPadTo: Int? = nil,
        hcDownPadTo: Int? = nil, hcDownForceUnsplit: Bool = false
    ) -> [(String, MLXArray)] {
        let input = MLX.tiled(embedTokens(inputIDs),
            repetitions: [1, 1, hyperConnectionMixer.hcCount])
        return layers[0].linearStageTraceForTesting(
            input: input, cache: cache, routerPadTo: routerPadTo,
            hcDownPadTo: hcDownPadTo,
            hcDownForceUnsplit: hcDownForceUnsplit)
    }

    func firstPLETraceForTesting(
        inputIDs: MLXArray
    ) -> (embedding: MLXArray, output: MLXArray)? {
        guard let layerIndex = layers.firstIndex(where: { $0.ple != nil }) else {
            return nil
        }
        let streams = layerStreams(inputIDs)
        return layers[layerIndex].pleTraceForTesting(
            hidden: streams[layerIndex], inputIDs: inputIDs)
    }

    func firstPLERequestBatchForTesting(
        hidden: MLXArray, tokens: [Int], caches: [[KVCache]], shared: Bool
    ) -> MLXArray? {
        guard let index = layers.firstIndex(where: { $0.ple != nil }),
              tokens.count > 1, tokens.count == caches.count,
              caches.allSatisfy({ $0.count == layers.count }) else { return nil }
        let ple = layers[index].ple!
        let ids = MLXArray(tokens).reshaped(tokens.count, 1)
        let rows = caches.map { $0[index] }
        if shared {
            return ple.callRequestBatch(hidden, inputIDs: ids,
                caches: rows, hostTokenIDs: tokens)
        }
        return concatenated(rows.indices.map { row in
            ple(hidden[row..<(row + 1)], inputIDs: ids[row..<(row + 1)],
                cache: rows[row] as? ArraysCache,
                hostTokenIDs: [tokens[row]], verificationPolicy: nil)
        }, axis: 0)
    }

    func firstPLERowIDsForTesting(_ inputIDs: MLXArray) -> MLXArray? {
        layers.first(where: { $0.ple != nil })?.pleRowIDsForTesting(inputIDs)
    }

    func callAsFunction(
        _ inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]?,
        hostTokenIDs: [Int]? = nil,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        forwardStream(
            inputIDs,
            inputEmbeddings: inputEmbeddings,
            positionIDs: positionIDs,
            cache: cache,
            hostTokenIDs: hostTokenIDs,
            verificationPolicy: verificationPolicy,
            combineWithFinalMixer: true
        )
    }

    func combineStream(
        _ stream: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        hyperConnectionMixer.combine(
            stream, verificationPolicy: verificationPolicy)
    }
}

// MARK: - Native MTP head

/// Resolves Qwen Next's native predictor from the main checkpoint without
/// sweeping unrelated model shards. This follows the in-checkpoint layout
/// used by the official Qwen release and the MIT-licensed ddalcu/mlx-serve
/// loader: only shards assigned to `language_model.mtp.*` are opened.
private struct Qwen4ExpEmbeddedMTPCheckpoint {
    static let prefix = "language_model.mtp."
    let nativeLayout: Bool

    let shardURLs: [URL]
    let indexedKeys: Set<String>

    init(modelDirectory: URL) throws {
        let indexURL = modelDirectory.appendingPathComponent(
            "model.safetensors.index.json")
        let data = try Data(contentsOf: indexURL, options: [.mappedIfSafe])
        guard data.count <= 128 * 1_024 * 1_024,
              let object = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let weightMap = object["weight_map"] as? [String: String]
        else {
            throw Self.error("Qwen Next safetensor index is missing or malformed")
        }

        let selectedPrefix = weightMap.keys.contains(where: { $0.hasPrefix(Self.prefix) })
            ? Self.prefix : "mtp."
        let assignments = weightMap.filter { $0.key.hasPrefix(selectedPrefix) }
        nativeLayout = selectedPrefix == "mtp."
            && assignments["mtp.fc_embedding.scales"] == nil
        let requiredMarkers = [
            "fc_embedding.weight",
            "fc_hidden.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp.switch_mlp.gate_proj.weight",
            "hyper_connection_mixer.hc_norm.weight",
        ]
        guard requiredMarkers.allSatisfy({ assignments[selectedPrefix + $0] != nil })
        else {
            throw Self.error("Qwen Next checkpoint has no complete native MTP head")
        }

        indexedKeys = Set(assignments.keys)
        var seen = Set<String>()
        var urls = [URL]()
        for shard in assignments.values.sorted() where seen.insert(shard).inserted {
            urls.append(try Self.containedShardURL(
                named: shard, modelDirectory: modelDirectory))
        }
        shardURLs = urls
    }

    func loadArrays() throws -> [String: MLXArray] {
        var selected = [String: MLXArray]()
        for url in shardURLs {
            let arrays = try MLX.loadArrays(url: url)
            for (key, value) in arrays where indexedKeys.contains(key) {
                guard selected.updateValue(value, forKey: key) == nil else {
                    throw Self.error("Qwen Next MTP tensor appears in multiple shards: \(key)")
                }
            }
        }
        guard Set(selected.keys) == indexedKeys else {
            throw Self.error("Qwen Next MTP index and shard payloads disagree")
        }
        return selected
    }

    private static func containedShardURL(
        named name: String,
        modelDirectory: URL
    ) throws -> URL {
        guard !name.isEmpty, !name.hasPrefix("/"),
              !name.split(separator: "/").contains("..")
        else { throw error("Unsafe Qwen Next shard path in safetensor index") }

        let root = modelDirectory.resolvingSymlinksInPath().standardizedFileURL
        let candidate = modelDirectory.appendingPathComponent(name)
            .standardizedFileURL
        guard FileManager.default.fileExists(atPath: candidate.path) else {
            throw error("Qwen Next MTP tensor shard is missing: \(name)")
        }
        let resolved = candidate.resolvingSymlinksInPath()
        guard qwenNGramPathIsInsideCheckpointBoundary(resolved, modelRoot: root) else {
            throw error("Qwen Next shard path escapes the model directory")
        }
        // MLX dispatches on the .safetensors extension of the snapshot entry.
        return candidate
    }

    private static func error(_ message: String) -> NSError {
        NSError(
            domain: "Qwen4ExpEmbeddedMTP", code: 1,
            userInfo: [NSLocalizedDescriptionKey: message])
    }
}

/// Qwen3.8-Flash-Next's one-layer native multi-token-prediction head.
///
/// Unlike the earlier Qwen MTP head, `fc_hidden` is shared across each of the
/// four hyper-connection streams. The head then runs a complete QSA + sparse
/// MoE decoder layer and its own final hyper-connection mixer.
public final class Qwen4ExpMTPHead: Module {
    private static let cacheOnlyRepairEnabled = QwenMTPExecutionProfile.environment[
        "AFM_QWEN_MTP_CACHE_ONLY_REPAIR"] == "1"
    private static let attentionDiagnosticsEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_ATTN"] == "all"
        || ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_ATTN_HOST"] == "all"
        || ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_QSA"] == "1"
    @ModuleInfo(key: "pre_fc_norm_embedding") private var preFcNormEmbedding: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") private var preFcNormHidden: RMSNorm
    @ModuleInfo(key: "fc_embedding") private var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") private var fcHidden: Linear
    @ModuleInfo private var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") private var hyperConnectionMixer: Qwen4ExpGatedResidual

    private let hiddenSize: Int
    private let hcCount: Int
    private let indexerCompressRatio: Int

    init(_ config: Qwen4ExpTextConfiguration) {
        hiddenSize = config.hiddenSize
        hcCount = config.hcCount
        indexerCompressRatio = config.indexerCompressRatio
        _preFcNormEmbedding.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _preFcNormHidden.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize * config.hcCount, eps: config.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(
            config.hiddenSize, config.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(
            config.hiddenSize, config.hiddenSize, bias: false)
        _layers.wrappedValue = [
            Qwen4ExpDecoderLayer(
                config,
                layerIndex: 0,
                forceFullAttention: true,
                disablePLE: true
            )
        ]
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            config, useCombine: false)
    }

    public struct Output {
        public let stream: MLXArray
        public let hidden: MLXArray
    }

    public func callAsFunction(
        hiddenStream: MLXArray,
        tokenEmbeddings: MLXArray,
        tokenIDs: MLXArray,
        positionIDs: MLXArray,
        cache: [KVCache]
    ) -> Output {
        forward(hiddenStream: hiddenStream, tokenEmbeddings: tokenEmbeddings,
            tokenIDs: tokenIDs, positionIDs: positionIDs, cache: cache)
    }

    /// Share pure head transforms without padding or merging attention caches.
    /// Each cache is updated exactly once; positions are explicit per request.
    func forwardRequestBatch(
        hiddenStream: MLXArray, tokenEmbeddings: MLXArray,
        tokenIDs: MLXArray, positionIDs: MLXArray, caches: [[KVCache]]
    ) -> Output? {
        guard (2...8).contains(caches.count), tokenIDs.ndim == 2,
              (1...4).contains(tokenIDs.dim(1)), tokenIDs.dim(0) == caches.count,
              hiddenStream.dim(0) == caches.count, positionIDs.shape == tokenIDs.shape,
              caches.allSatisfy({ $0.count == 1 && $0[0] is Qwen4ExpAttentionCache }),
              Set(caches.map { ObjectIdentifier($0[0] as! Qwen4ExpAttentionCache) }).count == caches.count else { return nil }
        return forward(hiddenStream: hiddenStream, tokenEmbeddings: tokenEmbeddings,
            tokenIDs: tokenIDs, positionIDs: positionIDs, cache: caches[0],
            requestCaches: caches.map { $0[0] })
    }

    private func forward(
        hiddenStream: MLXArray, tokenEmbeddings: MLXArray,
        tokenIDs: MLXArray, positionIDs: MLXArray, cache: [KVCache],
        requestCaches: [KVCache]? = nil
    ) -> Output {
        var stream = projectInput(hiddenStream: hiddenStream, tokenEmbeddings: tokenEmbeddings)
        let mask = createAttentionMask(h: stream, cache: cache[0])
        stream = layers[0](
            stream,
            inputIDs: tokenIDs,
            attentionMask: mask,
            positionIDs: positionIDs,
            cache: cache[0], headAttentionRows: requestCaches
        )
        return Output(
            stream: stream,
            hidden: hyperConnectionMixer.combine(stream)
        )
    }

    private func projectInput(hiddenStream: MLXArray, tokenEmbeddings: MLXArray) -> MLXArray {
        let shape = Array(hiddenStream.shape.dropLast())
        let normalizedEmbedding = preFcNormEmbedding(tokenEmbeddings)
        let normalizedHidden = preFcNormHidden(hiddenStream)
            .reshaped(shape + [hcCount, hiddenSize])
        let projectedHidden = fcHidden(normalizedHidden)
        let projectedEmbedding = expandedDimensions(
            fcEmbedding(normalizedEmbedding), axis: -2)
        return (projectedHidden + projectedEmbedding)
            .reshaped(shape + [hcCount * hiddenSize])
    }

    /// Default-off repair experiment. No outputs are emitted or sampled, and
    /// every request cache remains caller-owned. False means nothing was
    /// appended, so the caller can safely fall back to the complete head.
    func repairCacheOnly(
        hiddenStream: MLXArray, tokenEmbeddings: MLXArray,
        positionIDs: MLXArray, cache: [KVCache], forceForTesting: Bool = false
    ) -> Bool {
        guard Self.cacheOnlyRepairEnabled || forceForTesting,
              !Self.attentionDiagnosticsEnabled,
              hiddenStream.ndim == 3, hiddenStream.dim(0) == 1,
              (1...VerifyWidthLinear.maximumAcceleratedWidth).contains(hiddenStream.dim(1)),
              hiddenStream.dim(2) == hcCount * hiddenSize,
              hiddenStream.dtype == .bfloat16,
              tokenEmbeddings.shape == [1, hiddenStream.dim(1), hiddenSize],
              tokenEmbeddings.dtype == .bfloat16,
              positionIDs.shape == [1, hiddenStream.dim(1)],
              cache.count == 1, let attentionCache = cache[0] as? Qwen4ExpAttentionCache
        else { return false }
        return layers[0].repairHeadCacheOnly(
            projectInput(hiddenStream: hiddenStream, tokenEmbeddings: tokenEmbeddings),
            positionIDs: positionIDs, cache: attentionCache)
    }

    public func newCache() -> [KVCache] {
        [Qwen4ExpAttentionCache(indexerCompressRatio: indexerCompressRatio)]
    }

    static func prepareCheckpointWeights(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        let zeroCenteredNormSuffixes = [
            ".hc_norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            ".q_layernorm.weight",
            ".k_layernorm.weight",
        ]
        let standardNormRawZeroCenteredKeys = [
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
        ]

        for (originalKey, value) in raw {
            var key = originalKey.hasPrefix("mtp.")
                ? String(originalKey.dropFirst("mtp.".count))
                : originalKey
            switch key {
            case "layers.0.mlp.experts.gate_up_proj":
                let parts = MLX.split(value, parts: 2, axis: 1)
                weights["layers.0.mlp.switch_mlp.gate_proj.weight"] = parts[0]
                weights["layers.0.mlp.switch_mlp.up_proj.weight"] = parts[1]
                continue
            case "layers.0.mlp.experts.down_proj":
                key = "layers.0.mlp.switch_mlp.down_proj.weight"
            default:
                break
            }
            if standardNormRawZeroCenteredKeys.contains(key) {
                // The published MTP sidecar stores these two ordinary RMSNorm
                // weights in torch's zero-centered convention.
                weights[key] = value + 1
            } else if zeroCenteredNormSuffixes.contains(where: key.hasSuffix) {
                // The raw torch-layout MTP sidecar already stores the delta
                // consumed by Qwen's zero-centered `1 + weight` norms. Keep
                // that value unchanged; subtracting one here applies the
                // convention conversion twice and distorts proposal logits.
                weights[key] = value
            } else {
                weights[key] = value
            }
        }
        return weights
    }

    /// Converted in-checkpoint weights already use AFM/MLX module names and
    /// affine triples. Only the zero-centered norm convention needs restoring
    /// after the converter folded it for checkpoint portability.
    static func prepareEmbeddedCheckpointWeights(
        _ raw: [String: MLXArray]
    ) -> [String: MLXArray] {
        let zeroCenteredNormSuffixes = [
            ".hc_norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            ".q_layernorm.weight",
            ".k_layernorm.weight",
        ]
        return Dictionary(uniqueKeysWithValues: raw.map { originalKey, value in
            let key = originalKey.hasPrefix(Qwen4ExpEmbeddedMTPCheckpoint.prefix)
                ? String(originalKey.dropFirst(
                    Qwen4ExpEmbeddedMTPCheckpoint.prefix.count))
                : originalKey
            let prepared = zeroCenteredNormSuffixes.contains(where: key.hasSuffix)
                ? value - 1
                : value
            return (key, prepared)
        })
    }

    fileprivate static func load(
        sidecarPath: String,
        config: Qwen4ExpTextConfiguration,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) throws -> Qwen4ExpMTPHead {
        let head = Qwen4ExpMTPHead(config)
        let raw = try MLX.loadArrays(url: URL(fileURLWithPath: sidecarPath))
        let weights = prepareCheckpointWeights(raw)

        try head.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        // The published sidecar preserves the MTP layer in FP16 torch layout.
        // Quantize only after assigning the real tensors so no random placeholder
        // is quantized and no 5.2 GB FP16 expert layer remains on the decode path.
        quantize(model: head, groupSize: groupSize, bits: bits, mode: mode)
        eval(head)
        return head
    }

    fileprivate static func loadEmbedded(
        modelDirectory: URL,
        config: Qwen4ExpTextConfiguration,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) throws -> Qwen4ExpMTPHead {
        let checkpoint = try Qwen4ExpEmbeddedMTPCheckpoint(
            modelDirectory: modelDirectory)
        let raw = try checkpoint.loadArrays()
        // The top-level oQ mtp.* tensors preserve the native delta norms
        // even when fc_embedding is packed. AFM conversions use folded norms.
        let community = config.modelType == "qwen4_moe_text" && raw["mtp.fc_embedding.scales"] != nil
        let weights = checkpoint.nativeLayout || community
            ? prepareCheckpointWeights(raw)
            : prepareEmbeddedCheckpointWeights(raw)
        let head = Qwen4ExpMTPHead(config)
        var overrides: BaseConfiguration.PerLayerQuantization?
        if community {
            let data = try Data(contentsOf: modelDirectory.appendingPathComponent("config.json"))
            overrides = try JSONDecoder().decode(BaseConfiguration.self, from: data).perLayerQuantization
            guard let overrides else {
                throw Qwen4ExpMappedNGramTableError.invalidHeader("Missing MTP quantization")
            }
            for key in weights.keys where key.hasSuffix(".scales") {
                let path = String(key.dropLast(".scales".count))
                guard let q = overrides.quantization(layer: "mtp." + path),
                      q.mode == .affine, [2, 3, 4, 5, 6, 8].contains(q.bits),
                      [32, 64, 128].contains(q.groupSize) else {
                    throw Qwen4ExpMappedNGramTableError.invalidHeader("Invalid MTP quantization: " + path)
                }
            }
        }
        quantize(model: head, filter: { path, _ in
            guard weights["\(path).scales"] != nil else { return nil }
            return overrides?.quantization(layer: "mtp." + path)?.asTuple ?? (groupSize, bits, mode)
        })
        try head.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(head)
        return head
    }
}

public final class Qwen4ExpModel: Module, LLMModel, CheckpointLayoutPreparing, KVCacheDimensionProvider, RetainedRequestOwnedDecodeBatchModel, InteriorPrefillCaptureModel {
    /// Qwen Next's native predictor is precision-sensitive. Quantizing the
    /// raw sidecar below q8 materially reduces draft acceptance, so every
    /// public loading path uses this floor unless a higher precision is
    /// requested explicitly.
    public static let defaultMTPHeadBits = 8

    public let vocabularySize: Int
    public let kvHeads: [Int]
    @ModuleInfo(key: "model") private var model: Qwen4ExpModelInner
    let configuration: Qwen4ExpTextConfiguration
    private let ngramTableConfiguration: Qwen4ExpNGramTableConfiguration?
    private var usesMappedNGramTable = false

    /// Captured once per model. Narrowing the final projection changes the
    /// GEMM/GEMV rounding path, so ordinary preparation remains opt-in.
    let prefillLastLogits: Bool
    private static let tilePrefillHead =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PREFILL_HEAD_TILE"] == "1"

    // Preserve the final 32-row QMM tile and keep at least one full tile
    // before a partial tail. A single row would switch to a different QMV
    // reduction. At 248,320 columns MLX never needs split-K for either size.
    static func prefillHeadStart(rows: Int) -> Int {
        max(0, (rows / 32 - 1) * 32)
    }

    private static let defaultPrefillWindowSize = 512
    private static let leanExperts =
        ProcessInfo.processInfo.environment["AFM_QWEN4_LEAN_EXPERTS"] == "1"
    private static let planCache =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PLAN_CACHE"] == "1"
    private static let overlapPrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PIPELINE"] == "1"

    enum PrefillPreparationError: Error, Equatable {
        case invalidWindowSize(Int)
    }

    static func prefillLastLogitsEnabled(environment: [String: String]) -> Bool {
        environment["AFM_QWEN_PREFILL_LAST_LOGITS"] == "1"
    }

    /// Diagnostic parity path for the mapped PLE table. The reference token
    /// loop reaches the PLE boundary before resolving the pending sampled
    /// scalar. Keep this opt-in until the fixed-gate A/B proves that scheduling
    /// is beneficial in the Swift runtime.
    private static let resolveMappedNGramTokenAtPLE =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_RESOLVE_MAPPED_NGRAM_TOKEN_AT_PLE"
        ] != "0"
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    private lazy var draftSelector: Qwen4ExpDraftSelector? = {
        guard QwenMTPExecutionProfile.environment[
            "AFM_QWEN_MTP_DRAFT_SHORTLIST"
        ] == "1", let head = lmHead as? QuantizedLinear else { return nil }
        return Qwen4ExpDraftSelector(target: head)
    }()

    func projectDraftShortlist(_ hidden: MLXArray) -> Qwen4ExpDraftShortlist? {
        draftSelector?.shortlist(hidden)
    }

    func projectDraftShortlistGreedyBatch(_ hidden: MLXArray) -> MLXArray? {
        guard ProcessInfo.processInfo.environment[
            "AFM_QWEN_MTP_BATCH_DRAFT_SHORTLIST"
        ] == "1" else { return nil }
        return draftSelector?.greedyBatch(hidden)
    }

    public convenience init(_ wrapper: Qwen4ExpConfiguration) {
        self.init(wrapper, prefillLastLogits: Self.prefillLastLogitsEnabled(
            environment: ProcessInfo.processInfo.environment))
    }

    /// Internal injection keeps tests independent of process-global environment
    /// mutation and does not expose a second public generation interface.
    init(_ wrapper: Qwen4ExpConfiguration, prefillLastLogits: Bool) {
        let config = wrapper.textConfig
        configuration = config
        self.prefillLastLogits = prefillLastLogits
        ngramTableConfiguration = wrapper.ngramTable
        vocabularySize = config.vocabularySize
        kvHeads = config.layerTypes.map { $0 == "linear_attention" ? 0 : config.kvHeads }
        let inner = Qwen4ExpModelInner(config)
        // The community layout may never visit the sharded oQ loader.
        // Apply the opt-out to both at construction, before any short warmup
        // can materialize forty extra gate/up projection pairs.
        if config.modelType == "qwen4_moe_text", config.hiddenSize == 2048,
           config.hiddenLayers == 40, Self.leanExperts {
            for layer in inner.layers { layer.mlp.switchMLP.allowsFusedGateUpCache = false }
        }
        _model.wrappedValue = inner
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }

    /// Replaces the resident PLE table with an explicitly selected mapped
    /// sidecar. Callers must opt in before checkpoint weights are loaded.
    public func configureMappedNGramTable(url: URL) throws {
        guard let tableConfiguration = ngramTableConfiguration else {
            throw Qwen4ExpMappedNGramTableError.invalidHeader(
                "config.json does not declare ngram_table")
        }
        let configured = try model.configureMappedNGramTable(
            url: url,
            bits: tableConfiguration.bits,
            groupSize: tableConfiguration.groupSize)
        guard configured > 0 else {
            throw Qwen4ExpMappedNGramTableError.invalidHeader(
                "model has no PLE layers")
        }
        usesMappedNGramTable = true
    }

    public func applyMappedNGramResidency(
        _ policy: QwenNGramResidencyPolicy
    ) throws {
        guard usesMappedNGramTable else { return }
        try model.applyMappedNGramResidency(policy)
    }

    /// The 35B community text trunk shares this model class with Qwen Next.
    package var supportsQwen4ChunkReplay: Bool {
        configuration.modelType == "qwen4_moe_text" && configuration.hiddenSize == 2048
            && configuration.hiddenLayers == 40
    }

    public var consumesHostTokenIDs: Bool {
        (usesMappedNGramTable || (Qwen4ExpNGramEmbedding.residentCPULookupEnabled
            && !configuration.pleLayerIDs.isEmpty)) && !Self.resolveMappedNGramTokenAtPLE
    }

    private static let planOutput = ProcessInfo.processInfo.environment["AFM_QWEN4_RESERVE_OUTPUT"] == "1"

    /// Submit one cache-only chunk of an independent text prompt. The
    /// scheduler retires the previous chunk using the recurrent-state fence.
    package func submitPromptChunk(
        _ text: LMInput.Text, range: Range<Int>, cache: [KVCache], maxTokens: Int? = nil
    ) -> MLXArray? {
        if range.lowerBound == 0, Self.planCache {
            for case let bank as Qwen4ExpAttentionCache in cache {
                bank.planInitialPrompt(tokens: text.tokens.size,
                                       continuation: Self.planOutput ? maxTokens : nil)
            }
        }
        let chunk = text[.newAxis, range]
        _ = self(chunk, cache: cache, state: nil)
        if Self.overlapPrefill, range.count >= 128, cache.count == configuration.hiddenLayers,
           let recurrent = cache[cache.count - 2] as? Qwen4ExpLayerCache,
           let fence = recurrent.state.last {
            asyncEval(cache)
            return fence
        }
        eval(cache)
        return nil
    }

    public func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws
        -> PrepareResult
    {
        let step = windowSize ?? Self.defaultPrefillWindowSize
        guard step > 0 else { throw PrefillPreparationError.invalidWindowSize(step) }
        var remaining = input.text

        // Preserve LLMModel.prepare's chunk widths, full trunk, host-token
        // behavior and cache materialization. Earlier unused chunk logits stay
        // lazy; only the final remainder needs a vocabulary projection.
        if Self.planCache, supportsQwen4ChunkReplay, input.image == nil, input.video == nil,
           input.text.mask == nil, remaining.tokens.ndim == 1 {
            for case let bank as Qwen4ExpAttentionCache in cache {
                bank.planInitialPrompt(tokens: remaining.tokens.size)
            }
        }
        let pipeline = Self.overlapPrefill && supportsQwen4ChunkReplay
            && input.image == nil && input.video == nil && input.text.mask == nil
            && step >= 128 && cache.count == configuration.hiddenLayers
            && cache[cache.count - 2] is Qwen4ExpLayerCache
        var pending: MLXArray?
        while remaining.tokens.size > step {
            let chunk = remaining[.newAxis, ..<step]
            _ = self(chunk, cache: cache.isEmpty ? nil : cache, state: nil)
            if pipeline, remaining.tokens.size - step > step,
               let fence = cache[cache.count - 2].state.last {
                // Keep at most two cache-only forwards in flight. A recurrent
                // state near the end of the trunk bounds submission without
                // holding another reference to the growing attention banks.
                asyncEval(cache)
                if let pending { eval(pending) }
                pending = fence
            } else {
                eval(cache)
            }
            remaining = remaining[step...]
        }

        let tileHead = Self.tilePrefillHead && !prefillLastLogits
            && supportsQwen4ChunkReplay && vocabularySize == 248_320
            && remaining.tokens.size >= 128
            && (lmHead as? QuantizedLinear).map {
                $0.bits == 4 && $0.groupSize == 64 && $0.mode == .affine
                    && $0.scales.dtype == .bfloat16
            } == true
        guard prefillLastLogits || tileHead,
              input.image == nil, input.video == nil,
              remaining.mask == nil, remaining.tokens.ndim == 1,
              remaining.tokens.size > 0
        else { return .tokens(remaining) }

        let hostTokenIDs = consumesHostTokenIDs
            ? remaining.tokens.reshaped(-1).asArray(Int.self) : nil
        // The ordinary inner forward includes the existing fused final mixer.
        // forwardStreamState would materialize/combine that stream differently.
        let hidden = model(remaining.tokens[.newAxis],
                           cache: cache.isEmpty ? nil : cache, hostTokenIDs: hostTokenIDs)
        if tileHead, let lmHead {
            let start = Self.prefillHeadStart(rows: hidden.dim(1))
            let logits = lmHead(hidden[0..., start..., 0...])
            return .logits(LMOutput(logits: logits[0..., (logits.dim(1) - 1)..., 0...]))
        }
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        return .logits(LMOutput(logits: projectLMHead(last)))
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [KVCache]?,
        state: LMOutput.State?,
        hostTokenIDs: [Int]?
    ) -> LMOutput {
        let hidden = model(
            input.tokens,
            cache: cache,
            hostTokenIDs: hostTokenIDs)
        return .init(logits: lmHead?(hidden) ?? model.embedTokens.asLinear(hidden))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let hidden = model(inputs, cache: cache)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    public func embedTokens(_ inputIDs: MLXArray) -> MLXArray {
        model.embedTokens(inputIDs)
    }

    enum InteriorCaptureError: Error {
        case incompleteLayer(Int)
    }

    public func prefillCapturingBoundary(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?,
        restoredPrefix: Int, boundary: Int, hostTokenIDs: [Int]?
    ) throws -> InteriorPrefillCapture? {
        guard state == nil, input.mask == nil, input.tokens.ndim == 2,
              input.tokens.dim(0) == 1, restoredPrefix >= 0,
              boundary > 0, boundary < input.tokens.dim(1),
              restoredPrefix <= Int.max - input.tokens.dim(1),
              hostTokenIDs == nil || hostTokenIDs?.count == input.tokens.dim(1),
              cache.count == model.layers.count, !cache.isEmpty,
              Set(cache.map { ObjectIdentifier($0 as AnyObject) }).count == cache.count,
              Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let width = input.tokens.dim(1)
        let dtype = (model.embedTokens as? QuantizedEmbedding)?.scales.dtype
            ?? model.embedTokens.weight.dtype
        // This opt-in envelope covers homogeneous BF16 checkpoints only.
        // Upstream HC/norm/quantization metadata can promote the activation,
        // even when GDN's own projections appear compatible. Inspect metadata
        // (not tensor values) before any forward; never discover that promotion
        // by failing capture after mutation. This runs only at a cold/interior
        // checkpoint, not per token, and deliberately does not cache eligibility
        // across caller-driven parameter/module updates.
        // Mapped PLE is not in parameters() and returns BF16; admitting an
        // FP16 trunk would otherwise miss upstream promotion to FP32.
        guard dtype == .bfloat16,
              model.parameters().flattened().allSatisfy({ _, value in
                  !value.dtype.isFloatingPoint || value.dtype == dtype
              }), model.modules().allSatisfy({ module in
                  if module is Linear {
                      return type(of: module) == Linear.self || type(of: module) == QuantizedLinear.self
                  }
                  if module is Embedding {
                      return type(of: module) == Embedding.self || type(of: module) == QuantizedEmbedding.self
                  }
                  return true
              }) else { return nil }
        var recurrentLayers: [Qwen4ExpLayerCache] = []
        for (layer, item) in zip(model.layers, cache) {
            if let recurrent = item as? Qwen4ExpLayerCache {
                let expectedSlots = layer.ple == nil ? 2 : 4
                guard let linear = layer.linearAttention,
                      recurrent.state.isEmpty || recurrent.state.count == expectedSlots,
                      recurrent.prefillCapture == nil, recurrent.mtpVerificationWidth == nil,
                      recurrent.gatedDeltaRollback == nil, recurrent.pleRollback == nil,
                      linear.supportsPrefillCapture(width: width, dtype: dtype, cache: recurrent)
                else { return nil }
                recurrentLayers.append(recurrent)
            } else if let attention = item as? Qwen4ExpAttentionCache {
                guard layer.linearAttention == nil, layer.ple == nil,
                      attention.offset == restoredPrefix,
                      attention.mtpVerificationWidth == nil,
                      attention.mtpVerificationStartOffset == nil else { return nil }
            } else { return nil }
        }
        guard !recurrentLayers.isEmpty else { return nil }
        for item in recurrentLayers { item.prefillCapture = .init(keep: boundary) }
        defer { for item in recurrentLayers { item.prefillCapture = nil } }
        // Preserve the ordinary final HC mixer and projection geometry. This
        // must not select MTP's forwardStreamState or verification arithmetic.
        let output = self(input, cache: cache, state: nil, hostTokenIDs: hostTokenIDs)
        var states: [[MLXArray]] = []
        var metadata: [[String]] = []
        for (index, item) in cache.enumerated() {
            if let recurrent = item as? Qwen4ExpLayerCache {
                let expectedSlots = model.layers[index].ple == nil ? 2 : 4
                guard let capture = recurrent.prefillCapture,
                      recurrent.state.count == expectedSlots,
                      capture.arrays.prefix(expectedSlots).allSatisfy({ $0 != nil }),
                      capture.arrays.dropFirst(expectedSlots).allSatisfy({ $0 == nil })
                else { throw InteriorCaptureError.incompleteLayer(index) }
                states.append(capture.arrays.compactMap { $0.map { $0 * 1 } })
                metadata.append(recurrent.metaState)
            } else if let attention = item as? Qwen4ExpAttentionCache {
                let absoluteBoundary = restoredPrefix + boundary
                guard attention.offset == restoredPrefix + width else {
                    throw InteriorCaptureError.incompleteLayer(index)
                }
                let copy = Qwen4ExpAttentionCache(
                    indexerCompressRatio: attention.indexerCompressRatio, usesCapacityStorage: false)
                copy.restorePromptReplayArrays(attention.promptReplayArrays,
                    hasOnlyImplicitIndexPositions: attention.hasOnlyImplicitIndexPositions)
                copy.trim(copy.offset - absoluteBoundary)
                // Persist primary tensors, not derived score banks. Detach the
                // slices so the checkpoint cannot retain the whole later chunk.
                states.append(copy.state.map { $0 * 1 })
                metadata.append(copy.metaState)
            } else { throw InteriorCaptureError.incompleteLayer(index) }
        }
        asyncEval(states.flatMap { $0 })
        return .init(output: output, states: states, metadata: metadata)
    }

    // Share packed weights while preserving the single-vector affine qmv_fast
    // lane mapping and reduction order from MLX quantized.h (MIT).
    private static let shareHead =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SHARE_HEAD"] == "1"
    private static let groupedProjection = MLXFast.metalKernel(
        name: "q4_grouped_projection",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = (thread_position_in_grid.x / 32) * 2;
            const device ushort* packed = (const device ushort*)w;
            float acc[2][B] = {};
            for (uint k = lane * 16; k < K; k += 512) {
                #pragma unroll
                for (uint v = 0; v < B; v++) {
                    float sum = 0, dot[2] = {};
                    #pragma unroll
                    for (uint j = 0; j < 16; j += 4) {
                        uint p = K*v+k+j;
                        sum += x[p]+x[p+1]+x[p+2]+x[p+3];
                        #pragma unroll
                        for (uint r = 0; r < 2; r++) {
                            ushort a = packed[(row+r)*(K/4) + (k+j)/4];
                            dot[r] += float(x[p]) * (a & 15) + (float(x[p+1])/16.0f) * (a & 240)
                                + (float(x[p+2])/256.0f) * (a & 3840) + (float(x[p+3])/4096.0f) * (a & 61440);
                        }
                    }
                    #pragma unroll
                    for (uint r = 0; r < 2; r++) {
                        uint g = (row+r)*(K/64)+k/64;
                        acc[r][v] += float(scales[g])*dot[r] + sum*float(biases[g]);
                    }
                }
            }
            for (uint r = 0; r < 2; r++) {
                for (uint v = 0; v < B; v++) {
                    float value = simd_sum(acc[r][v]);
                    if (lane == 0) out[v*N+row+r] = T(value);
                }
            }
        """)

    fileprivate static func supportsColumns(_ layer: Linear, _ k: Int, _ n: Int) -> Bool {
        guard (k == 2048 && [32, 512, 640, 4096, 8192, 248320].contains(n))
                || (k == 4096 && n == 2048),
              let q = layer as? QuantizedLinear, type(of: q) == QuantizedLinear.self,
              q.mode == .affine, q.bits == 4, q.groupSize == 64, q.bias == nil,
              q.weight.dtype == .uint32, q.weight.shape == [n, k / 8],
              q.scales.dtype == .bfloat16, q.scales.shape == [n, k / 64],
              let biases = q.biases, biases.dtype == .bfloat16, biases.shape == q.scales.shape
        else { return false }
        return true
    }

    static func projectColumns(_ x: MLXArray, layer: Linear, columns n: Int) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, (2...8).contains(x.dim(1)), x.dtype == .bfloat16,
              supportsColumns(layer, x.dim(2), n),
              let layer = layer as? QuantizedLinear, let biases = layer.biases
        else { return nil }
        return groupedProjection([x, layer.weight, layer.scales, biases],
            template: [("T", x.dtype), ("B", x.dim(1)), ("K", x.dim(2)), ("N", n)],
            grid: (n * 16, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, x.dim(1), n]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }

    static func projectRows(_ hidden: [MLXArray], head: Linear) -> [MLXArray]? {
        guard (2...8).contains(hidden.count),
              hidden.allSatisfy({ $0.shape == [1, 1, 2048] && $0.dtype == .bfloat16 }),
              let y = projectColumns(concatenated(hidden, axis: 1), layer: head, columns: 248320)
        else { return nil }
        return hidden.indices.map { y[0, $0, 0...] }
    }

    package var supportsInterleavedRows: Bool {
        supportsQwen4ChunkReplay && !consumesHostTokenIDs && !usesMappedNGramTable
            && lmHead != nil && Device.defaultDevice().deviceType == .gpu
    }

    package func decodeInterleavedRows(tokens: [Int], caches: [[KVCache]]) -> [MLXArray]? {
        guard supportsInterleavedRows, let lmHead,
              let hidden = model.interleavedDecode(tokens, caches: caches) else { return nil }
        if Self.shareHead, let grouped = Self.projectRows(hidden, head: lmHead) {
            return grouped
        }
        return hidden.map { lmHead($0)[0, -1, 0...] }
    }

    public func decodeRequestBatch(tokens: [Int], caches: [[KVCache]]) -> LMOutput? {
        guard let hidden = model.forwardRequestBatch(tokens: tokens, caches: caches) else { return nil }
        return LMOutput(logits: projectLMHead(hidden))
    }

    func firstPLERequestBatchForTesting(
        hidden: MLXArray, tokens: [Int], caches: [[KVCache]], shared: Bool
    ) -> MLXArray? {
        model.firstPLERequestBatchForTesting(
            hidden: hidden, tokens: tokens, caches: caches, shared: shared)
    }

    public func makeRequestOwnedDecodeBatchState() -> any RequestOwnedDecodeBatchState {
        Qwen4ExpRetainedBatchState(model: self)
    }

    public func decodeRequestBatch(
        tokens: [Int], caches: [[KVCache]], state: any RequestOwnedDecodeBatchState
    ) -> LMOutput? {
        guard let retained = state as? Qwen4ExpRetainedBatchState,
              retained.modelID == ObjectIdentifier(self) else { state.reset(); return nil }
        guard let hidden = model.forwardRequestBatch(tokens: tokens, caches: caches, retainedState: retained)
        else { retained.reset(); return nil }
        return LMOutput(logits: projectLMHead(hidden))
    }

    public func projectLMHead(
        _ hidden: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if let lmHead {
            return qwen4ExpVerificationLinear(
                lmHead, hidden, verificationPolicy: verificationPolicy,
                role: .lmHead)
        }
        guard verificationPolicy == .strictSingletonEquivalent,
              hidden.ndim == 3,
              hidden.dim(1) > 1
        else {
            return model.embedTokens.asLinear(hidden)
        }
        return VerifyWidthLinear.singletonRows(
            hidden, transform: model.embedTokens.asLinear)
    }

    public func projectLMHeadArgmax(
        _ hidden: MLXArray,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        if let lmHead,
           let exact = VerifyWidthLinear.argmax(
               lmHead, hidden,
               verificationPolicy: verificationPolicy,
               role: .lmHead)
        {
            return exact
        }
        return MLX.argMax(projectLMHead(
            hidden, verificationPolicy: verificationPolicy), axis: -1)
    }

    /// Experimental bounded vocabulary projection, with no request state.
    /// Shared arithmetic can differ from singleton QMM. The caller retains
    /// independent samplers and may use this only for explicit batched MTP.
    func projectSharedVerificationVocabulary(_ hidden: MLXArray, greedy: Bool) -> MLXArray? {
        let maximumTokenRows = 16
        guard hidden.ndim == 3, (2...4).contains(hidden.dim(0)),
              hidden.dim(1) > 1, hidden.dim(0) * hidden.dim(1) <= maximumTokenRows
        else { return nil }
        return greedy ? projectLMHeadArgmax(hidden, verificationPolicy: .batched)
            : projectLMHead(hidden, verificationPolicy: .batched)
    }

    public func forwardStreamState(
        inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]?,
        verificationPolicy: MTPVerificationPolicy? = nil,
        hostTokenIDs: [Int]? = nil
    ) -> (stream: MLXArray, hidden: MLXArray) {
        forwardCapturing(inputIDs: inputIDs, inputEmbeddings: inputEmbeddings, positionIDs: positionIDs,
            cache: cache, verificationPolicy: verificationPolicy, hostTokenIDs: hostTokenIDs, draftContext: nil)
    }

    fileprivate func forwardCapturing(
        inputIDs: MLXArray, inputEmbeddings: MLXArray? = nil, positionIDs: MLXArray? = nil,
        cache: [KVCache]?, verificationPolicy: MTPVerificationPolicy? = nil,
        hostTokenIDs: [Int]? = nil, draftContext: Qwen4DraftContext?
    ) -> (stream: MLXArray, hidden: MLXArray) {
        if verificationPolicy != nil, let cache {
            let width = inputIDs.dim(1)
            for cacheEntry in cache {
                if let layerCache = cacheEntry as? Qwen4ExpLayerCache {
                    layerCache.beginMTPVerification(width: width)
                } else if let attentionCache = cacheEntry as? Qwen4ExpAttentionCache {
                    attentionCache.beginMTPVerification(width: width)
                }
            }
        }
        let stream = model.forwardStream(
            inputIDs,
            inputEmbeddings: inputEmbeddings,
            positionIDs: positionIDs,
            cache: cache,
            hostTokenIDs: hostTokenIDs,
            verificationPolicy: verificationPolicy,
            combineWithFinalMixer: draftContext != nil, draftContext: draftContext
        )
        // DFlash consumes the ordinary target mixer output directly. Only
        // the embedded MTP head needs the uncombined residual stream.
        let hidden = draftContext != nil ? stream : model.combineStream(stream, verificationPolicy: verificationPolicy)
        draftContext?.capture(at: configuration.hiddenLayers)?.record(hidden)
        return (stream, hidden)
    }

    func layerStreamsForTesting(
        inputIDs: MLXArray, cache: [KVCache]? = nil, lastRowOnly: Bool = false
    ) -> [MLXArray] {
        model.layerStreams(inputIDs, cache: cache, lastRowOnly: lastRowOnly)
    }

    func firstLinearLayerStageTraceForTesting(
        inputIDs: MLXArray, cache: [KVCache], routerPadTo: Int? = nil,
        hcDownPadTo: Int? = nil, hcDownForceUnsplit: Bool = false
    ) -> [(String, MLXArray)] {
        model.firstLinearLayerStageTraceForTesting(
            inputIDs: inputIDs, cache: cache[0], routerPadTo: routerPadTo,
            hcDownPadTo: hcDownPadTo,
            hcDownForceUnsplit: hcDownForceUnsplit)
    }

    func verificationStreamForTesting(
        inputIDs: MLXArray, cache: [KVCache], ladderStride: Int
    ) -> MLXArray {
        for entry in cache {
            (entry as? Qwen4ExpLayerCache)?.beginMTPVerification(width: inputIDs.dim(1))
            (entry as? Qwen4ExpAttentionCache)?.beginMTPVerification(width: inputIDs.dim(1))
        }
        return model.forwardStream(
            inputIDs, cache: cache, verificationPolicy: .batched,
            verificationLadderOverride: ladderStride)
    }

    func firstPLETraceForTesting(
        inputIDs: MLXArray
    ) -> (embedding: MLXArray, output: MLXArray)? {
        model.firstPLETraceForTesting(inputIDs: inputIDs)
    }

    func firstPLERowIDsForTesting(_ inputIDs: MLXArray) -> MLXArray? {
        model.firstPLERowIDsForTesting(inputIDs)
    }

    var hostNGramMultipliersForTesting: [[Int64]] {
        model.hostNGramMultipliers
    }

    public func forwardStreamHidden(
        inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]?,
        verificationPolicy: MTPVerificationPolicy? = nil
    ) -> (stream: MLXArray, hidden: MLXArray, logits: MLXArray) {
        let state = forwardStreamState(
            inputIDs: inputIDs,
            inputEmbeddings: inputEmbeddings,
            positionIDs: positionIDs,
            cache: cache,
            verificationPolicy: verificationPolicy)
        return (
            state.stream,
            state.hidden,
            projectLMHead(
                state.hidden, verificationPolicy: verificationPolicy))
    }

    public func loadMTPHead(
        sidecarPath: String,
        groupSize: Int = 64,
        bits: Int = Qwen4ExpModel.defaultMTPHeadBits,
        mode: QuantizationMode = .affine
    ) throws -> Qwen4ExpMTPHead {
        try Qwen4ExpMTPHead.load(
            sidecarPath: sidecarPath,
            config: configuration,
            groupSize: groupSize,
            bits: bits,
            mode: mode
        )
    }

    public func loadEmbeddedMTPHead(
        modelDirectory: URL,
        groupSize: Int = 64,
        bits: Int = 4,
        mode: QuantizationMode = .affine
    ) throws -> Qwen4ExpMTPHead {
        try Qwen4ExpMTPHead.loadEmbedded(
            modelDirectory: modelDirectory,
            config: configuration,
            groupSize: groupSize,
            bits: bits,
            mode: mode)
    }

    public func forward(
        inputIDs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIDs: MLXArray? = nil,
        cache: [KVCache]?,
        hostTokenIDs: [Int]? = nil
    ) -> MLXArray {
        let hidden = model(
            inputIDs, inputEmbeddings: inputEmbeddings,
            positionIDs: positionIDs, cache: cache,
            hostTokenIDs: hostTokenIDs)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    /// Build shared fixed-size state with complete optional fields. The default
    /// also merges equal-position attention; the independent adapter leaves
    /// placeholders for private attention histories. Never pad or guess offsets.
    func mergedMTPVerificationCaches(
        _ rows: [[KVCache]], independentAttention: Bool = false, maximumRows: Int = 4,
        fixedState: [MLXArray?]? = nil
    ) -> [KVCache]? {
        let limit = min(independentAttention ? 8 : 4, max(2, maximumRows))
        guard (2...limit).contains(rows.count),
              rows.allSatisfy({ $0.count == model.layers.count }) else { return nil }
        func merge(_ arrays: [[MLXArray?]], preferred: [MLXArray?]? = nil) -> [MLXArray?]? {
            guard let first = arrays.first,
                  arrays.allSatisfy({ $0.count == first.count }) else { return nil }
            var result: [MLXArray?] = []
            for index in first.indices {
                guard let initial = first[index] else {
                    guard arrays.allSatisfy({ $0[index] == nil }) else { return nil }
                    result.append(nil)
                    continue
                }
                guard initial.ndim > 0, initial.dim(0) == 1 else { return nil }
                let values = arrays.compactMap { $0[index] }
                guard values.count == rows.count,
                      values.allSatisfy({ $0.shape == initial.shape && $0.dtype == initial.dtype })
                else { return nil }
                if let preferred, preferred.count == first.count,
                   let value = preferred[index], value.dtype == initial.dtype,
                   value.shape == [rows.count] + Array(initial.shape.dropFirst()) {
                    result.append(value)
                } else {
                    result.append(concatenated(values, axis: 0))
                }
            }
            return result
        }
        var result: [KVCache] = []
        for index in model.layers.indices {
            if let first = rows[0][index] as? Qwen4ExpAttentionCache {
                let caches = rows.compactMap { $0[index] as? Qwen4ExpAttentionCache }
                guard Set(caches.map(ObjectIdentifier.init)).count == rows.count else { return nil }
                if independentAttention {
                    // This slot is a placeholder, never advanced by attention.
                    // Private attention clones are prepared only after every
                    // layer passed validation, then adopted after the forward.
                    guard model.layers[index].ple == nil, caches.count == rows.count,
                          caches.allSatisfy({ $0.mtpVerificationWidth == nil && $0.offset > 0
                              && $0.indexerCompressRatio == first.indexerCompressRatio
                              && $0.state.allSatisfy({ $0.ndim > 0 && $0.dim(0) == 1 }) })
                    else { return nil }
                    result.append(Qwen4ExpAttentionCache(indexerCompressRatio: first.indexerCompressRatio))
                    continue
                }
                guard caches.count == rows.count,
                      caches.allSatisfy({ $0.offset == first.offset
                          && $0.indexerCompressRatio == first.indexerCompressRatio
                          && $0.mtpVerificationWidth == nil }),
                      let arrays = merge(caches.map(\.promptReplayArrays)) else { return nil }
                let cache = Qwen4ExpAttentionCache(indexerCompressRatio: first.indexerCompressRatio)
                cache.promptReplayArrays = arrays
                result.append(cache)
            } else if rows[0][index] is Qwen4ExpLayerCache {
                let caches = rows.compactMap { $0[index] as? Qwen4ExpLayerCache }
                guard caches.count == rows.count,
                      Set(caches.map(ObjectIdentifier.init)).count == rows.count,
                      caches.allSatisfy({ $0.mtpVerificationWidth == nil }),
                      let arrays = merge(caches.map { cache in (0..<4).map { cache[$0] } },
                        preferred: fixedState.flatMap { $0.count == model.layers.count * 4
                            ? Array($0[(index * 4)..<(index * 4 + 4)]) : nil })
                else { return nil }
                let cache = Qwen4ExpLayerCache()
                for slot in 0..<4 { cache[slot] = arrays[slot] }
                // Preserve every row's CPU mirror only when all are populated;
                // otherwise the model rebuilds it from the authoritative tensor.
                let histories = caches.compactMap(\.hostNGramHistory)
                if histories.count == rows.count,
                   histories.allSatisfy({ $0.count == histories[0].count }) {
                    cache.hostNGramHistory = histories.flatMap { $0 }
                }
                result.append(cache)
            } else {
                return nil
            }
        }
        return result
    }

    struct MTPVerificationBatch {
        let caches: [KVCache]
        let attentionRows: [[KVCache]]?
    }

    /// Share fixed-size recurrent/PLE state and backbone math, but keep full
    /// attention/QSA histories request-owned. Clones retain lazy array values;
    /// advancing or trimming one never advances an original or another row.
    func makeMTPVerificationBatch(
        _ rows: [[KVCache]], independentAttention: Bool, maximumRows: Int = 4,
        fixedState: [MLXArray?]? = nil
    ) -> MTPVerificationBatch? {
        guard let caches = mergedMTPVerificationCaches(
            rows, independentAttention: independentAttention, maximumRows: maximumRows,
            fixedState: fixedState)
        else { return nil }
        let attentionRows: [[KVCache]]? = independentAttention ? rows.map { row in
            row.map { entry in
                guard let attention = entry as? Qwen4ExpAttentionCache else { return entry }
                let copy = Qwen4ExpAttentionCache(indexerCompressRatio: attention.indexerCompressRatio)
                copy.promptReplayArrays = attention.promptReplayArrays
                return copy
            }
        } : nil
        return MTPVerificationBatch(caches: caches, attentionRows: attentionRows)
    }

    func forwardMTPVerificationBatch(
        inputIDs: MLXArray, batch: MTPVerificationBatch, hostTokenIDs: [Int]? = nil,
        ladderStride: Int? = nil
    ) -> (stream: MLXArray, hidden: MLXArray) {
        precondition(inputIDs.ndim == 2 && (hostTokenIDs == nil || hostTokenIDs!.count == inputIDs.size))
        if batch.attentionRows == nil, ladderStride == nil {
            return forwardStreamState(inputIDs: inputIDs, cache: batch.caches,
                verificationPolicy: .batched, hostTokenIDs: hostTokenIDs)
        }
        let width = inputIDs.dim(1)
        for entry in batch.caches {
            (entry as? Qwen4ExpLayerCache)?.beginMTPVerification(width: width)
            if batch.attentionRows == nil {
                (entry as? Qwen4ExpAttentionCache)?.beginMTPVerification(width: width)
            }
        }
        for row in batch.attentionRows ?? [] {
            for entry in row {
                (entry as? Qwen4ExpAttentionCache)?.beginMTPVerification(width: width)
            }
        }
        let stream = model.forwardStream(inputIDs, cache: batch.caches,
            hostTokenIDs: hostTokenIDs, verificationPolicy: .batched,
            verificationLadderOverride: ladderStride, verificationAttentionRows: batch.attentionRows)
        return (stream, model.combineStream(stream, verificationPolicy: .batched))
    }

    func adoptMTPVerificationRow(
        from batch: MTPVerificationBatch, row: Int, batchSize: Int, into cache: [KVCache]
    ) {
        precondition(batch.caches.count == cache.count && row >= 0 && row < batchSize)
        guard batch.attentionRows != nil else {
            adoptMTPVerificationRow(from: batch.caches, row: row, batchSize: batchSize, into: cache)
            return
        }
        // Recurrent rows use the existing complete rollback-metadata split.
        // Substitute only the selected private attention rows after that split.
        for index in cache.indices {
            if let source = batch.attentionRows?[row][index] as? Qwen4ExpAttentionCache,
               let destination = cache[index] as? Qwen4ExpAttentionCache {
                destination.adoptVerificationRow(from: source, row: 0)
            } else {
                adoptMTPVerificationRow(from: [batch.caches[index]], row: row,
                    batchSize: batchSize, into: [cache[index]])
            }
        }
    }

    func adoptMTPVerificationRow(from batch: [KVCache], row: Int, batchSize: Int, into cache: [KVCache]) {
        precondition(batch.count == cache.count && row >= 0 && row < batchSize)
        for (source, destination) in zip(batch, cache) {
            if let source = source as? Qwen4ExpAttentionCache,
               let destination = destination as? Qwen4ExpAttentionCache {
                destination.adoptVerificationRow(from: source, row: row)
            } else if let source = source as? Qwen4ExpLayerCache,
                      let destination = destination as? Qwen4ExpLayerCache {
                destination.adoptVerificationRow(from: source, row: row, batchSize: batchSize)
            } else {
                preconditionFailure("Qwen verification row cache mismatch")
            }
        }
    }

    /// Commit the accepted prefix of an MTP target-verification window.
    /// Full-attention layers trim their rejected KV suffix. Hybrid recurrent
    /// layers rebuild only their fixed-size state from verifier intermediates,
    /// avoiding a second full-backbone forward on every rejection. With the
    /// explicitly requested approximate batched verifier those intermediates
    /// follow its normal multi-token reduction schedule; the conformant strict
    /// verifier matches independent decode calls byte-for-byte.
    func finishMTPVerification(
        cache: [KVCache],
        acceptedDrafts: Int,
        draftedTokens: Int
    ) -> Bool {
        guard cache.count == model.layers.count,
              acceptedDrafts >= 0,
              acceptedDrafts <= draftedTokens
        else { return false }

        let verificationWidth = draftedTokens + 1
        for (layer, cacheEntry) in zip(model.layers, cache) {
            if layer.isLinear {
                guard let layerCache = cacheEntry as? Qwen4ExpLayerCache,
                      layerCache.mtpVerificationWidth == verificationWidth
                else { return false }
                if verificationWidth > 1 {
                    guard let gated = layerCache.gatedDeltaRollback,
                          gated.projectedQKV.dim(1) == verificationWidth,
                          layer.ple == nil || (
                              layerCache.pleRollback?.convolutionInputs.dim(1)
                                  == verificationWidth
                                  && layerCache.pleRollback?.inputIDs.dim(1)
                                  == verificationWidth)
                    else { return false }
                }
            } else {
                guard let attentionCache = cacheEntry as? Qwen4ExpAttentionCache,
                      attentionCache.hasCompleteMTPVerification(
                          width: verificationWidth)
                else { return false }
            }
        }

        let rejectedDrafts = draftedTokens - acceptedDrafts
        if rejectedDrafts == 0 {
            for cacheEntry in cache {
                (cacheEntry as? Qwen4ExpLayerCache)?.clearMTPRollback()
                (cacheEntry as? Qwen4ExpAttentionCache)?.clearMTPVerification()
            }
            return true
        }

        let keep = acceptedDrafts + 1
        for (layer, cacheEntry) in zip(model.layers, cache) {
            if layer.isLinear {
                guard let layerCache = cacheEntry as? Qwen4ExpLayerCache,
                      layer.linearAttention!.canRollbackTargetVerification(
                          cache: layerCache, keeping: keep),
                      layer.ple == nil || layer.ple!.canRollbackTargetVerification(
                          cache: layerCache, keeping: keep)
                else { return false }
            } else if !cacheEntry.isTrimmable {
                return false
            }
        }

        for (layer, cacheEntry) in zip(model.layers, cache) {
            if layer.isLinear {
                let layerCache = cacheEntry as! Qwen4ExpLayerCache
                layer.linearAttention!.rollbackTargetVerification(
                    cache: layerCache, keeping: keep)
                if let ple = layer.ple {
                    ple.rollbackTargetVerification(cache: layerCache, keeping: keep)
                }
                layerCache.clearMTPRollback()
            } else {
                precondition(cacheEntry.trim(rejectedDrafts) == rejectedDrafts)
                (cacheEntry as? Qwen4ExpAttentionCache)?.clearMTPVerification()
            }
        }
        return true
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        configuration.layerTypes.map { layerType -> KVCache in
            if layerType == "linear_attention" {
                return Qwen4ExpLayerCache()
            }
            return Qwen4ExpAttentionCache(
                indexerCompressRatio: configuration.indexerCompressRatio)
        }
    }

    /// The per-layer projection cache limit cannot account for forty copies
    /// across the stack. Leave headroom for Metal, the KV cache and macOS.
    static func canCacheExpertProjections(
        modelBytes: UInt64, projectionBytes: UInt64,
        memory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if environment["VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES"].flatMap(Int.init) != nil
            || environment["VMLX_FUSED_GATE_UP_CACHE_LIMIT_MB"].flatMap(Int.init) != nil {
            return true // let SwitchGLU apply the caller's explicit limit
        }
        let budget = memory / 5 * 4
        return modelBytes <= budget && projectionBytes <= budget - modelBytes
    }

    package func prepareCheckpointLayout(weights: [String: MLXArray]) throws {
        guard configuration.modelType == "qwen4_moe_text", !usesMappedNGramTable else { return }
        for (index, layerID) in configuration.pleLayerIDs.enumerated() {
            guard model.layers.indices.contains(layerID - 1),
                  let ple = model.layers[layerID - 1].ple else { continue }
            let path = "model.layers.\(layerID - 1).ple.ple_embedding.ngram_embedding."
            let prefix = weights["language_model." + path + "shards.0.weight"] == nil
                ? path : "language_model." + path
            let shards = prefix + "shards."
            // The original community export stores one prime-sized matrix per
            // hash head as ngram_embedding.N. oQ slices one padded, contiguous
            // table into equal pieces. Its hash offsets must be cumulative.
            guard weights.keys.contains(where: { $0.hasPrefix(shards) }) else { continue }
            let parts = configuration.splitNgramParts
            let divisor = configuration.ngramVocabularyDivisor
            let rows = ple.pleEmbedding.hostHeadSizes.reduce(0, +)
            guard parts > 0, divisor > 0, parts <= weights.count,
                  weights.keys.filter({ $0.hasPrefix(shards) && $0.hasSuffix(".weight") }).count == parts
            else { throw Qwen4ExpMappedNGramTableError.invalidHeader("Incomplete PLE shards for " + path) }
            let padded = ((rows + Int64(divisor) - 1) / Int64(divisor)) * Int64(divisor)
            guard padded.isMultiple(of: Int64(parts)),
                  (0..<parts).allSatisfy({ part in
                      guard let w = weights[shards + "\(part).weight"] else { return false }
                      return w.ndim == 2 && w.dim(0) == Int(padded) / parts
                  }) else {
                throw Qwen4ExpMappedNGramTableError.invalidHeader("Invalid PLE shard rows for " + path)
            }
            if let scale = weights[prefix + "weight_scale"],
               scale.size != 1 || scale.item(Float.self) != 1 {
                throw Qwen4ExpMappedNGramTableError.invalidHeader("Unsupported PLE weight scale")
            }
            let embedding = Qwen4ExpNGramEmbedding(
                configuration, pleLayerIndex: index, perHeadTables: false)
            var replacement = ModuleChildren()
            replacement["ple_embedding"] = .value(embedding)
            ple.update(modules: replacement)
        }
        if weights.keys.contains(where: { $0.contains(".ple.ple_embedding.ngram_embedding.shards.") }) {
            var total: UInt64 = 0
            var projections: UInt64 = 0
            for (key, value) in weights {
                total += UInt64(value.nbytes)
                if key.contains(".switch_mlp.gate_proj.") || key.contains(".switch_mlp.up_proj.") {
                    projections += UInt64(value.nbytes)
                }
            }
            let cache = !(Self.leanExperts && supportsQwen4ChunkReplay)
                && Self.canCacheExpertProjections(modelBytes: total, projectionBytes: projections)
            for layer in model.layers { layer.mlp.switchMLP.allowsFusedGateUpCache = cache }
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        // The native MLX sharded-embedding layout preserves Qwen's zero-centered
        // norms. Legacy shard_N and mapped-table conversions fold 1 + weight
        // into the checkpoint. Do not undo that fold on an unfurled checkpoint.
        // Detect the serialized layout before renaming its keys; never infer a
        // normalization convention from tensor values or a repository name.
        let nativeShardedLayout = ngramTableConfiguration == nil && weights.keys.contains {
            $0.contains(".ple.ple_embedding.ngram_embedding.shards.")
        }
        let zeroCenteredNormSuffixes = [
            ".hc_norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            ".norm_key.weight",
            ".norm_query.weight",
            ".norm_conv.weight",
            ".q_layernorm.weight",
            ".k_layernorm.weight",
        ]
        for (originalKey, value) in weights {
            let normalizedKey: String
            if originalKey.hasPrefix("language_model.") {
                normalizedKey = String(originalKey.dropFirst("language_model.".count))
            } else {
                // Text-only Qwen Next conversions publish the language-model
                // namespace directly instead of wrapping it in
                // `language_model.*`.
                normalizedKey = originalKey
            }

            // Keep this list aligned with Qwen4ExpModel's actual text module
            // tree. A broad `model.*` check would also accept nested visual,
            // MTP, or unknown provider-owned subtrees from multimodal bundles.
            let isTextWeight =
                normalizedKey.hasPrefix("model.embed_tokens.")
                || normalizedKey.hasPrefix("model.layers.")
                || normalizedKey.hasPrefix("model.hyper_connection_mixer.")
                || normalizedKey.hasPrefix("lm_head.")
            guard isTextWeight else { continue }
            if usesMappedNGramTable,
               normalizedKey.contains(".ple.ple_embedding.ngram_embedding.")
            {
                continue
            }
            guard !normalizedKey.hasSuffix(".ngram_heads_offsets"),
                  !normalizedKey.hasSuffix(".ngram_heads_vocab_sizes") else { continue }
            if nativeShardedLayout, configuration.modelType == "qwen4_moe_text",
               normalizedKey.hasSuffix(".ple.ple_embedding.ngram_embedding.weight_scale") {
                continue // validated identity scale, not a learnable parameter
            }
            var key = normalizedKey
            if key.contains(".ple.ple_embedding.ngram_embedding.shard_") {
                key = key.replacingOccurrences(
                    of: ".ple.ple_embedding.ngram_embedding.shard_",
                    with: ".ple.ple_embedding.ngram_embedding.shards.")
            }
            if configuration.modelType == "qwen4_moe_text" {
                let table = ".ple.ple_embedding.ngram_embedding."
                if let range = key.range(of: table),
                   key[range.upperBound...].first?.isNumber == true {
                    key.insert(contentsOf: "shards.", at: range.upperBound)
                }
                // mlx-lm appends the four injection rows to the down
                // projection. Keep packed weights and affine metadata aligned.
                if key.contains("_hyper_connection.input_mix_weight_down."),
                   value.ndim == 2,
                   value.dim(0) == configuration.hcLowRank + configuration.hcCount {
                    let split = configuration.hcLowRank
                    result[key] = value[0 ..< split]
                    let inject = key.replacingOccurrences(
                        of: ".input_mix_weight_down.", with: ".block_inject_weight.")
                    result[inject] = value[split...]
                    continue
                }
            }
            result[key] = !nativeShardedLayout
                && zeroCenteredNormSuffixes.contains(where: key.hasSuffix) ? value - 1 : value
        }
        // Mapped PLE lookups happen on the host, so they cannot read the
        // checkpoint's device-side `layer_multipliers` lazily. Capture the
        // authoritative three-value tensor once during model loading. The
        // deterministic initializer remains only a fallback for synthetic
        // models that do not load checkpoint weights.
        if configuration.modelType == "qwen4_moe_text" {
            // mlx-lm omits the deterministic hash constants from the index.
            for (layer, values) in zip(configuration.pleLayerIDs, model.hostNGramMultipliers) {
                let key = "model.layers.\(layer - 1).ple.ple_embedding.layer_multipliers"
                if result[key] == nil { result[key] = MLXArray(values) }
            }
        }
        model.applyCheckpointMultipliers(result)
        if configuration.tieWordEmbeddings { result["lm_head.weight"] = nil }
        return result
    }
}

/// Self-speculative decoding for Qwen3.8-Flash-Next's native MTP head.
/// Draft-head history is rebuilt from verifier streams after every round. The
/// conformant verifier reproduces independent greedy decode. Ordinary batched
/// target operators remain available as an explicitly approximate throughput
/// experiment because their reduction schedule can change greedy decisions.
///
/// Sampling normally uses deterministic drafts (one-hot proposal q). Draw y from the
/// user's filtered target p, accept when y == draft, otherwise emit y and stop
/// the round. P(accept) = p[draft]; conditional rejection samples p with that
/// token excluded, exactly the normalized max(p-q, 0) residual. This is the
/// one-hot specialization of Leviathan et al. (arXiv:2211.17192), also used by
/// David Dalcu's MIT-licensed mlx-serve (src/generate.zig, nextMtp / greedy
/// draft proposals). No source is copied. Target rows and RNG stay on device;
/// only the existing packed token-ID decision crosses the host boundary.
/// An opt-in sampled-proposal experiment retains the complete proposal density
/// and applies the general p/q acceptance and residual-correction law. This is
/// independently implemented from the algorithm described by Leviathan et al.;
/// the per-request policy and Qwen-specific proposal constants were informed by
/// David Dalcu's MIT-licensed mlx-serve (src/generate.zig). No source is copied.
/// Same-seed repeatability is scoped to a fixed verification width/policy,
/// not token identity with AR, which consumes a different sequence of draws.
struct Qwen4ExpMTPProbability {
    static func filtered(
        logits: MLXArray, temperature: Float, topP: Float, topK: Int
    ) -> MLXArray {
        precondition(temperature > 0)
        let shape = logits.shape
        let vocabulary = logits.dim(-1)
        var rows = logits.asType(.float32).reshaped(-1, vocabulary)
        if topK > 0, topK < vocabulary {
            let ordered = sorted(rows, axis: -1)
            let threshold = ordered[0..., vocabulary - topK].reshaped(-1, 1)
            rows = MLX.where(rows .>= threshold, rows, MLXArray(-Float.infinity))
        }
        var probabilities = softmax(rows / MLXArray(temperature), axis: -1)
        if topP > 0, topP < 1 {
            let order = argSort(probabilities, axis: -1)
            let ascending = takeAlong(probabilities, order, axis: -1)
            let retained = MLX.where(
                cumsum(ascending, axis: -1) .> (1 - MLXArray(topP)),
                ascending, zeros(like: ascending))
            let restored = putAlong(
                zeros(like: probabilities), order, values: retained, axis: -1)
            probabilities = restored / maximum(
                restored.sum(axis: -1, keepDims: true), MLXArray(Float.leastNonzeroMagnitude))
        }
        return probabilities.reshaped(shape)
    }

    static func sample(_ probabilities: MLXArray, state: MLXRandom.RandomState) -> MLXArray {
        MLXRandom.categorical(log(probabilities), key: state).asType(.int32)
    }
}

struct Qwen4ExpMTPCycleDecision: Equatable {
    let targetTokens: [Int]
    let draftTokens: [Int]
    let acceptedDraftCount: Int

    var nextPrimary: Int { targetTokens[acceptedDraftCount] }

    static func resolve(
        targetTokenIDs: MLXArray,
        draftTokenIDs: MLXArray,
        materialize: (MLXArray) -> [Int32] = { $0.asArray(Int32.self) }
    ) -> Self {
        let targetCount = targetTokenIDs.size
        let draftCount = draftTokenIDs.size
        precondition(targetCount == draftCount + 1)

        // Keep every draft dependency lazy until the verifier has been built,
        // then cross the host boundary once for the complete cycle decision.
        let payload = concatenated([
            targetTokenIDs.asType(.int32).reshaped(-1),
            draftTokenIDs.asType(.int32).reshaped(-1),
        ])
        let values = materialize(payload)
        precondition(values.count == targetCount + draftCount)
        let targets = values[..<targetCount].map(Int.init)
        let drafts = values[targetCount...].map(Int.init)

        var accepted = 0
        while accepted < drafts.count, targets[accepted] == drafts[accepted] {
            accepted += 1
        }
        return Self(
            targetTokens: targets,
            draftTokens: drafts,
            acceptedDraftCount: accepted)
    }

    static func resolve(
        targetProbabilities: MLXArray,
        proposalProbabilities: MLXArray,
        draftTokenIDs: MLXArray,
        acceptanceState: MLXRandom.RandomState,
        correctionState: MLXRandom.RandomState,
        materialize: (MLXArray) -> [Int32] = { $0.asArray(Int32.self) }
    ) -> Self {
        let draftCount = draftTokenIDs.size
        let vocabulary = targetProbabilities.dim(-1)
        let targetRows = targetProbabilities.reshaped(-1, vocabulary)
        let proposalRows = proposalProbabilities.reshaped(-1, vocabulary)
        precondition(targetRows.dim(0) == draftCount + 1)
        precondition(proposalRows.shape == [draftCount, vocabulary])

        let ids = draftTokenIDs.asType(.int32).reshaped(-1, 1)
        let targetDraftRows = targetRows[..<draftCount]
        let p = takeAlong(targetDraftRows, ids, axis: -1).squeezed(axis: -1)
        let q = takeAlong(proposalRows, ids, axis: -1).squeezed(axis: -1)
        let threshold = minimum(p / maximum(q, MLXArray(1e-12)), MLXArray(1))
        let accepted = (MLXRandom.uniform(0 ..< 1, [draftCount], key: acceptanceState)
            .< threshold).asType(.int32)

        let residual = maximum(targetDraftRows - proposalRows, MLXArray(0))
        let mass = residual.sum(axis: -1, keepDims: true)
        let corrected = MLX.where(
            mass .> 0, residual / maximum(mass, MLXArray(1e-12)), targetDraftRows)
        let candidates = concatenated([corrected, targetRows[draftCount...]], axis: 0)
        let corrections = Qwen4ExpMTPProbability.sample(candidates, state: correctionState)
            .reshaped(-1)
        let payload = concatenated([
            accepted.reshaped(-1), corrections.asType(.int32),
            draftTokenIDs.asType(.int32).reshaped(-1),
        ])
        let values = materialize(payload)
        precondition(values.count == draftCount + (draftCount + 1) + draftCount)
        let acceptMask = values[..<draftCount]
        let correctionStart = draftCount
        let draftStart = correctionStart + draftCount + 1
        let drafts = values[draftStart...].map(Int.init)
        var acceptedCount = 0
        while acceptedCount < draftCount, acceptMask[acceptedCount] != 0 {
            acceptedCount += 1
        }
        let choices = values[correctionStart..<draftStart].map(Int.init)
        return Self(
            targetTokens: choices, draftTokens: drafts,
            acceptedDraftCount: acceptedCount)
    }
}

/// The first draft-head row uses a true backbone stream and the already
/// verified primary token. Later rows use predicted streams, even when their
/// token IDs are accepted. Retain only that anchor; repair the entire suffix.
/// This changes head replay geometry, so it remains an opt-in experiment.
struct Qwen4ExpMTPHeadRepairPlan: Equatable {
    let retainedRows: Int
    let trimRows: Int
    let replayRows: Range<Int>

    init(drafted: Int, accepted: Int, retainAnchor: Bool) {
        precondition(drafted > 0 && accepted >= 0 && accepted <= drafted)
        retainedRows = retainAnchor ? 1 : 0
        trimRows = drafted - retainedRows
        replayRows = retainedRows ..< (accepted + 1)
    }
}

/// Immutable, generator-scoped complete state at a prompt boundary. Not Sendable: capture and
/// restore on the serialized model executor. No sampled token or RNG is shared.
public final class Qwen4ExpMTPPromptState {
    fileprivate enum Layer {
        case recurrent([MLXArray?], [Int64]?, Int)
        case attention([MLXArray?], hasOnlyImplicitIndexPositions: Bool)

        var arrays: [MLXArray] {
            switch self {
            case .recurrent(let values, _, _): values.compactMap { $0 }
            case .attention(let values, _): values.compactMap { $0 }
            }
        }

        init?(_ cache: KVCache) {
            if let cache = cache as? Qwen4ExpLayerCache {
                // Preserve nil slot positions; ArraysCache.state compacts them.
                self = .recurrent((0..<4).map { cache[$0].map { $0 * 1 } },
                    cache.hostNGramHistory, cache.offset)
            } else if let cache = cache as? Qwen4ExpAttentionCache {
                self = .attention(cache.promptReplayArrays.map { $0.map { $0 * 1 } },
                    hasOnlyImplicitIndexPositions: cache.hasOnlyImplicitIndexPositions)
            } else {
                return nil
            }
        }

        /// Snapshot an interior boundary without ever trimming live state.
        /// Recurrent arrays were saved during the forward; attention arrays
        /// are causal histories and can be cropped in an independent cache.
        init?(_ cache: KVCache, keeping rows: Int) {
            guard rows >= 0 else { return nil }
            if let cache = cache as? Qwen4ExpLayerCache {
                guard let capture = cache.prefillCapture,
                      capture.arrays[0] != nil, capture.arrays[1] != nil,
                      (0..<4).allSatisfy({ (cache[$0] == nil) == (capture.arrays[$0] == nil) })
                else { return nil }
                self = .recurrent(capture.arrays.map { $0.map { $0 * 1 } }, nil, cache.offset)
            } else if let cache = cache as? Qwen4ExpAttentionCache {
                guard rows <= cache.offset else { return nil }
                // Scratch crop needs tight tensors, not restored decode capacity.
                // Avoid padding the donor's bank merely to crop it again.
                let copy = Qwen4ExpAttentionCache(
                    indexerCompressRatio: cache.indexerCompressRatio, usesCapacityStorage: false)
                if rows == 0 {
                    self.init(copy)
                    return
                }
                copy.restorePromptReplayArrays(cache.promptReplayArrays,
                    hasOnlyImplicitIndexPositions: cache.hasOnlyImplicitIndexPositions)
                copy.trim(copy.offset - rows)
                self.init(copy)
            } else {
                return nil
            }
        }

        func restore(into cache: KVCache) {
            switch self {
            case .recurrent(let values, let history, let offset):
                let cache = cache as! Qwen4ExpLayerCache
                for i in values.indices { cache[i] = values[i].map { $0 * 1 } }
                cache.hostNGramHistory = history
                cache.offset = offset
                cache.clearMTPRollback()
            case .attention(let values, let hasOnlyImplicitIndexPositions):
                let cache = cache as! Qwen4ExpAttentionCache
                // A one-token prompt has not primed the head yet.
                // Sparse text caches materialize sequential position arrays;
                // preserve their known origin rather than disabling the
                // compiled text-QSA path merely because those arrays exist.
                cache.restorePromptReplayArrays(values.map { $0.map { $0 * 1 } },
                    hasOnlyImplicitIndexPositions: hasOnlyImplicitIndexPositions)
                cache.clearMTPVerification()
            }
        }
    }

    /// Exercise the real complete-snapshot capture/restore boundary without
    /// exposing a writable provenance flag or constructing a full model.
    static func captureAttentionForTesting(
        _ cache: Qwen4ExpAttentionCache, keeping rows: Int? = nil
    ) -> ((Qwen4ExpAttentionCache) -> Void)? {
        guard let layer = rows.map({ Layer(cache, keeping: $0) }) ?? Layer(cache) else { return nil }
        eval(layer.arrays)
        return { layer.restore(into: $0) }
    }

    public let promptIds: [Int]
    public let estimatedRetainedBytes: Int
    fileprivate let identity: UUID
    fileprivate let target: [Layer]
    fileprivate let head: [Layer]
    fileprivate let hidden: MLXArray
    fileprivate let stream: MLXArray
    fileprivate let prefillStepSize: Int?

    fileprivate convenience init?(
        identity: UUID, promptIds: [Int], target: [KVCache], head: [KVCache],
        hidden: MLXArray, stream: MLXArray, prefillStepSize: Int?, interiorBoundary: Bool = false
    ) {
        let targetLayers = target.compactMap {
            interiorBoundary ? Layer($0, keeping: promptIds.count) : Layer($0)
        }
        let headLayers = head.compactMap {
            interiorBoundary
                ? Layer($0, keeping: promptIds.count - 1) : Layer($0)
        }
        guard targetLayers.count == target.count, headLayers.count == head.count else { return nil }
        self.init(identity: identity, promptIds: promptIds, targetLayers: targetLayers,
            headLayers: headLayers, hidden: hidden, stream: stream, prefillStepSize: prefillStepSize)
    }

    private init(
        identity: UUID, promptIds: [Int], targetLayers: [Layer], headLayers: [Layer],
        hidden: MLXArray, stream: MLXArray, prefillStepSize: Int?
    ) {
        self.identity = identity
        self.promptIds = promptIds
        self.target = targetLayers
        self.head = headLayers
        self.hidden = hidden * 1
        self.stream = stream * 1
        self.prefillStepSize = prefillStepSize
        let arrays = (targetLayers + headLayers).flatMap(\.arrays) + [self.hidden, self.stream]
        eval(arrays)
        let historyBytes = (targetLayers + headLayers).reduce(0) { size, layer in
            if case .recurrent(_, let history, _) = layer {
                return size + (history?.count ?? 0) * MemoryLayout<Int64>.stride
            }
            return size
        }
        estimatedRetainedBytes = arrays.reduce(0) { $0 + $1.nbytes }
            + promptIds.count * MemoryLayout<Int>.stride + historyBytes
    }

    /// Internal qualification seam; restore uses the same deep-copy/provenance
    /// path as a live session. The saved state itself is never handed out.
    func restoreForTesting(target: [KVCache], head: [KVCache]) -> (hidden: MLXArray, stream: MLXArray) {
        precondition(target.count == self.target.count && head.count == self.head.count)
        for (layer, cache) in zip(self.target, target) { layer.restore(into: cache) }
        for (layer, cache) in zip(self.head, head) { layer.restore(into: cache) }
        return (hidden * 1, stream * 1)
    }
}

public final class Qwen4ExpMTPGenerator {
    private let model: Qwen4ExpModel
    private let head: Qwen4ExpMTPHead?
    private let drafter: Qwen4DFlashWeights?
    private let draftDispatchStride: Int
    private let retainHeadAnchor: Bool
    private let sampledProposalOverride: Bool?
    private let onePassPromptCapture: Bool
    private let replayIdentity = UUID()
    public let depth: Int
    public let verificationPolicy: MTPVerificationPolicy

    public convenience init(
        model: Qwen4ExpModel,
        head: Qwen4ExpMTPHead,
        depth: Int = 3,
        verificationPolicy: MTPVerificationPolicy = .strictSingletonEquivalent
    ) {
        self.init(
            model: model, head: head, depth: depth,
            verificationPolicy: verificationPolicy,
            draftDispatchStride: Int(QwenMTPExecutionProfile.environment[
                "AFM_QWEN_MTP_DRAFT_ASYNC_LADDER"] ?? "0") ?? 0,
            retainHeadAnchor: ProcessInfo.processInfo.environment[
                "AFM_QWEN_MTP_RETAIN_ANCHOR"] == "1",
            sampledProposalOverride: nil,
            // Experimental serving A/B only. No change without explicit opt-in;
            // capture still requires a retained interior backoff boundary.
            onePassPromptCapture: QwenMTPExecutionProfile.environment[
                "AFM_QWEN_MTP_ONE_PASS_CAPTURE"] == "1")
    }

    public init(model: Qwen4ExpModel, dflashDirectory: URL, depth: Int, promptBackoff: Int = 0,
                verificationPolicy: MTPVerificationPolicy) throws {
        self.model = model
        head = nil
        drafter = try Qwen4DFlashWeights(directory: dflashDirectory, target: model.configuration,
            promptBackoff: promptBackoff)
        self.depth = min(7, max(1, depth))
        self.verificationPolicy = verificationPolicy
        draftDispatchStride = 0
        retainHeadAnchor = false
        sampledProposalOverride = false
        onePassPromptCapture = false
    }

    // Internal stride injection allows request-isolation/cancellation tests
    // without mutating process-global environment settings.
    init(
        model: Qwen4ExpModel, head: Qwen4ExpMTPHead, depth: Int,
        verificationPolicy: MTPVerificationPolicy, draftDispatchStride: Int,
        retainHeadAnchor: Bool = false, sampledProposalOverride: Bool? = nil,
        onePassPromptCapture: Bool = false
    ) {
        self.model = model
        drafter = nil
        self.head = head
        self.depth = max(1, depth)
        self.verificationPolicy = verificationPolicy
        self.draftDispatchStride = max(0, draftDispatchStride)
        self.retainHeadAnchor = retainHeadAnchor && verificationPolicy == .batched
        self.sampledProposalOverride = sampledProposalOverride
        self.onePassPromptCapture = onePassPromptCapture
    }

    /// Creates request-owned state for serialized, resumable speculative work.
    /// Sharing immutable model/head weights does not share caches or RNG state.
    public func makeSession(
        promptIds: [Int], maxTokens: Int, eosIds: Set<Int> = [],
        temperature: Float = 0, topP: Float = 1, seed: UInt64? = nil,
        promptState: Qwen4ExpMTPPromptState? = nil, retainPromptState: Bool = false,
        allowPromptPrefixReplay: Bool = false, adaptiveDepth: Bool = false,
        prefillStepSize: Int? = nil, promptSnapshotBackoffTokens: Int = 0,
        verificationPolicyOverride: MTPVerificationPolicy? = nil
    ) -> Qwen4ExpMTPSession? {
        precondition(temperature.isFinite && temperature >= 0)
        precondition(topP.isFinite && (0...1).contains(topP))
        precondition(prefillStepSize == nil || prefillStepSize! > 0)
        precondition(promptSnapshotBackoffTokens >= 0)
        guard !promptIds.isEmpty, maxTokens > 0 else { return nil }
        if drafter != nil && promptState != nil { return nil }
        if let promptState {
            guard promptState.identity == replayIdentity,
                  promptState.prefillStepSize == prefillStepSize,
                  (promptState.promptIds == promptIds
                    || (allowPromptPrefixReplay && promptIds.starts(with: promptState.promptIds)))
            else { return nil }
        }
        return Qwen4ExpMTPSession(
            model: model, head: head, drafter: drafter, depth: depth,
            verificationPolicy: verificationPolicyOverride ?? verificationPolicy,
            draftDispatchStride: draftDispatchStride, retainHeadAnchor: retainHeadAnchor,
            promptIds: promptIds, maxTokens: maxTokens, eosIds: eosIds,
            temperature: temperature, topP: topP, seed: seed,
            replayIdentity: replayIdentity, promptState: promptState,
            retainPromptState: retainPromptState && drafter == nil, adaptiveDepth: adaptiveDepth,
            prefillStepSize: prefillStepSize, promptSnapshotBackoffTokens: promptSnapshotBackoffTokens,
            sampledProposalOverride: sampledProposalOverride,
            onePassPromptCapture: onePassPromptCapture)
    }

    /// Internal diagnostic seam: select a request-owned recording sampler at
    /// initialization. The ordinary decode loop gains no observer or branch.
    func makeSessionForTesting(
        promptIds: [Int], maxTokens: Int, sampler: LogitSampler,
        prefillStepSize: Int
    ) -> Qwen4ExpMTPSession {
        Qwen4ExpMTPSession(
            model: model, head: head, drafter: drafter, depth: depth,
            verificationPolicy: verificationPolicy,
            draftDispatchStride: draftDispatchStride, retainHeadAnchor: retainHeadAnchor,
            promptIds: promptIds, maxTokens: maxTokens, eosIds: [],
            temperature: 0, topP: 1, seed: nil, replayIdentity: replayIdentity,
            promptState: nil, retainPromptState: false, adaptiveDepth: false,
            prefillStepSize: prefillStepSize, sampledProposalOverride: false,
            samplerForTesting: sampler)
    }

    public func generate(
        promptIds: [Int],
        maxTokens: Int,
        eosIds: Set<Int> = [],
        temperature: Float = 0,
        topP: Float = 1,
        seed: UInt64? = nil,
        prefillStepSize: Int? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) -> [Int] {
        guard let session = makeSession(
            promptIds: promptIds, maxTokens: maxTokens, eosIds: eosIds,
            temperature: temperature, topP: topP, seed: seed,
            prefillStepSize: prefillStepSize)
        else { return [] }
        defer { session.reportDiagnostics() }
        var output: [Int] = []
        while let token = session.nextToken() {
            output.append(token)
            if let onToken, !onToken(token) { break }
        }
        return output
    }
}

/// A request-owned Qwen Next speculative state machine, not Sendable.
///
/// Call on one serialized model/GPU executor. Each nextToken call returns a
/// buffered accepted token or performs at most one bounded draft/verify cycle.
/// The already-known primary is returned before drafting. Head repair is
/// deferred until accepted tokens have been consumed, preserving early-stop
/// behavior without doing unnecessary repair after cancellation/EOS/length.
/// The optional prepareNextToken hook submits independent verification work
/// before its host decision is needed. This is not a multi-request GPU batch.
/// Prefill honors the caller's bounded chunk size. Exact replay snapshots
/// include that policy and are transferred separately through takePromptState.
public final class Qwen4ExpMTPSession {
    private struct PreparedDraft {
        let headOffset: Int
        let tokens: [MLXArray]
        let tokenIDs: MLXArray
        let proposalProbabilities: MLXArray?
    }

    private struct PreparedVerification {
        let headOffset: Int
        let draftTokenIDs: MLXArray
        let targetTokenIDs: MLXArray
        let targetProbabilities: MLXArray?
        let proposalProbabilities: MLXArray?
        let verifiedStream: MLXArray
        let snapshot: [Qwen3MTPCacheSnapshot.Layer]
        let usedSequentialVerifier: Bool
        var exactDecision: Qwen4ExpMTPCycleDecision? = nil
    }

    private struct Verification {
        let headOffset: Int
        let decision: Qwen4ExpMTPCycleDecision
        let verifiedStream: MLXArray
        let snapshot: [Qwen3MTPCacheSnapshot.Layer]
        let targetCommitted: Bool
    }

    private let model: Qwen4ExpModel
    private let head: Qwen4ExpMTPHead?
    private let draftContext: Qwen4DraftContext?
    private let targetCache: [KVCache]
    private let mtpCache: [KVCache]
    private let sampler: LogitSampler?
    private let sampledProposal: Bool
    private let targetTemperature: Float
    private let targetTopP: Float
    private let draftRandomState: MLXRandom.RandomState
    private let acceptanceRandomState: MLXRandom.RandomState
    private let correctionRandomState: MLXRandom.RandomState
    private let maxTokens: Int
    private let eosIds: Set<Int>
    private let depth: Int
    private let verificationPolicy: MTPVerificationPolicy
    private let draftDispatchStride: Int
    private let retainHeadAnchor: Bool
    public let promptTokenCount: Int
    public let stateIdentity = UUID()
    private var stateRevision = 0
    private var sharedFinalStateReusable = false
    private var depthController: AdaptiveSpeculationController?
    private var cycleStart: UInt64 = 0
    private var cohortDepth: Int?
    public var activeDraftDepth: Int { preparedDraft?.tokens.count ?? cohortDepth ?? depthController?.selectedDepth ?? depth }

    /// Change work only at an idle cycle boundary. Never resize a staged draft,
    /// acceptance decision, pending repair or strict-policy request.
    @discardableResult
    public func selectCohortDepth(_ proposed: Int) -> Bool {
        guard !finished, verificationPolicy == .batched,
              preparedDraft == nil, preparedVerification == nil, pendingVerification == nil else { return false }
        cohortDepth = min(depth, max(1, proposed))
        return true
    }
    public private(set) var tokenCount = 0
    public var verificationCycleCount: Int { totalCycles }

    private var primary: Int
    private var primaryStream: MLXArray
    private var primaryPosition: Int
    private var firstPrimaryPending = true
    private var repairedPrimaryPending = false
    private var preparedDraft: PreparedDraft?
    private var preparedVerification: PreparedVerification?
    private var pendingVerification: Verification?
    private var acceptedCursor = 0
    private var finished = false
    private var capturedPromptState: Qwen4ExpMTPPromptState?

    /// A scheduler may defer this request's next emission for one tick so
    /// buffered peers can reach the same shared-verification boundary. Do not
    /// stage a draft or advance any cache while this value is false.
    public var isAtVerificationBoundary: Bool {
        !finished && !firstPrimaryPending && !repairedPrimaryPending
            && pendingVerification == nil && preparedVerification == nil
            && preparedDraft == nil && verificationPolicy == .batched
    }

    /// Transfer a pre-generation snapshot to the owner's bounded replay cache.
    public func takePromptState() -> Qwen4ExpMTPPromptState? {
        defer { capturedPromptState = nil }
        return capturedPromptState
    }

    func cacheArraysForTesting() -> [MLXArray?] {
        (targetCache + mtpCache).flatMap { cache -> [MLXArray?] in
            if let cache = cache as? Qwen4ExpLayerCache {
                return (0..<4).map { cache[$0] }
            }
            return (cache as! Qwen4ExpAttentionCache).promptReplayArrays
        }
    }

    private var totalCycles = 0
    private var totalDrafted = 0
    private var totalAccepted = 0
    private var totalReplays = 0
    private var totalBackboneReplayFallbacks = 0
    private var totalRetainedAnchors = 0
    private var totalCacheOnlyHeadRepairs = 0
    private var acceptedByDepth: [Int]
    // Host laps do not add eval/synchronize calls. No lap spans a suspension.
    private let measurePhases = ProcessInfo.processInfo.environment["AFM_PERF"] == "1"
    private var phaseNanoseconds = [UInt64](repeating: 0, count: 5)
    private var phaseStart: UInt64 = 0
    // A separate lap clock covers the entire shared verifier, including the
    // host token materialization before the legacy verify-build lap. These
    // are host durations, not GPU kernel timings; no eval is added for timing.
    // Charge shared work once to the first member, never once per request row.
    private var sharedPhaseNanoseconds = [UInt64](repeating: 0, count: 9)
    private var sharedPhaseStart: UInt64 = 0
    private var sharedMergeAttempts = 0
    private var sharedGroups = 0
    private var sharedRows = 0
    private var reportedDiagnostics = false

    fileprivate init(
        model: Qwen4ExpModel, head: Qwen4ExpMTPHead?, drafter: Qwen4DFlashWeights?, depth: Int,
        verificationPolicy: MTPVerificationPolicy, draftDispatchStride: Int,
        retainHeadAnchor: Bool, promptIds: [Int], maxTokens: Int, eosIds: Set<Int>,
        temperature: Float, topP: Float, seed: UInt64?, replayIdentity: UUID,
        promptState: Qwen4ExpMTPPromptState?, retainPromptState: Bool, adaptiveDepth: Bool,
        prefillStepSize: Int?, promptSnapshotBackoffTokens: Int = 0,
        sampledProposalOverride: Bool? = nil,
        samplerForTesting: LogitSampler? = nil, onePassPromptCapture: Bool = false
    ) {
        // Request-owned RNG: no global seeding or mutable sampler on a shared
        // generator. Nil preserves the fused greedy readout and its graph.
        let sampler: LogitSampler? = samplerForTesting ?? (temperature > 0
            ? GenerateParameters(temperature: temperature, topP: topP, seed: seed).sampler()
            : nil)
        let sampledProposal = samplerForTesting == nil && temperature > 0.5
            && (sampledProposalOverride
                ?? (ProcessInfo.processInfo.environment["AFM_QWEN_MTP_SAMPLED_PROPOSALS"] == "1"))
        func requestState(_ salt: UInt64) -> MLXRandom.RandomState {
            guard let seed else { return MLXRandom.RandomState() }
            var value = seed &+ salt &+ 0x9E3779B97F4A7C15
            value = (value ^ (value >> 30)) &* 0xBF58476D1CE4E5B9
            value = (value ^ (value >> 27)) &* 0x94D049BB133111EB
            return MLXRandom.RandomState(seed: value ^ (value >> 31))
        }
        func targetTokens(_ hidden: MLXArray, policy: MTPVerificationPolicy? = nil) -> MLXArray {
            guard let sampler else {
                return model.projectLMHeadArgmax(hidden, verificationPolicy: policy)
            }
            let logits = model.projectLMHead(hidden, verificationPolicy: policy)
            return sampler.sample(logits: logits)
        }
        let targetCache = model.newCache(parameters: nil)
        let mtpCache = head?.newCache() ?? []
        let context = drafter.map { Qwen4DraftContext(weights: $0) }
        self.draftContext = context
        var lastHidden = promptState?.hidden
        var lastStream = promptState?.stream
        let primary: Int
        let primaryPosition = promptIds.count
        if let promptState {
            precondition(promptState.target.count == targetCache.count && promptState.head.count == mtpCache.count)
            for (layer, cache) in zip(promptState.target, targetCache) { layer.restore(into: cache) }
            for (layer, cache) in zip(promptState.head, mtpCache) { layer.restore(into: cache) }
        }
        // Match ordinary prefill's chunk geometry. The same four-bit target
        // can select a different first token when MTP silently prefills the
        // whole prompt instead. Keep this policy explicit and request-owned.
        // Each head row pairs stream[p] with token[p+1], including the pair
        // crossing a chunk/replay boundary. Never use a predicted head stream.
        var offset = promptState?.promptIds.count ?? 0
        let step = prefillStepSize ?? max(1, promptIds.count - offset)
        // Source credit: mlx-serve src/generate.zig, SSM_SNAPSHOT_BACKOFF.
        // Save BEFORE the changing assistant suffix, so a different next turn
        // can reuse complete target/head/PLE/QSA state. Never trim recurrence.
        // Opt-in: replace (not supplement) the endpoint snapshot within the
        // owner's existing entry/byte budget. Exact repeats re-forward the tail.
        // Short prompts retain the endpoint; disabled retention changes nothing.
        let prefixCaptureEnd: Int? = retainPromptState && promptSnapshotBackoffTokens > 0
            && promptIds.count > promptSnapshotBackoffTokens
            ? promptIds.count - promptSnapshotBackoffTokens : nil
        let supportsInteriorCapture = model.configuration.pleLayerIDs.allSatisfy {
            $0 > 0 && $0 <= model.configuration.layerTypes.count
                && model.configuration.layerTypes[$0 - 1] == "linear_attention"
        }
        while offset < promptIds.count {
            var end = offset + min(step, promptIds.count - offset)
            if let drafter {
                end = Qwen4DFlashWeights.prefillEnd(offset: offset, end: end,
                    count: promptIds.count, backoff: drafter.promptBackoff)
            }
            if !onePassPromptCapture, let prefixCaptureEnd, prefixCaptureEnd > offset {
                end = min(end, prefixCaptureEnd)
            }
            let interiorBoundary = onePassPromptCapture && supportsInteriorCapture && prefixCaptureEnd != nil
                && prefixCaptureEnd! > offset && prefixCaptureEnd! < end
                ? prefixCaptureEnd : nil
            if let interiorBoundary {
                for case let cache as Qwen4ExpLayerCache in targetCache {
                    cache.prefillCapture = .init(keep: interiorBoundary - offset)
                }
            }
            let ids = Self.tokens(Array(promptIds[offset..<end]))
            let initial = model.forwardCapturing(inputIDs: ids, cache: targetCache, draftContext: context)
            context?.commit(count: end - offset)
            let width = end - offset
            let headStart = max(1, offset)
            if let head, end > headStart {
                let streams: MLXArray
                if let previous = lastStream {
                    streams = width == 1 ? previous : concatenated([
                        previous, initial.stream[0..., ..<(width - 1), 0...],
                    ], axis: 1)
                } else {
                    streams = initial.stream[0..., ..<(width - 1), 0...]
                }
                let headIDs = Self.tokens(Array(promptIds[headStart..<end]))
                _ = head(
                    hiddenStream: streams,
                    tokenEmbeddings: model.embedTokens(headIDs), tokenIDs: headIDs,
                    positionIDs: Self.positions(headStart..<end),
                    cache: mtpCache)
            }
            lastHidden = initial.hidden[0..., (width - 1)..., 0...]
            lastStream = initial.stream[0..., (width - 1)..., 0...]
            // Bound the lazy graph at every prefill chunk, including head state.
            eval(targetCache.flatMap(\.state) + mtpCache.flatMap(\.state)
                + [lastHidden!, lastStream!])
            if let interiorBoundary {
                let row = interiorBoundary - offset - 1
                capturedPromptState = Qwen4ExpMTPPromptState(
                    identity: replayIdentity, promptIds: Array(promptIds.prefix(interiorBoundary)),
                    target: targetCache, head: mtpCache,
                    hidden: initial.hidden[0..., row..<(row + 1), 0...],
                    stream: initial.stream[0..., row..<(row + 1), 0...],
                    prefillStepSize: prefillStepSize, interiorBoundary: true)
                // Release all journals on success AND unsupported-shape failure.
                // The next chunk/decode must not keep capturing or retain donors.
                for case let cache as Qwen4ExpLayerCache in targetCache {
                    cache.prefillCapture = nil
                }
            }
            offset = end
            if offset == prefixCaptureEnd {
                // Capture before processing the suffix or sampling. The head
                // is one token behind the target by design; lastStream bridges
                // that pair when either the live request or a replay continues.
                capturedPromptState = Qwen4ExpMTPPromptState(
                    identity: replayIdentity, promptIds: Array(promptIds.prefix(end)),
                    target: targetCache, head: mtpCache, hidden: lastHidden!, stream: lastStream!,
                    prefillStepSize: prefillStepSize)
            }
        }
        let primaryHidden = lastHidden!
        let primaryStream = lastStream!
        // Exactly one request-local sample, even for exact prompt replay.
        primary = targetTokens(primaryHidden).item(Int.self)
        if retainPromptState && prefixCaptureEnd == nil && promptState?.promptIds.count != promptIds.count {
            capturedPromptState = Qwen4ExpMTPPromptState(
                identity: replayIdentity, promptIds: promptIds, target: targetCache,
                head: mtpCache, hidden: primaryHidden, stream: primaryStream,
                prefillStepSize: prefillStepSize)
        }
        self.model = model
        self.head = head
        self.depth = depth
        self.depthController = adaptiveDepth && verificationPolicy == .batched
            ? AdaptiveSpeculationController(maximumDepth: depth) : nil
        self.verificationPolicy = verificationPolicy
        self.draftDispatchStride = draftDispatchStride
        self.retainHeadAnchor = retainHeadAnchor
        self.targetCache = targetCache
        self.mtpCache = mtpCache
        self.sampler = sampler
        self.sampledProposal = sampledProposal
        self.targetTemperature = temperature
        self.targetTopP = topP
        self.draftRandomState = requestState(0x4452414654)
        self.acceptanceRandomState = requestState(0x414343455054)
        self.correctionRandomState = requestState(0x434F5252454354)
        self.maxTokens = maxTokens
        self.eosIds = eosIds
        self.promptTokenCount = promptIds.count
        self.primary = primary
        self.primaryStream = primaryStream
        self.primaryPosition = primaryPosition
        self.acceptedByDepth = [Int](repeating: 0, count: depth)
    }

    private static func tokens(_ ids: [Int]) -> MLXArray {
        MLXArray(ids.map(Int32.init)).reshaped([1, ids.count])
    }

    private static func positions(_ range: Range<Int>) -> MLXArray {
        MLXArray(range.map(Int32.init)).reshaped([1, range.count])
    }

    private func targetTokens(
        _ hidden: MLXArray, policy: MTPVerificationPolicy? = nil
    ) -> MLXArray {
        guard let sampler else {
            return model.projectLMHeadArgmax(hidden, verificationPolicy: policy)
        }
        return sampler.sample(logits: model.projectLMHead(hidden, verificationPolicy: policy))
    }

    /// Stop future work. The owner should then release this session. No global
    /// stream synchronization or cache snapshot publication is performed here.
    public func cancel() {
        finished = true
        preparedDraft = nil
        preparedVerification = nil
        pendingVerification = nil
    }

    /// Submit this request's head chain before any target verifier in the
    /// bounded owner window. The draft-only stage has no PLE host read. Once
    /// all heads are submitted, prepareNextToken can reuse their token IDs on
    /// the CPU rather than casting/reading IDs separately in every PLE layer.
    @discardableResult
    public func prepareDraftTokens() -> Bool {
        guard !finished, !firstPrimaryPending, !repairedPrimaryPending, pendingVerification == nil,
              preparedVerification == nil, preparedDraft == nil else { return false }
        preparedDraft = prepareDraft()
        return true
    }

    /// Draft one compatible owner group in [request, token] head passes.
    /// This optimized batch currently remains greedy; sampled-proposal rows
    /// retain their request-owned RNG and probability graph in the fallback.
    /// The caller subsequently invokes prepareDraftTokens for fallback rows.
    public static func prepareCompatibleDraftBatch(_ sessions: [Qwen4ExpMTPSession]) -> Int {
        guard (2...8).contains(sessions.count),
              Set(sessions.map(ObjectIdentifier.init)).count == sessions.count,
              let first = sessions.first, let batchHead = first.head,
              sessions.allSatisfy({ session in
                  !session.finished && !session.firstPrimaryPending && !session.repairedPrimaryPending
                      && session.pendingVerification == nil && session.preparedDraft == nil
                      && session.preparedVerification == nil && session.verificationPolicy == .batched
                      && session.model === first.model && session.head === first.head
                      && !session.sampledProposal
                      && session.activeDraftDepth == first.activeDraftDepth
                      && session.mtpCache.count == 1 && session.mtpCache[0] is Qwen4ExpAttentionCache
              }) else { return 0 }
        let depth = first.activeDraftDepth
        let offsets = sessions.map { $0.mtpCache[0].offset }
        var stream = concatenated(sessions.map(\.primaryStream), axis: 0)
        var token = MLXArray(sessions.map { Int32($0.primary) }).reshaped(sessions.count, 1)
        var drafts: [MLXArray] = []
        for session in sessions {
            session.totalCycles += 1
            if session.depthController != nil { session.cycleStart = DispatchTime.now().uptimeNanoseconds }
        }
        for index in 0..<depth {
            let positions = MLXArray(sessions.map { Int32($0.primaryPosition + index) }).reshaped(sessions.count, 1)
            // All eligibility is established before any cache is advanced.
            let output = batchHead.forwardRequestBatch(hiddenStream: stream,
                tokenEmbeddings: first.model.embedTokens(token), tokenIDs: token,
                positionIDs: positions, caches: sessions.map(\.mtpCache))!
            token = (first.model.projectDraftShortlistGreedyBatch(output.hidden)
                ?? first.model.projectLMHeadArgmax(output.hidden).asType(.int32)
                    .reshaped(sessions.count, 1))
            stream = output.stream
            drafts.append(token)
            if first.draftDispatchStride > 0, index + 1 < depth,
               (index + 1).isMultiple(of: first.draftDispatchStride) { asyncEval(token) }
        }
        let ids = concatenated(drafts, axis: 1)
        asyncEval(ids)
        for (row, session) in sessions.enumerated() {
            session.preparedDraft = PreparedDraft(headOffset: offsets[row],
                tokens: drafts.map { $0[row..<(row + 1)] }, tokenIDs: ids[row..<(row + 1)],
                proposalProbabilities: nil)
            session.totalDrafted += depth
        }
        return sessions.count
    }

    /// Repair only rows whose accepted output has already been consumed.
    /// Group by actual repair width; never pad histories or repair cancelled
    /// requests. The nextToken call still emits exactly one primary per row.
    public static func prepareCompatibleHeadRepairs(
        _ sessions: [Qwen4ExpMTPSession], maximumRows: Int = 8
    ) -> (batches: Int, rows: Int) {
        guard Set(sessions.map(ObjectIdentifier.init)).count == sessions.count else { return (0, 0) }
        var eligible = sessions.filter { session in
            !session.finished && !session.repairedPrimaryPending && !session.retainHeadAnchor
                && session.verificationPolicy == .batched && session.mtpCache.count == 1
                && session.mtpCache[0] is Qwen4ExpAttentionCache
                && session.pendingVerification.map { session.acceptedCursor == $0.decision.acceptedDraftCount } == true
        }
        var batches = 0
        var rows = 0
        while let first = eligible.first, let batchHead = first.head {
            let width = first.pendingVerification!.decision.acceptedDraftCount + 1
            let group = Array(eligible.filter { $0.head === first.head && $0.model === first.model
                && $0.pendingVerification!.decision.acceptedDraftCount + 1 == width }.prefix(min(8, max(2, maximumRows))))
            let ids = Set(group.map(ObjectIdentifier.init))
            eligible.removeAll { ids.contains(ObjectIdentifier($0)) }
            guard group.count > 1, width <= 4 else { continue }
            let verifications = group.map { $0.pendingVerification! }
            let inputs = zip(group, verifications).map { session, verification in
                tokens([session.primary] + Array(verification.decision.draftTokens.prefix(width - 1)))
            }
            let streams = zip(group, verifications).map { session, verification in
                width == 1 ? session.primaryStream : concatenated([
                    session.primaryStream, verification.verifiedStream[0..., 0..<(width - 1), 0...]], axis: 1)
            }
            let positions = group.map { Self.positions($0.primaryPosition..<($0.primaryPosition + width)) }
            for (session, verification) in zip(group, verifications) {
                let trim = session.mtpCache[0].offset - verification.headOffset
                precondition(trim >= 0)
                if trim > 0 { _ = session.mtpCache[0].trim(trim) }
            }
            let input = concatenated(inputs, axis: 0)
            let output = batchHead.forwardRequestBatch(hiddenStream: concatenated(streams, axis: 0),
                tokenEmbeddings: first.model.embedTokens(input), tokenIDs: input,
                positionIDs: concatenated(positions, axis: 0), caches: group.map(\.mtpCache))
            precondition(output != nil)
            for (session, verification) in zip(group, verifications) {
                session.repairAndAdvance(verification, headAlreadyRepaired: true)
                session.pendingVerification = nil
                session.repairedPrimaryPending = true
            }
            batches += 1
            rows += group.count
        }
        return (batches, rows)
    }

    /// Stable first-seen grouping across the active queue, not just neighboring
    /// slots. The owner processes and consumes one bounded group at a time.
    /// Buffered tokens, repairs and strict-policy sessions remain singletons.
    public static func compatibleVerificationGroups(
        _ sessions: [Qwen4ExpMTPSession], maximumRows: Int = 4,
        independentAttention: Bool = false
    ) -> [[Int]] {
        struct Key: Hashable {
            let model: ObjectIdentifier
            let head: ObjectIdentifier
            let depth: Int
            let position: Int
        }
        let maximumLimit = min(independentAttention ? 8 : 4, max(2, maximumRows))
        var locations: [Key: Int] = [:]
        var groups: [[Int]] = []
        for (index, session) in sessions.enumerated() {
            guard !session.finished, !session.firstPrimaryPending, !session.repairedPrimaryPending,
                  session.pendingVerification == nil, session.preparedVerification == nil,
                  session.verificationPolicy == .batched, let head = session.head else {
                groups.append([index])
                continue
            }
            let key = Key(model: ObjectIdentifier(session.model), head: ObjectIdentifier(head),
                depth: session.activeDraftDepth, position: independentAttention ? 0 : session.primaryPosition)
            let limit = session.activeDraftDepth <= 3 ? maximumLimit : min(4, maximumLimit)
            if let location = locations[key], groups[location].count < limit {
                groups[location].append(index)
            } else {
                locations[key] = groups.count
                groups.append([index])
            }
        }
        return groups
    }

    /// Verify compatible request rows in a genuine [B, T] target forward.
    /// The caller supplies one bounded window on the serialized model owner.
    /// Only the explicit batched arithmetic policy is eligible; strict policy,
    /// different models/depths and incomplete state fall back. Different positions
    /// require the separate private-attention opt-in. Heads,
    /// target sampling, acceptance, cache commit and repairs remain per request.
    public static func prepareCompatibleVerificationBatches(
        _ sessions: [Qwen4ExpMTPSession], independentAttention: Bool = false,
        sharedVocabularyProjection: Bool = false,
        deferMappedPLEHostTokenIDs: Bool = false, maximumRows: Int = 4,
        persistentState: SpeculativeRowStateCache? = nil
    ) -> (batches: Int, rows: Int) {
        let limit = min(independentAttention ? 8 : 4, max(2, maximumRows))
        guard (2...limit).contains(sessions.count),
              Set(sessions.map(ObjectIdentifier.init)).count == sessions.count,
              ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_SEQUENTIAL"] != "1"
        else { return (0, 0) }
        let eligible = sessions.filter {
            !$0.finished && !$0.firstPrimaryPending && !$0.repairedPrimaryPending && $0.pendingVerification == nil
                && $0.head != nil && $0.preparedVerification == nil && $0.preparedDraft != nil
                && $0.verificationPolicy == .batched
        }
        var consumed = Set<ObjectIdentifier>()
        var batchCount = 0
        var rowCount = 0
        for first in eligible where !consumed.contains(ObjectIdentifier(first)) {
            let group = eligible.filter {
                !consumed.contains(ObjectIdentifier($0)) && $0.model === first.model
                    && $0.head === first.head && $0.activeDraftDepth == first.activeDraftDepth
                    && (independentAttention || $0.primaryPosition == first.primaryPosition)
            }
            guard group.count > 1 else { continue }
            if independentAttention && !qwen4ExpSupportsSharedVerificationGeometry(
                batchSize: group.count, width: first.activeDraftDepth + 1) { continue }
            first.startSharedPhase()
            let fixedState = independentAttention ? persistentState?.restore(
                rowIDs: group.map(\.stateIdentity), revisions: group.map(\.stateRevision),
                reusable: group.map(\.sharedFinalStateReusable), rows: group.map {
                    fixedStateArrays($0.targetCache)
                }) : nil
            let mergedCache = first.model.makeMTPVerificationBatch(
                group.map(\.targetCache), independentAttention: independentAttention, maximumRows: limit,
                fixedState: fixedState)
            first.endSharedPhase(0)
            if first.measurePhases { first.sharedMergeAttempts += 1 }
            guard let cache = mergedCache else { continue }
            if first.measurePhases {
                first.sharedGroups += 1
                first.sharedRows += group.count
            }
            let drafts = group.map { $0.preparedDraft! }
            let snapshots = group.map { Qwen3MTPCacheSnapshot.capture($0.targetCache) }
            first.endSharedPhase(1)
            let inputs = zip(group, drafts).map { session, draft in
                concatenated([tokens([session.primary]), draft.tokenIDs], axis: 1)
            }
            first.endSharedPhase(2)
            // The mapped PLE path already owns a private deferred leaf and
            // flushes it before every graph submission. Let that barrier read
            // draft IDs after the earlier graph has been constructed instead
            // of forcing a synchronization here. Adapted from the deferred
            // scheduling in David Dalcu's MIT-licensed mlx-serve.
            let hostIDs: [Int]? = deferMappedPLEHostTokenIDs ? nil
                : zip(group, drafts).flatMap { session, draft in
                    [session.primary] + draft.tokenIDs.asArray(Int32.self).map(Int.init)
                }
            first.endSharedPhase(3)
            first.startPhase()
            let verified = first.model.forwardMTPVerificationBatch(
                inputIDs: concatenated(inputs, axis: 0), batch: cache, hostTokenIDs: hostIDs)
            first.endSharedPhase(4)
            var sampled: [MLXArray] = []
            let allGreedy = sharedVocabularyProjection && group.allSatisfy { $0.sampler == nil }
            let vocabulary = sharedVocabularyProjection
                ? first.model.projectSharedVerificationVocabulary(verified.hidden, greedy: allGreedy) : nil
            for (row, session) in group.enumerated() {
                first.model.adoptMTPVerificationRow(
                    from: cache, row: row, batchSize: group.count, into: session.targetCache)
                session.stateRevision += 1
                session.sharedFinalStateReusable = false
                first.endSharedPhase(5)
                // Sharing the pure projection never shares a sampler or
                // changes its call order. Mixed greedy/sampled groups retain
                // one request-local decision per verification token.
                let targetIDs: MLXArray
                let targetProbabilities: MLXArray?
                if let vocabulary {
                    let values = vocabulary[row..<(row + 1)]
                    if session.sampledProposal {
                        targetProbabilities = Qwen4ExpMTPProbability.filtered(
                            logits: values, temperature: session.targetTemperature,
                            topP: session.targetTopP, topK: 0)
                        targetIDs = MLXArray.zeros([0], dtype: .int32)
                    } else {
                        targetProbabilities = nil
                        targetIDs = allGreedy ? values[0, 0...]
                            : (session.sampler?.sample(logits: values)
                                ?? MLX.argMax(values, axis: -1))[0, 0...]
                    }
                } else if session.sampledProposal {
                    targetProbabilities = Qwen4ExpMTPProbability.filtered(
                        logits: session.model.projectLMHead(
                            verified.hidden[row..<(row + 1)], verificationPolicy: .batched),
                        temperature: session.targetTemperature,
                        topP: session.targetTopP, topK: 0)
                    targetIDs = MLXArray.zeros([0], dtype: .int32)
                } else {
                    targetProbabilities = nil
                    targetIDs = session.targetTokens(
                        verified.hidden[row..<(row + 1)], policy: .batched)[0, 0...]
                }
                first.endSharedPhase(6)
                session.preparedDraft = nil
                session.preparedVerification = PreparedVerification(
                    headOffset: drafts[row].headOffset, draftTokenIDs: drafts[row].tokenIDs,
                    targetTokenIDs: targetIDs, targetProbabilities: targetProbabilities,
                    proposalProbabilities: drafts[row].proposalProbabilities,
                    verifiedStream: verified.stream[row..<(row + 1)],
                    snapshot: snapshots[row], usedSequentialVerifier: false)
                sampled.append(targetProbabilities ?? targetIDs)
                consumed.insert(ObjectIdentifier(session))
                first.endSharedPhase(5)
            }
            // Shared host construction is charged once, to the first member.
            first.endPhase(1)
            asyncEval(sampled)
            first.endSharedPhase(7)
            if independentAttention {
                persistentState?.store(rowIDs: group.map(\.stateIdentity),
                    revisions: group.map(\.stateRevision), arrays: fixedStateArrays(cache.caches))
            }
            first.endSharedPhase(8)
            batchCount += 1
            rowCount += group.count
        }
        return (batchCount, rowCount)
    }

    private static func fixedStateArrays(_ caches: [KVCache]) -> [MLXArray?] {
        caches.flatMap { entry -> [MLXArray?] in
            guard let recurrent = entry as? Qwen4ExpLayerCache else { return [nil, nil, nil, nil] }
            return (0..<4).map { recurrent[$0] }
        }
    }

    /// Submit at most one upcoming cycle without materializing its decision on
    /// the host. The serialized owner must bound how many sessions it prepares
    /// ahead: each retains its own speculative cache graph and rollback state.
    /// Idempotent until nextToken consumes the work; never advances a buffered
    /// token, performs a deferred repair, or drafts past a finished session.
    /// In-flight GPU work cannot be cancelled, but no result is emitted after
    /// cancel(). No actor/task transfer or cross-request cache sharing occurs.
    @discardableResult
    public func prepareNextToken() -> Bool {
        guard !finished, !firstPrimaryPending, !repairedPrimaryPending, pendingVerification == nil,
              preparedVerification == nil else { return false }
        let prepared = prepareVerification()
        // forwardStreamState has flushed every request-owned deferred PLE
        // leaf before returning. Submit the probability graph used by sampled
        // proposals as well as the draft IDs; otherwise its first evaluation
        // is delayed until the host resolves the cycle and loses the overlap
        // this staging point is intended to provide.
        if let targetProbabilities = prepared.targetProbabilities {
            asyncEval(targetProbabilities, prepared.draftTokenIDs)
        } else {
            asyncEval(prepared.targetTokenIDs, prepared.draftTokenIDs)
        }
        preparedVerification = prepared
        return true
    }

    public func nextToken() -> Int? {
        guard !finished else { return nil }
        if firstPrimaryPending {
            firstPrimaryPending = false
            return emit(primary)
        }
        if repairedPrimaryPending {
            repairedPrimaryPending = false
            return emit(primary)
        }
        if pendingVerification == nil {
            let prepared = preparedVerification ?? prepareVerification()
            preparedVerification = nil
            pendingVerification = resolveVerification(prepared)
            acceptedCursor = 0
        }
        let verification = pendingVerification!
        if acceptedCursor < verification.decision.acceptedDraftCount {
            let token = verification.decision.draftTokens[acceptedCursor]
            acceptedCursor += 1
            return emit(token)
        }
        repairAndAdvance(verification)
        pendingVerification = nil
        return emit(primary)
    }

    /// Materialize a staged decision without emitting or repairing. An owner
    /// may resolve a bounded group before batching zero-acceptance repairs.
    /// No extra sample is drawn; cancellation drops prepared work untouched.
    @discardableResult
    public func resolvePreparedVerification() -> Bool {
        guard !finished, !firstPrimaryPending, !repairedPrimaryPending,
              pendingVerification == nil, let prepared = preparedVerification else { return false }
        preparedVerification = nil
        pendingVerification = resolveVerification(prepared)
        acceptedCursor = 0
        return true
    }

    private func emit(_ token: Int) -> Int {
        tokenCount += 1
        if tokenCount >= maxTokens || eosIds.contains(token) { finished = true }
        return token
    }

    private func startPhase() {
        if measurePhases { phaseStart = DispatchTime.now().uptimeNanoseconds }
    }

    private func startSharedPhase() {
        if measurePhases { sharedPhaseStart = DispatchTime.now().uptimeNanoseconds }
    }

    private func endSharedPhase(_ index: Int) {
        if measurePhases {
            let now = DispatchTime.now().uptimeNanoseconds
            sharedPhaseNanoseconds[index] += now - sharedPhaseStart
            sharedPhaseStart = now
        }
    }

    private func endPhase(_ index: Int) {
        if measurePhases {
            phaseNanoseconds[index] += DispatchTime.now().uptimeNanoseconds - phaseStart
        }
    }

    private func prepareDraft() -> PreparedDraft {
        totalCycles += 1
        if depthController != nil { cycleStart = DispatchTime.now().uptimeNanoseconds }
        let depth = activeDraftDepth

        startPhase()
        if let draftContext {
            let ids = draftContext.propose(model: model, primary: primary, depth: depth)
            asyncEval(ids)
            totalDrafted += depth
            endPhase(0)
            return PreparedDraft(headOffset: 0, tokens: MLX.split(ids, parts: depth, axis: 1),
                tokenIDs: ids, proposalProbabilities: nil)
        }
        guard let head else { preconditionFailure("Missing Qwen draft source") }
        let roundHeadOffset = mtpCache[0].offset
        var draftTokens: [MLXArray] = []
        var proposalRows: [MLXArray] = []
        draftTokens.reserveCapacity(depth)
        proposalRows.reserveCapacity(depth)
        var chainStream = primaryStream
        var chainToken = Self.tokens([primary])
        for index in 0 ..< depth {
            let draftOutput = head(
                hiddenStream: chainStream,
                tokenEmbeddings: model.embedTokens(chainToken),
                tokenIDs: chainToken,
                positionIDs: Self.positions(
                    (primaryPosition + index) ..< (primaryPosition + index + 1)),
                cache: mtpCache
            )
            let draft: MLXArray
            if sampledProposal {
                if let shortlist = model.projectDraftShortlist(draftOutput.hidden) {
                    let compact = Qwen4ExpMTPProbability.filtered(
                        logits: shortlist.logits,
                        temperature: 1, topP: 0.95, topK: 20).reshaped(-1)
                    // The exact acceptance/correction implementation consumes
                    // dense q rows. Only this cheap scatter is full-vocabulary;
                    // the expensive draft projection remains 3-bit + 32 rows.
                    let proposal = MLXArray.zeros(
                        [shortlist.vocabularySize], dtype: compact.dtype
                    ).at[shortlist.tokenIDs].add(compact).reshaped(1, -1)
                    proposalRows.append(proposal)
                    let local = Qwen4ExpMTPProbability.sample(
                        compact, state: draftRandomState).reshaped(-1)
                    draft = shortlist.tokenIDs[local].asType(.int32).reshaped([1, 1])
                } else {
                    let proposal = Qwen4ExpMTPProbability.filtered(
                        logits: model.projectLMHead(draftOutput.hidden),
                        temperature: 1, topP: 0.95, topK: 20).reshaped(1, -1)
                    proposalRows.append(proposal)
                    draft = Qwen4ExpMTPProbability.sample(
                        proposal, state: draftRandomState).reshaped([1, 1])
                }
            } else {
                if let shortlist = model.projectDraftShortlist(draftOutput.hidden) {
                    let local = MLX.argMax(shortlist.logits.reshaped(-1))
                    draft = shortlist.tokenIDs[local].asType(.int32).reshaped([1, 1])
                } else {
                    draft = model.projectLMHeadArgmax(draftOutput.hidden)
                        .asType(.int32)
                        .reshaped([1, 1])
                }
            }
            draftTokens.append(draft)
            chainStream = draftOutput.stream
            chainToken = draft
            // Scheduling-only experiment: overlap early head execution
            // with construction of later draft graphs. The head disables
            // PLE, so it has no deferred host-filled leaves to flush.
            // Unlike mlx-serve's chunk-boundary dispatch (David Dalcu,
            // MIT, src/generate.zig mtpChainDispatch), this optionally
            // submits within a fixed chain to measure Swift host overlap.
            // No host read, extra draft, or cache-history update is added.
            if draftDispatchStride > 0, index + 1 < depth,
               (index + 1).isMultiple(of: draftDispatchStride)
            {
                asyncEval(draft)
            }
        }
        totalDrafted += draftTokens.count

        let draftTokenIDs = concatenated(draftTokens, axis: 1)
        // Dispatch the complete lazy draft chain without crossing the host
        // boundary here. A staged window reads these IDs once for CPU PLE;
        // the ordinary path keeps its deferred token lookup schedule.
        asyncEval(draftTokenIDs)
        endPhase(0)
        return PreparedDraft(
            headOffset: roundHeadOffset, tokens: draftTokens, tokenIDs: draftTokenIDs,
            proposalProbabilities: sampledProposal ? concatenated(proposalRows, axis: 0) : nil)
    }

    private func prepareVerification() -> PreparedVerification {
        let staged = preparedDraft != nil
        let draft = preparedDraft ?? prepareDraft()
        preparedDraft = nil
        startPhase()
        let draftTokens = draft.tokens
        let draftTokenIDs = draft.tokenIDs
        // All head chains in a staged owner window were submitted before any
        // target graph. Read the already-submitted int32 IDs without adding a
        // per-layer int64 cast/read behind earlier target work on the stream.
        // The ordinary single-request path preserves its deferred PLE overlap.
        let hostTokenIDs = staged
            ? [primary] + draftTokenIDs.asArray(Int32.self).map(Int.init) : nil
        let verifyTokenIDs = concatenated(
            [Self.tokens([primary]), draftTokenIDs], axis: 1)
        if let draftContext, verificationPolicy == .strictSingletonEquivalent
            || ProcessInfo.processInfo.environment["AFM_QWEN_VERIFY_SEQUENTIAL"] == "1" {
            // Consume only the accepted prefix. Feeding a rejected row into
            // recurrent state and then replaying it at another width can
            // change subsequent greedy tokens. Keep the target on its AR path.
            stateRevision += 1
            let proposals = draftTokenIDs.asArray(Int32.self).map(Int.init)
            var predictions = [Int]()
            var streams = [MLXArray]()
            for (i, id) in ([primary] + proposals).enumerated() {
                let state = model.forwardCapturing(inputIDs: Self.tokens([id]),
                    cache: targetCache, hostTokenIDs: model.consumesHostTokenIDs ? [id] : nil,
                    draftContext: draftContext)
                let prediction = targetTokens(state.hidden).item(Int.self)
                predictions.append(prediction)
                streams.append(state.stream)
                if i == proposals.count || prediction != proposals[i] { break }
            }
            let exact = Qwen4ExpMTPCycleDecision(targetTokens: predictions,
                draftTokens: proposals, acceptedDraftCount: predictions.count - 1)
            endPhase(1)
            return PreparedVerification(headOffset: 0, draftTokenIDs: draftTokenIDs,
                targetTokenIDs: Self.tokens(predictions), targetProbabilities: nil,
                proposalProbabilities: nil, verifiedStream: concatenated(streams, axis: 1),
                snapshot: [], usedSequentialVerifier: true, exactDecision: exact)
        }
        let targetSnapshot = Qwen3MTPCacheSnapshot.capture(targetCache)
        stateRevision += 1
        sharedFinalStateReusable = false
        let verifiedStream: MLXArray
        let targetTokenIDs: MLXArray
        let targetProbabilities: MLXArray?
        let usedSequentialVerifier = ProcessInfo.processInfo.environment[
            "AFM_QWEN_VERIFY_SEQUENTIAL"
        ] == "1"
        if usedSequentialVerifier {
            var streams: [MLXArray] = []
            var sampledRows: [MLXArray] = []
            var probabilityRows: [MLXArray] = []
            let verifyInputs = [Self.tokens([primary])] + draftTokens
            for (index, token) in verifyInputs.enumerated() {
                let state = model.forwardStreamState(
                    inputIDs: token, cache: targetCache,
                    hostTokenIDs: hostTokenIDs.map { [$0[index]] })
                streams.append(state.stream)
                if sampledProposal {
                    probabilityRows.append(Qwen4ExpMTPProbability.filtered(
                        logits: model.projectLMHead(state.hidden),
                        temperature: targetTemperature, topP: targetTopP, topK: 0))
                } else {
                    sampledRows.append(targetTokens(state.hidden))
                }
            }
            verifiedStream = concatenated(streams, axis: 1)
            targetProbabilities = sampledProposal
                ? concatenated(probabilityRows, axis: 1) : nil
            targetTokenIDs = sampledProposal ? MLXArray.zeros([0], dtype: .int32)
                : concatenated(sampledRows, axis: 1)
        } else {
            let verified = model.forwardCapturing(
                inputIDs: verifyTokenIDs, cache: targetCache,
                verificationPolicy: verificationPolicy, hostTokenIDs: hostTokenIDs, draftContext: draftContext)
            verifiedStream = verified.stream
            if sampledProposal {
                targetProbabilities = Qwen4ExpMTPProbability.filtered(
                    logits: model.projectLMHead(
                        verified.hidden, verificationPolicy: verificationPolicy),
                    temperature: targetTemperature, topP: targetTopP, topK: 0)
                targetTokenIDs = MLXArray.zeros([0], dtype: .int32)
            } else {
                targetProbabilities = nil
                targetTokenIDs = targetTokens(
                    verified.hidden,
                    policy: verificationPolicy)[0, 0...]
            }
        }
        endPhase(1)
        return PreparedVerification(
            headOffset: draft.headOffset, draftTokenIDs: draftTokenIDs,
            targetTokenIDs: targetTokenIDs, targetProbabilities: targetProbabilities,
            proposalProbabilities: draft.proposalProbabilities, verifiedStream: verifiedStream,
            snapshot: targetSnapshot, usedSequentialVerifier: usedSequentialVerifier)
    }

    private func resolveVerification(_ prepared: PreparedVerification) -> Verification {
        startPhase()
        let decision: Qwen4ExpMTPCycleDecision
        if let exact = prepared.exactDecision {
            decision = exact
        } else if let target = prepared.targetProbabilities,
           let proposal = prepared.proposalProbabilities {
            decision = Qwen4ExpMTPCycleDecision.resolve(
                targetProbabilities: target, proposalProbabilities: proposal,
                draftTokenIDs: prepared.draftTokenIDs,
                acceptanceState: acceptanceRandomState,
                correctionState: correctionRandomState)
        } else {
            decision = Qwen4ExpMTPCycleDecision.resolve(
                targetTokenIDs: prepared.targetTokenIDs,
                draftTokenIDs: prepared.draftTokenIDs)
        }
        endPhase(2)
        startPhase()
        for index in 0 ..< decision.acceptedDraftCount {
            acceptedByDepth[index] += 1
        }
        totalAccepted += decision.acceptedDraftCount
        let targetCacheCommitted = prepared.exactDecision != nil || !prepared.usedSequentialVerifier
            && model.finishMTPVerification(
                cache: targetCache,
                acceptedDrafts: decision.acceptedDraftCount,
                draftedTokens: decision.draftTokens.count)
        sharedFinalStateReusable = targetCacheCommitted
            && decision.acceptedDraftCount == decision.draftTokens.count
        if depthController != nil {
            depthController?.observe(drafted: decision.draftTokens.count,
                accepted: decision.acceptedDraftCount,
                elapsedSeconds: Double(DispatchTime.now().uptimeNanoseconds - cycleStart) / 1e9)
        }
        endPhase(3)
        return Verification(
            headOffset: prepared.headOffset, decision: decision,
            verifiedStream: prepared.verifiedStream,
            snapshot: prepared.snapshot, targetCommitted: targetCacheCommitted)
    }

    private func repairAndAdvance(_ verification: Verification, headAlreadyRepaired: Bool = false) {
        let decision = verification.decision
        let roundHeadOffset = verification.headOffset
        let verifiedStream = verification.verifiedStream
        let targetCacheCommitted = verification.targetCommitted
        let targetSnapshot = verification.snapshot
        let committedTokens = [primary]
            + Array(decision.draftTokens.prefix(decision.acceptedDraftCount))
        let committedTokenArray = Self.tokens(committedTokens)
        // The first row was built from primaryStream, not a predicted
        // stream. The experimental path keeps it and repairs only the
        // suffix. Never retain subsequent rows based on token equality:
        // their predicted hidden streams can still be wrong.
        if let head, !headAlreadyRepaired {
            startPhase()
            let speculativeRows = mtpCache[0].offset - roundHeadOffset
            let repair = Qwen4ExpMTPHeadRepairPlan(
                drafted: decision.draftTokens.count, accepted: decision.acceptedDraftCount,
                retainAnchor: retainHeadAnchor
                    && mtpCache.count == 1 && mtpCache[0] is Qwen4ExpAttentionCache
                    && speculativeRows == decision.draftTokens.count)
            let trimRows = speculativeRows - repair.retainedRows
            if trimRows > 0 { _ = mtpCache[0].trim(trimRows) }
            totalRetainedAnchors += repair.retainedRows
            if !repair.replayRows.isEmpty {
                let repairStreams: MLXArray
                if repair.retainedRows == 1 {
                    repairStreams = verifiedStream[
                        0..., 0 ..< decision.acceptedDraftCount, 0...]
                } else if decision.acceptedDraftCount == 0 {
                    repairStreams = primaryStream
                } else {
                    repairStreams = concatenated([
                        primaryStream,
                        verifiedStream[0..., 0 ..< decision.acceptedDraftCount, 0...],
                    ], axis: 1)
                }
                let repairTokens = repair.retainedRows == 0 ? committedTokenArray
                    : Self.tokens(Array(committedTokens.dropFirst(repair.retainedRows)))
                let repairEmbeddings = model.embedTokens(repairTokens)
                let repairPositions = Self.positions(
                    (primaryPosition + repair.retainedRows)
                        ..< (primaryPosition + committedTokens.count))
                if head.repairCacheOnly(
                    hiddenStream: repairStreams, tokenEmbeddings: repairEmbeddings,
                    positionIDs: repairPositions, cache: mtpCache)
                {
                    totalCacheOnlyHeadRepairs += 1
                } else {
                    _ = head(
                        hiddenStream: repairStreams, tokenEmbeddings: repairEmbeddings,
                        tokenIDs: repairTokens, positionIDs: repairPositions, cache: mtpCache)
                }
            }
            endPhase(4)
        }

        if decision.acceptedDraftCount != decision.draftTokens.count {
            totalReplays += 1
        }
        if !targetCacheCommitted {
            stateRevision += 1
            sharedFinalStateReusable = false
            totalBackboneReplayFallbacks += 1
            Qwen3MTPCacheSnapshot.restore(targetSnapshot, into: targetCache)
            draftContext?.discardPending()
            _ = model.forwardCapturing(
                inputIDs: committedTokenArray, cache: targetCache,
                verificationPolicy: verificationPolicy, draftContext: draftContext)
            _ = model.finishMTPVerification(
                cache: targetCache,
                acceptedDrafts: max(0, committedTokens.count - 1),
                draftedTokens: max(0, committedTokens.count - 1))
        }

        draftContext?.commit(count: committedTokens.count)
        primary = decision.nextPrimary
        primaryStream = verifiedStream[
            0..., decision.acceptedDraftCount ..< (decision.acceptedDraftCount + 1),
            0...]
        primaryPosition += decision.acceptedDraftCount + 1
    }

    fileprivate func reportDiagnostics() {
        guard !reportedDiagnostics else { return }
        reportedDiagnostics = true
        if totalCacheOnlyHeadRepairs > 0,
           ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
        {
            FileHandle.standardError.write(Data(
                "[MTP][QwenNext][cache-only-repair] selected=\(totalCacheOnlyHeadRepairs)\n".utf8))
        }
        if measurePhases, sharedMergeAttempts > 0 {
            let labels = ["merge", "snapshot", "inputs", "host-ids", "target-forward",
                          "adopt-state", "head-sample", "submit", "retain-state"]
            let laps = zip(labels, sharedPhaseNanoseconds).map { label, nanos in
                "\(label)=\(nanos)ns"
            }.joined(separator: " ")
            let message = "[MTP][QwenNext][shared-host-phases] attempts=\(sharedMergeAttempts) "
                + "groups=\(sharedGroups) rows=\(sharedRows) \(laps)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        if measurePhases, totalCycles > 0 {
            let labels = ["draft-build", "verify-build", "decision-wait", "commit-build", "history-build"]
            let laps = zip(labels, phaseNanoseconds).map { label, nanos in
                String(format: "%@=%.3fms/cycle", label,
                       Double(nanos) / 1_000_000 / Double(totalCycles))
            }.joined(separator: " ")
            FileHandle.standardError.write(Data("[MTP][QwenNext][host-phases] \(laps)\n".utf8))
        }
        if ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1" {
            let acceptance = totalDrafted > 0
                ? Double(totalAccepted) / Double(totalDrafted)
                : 0
            let tokensPerCycle = totalCycles > 0
                ? Double(tokenCount) / Double(totalCycles)
                : 0
            let depthCounts = acceptedByDepth.enumerated()
                .map { "d\($0.offset + 1)=\($0.element)" }
                .joined(separator: ",")
            let message = String(
                format:
                    "[MTP][QwenNext] %d tok in %d cycles — %.2f tok/cycle, accept %.1f%% (%d/%d), replays %d, backbone fallbacks %d, retained anchors %d, %@\n",
                tokenCount,
                totalCycles,
                tokensPerCycle,
                acceptance * 100,
                totalAccepted,
                totalDrafted,
                totalReplays,
                totalBackboneReplayFallbacks,
                totalRetainedAnchors,
                depthCounts
            )
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    deinit { reportDiagnostics() }
}

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] { model.layers.map { $0 as Module } }
}
