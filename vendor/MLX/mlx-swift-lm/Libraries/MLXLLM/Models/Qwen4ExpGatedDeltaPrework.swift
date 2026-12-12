// Copyright © 2026 Apple Inc. and the mlx-swift-lm authors.

import Foundation
import MLX
import MLXFast

struct Qwen4ExpGatedDeltaPreworkOutput {
    let queries: MLXArray
    let keys: MLXArray
    let values: MLXArray
    let convolutionState: MLXArray
    let gate: MLXArray
    let beta: MLXArray
}

/// Fuses prefill, decode and short target-verification prework used by Qwen's
/// gated-delta layers. The packed gate/beta extension follows the MIT-licensed
/// mlx-serve implementation in `src/transformer.zig`; see
/// `LICENSE-mlx-serve`. The kernel deliberately has a narrow, fail-closed
/// eligibility envelope; unsupported shapes continue through the stock graph.
enum Qwen4ExpGatedDeltaPrework {
    private static let SIMDWidth = 32
    private static let minimumWidth = 1
    static let maximumBatchSize = 32
    private static let maximumBatchedSequenceLength = 8
    static let minimumReferencePrefillSequenceLength = 16
    private static let referenceNormalizationHeadDimension = 128
    /// Select only the qualified reference arm. Other supported head widths
    /// must still reach ordinary fused prework, rather than fail its guard and
    /// unnecessarily fall back to the generic graph.
    static func shouldUseReferencePrefillNormalization(
        enabled: Bool, batchSize: Int, sequenceLength: Int,
        keyHeadDimension: Int, valueHeadDimension: Int, hasVerificationPolicy: Bool
    ) -> Bool {
        enabled && batchSize == 1 && !hasVerificationPolicy
            && sequenceLength >= minimumReferencePrefillSequenceLength
            && keyHeadDimension == referenceNormalizationHeadDimension
            && valueHeadDimension == referenceNormalizationHeadDimension
    }
    static let batchEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_GDN_PREWORK"] == "1"

    static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_FUSED_GDN_PREWORK"] != "0"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_gated_delta_verify_prework",
        inputNames: [
            "projected", "prior", "convolution_weight",
            "projected_a", "projected_b", "a_log", "dt_bias",
        ],
        outputNames: [
            "queries", "keys", "values", "next_prior", "gate", "beta",
        ],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            // Request-major token indexing, following David Dalcu's
            // MIT-licensed mlx-serve gdnPreworkFused. Convolution history is
            // strictly row-owned, including when a batch is shrunk/reordered.
            const uint row_token = threadgroup_position_in_grid.y;
            const uint batch = row_token / uint(VERIFY_WIDTH);
            const uint token = row_token % uint(VERIFY_WIDTH);
            const uint prior_base = batch * uint(CONVOLUTION_KERNEL - 1) * uint(CHANNELS);
            const uint projected_base = batch * uint(VERIFY_WIDTH) * uint(CHANNELS);
            const uint logical_head = threadgroup_position_in_grid.z;

            constexpr uint query_head_count = uint(KEY_HEADS);
            constexpr uint key_head_base = uint(KEY_HEADS);
            constexpr uint value_head_base = 2u * uint(KEY_HEADS);
            constexpr uint prior_length = uint(CONVOLUTION_KERNEL - 1);
            constexpr uint values_per_lane = uint(HEAD_DIMENSION / SIMD_WIDTH);

            const bool is_query = logical_head < query_head_count;
            const bool is_key = logical_head >= key_head_base
                && logical_head < value_head_base;
            const uint head = is_query
                ? logical_head
                : (is_key
                    ? logical_head - key_head_base
                    : logical_head - value_head_base);
            const uint channel_base = is_query
                ? head * uint(HEAD_DIMENSION)
                : (is_key
                    ? uint(KEY_HEADS * HEAD_DIMENSION) + head * uint(HEAD_DIMENSION)
                    : uint(2 * KEY_HEADS * HEAD_DIMENSION)
                        + head * uint(HEAD_DIMENSION));

            T activated[HEAD_DIMENSION / SIMD_WIDTH];
            T sum_of_squares = T(0);
            float reference_sum_of_squares = 0.0f;
            for (uint element = 0; element < values_per_lane; ++element) {
                const uint channel = channel_base + lane * values_per_lane + element;
                float accumulator = 0.0f;
                for (uint tap = 0; tap < uint(CONVOLUTION_KERNEL); ++tap) {
                    const uint source_row = token + tap;
                    const T input_value = source_row < prior_length
                        ? prior[prior_base + source_row * uint(CHANNELS) + channel]
                        : projected[
                            projected_base + (source_row - prior_length) * uint(CHANNELS) + channel];
                    accumulator += float(input_value) * float(
                        convolution_weight[channel * uint(CONVOLUTION_KERNEL) + tap]);
                }

                // Match the model graph's convolution output rounding before
                // applying its stable SiLU formulation in the model dtype.
                const T convolution = T(accumulator);
                const T sigmoid_tail = T(1) /
                    (T(1) + metal::exp(metal::abs(convolution)));
                const T activation = convolution * (
                    convolution < T(0) ? sigmoid_tail : T(1) - sigmoid_tail);
                activated[element] = activation;
                if constexpr (REFERENCE_QK_NORMALIZATION) {
                    // ddalcu/mlx-serve (MIT), v26.9.2 gatedDeltaNet uses
                    // MLX RMSNorm, not the stock low-precision L2 expression.
                    // Match mlx/backend/metal/kernels/rms_norm.metal:
                    // four adjacent values per lane, FP32 square/reduction.
                    const float value = float(activation);
                    reference_sum_of_squares += value * value;
                } else {
                    // Preserve the existing decode/verifier rounding sites.
                    const T squared = activation * activation;
                    sum_of_squares = squared + sum_of_squares;
                }
            }

            if (is_query || is_key) {
                const uint output_base =
                    (row_token * uint(KEY_HEADS) + head) * uint(HEAD_DIMENSION)
                    + lane * values_per_lane;
                if constexpr (REFERENCE_QK_NORMALIZATION) {
                    const float total = simd_sum(reference_sum_of_squares);
                    const float inverse_rms = metal::precise::rsqrt(
                        total / float(HEAD_DIMENSION) + 1.0e-6f);
                    const T scale = is_query
                        ? T(1.0f / float(HEAD_DIMENSION))
                        : T(metal::precise::sqrt(1.0f / float(HEAD_DIMENSION)));
                    for (uint element = 0; element < values_per_lane; ++element) {
                        // The RMS output rounds before the separate scale.
                        // Combining these FP32 multiplies changes BF16 output.
                        const T normalized = T(float(activated[element]) * inverse_rms);
                        const T scaled = normalized * scale;
                        if (is_query) {
                            queries[output_base + element] = scaled;
                        } else {
                            keys[output_base + element] = scaled;
                        }
                    }
                } else {
                    sum_of_squares = simd_sum(sum_of_squares);
                    const T inverse_l2 = metal::precise::rsqrt(
                        sum_of_squares + T(1.0e-6f));
                    for (uint element = 0; element < values_per_lane; ++element) {
                        const T normalized = activated[element] * inverse_l2;
                        if (is_query) {
                            const T query_scale = T(
                                metal::precise::rsqrt(float(HEAD_DIMENSION)));
                            queries[output_base + element] = normalized * query_scale;
                        } else {
                            keys[output_base + element] = normalized;
                        }
                    }
                }
            } else {
                const uint output_base =
                    (row_token * uint(VALUE_HEADS) + head) * uint(HEAD_DIMENSION)
                    + lane * values_per_lane;
                for (uint element = 0; element < values_per_lane; ++element) {
                    values[output_base + element] = activated[element];
                }

                if (lane == 0) {
                    // Compute each scalar gate once per value head instead of
                    // repeating it across every recurrence-state row. These
                    // are the same model-dtype rounding points as the stock
                    // computeG/sigmoid graph and mlx-serve's packed prework.
                    const uint scalar_index = row_token * uint(VALUE_HEADS) + head;
                    const T beta_input = projected_b[scalar_index];
                    const T sigmoid_tail = T(1) /
                        (T(1) + metal::exp(metal::abs(beta_input)));
                    beta[scalar_index] = beta_input < T(0)
                        ? sigmoid_tail
                        : T(1) - sigmoid_tail;

                    const T biased_a = T(
                        float(projected_a[scalar_index]) + float(dt_bias[head]));
                    const float exp_a = metal::precise::exp(float(biased_a));
                    const float plus_one = 1.0f + exp_a;
                    const float softplus = plus_one == 1.0f
                        ? exp_a
                        : (plus_one == metal::numeric_limits<float>::max()
                            ? metal::numeric_limits<float>::max()
                            : exp_a * (metal::log(plus_one) / (plus_one - 1.0f)));
                    const float decay = metal::precise::exp(float(a_log[head]));
                    gate[scalar_index] = T(
                        metal::precise::exp(-(decay * softplus)));
                }
            }

            // Only token zero writes the next rolling convolution state. Each
            // logical head owns a disjoint channel range, avoiding duplicate
            // stores while supporting verify widths smaller than the cache.
            if (token == 0) {
                for (uint state_row = 0; state_row < prior_length; ++state_row) {
                    const uint source_row = uint(VERIFY_WIDTH) + state_row;
                    for (uint element = 0; element < values_per_lane; ++element) {
                        const uint channel =
                            channel_base + lane * values_per_lane + element;
                        const T value = source_row < prior_length
                            ? prior[prior_base + source_row * uint(CHANNELS) + channel]
                            : projected[
                                projected_base + (source_row - prior_length) * uint(CHANNELS) + channel];
                        next_prior[prior_base + state_row * uint(CHANNELS) + channel] = value;
                    }
                }
            }
        """)

    static func call(
        projected: MLXArray,
        prior: MLXArray,
        convolutionWeight: MLXArray,
        projectedA: MLXArray,
        projectedB: MLXArray,
        aLog: MLXArray,
        dtBias: MLXArray,
        keyHeads: Int,
        valueHeads: Int,
        keyHeadDimension: Int,
        valueHeadDimension: Int,
        convolutionKernel: Int,
        allowBatch: Bool = batchEnabled,
        referencePrefillQKNormalization: Bool = false
    ) -> Qwen4ExpGatedDeltaPreworkOutput? {
        let verifyWidth = projected.ndim == 3 ? projected.dim(1) : 0
        let batchSize = projected.ndim == 3 ? projected.dim(0) : 0
        let channels = 2 * keyHeads * keyHeadDimension
            + valueHeads * valueHeadDimension
        let supportedType = projected.dtype == .bfloat16 || projected.dtype == .float16

        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              projected.ndim == 3,
              batchSize == 1 || (allowBatch && batchSize > 1 && batchSize <= maximumBatchSize
                  && verifyWidth <= maximumBatchedSequenceLength),
              verifyWidth >= minimumWidth,
              keyHeads > 0,
              valueHeads > 0,
              keyHeadDimension == valueHeadDimension,
              keyHeadDimension.isMultiple(of: SIMDWidth),
              convolutionKernel > 1,
              projected.dim(2) == channels,
              prior.shape == [batchSize, convolutionKernel - 1, channels],
              convolutionWeight.shape == [channels, convolutionKernel, 1],
              projectedA.shape == [batchSize, verifyWidth, valueHeads],
              projectedB.shape == [batchSize, verifyWidth, valueHeads],
              aLog.shape == [valueHeads],
              dtBias.shape == [valueHeads],
              supportedType,
              // Fail closed outside the qualified single-SIMD RMS geometry.
              // Only caller-designated single-slot prefills enter this arm;
              // decode and verifier calls retain their existing arithmetic.
              !referencePrefillQKNormalization || (
                batchSize == 1 && verifyWidth >= minimumReferencePrefillSequenceLength
                    && keyHeadDimension == referenceNormalizationHeadDimension),
              prior.dtype == projected.dtype,
              convolutionWeight.dtype == projected.dtype,
              projectedA.dtype == projected.dtype,
              projectedB.dtype == projected.dtype,
              aLog.dtype == projected.dtype,
              dtBias.dtype == projected.dtype
        else {
            return nil
        }

        let outputs = kernel(
            [
                projected, prior, convolutionWeight,
                projectedA, projectedB, aLog, dtBias,
            ],
            template: [
                ("T", projected.dtype),
                ("KEY_HEADS", keyHeads),
                ("VALUE_HEADS", valueHeads),
                ("HEAD_DIMENSION", keyHeadDimension),
                ("CONVOLUTION_KERNEL", convolutionKernel),
                ("CHANNELS", channels),
                ("VERIFY_WIDTH", verifyWidth),
                ("SIMD_WIDTH", SIMDWidth),
                ("REFERENCE_QK_NORMALIZATION", referencePrefillQKNormalization),
            ],
            grid: (SIMDWidth, batchSize * verifyWidth, 2 * keyHeads + valueHeads),
            threadGroup: (SIMDWidth, 1, 1),
            outputShapes: [
                [batchSize, verifyWidth, keyHeads, keyHeadDimension],
                [batchSize, verifyWidth, keyHeads, keyHeadDimension],
                [batchSize, verifyWidth, valueHeads, valueHeadDimension],
                [batchSize, convolutionKernel - 1, channels],
                [batchSize, verifyWidth, valueHeads],
                [batchSize, verifyWidth, valueHeads],
            ],
            outputDTypes: Array(repeating: projected.dtype, count: 6),
            cacheConfiguration: true)

        return Qwen4ExpGatedDeltaPreworkOutput(
            queries: outputs[0],
            keys: outputs[1],
            values: outputs[2],
            convolutionState: outputs[3],
            gate: outputs[4],
            beta: outputs[5])
    }
}

extension Qwen4ExpGatedDeltaPrework {
    private static let fusedStepEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_FUSED_RECURRENCE"] != "0"

    // Decode scheduling inspired by ddalcu/mlx-serve (MIT), decode_k1.metal.
    // Retain AFM's BF16 L2 normalization and its FP32 recurrence.
    private static let stepKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_single_step",
        inputNames: ["projected", "prior", "conv", "a", "b", "a_log", "dt_bias", "state"],
        outputNames: ["result", "next_prior", "next_state"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint head = threadgroup_position_in_grid.y;
            const uint chunk = threadgroup_position_in_grid.x;
            // One SIMD group per state row. Within each 16-row block only
            // the first four groups prepare Q, K, V and the scalar gates.
            const uint row = chunk * 16 + sg;
            threadgroup float shared_qkv[384];
            threadgroup float factors[2];
            float memory[4];
            {
                const uint base = (head * 128 + row) * 128 + lane * 4;
                for (uint i = 0; i < 4; ++i) memory[i] = state[base + i];
            }
            if (sg < 3) {
                const uint start = sg == 2 ? 4096 + 128 * head : sg * 2048 + 128 * (head / 2);
                T act[4];
                T squares = T(0);
                for (uint i = 0; i < 4; ++i) {
                    const uint ch = start + lane * 4 + i;
                    float acc = 0.0f;
                    for (uint tap = 0; tap < 3; ++tap)
                        acc += float(prior[8192 * tap + ch]) * float(conv[ch * 4 + tap]);
                    acc += float(projected[ch]) * float(conv[ch * 4 + 3]);
                    const T x = T(acc);
                    const T t = T(1) / (T(1) + metal::exp(metal::abs(x)));
                    act[i] = x * (x < T(0) ? t : T(1) - t);
                    const T square = act[i] * act[i];
                    squares = square + squares;
                }
                if (sg != 2) {
                    const T inv = metal::precise::rsqrt(simd_sum(squares) + T(1.0e-6f));
                    for (uint i = 0; i < 4; ++i) {
                        const T n = act[i] * inv;
                        act[i] = sg == 0 ? n * T(metal::precise::rsqrt(128.0f)) : n;
                    }
                }
                for (uint i = 0; i < 4; ++i)
                    shared_qkv[sg * 128 + lane * 4 + i] = float(act[i]);
                // Adjacent value heads share Q and K. Give each channel
                // exactly one writer even though every block reads history.
                if (chunk == 0 && (sg == 2 || (head % 2 == 0))) {
                    for (uint i = 0; i < 4; ++i) {
                        const uint ch = start + lane * 4 + i;
                        next_prior[ch] = prior[8192 + ch];
                        next_prior[8192 + ch] = prior[16384 + ch];
                        next_prior[16384 + ch] = projected[ch];
                    }
                }
            }
            if (sg == 3 && lane == 0) {
                const T bv = b[head];
                const T tail = T(1) / (T(1) + metal::exp(metal::abs(bv)));
                factors[1] = float(bv < T(0) ? tail : T(1) - tail);
                const T biased = T(float(a[head]) + float(dt_bias[head]));
                const float ex = metal::precise::exp(float(biased));
                const float one = 1.0f + ex;
                const float sp = one == 1.0f ? ex : (one == metal::numeric_limits<float>::max()
                    ? metal::numeric_limits<float>::max() : ex * (metal::log(one) / (one - 1.0f)));
                factors[0] = float(T(metal::precise::exp(-(metal::precise::exp(float(a_log[head])) * sp))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                float kv = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    memory[i] *= factors[0];
                    kv += memory[i] * shared_qkv[128 + lane * 4 + i];
                }
                const float d = (shared_qkv[256 + row] - simd_sum(kv)) * factors[1];
                float y = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    memory[i] += shared_qkv[128 + lane * 4 + i] * d;
                    y += memory[i] * shared_qkv[lane * 4 + i];
                }
                y = simd_sum(y);
                if (lane == 0) result[head * 128 + row] = T(y);
                const uint base = (head * 128 + row) * 128 + lane * 4;
                for (uint i = 0; i < 4; ++i) next_state[base + i] = memory[i];
            }
        """)

    static func decodeStep(
        projected: MLXArray, prior: MLXArray, convolutionWeight: MLXArray,
        projectedA: MLXArray, projectedB: MLXArray, aLog: MLXArray,
        dtBias: MLXArray, state: MLXArray
    ) -> (output: MLXArray, convolution: MLXArray, state: MLXArray)? {
        guard enabled, fusedStepEnabled, Device.defaultDevice().deviceType == .gpu,
              projected.shape == [1, 1, 8192], prior.shape == [1, 3, 8192],
              convolutionWeight.shape == [8192, 4, 1],
              projectedA.shape == [1, 1, 32], projectedB.shape == projectedA.shape,
              aLog.shape == [32], dtBias.shape == [32],
              state.shape == [1, 32, 128, 128], state.dtype == .float32 else { return nil }
        let inputs = [projected, prior, convolutionWeight, projectedA, projectedB, aLog, dtBias]
        guard inputs.allSatisfy({ $0.dtype == .bfloat16 }) else { return nil }
        let values = stepKernel(
            inputs + [state], template: [("T", DType.bfloat16)],
            grid: (32 * 128, 32, 1), threadGroup: (32 * 16, 1, 1),
            outputShapes: [[1, 1, 32, 128], prior.shape, state.shape],
            outputDTypes: [.bfloat16, .bfloat16, .float32], cacheConfiguration: true)
        return (values[0], values[1], values[2])
    }
}
