// Copyright © 2026 Apple Inc. and the mlx-swift-lm authors.
//
// Decode-width hyper-connection kernels adapted from the Qwen Next equations
// and launch geometry in https://github.com/ddalcu/mlx-serve (MIT licensed).
// The kernels retain the stock graph as a fail-closed fallback.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN
#if canImport(Metal)
import Metal
#endif

struct Qwen4ExpHyperConnectionFusionOutput {
    let mixed: MLXArray
    let injection: MLXArray
    let stream: MLXArray
}

enum Qwen4ExpHyperConnectionFusion {
    private static let maximumRows = 16

    private static let prefillNormalizationEnabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_FUSED_HC_PREFILL_NORM"
        ] != "0"

    /// Avoid materializing sigmoid(up), its elementwise product with every HC
    /// stream, and the HC reduction as three separate graph operations. Live
    /// API/cache qualification and graph-equivalence tests cover the default;
    /// retain `0` only as a diagnostic and recovery escape hatch.
    private static let prefillMixEnabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_FUSED_HC_PREFILL_MIX"
        ] != "0"

    /// Assign four hidden values to each thread for grouped prefill
    /// normalization (640 threads at Qwen Next's hidden size 2,560). This
    /// matches the qualified reference launch geometry; retain `0` as a
    /// diagnostic fallback.
    private static let prefillReferenceNormGeometryEnabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_HC_PREFILL_REFERENCE_NORM_GEOMETRY"
        ] != "0"

    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_FUSED_HYPER_CONNECTION"] != "0"

    static let quantizedInjectionEnabled =
        QwenMTPExecutionProfile.environment["AFM_QWEN_FUSED_QUANTIZED_HC"] == "1"

    /// The compound C++ graph-construction boundary is qualified for decode;
    /// retain `0` as a diagnostic and recovery escape hatch.
    private static let nativeChainEnabled =
        QwenMTPExecutionProfile.environment["AFM_QWEN_HC_NATIVE_CHAIN"] == "1"

    /// Keep pure graph replay separate from the compound native-chain screen
    /// and from the unfused fallback arithmetic.
    static var permitsStrictReadCompilation: Bool { enabled && !nativeChainEnabled }

    private enum ChainExternalInput: Int {
        case input
        case normWeight
        case injectWeight
        case epsilon
        case downWeight
        case downScales
        case downBiases
        case upWeight
        case upScales
        case upBiases
        case pendingOutput
        case pendingWeights
        case injectScales
        case injectBiases
    }

    private struct ChainKey: Hashable {
        let rows: Int
        let hcCount: Int
        let hiddenSize: Int
        let rank: Int
        let bits: Int
        let groupSize: Int
        let dtype: DType
        let epsilon: Float
        let hasInject: Bool
        let hasPending: Bool
        let matchFusedInjection: Bool
        let injectBits: Int
        let injectGroupSize: Int
    }

    private final class ChainPlan: @unchecked Sendable {
        let chain: MLXFast.MetalKernelChain
        let epsilon: MLXArray

        init(chain: MLXFast.MetalKernelChain, epsilon: Float) {
            self.chain = chain
            self.epsilon = MLXArray(epsilon)
        }
    }

    private static let chainPlanLock = NSLock()
    nonisolated(unsafe) private static var chainPlans: [ChainKey: ChainPlan] = [:]

    private static let injectKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_inject",
        inputNames: ["stream", "output", "weights"],
        outputNames: ["next_stream"],
        source: """
            const uint element = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const uint stream_index = element / HIDDEN;
            const uint hidden_index = element - stream_index * HIDDEN;
            const size_t stream_offset = size_t(row) * size_t(HC * HIDDEN) + element;
            const size_t output_offset = size_t(row) * size_t(HIDDEN) + hidden_index;
            const size_t weight_offset = size_t(row) * size_t(HC) + stream_index;
            next_stream[stream_offset] = T(
                float(stream[stream_offset])
                    + float(output[output_offset]) * float(weights[weight_offset]));
        """)

    /// Long-prefill grouped zero-centered RMSNorm. This is intentionally a
    /// normalization-only kernel: the downstream quantized projections remain
    /// on MLX's tiled matrix-multiply path. The decode compound kernels below
    /// are optimized for a handful of rows and are not suitable for prefill.
    /// Launch geometry follows ddalcu/mlx-serve's grouped HC normalization
    /// implementation (MIT licensed).
    private static let prefillNormalizeKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_prefill_normalize",
        inputNames: ["x_in", "norm_weight", "epsilon"],
        outputNames: ["normalized"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint stream = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            threadgroup float sums[THREADS / 32];
            constexpr int elements_per_thread = HIDDEN / THREADS;
            const int stream_base = int(stream) * HIDDEN;
            const device T* input = x_in + size_t(row) * size_t(HC * HIDDEN);
            device T* output = normalized + size_t(row) * size_t(HC * HIDDEN);

            float values[elements_per_thread];
            float sum = 0.0f;
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + THREADS * element;
                const float value = float(input[index]);
                values[element] = value;
                sum += value * value;
            }
            sum = simd_sum(sum);
            if (lane == 0) sums[simd_group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int group = 0; group < THREADS / 32; ++group) total += sums[group];
            const float inverse_rms = precise::rsqrt(
                total / float(HIDDEN) + epsilon);

            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + THREADS * element;
                output[index] = T(values[element] * inverse_rms
                    * (float(norm_weight[index]) + 1.0f));
            }
        """)

    /// Long-prefill layer-boundary fusion. The ordinary graph materializes
    /// `stream + output * weights` and then launches grouped RMSNorm. Folding
    /// the pending write into normalization removes one full-width read/write
    /// of the HC stream without changing the projection or MoE graphs.
    ///
    /// The scheduling idea and two-rounding pending-write contract follow
    /// ddalcu/mlx-serve's `hc_prefill_norm.metal` (MIT licensed). The norm
    /// itself deliberately preserves AFM's qualified single final rounding.
    private static let prefillNormalizePendingKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_prefill_normalize_pending",
        inputNames: [
            "x_in", "norm_weight", "epsilon", "pending_output", "pending_weights",
        ],
        outputNames: ["normalized", "next_stream"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint stream = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            threadgroup float sums[THREADS / 32];
            constexpr int elements_per_thread = HIDDEN / THREADS;
            const int stream_base = int(stream) * HIDDEN;
            const device T* input = x_in + size_t(row) * size_t(HC * HIDDEN);
            const device T* pending = pending_output + size_t(row) * size_t(HIDDEN);
            const float gate = float(
                pending_weights[size_t(row) * size_t(HC) + stream]);
            device T* output = normalized + size_t(row) * size_t(HC * HIDDEN);
            device T* written = next_stream + size_t(row) * size_t(HC * HIDDEN);

            float values[elements_per_thread];
            float sum = 0.0f;
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + THREADS * element;
                const T delta = T(float(pending[index - stream_base]) * gate);
                const T value = T(float(input[index]) + float(delta));
                written[index] = value;
                values[element] = float(value);
                sum += float(value) * float(value);
            }
            sum = simd_sum(sum);
            if (lane == 0) sums[simd_group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int group = 0; group < THREADS / 32; ++group) total += sums[group];
            const float inverse_rms = precise::rsqrt(
                total / float(HIDDEN) + epsilon);

            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + THREADS * element;
                output[index] = T(values[element] * inverse_rms
                    * (float(norm_weight[index]) + 1.0f));
            }
        """)

    /// Long-prefill HC mixer adapted from ddalcu/mlx-serve's
    /// `hc_prefill_mix.metal` (MIT licensed). A BF16 sigmoid lookup table keeps
    /// the same rounded sigmoid values as MLX while one pass performs the
    /// multiply and HC mean, eliminating two full-width intermediates.
    /// Keep the row count as a runtime input, as in the reference, so a new
    /// prompt length does not create another Metal source specialization.
    private static let prefillMixKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_prefill_mix",
        inputNames: ["up", "normalized", "sigmoid_table", "row_count"],
        outputNames: ["mixed"],
        source: """
            const uint index = thread_position_in_grid.x;
            if (index >= uint(row_count * HIDDEN)) return;
            const uint row = index / HIDDEN;
            const uint column = index - row * HIDDEN;
            T value = T(0.0f);
            for (int stream = 0; stream < HC; ++stream) {
                const size_t offset = (size_t(row) * size_t(HC) + stream)
                    * size_t(HIDDEN) + column;
                const T sigmoid_value = sigmoid_table[as_type<ushort>(up[offset])];
                const T product = T(float(sigmoid_value) * float(normalized[offset]));
                value = stream == 0 ? product : T(float(product) + float(value));
            }
            // Match MLX mean: materialize the reciprocal in T before multiply.
            mixed[index] = T(float(value) * float(T(1.0f / float(HC))));
        """)

    // Materialized once on first use. Every UInt16 bit pattern is represented
    // by the corresponding BF16 value before MLX computes the lookup result.
    nonisolated(unsafe) static let sigmoidTableBF16: MLXArray = {
        let values = (0 ..< (1 << 16)).map { index in
            Float(bitPattern: UInt32(index) << 16)
        }
        let table = MLX.sigmoid(MLXArray(values).asType(.bfloat16))
        MLX.eval(table)
        return table
    }()

    private static let compiledNormEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_COMPILED_HC_NORM"] != "0"

    private static let pendingDecodeEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PENDING_HC_NORM"] != "0"

    private static func supportsPendingDecode(
        input: MLXArray, normWeight: MLXArray, output: MLXArray, weights: MLXArray, rows: Int = 1,
        epsilon: Float, compiled: Bool
    ) -> Bool {
        return (1...8).contains(rows) && enabled && pendingDecodeEnabled
            && compiled == CompiledDecodeTrace.isActive
            && (compiled ? compiledNormEnabled : prefillNormalizationEnabled)
            && input.shape == [1, rows, 8192] && output.shape == [1, rows, 2048]
            && weights.shape == [1, rows, 4] && normWeight.shape == [8192]
            && input.dtype == .bfloat16 && output.dtype == input.dtype
            && normWeight.dtype == input.dtype && weights.dtype == input.dtype
            && epsilon == 1e-6 && Device.defaultDevice().deviceType == .gpu
    }

    /// Merge the existing one-rounding stream update into the grouped norm.
    /// The two reads use different reciprocals. Preserve each read's mode
    /// and return the updated residual for the following layer.
    static func normalizePendingDecode(
        input: MLXArray, normWeight: MLXArray, output: MLXArray, weights: MLXArray,
        epsilon: Float, compiled: Bool
    ) -> (normalized: MLXArray, stream: MLXArray)? {
        guard supportsPendingDecode(input: input, normWeight: normWeight, output: output,
                                    weights: weights, epsilon: epsilon, compiled: compiled)
        else { return nil }
        return normalizeQuantizedRows(
            input: input, normWeight: normWeight, hcCount: 4, hiddenSize: 2048,
            epsilon: epsilon, pendingOutput: output, pendingWeights: weights,
            matchFusedInjection: true, compiledMean: compiled)
    }

    /// Only the compiled single-token MLP read uses MLX's printed reciprocal.
    /// The ordinary eager and verification paths keep their own rounding.
    static func normalizeCompiledDecode(
        input: MLXArray, normWeight: MLXArray, epsilon: Float
    ) -> MLXArray? {
        guard compiledNormEnabled, prefillNormalizationEnabled, CompiledDecodeTrace.isActive,
              Device.defaultDevice().deviceType == .gpu,
              input.shape == [1, 1, 8192], input.dtype == .bfloat16,
              normWeight.shape == [8192], normWeight.dtype == input.dtype,
              epsilon == 1e-6 else { return nil }
        return normalizeQuantizedRows(
            input: input, normWeight: normWeight, hcCount: 4, hiddenSize: 2048,
            epsilon: epsilon, compiledMean: true).normalized
    }

    static func normalizeGroupedPrefill(
        input: MLXArray,
        normWeight: MLXArray,
        groupSize: Int,
        epsilon: Float
    ) -> MLXArray? {
        guard prefillNormalizationEnabled,
              Device.defaultDevice().deviceType == .gpu,
              input.ndim >= 2,
              input.dtype == .bfloat16 || input.dtype == .float16,
              normWeight.dtype == input.dtype,
              input.dim(-1).isMultiple(of: groupSize),
              groupSize.isMultiple(of: 256),
              groupSize > 0
        else { return nil }

        let hcCount = input.dim(-1) / groupSize
        let rows = input.size / input.dim(-1)
        // Qwen4-35B eager decode uses a four-stream BF16 reduction. The
        // compiled layer tail rounds differently, so keep its traced graph.
        if rows == 1, groupSize == 2048, hcCount == 4, input.dtype == .bfloat16,
           normWeight.shape == [input.dim(-1)], !CompiledDecodeTrace.isActive {
            return normalizeQuantizedRows(
                input: input, normWeight: normWeight, hcCount: hcCount,
                hiddenSize: groupSize, epsilon: epsilon).normalized
        }
        let threadCount = prefillReferenceNormGeometryEnabled
            ? groupSize / 4 : 256
        guard rows >= 128,
              hcCount > 1, hcCount <= 8,
              threadCount >= 32, threadCount <= 1_024,
              threadCount.isMultiple(of: 32),
              groupSize.isMultiple(of: threadCount),
              normWeight.shape == [input.dim(-1)]
        else { return nil }

        let epsilonArray = MLXArray(epsilon)
        return prefillNormalizeKernel(
            [input, normWeight, epsilonArray],
            template: [
                ("T", input.dtype), ("HC", hcCount), ("HIDDEN", groupSize),
                ("THREADS", threadCount),
            ],
            grid: (threadCount * hcCount, rows, 1),
            threadGroup: (threadCount, 1, 1),
            outputShapes: [[rows, hcCount * groupSize]],
            outputDTypes: [input.dtype],
            cacheConfiguration: true)[0].reshaped(input.shape)
    }

    static func normalizeGroupedPrefillAfterInjection(
        input: MLXArray,
        normWeight: MLXArray,
        output: MLXArray,
        weights: MLXArray,
        groupSize: Int,
        epsilon: Float
    ) -> (normalized: MLXArray, stream: MLXArray)? {
        guard prefillNormalizationEnabled,
              Device.defaultDevice().deviceType == .gpu,
              input.ndim == 3,
              input.dtype == .bfloat16 || input.dtype == .float16,
              normWeight.dtype == input.dtype,
              output.dtype == input.dtype,
              weights.dtype == input.dtype,
              input.dim(-1).isMultiple(of: groupSize),
              groupSize.isMultiple(of: 256),
              groupSize > 0
        else { return nil }

        let hcCount = input.dim(-1) / groupSize
        let rows = input.size / input.dim(-1)
        let threadCount = prefillReferenceNormGeometryEnabled
            ? groupSize / 4 : 256
        // Match the reference's qualified long-prefill envelope. Decode and
        // speculative widths retain their separately qualified kernels.
        guard rows >= 128, rows <= 8_447,
              hcCount > 1, hcCount <= 8,
              threadCount >= 32, threadCount <= 1_024,
              threadCount.isMultiple(of: 32),
              groupSize.isMultiple(of: threadCount),
              normWeight.shape == [input.dim(-1)],
              output.size == rows * groupSize,
              weights.size == rows * hcCount
        else { return nil }

        let epsilonArray = MLXArray(epsilon)
        let result = prefillNormalizePendingKernel(
            [input, normWeight, epsilonArray, output, weights],
            template: [
                ("T", input.dtype), ("HC", hcCount), ("HIDDEN", groupSize),
                ("THREADS", threadCount),
            ],
            grid: (threadCount * hcCount, rows, 1),
            threadGroup: (threadCount, 1, 1),
            outputShapes: [
                [rows, hcCount * groupSize],
                [rows, hcCount * groupSize],
            ],
            outputDTypes: [input.dtype, input.dtype],
            cacheConfiguration: true)
        return (
            result[0].reshaped(input.shape),
            result[1].reshaped(input.shape))
    }

    // Qwen4-35B community checkpoint. Match the per-lane grouping in MLX's
    // affine qmv_fast (down, 16 values) and qmv (inject/up, 8 values).
    // Arithmetic adapted from Apple's MLX quantized.h (MIT, 2023–2024).
    private static let decodeBanks = MLXFast.metalKernel(
        name: "qwen4_decode_banks",
        inputNames: ["x", "dw", "ds", "db", "iw", "isc", "ib", "table"],
        outputNames: ["activated", "gates"],
        source: """
            const uint row = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            const bool inj = row >= 256;
            const uint r = inj ? row - 256 : row;
            const uint width = inj ? 8 : 16;
            const device ushort* bankWords = (const device ushort*)(inj ? iw : dw);
            float result = 0.0f;
            for (uint k = lane * width; k < 8192; k += 32 * width) {
                float sum = 0.0f, dot = 0.0f;
                for (uint j = 0; j < width; j += 4) {
                    const uint p = k + j;
                    const ushort w = bankWords[r * 2048 + p / 4];
                    const float a = float(x[p]), b = float(x[p+1]);
                    const float c = float(x[p+2]), d = float(x[p+3]);
                    sum += x[p] + x[p+1] + x[p+2] + x[p+3];
                    dot += a * (w & 15) + (b / 16.0f) * (w & 240)
                        + (c / 256.0f) * (w & 3840) + (d / 4096.0f) * (w & 61440);
                }
                const uint g = r * 128 + k / 64;
                result += float(inj ? isc[g] : ds[g]) * dot + sum * float(inj ? ib[g] : db[g]);
            }
            result = simd_sum(result);
            if (lane == 0) {
                const T v = T(float(T(result)) * 0.25f);
                const T s = table[as_type<ushort>(v)];
                if (inj) gates[r] = T(2.0f * float(s));
                else activated[r] = T(float(v) * float(s));
            }
        """)

    // One 512-thread group per row. Each lane writes one partial for down
    // and two for injection. Only the first SIMD group folds those partials,
    // in the same order as the original 32-lane QMV. A tree reduction across
    // the whole threadgroup would change the FP32 accumulation order.
    private static let parallelBanks = MLXFast.metalKernel(
        name: "qwen4_parallel_decode_banks",
        inputNames: ["x", "dw", "ds", "db", "iw", "isc", "ib", "table"],
        outputNames: ["activated", "gates"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const bool inj = row >= 256;
            const uint r = inj ? row - 256 : row;
            threadgroup float partials[1024];
            if (inj) {
                \(bankPartials(width: 8, weights: "iw", scales: "isc", biases: "ib"))
            } else {
                \(bankPartials(width: 16, weights: "dw", scales: "ds", biases: "db"))
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= 32) return;
            float result = 0.0f;
            for (uint t = lane; t < (inj ? 1024u : 512u); t += 32) result += partials[t];
            result = simd_sum(result);
            if (lane == 0) {
                const T v = T(float(T(result)) * 0.25f);
                const T s = table[as_type<ushort>(v)];
                if (inj) gates[r] = T(2.0f * float(s));
                else activated[r] = T(float(v) * float(s));
            }
        """)

    // oQ checkpoints use affine8 for the hyper-connections. MLX assigns
    // four values per lane for the narrow injection and eight otherwise.
    // Preserve the original lane-local addition order before simd_sum.
    private static let parallelBanks8 = MLXFast.metalKernel(
        name: "qwen4_parallel_decode_banks8",
        inputNames: ["x", "dw", "ds", "db", "iw", "isc", "ib", "table"],
        outputNames: ["activated", "gates"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const bool inj = row >= 256;
            const uint r = inj ? row - 256 : row;
            threadgroup float partials[2048];
            if (inj) {
                \(bytePartials(width: 4, weights: "iw", scales: "isc", biases: "ib"))
            } else {
                \(bytePartials(width: 8, weights: "dw", scales: "ds", biases: "db"))
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= 32) return;
            float result = 0.0f;
            for (uint t = lane; t < (inj ? 2048u : 1024u); t += 32) result += partials[t];
            result = simd_sum(result);
            if (lane == 0) {
                const T v = T(float(T(result)) * 0.25f);
                const T s = table[as_type<ushort>(v)];
                if (inj) gates[r] = T(2.0f * float(s));
                else activated[r] = T(float(v) * float(s));
            }
        """)

    private static func bytePartials(
        width: Int, weights: String, scales: String, biases: String
    ) -> String {
        """
        const device uchar* bytes = (const device uchar*)\(weights);
        for (uint k = tid * \(width); k < 8192; k += 512 * \(width)) {
            float sum = 0.0f, dot = 0.0f;
            for (uint j = 0; j < \(width); ++j) {
                const float a = float(x[k + j]);
                sum += a;
                dot += a * bytes[r * 8192 + k + j];
            }
            const uint g = r * 128 + k / 64;
            partials[k / \(width)] = float(\(scales)[g]) * dot + sum * float(\(biases)[g]);
        }
        """
    }

    private static let vectorUp8 = MLXFast.metalKernel(
        name: "qwen4_vector_up_mix8",
        inputNames: ["x", "active", "uw", "us", "ub", "table"],
        outputNames: ["mixed"],
        source: """
            const uint col = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint k = lane * 8;
            const device uchar* bytes = (const device uchar*)uw;
            float sum = 0.0f;
            for (uint j = 0; j < 8; ++j) sum += float(active[k + j]);
            T u[4];
            #pragma unroll
            for (uint stream = 0; stream < 4; ++stream) {
                const uint row = stream * 2048 + col;
                float dot = 0.0f;
                for (uint j = 0; j < 8; ++j) {
                    dot += float(active[k + j]) * bytes[row * 256 + k + j];
                }
                const uint g = row * 4 + k / 64;
                u[stream] = T(simd_sum(float(us[g]) * dot + sum * float(ub[g])));
            }
            if (!lane) {
                T total = T(0);
                #pragma unroll
                for (uint stream = 0; stream < 4; ++stream) {
                    const T product = T(float(x[stream * 2048 + col]) * float(table[as_type<ushort>(u[stream])]));
                    total = T(float(total) + float(product));
                }
                mixed[col] = T(float(total) * 0.25f);
            }
        """)

    // Generate both branches with literal widths so Metal can unroll the
    // packed dot products and keep the weights in separate address ranges.
    private static func bankPartials(
        width: Int, weights: String, scales: String, biases: String, threads: Int = 512
    ) -> String {
        """
        const device ushort* bankWords = (const device ushort*)\(weights);
        for (uint k = tid * \(width); k < 8192; k += \(threads) * \(width)) {
            \(bankPartial(width: width, scales: scales, biases: biases, index: "k / \(width)"))
        }
        """
    }

    private static func bankPartial(
        width: Int, scales: String, biases: String, index: String
    ) -> String {
        """
        float sum = 0.0f, dot = 0.0f;
        for (uint j = 0; j < \(width); j += 4) {
            const uint p = k + j;
            const ushort w = bankWords[r * 2048 + p / 4];
            const float a = float(x[p]), b = float(x[p+1]);
            const float c = float(x[p+2]), d = float(x[p+3]);
            sum += x[p] + x[p+1] + x[p+2] + x[p+3];
            dot += a * (w & 15) + (b / 16.0f) * (w & 240)
                + (c / 256.0f) * (w & 3840) + (d / 4096.0f) * (w & 61440);
        }
        const uint g = r * 128 + k / 64;
        partials[\(index)] = float(\(scales)[g]) * dot + sum * float(\(biases)[g]);
        """
    }

    private static let vectorUpEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_VECTOR_HC_UP"] != "0"

    // All four streams use the same eight activations per SIMD lane.
    // Compute the BF16 correction once and finish the four projections
    // before the sigmoid table reads. Keep stream products and sums in BF16.
    private static let vectorUp = MLXFast.metalKernel(
        name: "qwen4_vector_up_mix",
        inputNames: ["x", "active", "uw", "us", "ub", "table"],
        outputNames: ["mixed"],
        source: """
            if (GROUPED) {
                x += thread_position_in_grid.y * 8192;
                active += thread_position_in_grid.y * 256;
                mixed += thread_position_in_grid.y * 2048;
            }
            const uint col = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint k = lane * 8;
            float4 v[2];
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint j = k + 4 * i;
                sum += active[j] + active[j+1] + active[j+2] + active[j+3];
                v[i] = float4(float(active[j]), float(active[j+1]), float(active[j+2]), float(active[j+3]))
                     * float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
            }
            T u[4];
            #pragma unroll
            for (uint stream = 0; stream < 4; ++stream) {
                const uint row = stream * 2048 + col;
                const uint word = uw[row * 32 + lane];
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    const ushort w = ushort(word >> (i * 16));
                    dot += v[i].x * (w & 15) + v[i].y * (w & 240)
                        + v[i].z * (w & 3840) + v[i].w * (w & 61440);
                }
                const uint g = row * 4 + k / 64;
                u[stream] = T(simd_sum(float(us[g]) * dot + sum * float(ub[g])));
            }
            if (!lane) {
                T total = T(0);
                #pragma unroll
                for (uint stream = 0; stream < 4; ++stream) {
                    const T product = T(float(x[stream * 2048 + col]) * float(table[as_type<ushort>(u[stream])]));
                    total = T(float(total) + float(product));
                }
                mixed[col] = T(float(total) * 0.25f);
            }
        """)

    private static let decodeUpMix = MLXFast.metalKernel(
        name: "qwen4_decode_up_mix",
        inputNames: ["x", "active", "uw", "us", "ub", "table"],
        outputNames: ["mixed"],
        source: """
            const uint column = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint k = lane * 8;
            const device ushort* bankWords = (const device ushort*)uw;
            T total = T(0);
            for (uint stream = 0; stream < 4; ++stream) {
                const uint row = stream * 2048 + column;
                float sum = 0.0f, dot = 0.0f;
                for (uint j = 0; j < 8; j += 4) {
                    const uint p = k + j;
                    const ushort w = bankWords[row * 64 + p / 4];
                    const float a = float(active[p]), b = float(active[p+1]);
                    const float c = float(active[p+2]), d = float(active[p+3]);
                    sum += active[p] + active[p+1] + active[p+2] + active[p+3];
                    dot += a * (w & 15) + (b / 16.0f) * (w & 240)
                        + (c / 256.0f) * (w & 3840) + (d / 4096.0f) * (w & 61440);
                }
                const uint g = row * 4 + k / 64;
                const T up = T(simd_sum(float(us[g]) * dot + sum * float(ub[g])));
                if (lane == 0) {
                    const T product = T(float(x[row]) * float(table[as_type<ushort>(up)]));
                    total = T(float(total) + float(product));
                }
            }
            if (lane == 0) mixed[column] = T(float(total) * 0.25f);
        """)

    private static let parallelBanksEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_PARALLEL_HC"] != "0"
    private static let decodeProjectionEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_HC_DECODE"] != "0"

    // Only the community four-stream, rank-256 affine layout is qualified.
    // Use the original packed tensors and keep the two QMV lane widths distinct.
    // The BF16 sums must round before accumulating into float, as in MLX.
    private static func decodeWeights(
        _ x: MLXArray, down: Linear, up: Linear, inject: Linear?, rows: Int = 1
    ) -> (QuantizedLinear, QuantizedLinear, QuantizedLinear)? {
        guard enabled, prefillMixEnabled, decodeProjectionEnabled,
              x.ndim == 3, x.dim(1) == rows, x.dim(0) == 1, x.dim(2) == 8192,
              x.dtype == .bfloat16,
              Device.defaultDevice().deviceType == .gpu,
              let d = down as? QuantizedLinear, let u = up as? QuantizedLinear,
              let i = inject as? QuantizedLinear, d.shape == (256, 8192),
              u.shape == (8192, 256), i.shape == (4, 8192)
        else { return nil }
        guard d.bits == 4 || d.bits == 8 else { return nil }
        for layer in [d, u, i] {
            guard type(of: layer) == QuantizedLinear.self, layer.mode == .affine,
                  layer.bits == d.bits, layer.groupSize == 64, layer.bias == nil,
                  layer.weight.dtype == .uint32, layer.scales.dtype == .bfloat16,
                  layer.biases?.dtype == .bfloat16,
                  layer.weight.shape == [layer.shape.0, layer.shape.1 / (32 / d.bits)],
                  layer.scales.shape == [layer.shape.0, layer.shape.1 / 64],
                  layer.biases?.shape == layer.scales.shape
            else { return nil }
        }
        return (d, u, i)
    }

    static func decodeProjections(
        _ x: MLXArray, down: Linear, up: Linear, inject: Linear?,
        parallelForTesting: Bool? = nil, vectorUpForTesting: Bool? = nil
    ) -> (MLXArray, MLXArray)? {
        guard let (d, u, i) = decodeWeights(x, down: down, up: up, inject: inject) else { return nil }
        let parallel = parallelForTesting ?? parallelBanksEnabled
        let useVector = vectorUpForTesting ?? vectorUpEnabled
        let byteWeights = d.bits == 8
        guard d.bits == 4 || (byteWeights && parallel && useVector) else { return nil }
        let banks = (byteWeights ? parallelBanks8 : (parallel ? parallelBanks : decodeBanks))(
            [x, d.weight, d.scales, d.biases!, i.weight, i.scales, i.biases!, sigmoidTableBF16],
            template: [("T", x.dtype)],
            grid: (260 * (parallel ? 512 : 32), 1, 1), threadGroup: (parallel ? 512 : 64, 1, 1),
            outputShapes: [[1, 1, 256], [1, 1, 4]],
            outputDTypes: [x.dtype, x.dtype], cacheConfiguration: true)
        let mixed = (byteWeights ? vectorUp8 : (useVector ? vectorUp : decodeUpMix))(
            [x, banks[0], u.weight, u.scales, u.biases!, sigmoidTableBF16],
            template: [("T", x.dtype), ("GROUPED", false)], grid: (2048 * 32, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, 2048]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
        return (mixed, banks[1])
    }

    private static let pendingBanksEnabled: Bool = {
        if let override = ProcessInfo.processInfo.environment["AFM_QWEN4_PENDING_BANKS"] {
            return override == "1"
        }
        #if canImport(Metal)
        return MTLCreateSystemDefaultDevice()?.name == "Apple M3 Ultra"
        #else
        return false
        #endif
    }()

    // The 64 down groups each compute four rows. Four more groups compute
    // the injection gates. Each group reconstructs the same normalized
    // vector in local memory, avoiding a separate RMS dispatch. The first
    // 32 groups also save one SIMD group's slice each for the next read.
    private static let pendingBanks = MLXFast.metalKernel(
        name: "qwen4_pending_banks",
        inputNames: ["x_in", "norm_weight", "epsilon", "pending_output", "pending_weights",
                     "dw", "ds", "db", "iw", "isc", "ib", "table"],
        outputNames: ["normalized", "next_stream", "activated", "gates"],
        source: """
            if (GROUPED) {
                const uint batch = thread_position_in_grid.y;
                x_in += batch * 8192;
                pending_output += batch * 2048;
                pending_weights += batch * 4;
                normalized += batch * 8192;
                next_stream += batch * 8192;
                activated += batch * 256;
                gates += batch * 4;
            }
            const uint block = threadgroup_position_in_grid.x;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = tid / 32;
            const uint stream = tid / 256;
            const uint base = stream * 2048 + (tid % 256) * 4;
            threadgroup float squares[64];
            threadgroup T x[8192];
            {
                #pragma clang fp contract(off)
                T gamma[8], raw[8];
                const float gate = float(pending_weights[stream]);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint c = 0; c < 4; ++c) {
                        const uint t = base + j * 1024 + c;
                        const T v = T(float(x_in[t]) + float(pending_output[t % 2048]) * gate);
                        raw[j * 4 + c] = v;
                        gamma[j * 4 + c] = T(float(norm_weight[t]) + 1.0f);
                        sum = float(v) * float(v) + sum;
                    }
                    sum = simd_sum(sum);
                    if (lane == 0) squares[sg * 2 + j] = sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Recover the 16 partials per stream in the original order.
                const uint src = (lane & 7) * 2 + (lane >> 3);
                const float sq = lane < 16 ? squares[stream * 16 + src] : 0.0f;
                const float reciprocal = COMPILED_MEAN ? 0.0004882812f : 1.0f / 2048.0f;
                const float rms = precise::rsqrt(simd_sum(sq) * reciprocal + epsilon);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (uint c = 0; c < 4; ++c) {
                        const uint t = base + j * 1024 + c;
                        const T v = raw[j * 4 + c];
                        const T y = T((float(v) * rms) * float(gamma[j * 4 + c]));
                        x[t] = y;
                        if (block == sg) {
                            next_stream[t] = v;
                            normalized[t] = y;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool inj = block >= 64;
            threadgroup float partials[2048];
            if (inj) {
                const uint r = block - 64;
                \(bankPartials(width: 8, weights: "iw", scales: "isc", biases: "ib", threads: 1024))
            } else {
                const device ushort* bankWords = (const device ushort*)dw;
                for (uint z = tid; z < 2048; z += 1024) {
                    const uint k = (z % 512) * 16;
                    const uint r = block * 4 + z / 512;
                    \(bankPartial(width: 16, scales: "ds", biases: "db", index: "z"))
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= (inj ? 1u : 4u)) return;
            float result = 0.0f;
            for (uint t = lane; t < (inj ? 1024u : 512u); t += 32) {
                result += partials[sg * 512 + t];
            }
            result = simd_sum(result);
            if (lane == 0) {
                const T v = T(float(T(result)) * 0.25f);
                const T s = table[as_type<ushort>(v)];
                if (inj) gates[block - 64] = T(2.0f * float(s));
                else activated[block * 4 + sg] = T(float(v) * float(s));
            }
        """)

    static func mixPendingDecode(
        input: MLXArray, normWeight: MLXArray, output: MLXArray, weights: MLXArray,
        epsilon: Float, compiled: Bool, down: Linear, up: Linear, inject: Linear?,
        enabledForTesting: Bool? = nil, rows: Int = 1
    ) -> Qwen4ExpHyperConnectionFusionOutput? {
        guard enabledForTesting ?? pendingBanksEnabled, parallelBanksEnabled, vectorUpEnabled,
              supportsPendingDecode(input: input, normWeight: normWeight, output: output,
                                    weights: weights, rows: rows, epsilon: epsilon, compiled: compiled),
              let (d, u, i) = decodeWeights(input, down: down, up: up, inject: inject, rows: rows), d.bits == 4
        else { return nil }
        let banks = pendingBanks(
            [input, normWeight, MLXArray(epsilon), output, weights, d.weight, d.scales,
             d.biases!, i.weight, i.scales, i.biases!, sigmoidTableBF16],
            template: [("T", input.dtype), ("COMPILED_MEAN", compiled), ("GROUPED", rows > 1)],
            grid: (68 * 1024, rows, 1), threadGroup: (1024, 1, 1),
            outputShapes: [input.shape, input.shape, [1, rows, 256], [1, rows, 4]],
            outputDTypes: Array(repeating: input.dtype, count: 4), cacheConfiguration: true)
        let mixed = vectorUp(
            [banks[0], banks[2], u.weight, u.scales, u.biases!, sigmoidTableBF16],
            template: [("T", input.dtype), ("GROUPED", rows > 1)], grid: (2048 * 32, rows, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, rows, 2048]], outputDTypes: [input.dtype], cacheConfiguration: true)[0]
        return Qwen4ExpHyperConnectionFusionOutput(mixed: mixed, injection: banks[3], stream: banks[1])
    }


    static func mixGroupedPrefill(
        up: MLXArray,
        normalized: MLXArray,
        groupSize: Int,
        forceEnabledForTesting: Bool = false
    ) -> MLXArray? {
        guard (prefillMixEnabled || forceEnabledForTesting),
              Device.defaultDevice().deviceType == .gpu,
              up.ndim >= 2,
              up.dtype == .bfloat16,
              normalized.dtype == up.dtype,
              normalized.shape == up.shape,
              up.dim(-1).isMultiple(of: groupSize),
              groupSize.isMultiple(of: 256),
              groupSize > 0
        else { return nil }

        let hcCount = up.dim(-1) / groupSize
        let rows = up.size / up.dim(-1)
        // The four-stream Qwen4-35B decode shape can reuse the BF16 lookup
        // and reduction. Keep short verification blocks on native MLX.
        let singleton = rows == 1 && groupSize == 2048 && hcCount == 4
        guard (rows >= 128 || singleton), rows <= 8_447,
              hcCount > 1, hcCount <= 8
        else { return nil }

        let mixed = prefillMixKernel(
            [up, normalized, sigmoidTableBF16, MLXArray(Int32(rows))],
            template: [
                ("T", up.dtype), ("HC", hcCount), ("HIDDEN", groupSize),
            ],
            grid: (rows * groupSize, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, groupSize]],
            outputDTypes: [up.dtype],
            cacheConfiguration: true)[0]
        return mixed.reshaped(Array(up.shape.dropLast()) + [groupSize])
    }

    private static let normalizeKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_normalize_inject",
        inputNames: ["x_in", "norm_weight", "inject_weight", "epsilon", "inject_scales", "inject_biases"],
        outputNames: ["normalized", "inject_partials"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint stream = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            threadgroup float sums[8];
            threadgroup float inject_sums[8 * HC];
            constexpr int elements_per_thread = HIDDEN / 256;
            const int stream_base = int(stream) * HIDDEN;
            const device T* input = x_in + size_t(row) * size_t(HC * HIDDEN);
            device T* output = normalized + size_t(row) * size_t(HC * HIDDEN);
            device float* partials = inject_partials
                + size_t(row) * size_t(HC * HC);

            float values[elements_per_thread];
            float sum = 0.0f;
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + 256 * element;
                const float value = float(input[index]);
                values[element] = value;
                sum += value * value;
            }
            sum = simd_sum(sum);
            if (lane == 0) sums[simd_group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int group = 0; group < 8; ++group) total += sums[group];
            const float inverse_rms = precise::rsqrt(
                total / float(HIDDEN) + epsilon);

            float inject[HC];
            if (HAS_INJECT) {
                for (int column = 0; column < HC; ++column) inject[column] = 0.0f;
            }
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + 256 * element;
                // Preserve the stock zero-centered norm's two BF16 rounding sites.
                const T normed = T(values[element] * inverse_rms);
                // Match the generic grouped norm used by native quantized HC:
                // round gamma in T, normalize in FP32, then cast once.
                const T weighted = QUANTIZED_INJECT
                    ? T(values[element] * inverse_rms
                        * float(T(float(norm_weight[index]) + 1.0f)))
                    : T(float(normed) * (float(norm_weight[index]) + 1.0f));
                output[index] = weighted;
                if (HAS_INJECT) {
                    for (int column = 0; column < HC; ++column) {
                        float weight;
                        if (QUANTIZED_INJECT) {
                            constexpr int values_per_word = 32 / INJECT_BITS;
                            const int packed_index = column * (HC * HIDDEN / values_per_word)
                                + index / values_per_word;
                            const uint word = uint(inject_weight[packed_index]);
                            const uint q = (word >> ((index % values_per_word) * INJECT_BITS))
                                & ((1u << INJECT_BITS) - 1u);
                            const int group = column * (HC * HIDDEN / INJECT_GROUP_SIZE)
                                + index / INJECT_GROUP_SIZE;
                            weight = float(q) * float(inject_scales[group])
                                + float(inject_biases[group]);
                        } else {
                            weight = float(inject_weight[column * (HC * HIDDEN) + index]);
                        }
                        inject[column] += float(weighted) * weight;
                    }
                }
            }
            if (HAS_INJECT) {
                for (int column = 0; column < HC; ++column) {
                    const float value = simd_sum(inject[column]);
                    if (lane == 0) inject_sums[simd_group * HC + column] = value;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < uint(HC)) {
                    float value = 0.0f;
                    for (int group = 0; group < 8; ++group) {
                        value += inject_sums[group * HC + tid];
                    }
                    partials[stream * HC + tid] = value;
                }
            }
        """)

    private static let normalizePendingKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_normalize_pending_inject",
        inputNames: [
            "x_in", "norm_weight", "inject_weight", "epsilon",
            "pending_output", "pending_weights",
            "inject_scales", "inject_biases",
        ],
        outputNames: ["normalized", "inject_partials", "next_stream"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint stream = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            threadgroup float sums[8];
            threadgroup float inject_sums[8 * HC];
            constexpr int elements_per_thread = HIDDEN / 256;
            const int stream_base = int(stream) * HIDDEN;
            const device T* input = x_in + size_t(row) * size_t(HC * HIDDEN);
            device T* output = normalized + size_t(row) * size_t(HC * HIDDEN);
            device T* written = next_stream + size_t(row) * size_t(HC * HIDDEN);
            device float* partials = inject_partials
                + size_t(row) * size_t(HC * HC);
            const device T* pending = pending_output + size_t(row) * size_t(HIDDEN);
            const float gate = float(pending_weights[size_t(row) * size_t(HC) + stream]);

            float values[elements_per_thread];
            float sum = 0.0f;
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + 256 * element;
                // The ordinary pending path retains stock two-rounding
                // semantics. A verifier replacing injectKernel must instead
                // match that kernel's single final rounding exactly.
                const T value = MATCH_FUSED_INJECTION
                    ? T(float(input[index]) + float(pending[index - stream_base]) * gate)
                    : T(float(input[index]) + float(T(float(pending[index - stream_base]) * gate)));
                written[index] = value;
                values[element] = float(value);
                sum += float(value) * float(value);
            }
            sum = simd_sum(sum);
            if (lane == 0) sums[simd_group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int group = 0; group < 8; ++group) total += sums[group];
            const float inverse_rms = precise::rsqrt(
                total / float(HIDDEN) + epsilon);

            float inject[HC];
            if (HAS_INJECT) {
                for (int column = 0; column < HC; ++column) inject[column] = 0.0f;
            }
            for (int element = 0; element < elements_per_thread; ++element) {
                const int index = stream_base + int(tid) + 256 * element;
                const T normed = T(values[element] * inverse_rms);
                // Match the generic grouped norm used by native quantized HC:
                // round gamma in T, normalize in FP32, then cast once.
                const T weighted = QUANTIZED_INJECT
                    ? T(values[element] * inverse_rms
                        * float(T(float(norm_weight[index]) + 1.0f)))
                    : T(float(normed) * (float(norm_weight[index]) + 1.0f));
                output[index] = weighted;
                if (HAS_INJECT) {
                    for (int column = 0; column < HC; ++column) {
                        float weight;
                        if (QUANTIZED_INJECT) {
                            constexpr int values_per_word = 32 / INJECT_BITS;
                            const int packed_index = column * (HC * HIDDEN / values_per_word)
                                + index / values_per_word;
                            const uint word = uint(inject_weight[packed_index]);
                            const uint q = (word >> ((index % values_per_word) * INJECT_BITS))
                                & ((1u << INJECT_BITS) - 1u);
                            const int group = column * (HC * HIDDEN / INJECT_GROUP_SIZE)
                                + index / INJECT_GROUP_SIZE;
                            weight = float(q) * float(inject_scales[group])
                                + float(inject_biases[group]);
                        } else {
                            weight = float(inject_weight[column * (HC * HIDDEN) + index]);
                        }
                        inject[column] += float(weighted) * weight;
                    }
                }
            }
            if (HAS_INJECT) {
                for (int column = 0; column < HC; ++column) {
                    const float value = simd_sum(inject[column]);
                    if (lane == 0) inject_sums[simd_group * HC + column] = value;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < uint(HC)) {
                    float value = 0.0f;
                    for (int group = 0; group < 8; ++group) {
                        value += inject_sums[group * HC + tid];
                    }
                    partials[stream * HC + tid] = value;
                }
            }
        """)

    private static let downKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_down",
        inputNames: [
            "normalized", "down_weight", "down_scales", "down_biases",
            "inject_partials",
        ],
        outputNames: ["activation", "injection"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint output_row = threadgroup_position_in_grid.y;
            const uint row = threadgroup_position_in_grid.z;
            threadgroup float partial[8];
            constexpr int input_size = HC * HIDDEN;
            constexpr int values_per_word = 32 / BITS;
            constexpr int packed_input = input_size / values_per_word;
            constexpr int groups_per_row = input_size / GROUP_SIZE;
            constexpr int slice = packed_input / 8;
            constexpr int iterations = slice / 32;
            const device T* input = normalized + size_t(row) * size_t(input_size);
            const device float* inject = inject_partials
                + size_t(row) * size_t(HC * HC);
            device T* active = activation + size_t(row) * size_t(RANK);
            device T* gates = injection + size_t(row) * size_t(HC);
            const uint mask = (1u << BITS) - 1u;

            if (output_row < uint(RANK)) {
                const size_t weight_base = size_t(output_row) * size_t(packed_input);
                const size_t group_base = size_t(output_row) * size_t(groups_per_row);
                const int packed_start = int(simd_group) * slice + int(lane);
                float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    const int packed_index = packed_start + 32 * iteration;
                    const uint word = down_weight[weight_base + size_t(packed_index)];
                    const int input_base = packed_index * values_per_word;
                    const int group = input_base / GROUP_SIZE;
                    const float scale = float(down_scales[group_base + size_t(group)]);
                    const float bias = float(down_biases[group_base + size_t(group)]);
                    for (int offset = 0; offset < values_per_word; offset += 4) {
                        const uint packed = word >> (offset * BITS);
                        for (int component = 0; component < 4; ++component) {
                            const float weight = float(
                                (packed >> (component * BITS)) & mask) * scale + bias;
                            accumulators[component] += float(
                                input[input_base + offset + component]) * weight;
                        }
                    }
                }
                const float subtotal = simd_sum(
                    (accumulators[0] + accumulators[1])
                        + (accumulators[2] + accumulators[3]));
                if (lane == 0) partial[simd_group] = subtotal;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float total = 0.0f;
                    for (int group = 0; group < 8; ++group) total += partial[group];
                    const T divided = T(float(T(total)) / float(HC));
                    const T sigmoid_value = T(1.0f / (1.0f + exp(-float(divided))));
                    active[output_row] = divided * sigmoid_value;
                }
            } else if (HAS_INJECT && tid == 0) {
                const int column = int(output_row) - RANK;
                float total = 0.0f;
                for (int stream = 0; stream < HC; ++stream) {
                    total += inject[stream * HC + column];
                }
                const T divided = T(float(T(total)) / float(HC));
                gates[column] = T(2.0f) / (T(1.0f) + exp(-divided));
            }
        """)

    private static let upKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_up_mix",
        inputNames: [
            "normalized", "activation", "up_weight", "up_scales", "up_biases",
        ],
        outputNames: ["mixed"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint column = thread_position_in_grid.y;
            const uint batch_row = thread_position_in_grid.z;
            constexpr int values_per_word = 32 / BITS;
            constexpr int packed_rank = RANK / values_per_word;
            constexpr int groups_per_row = RANK / GROUP_SIZE;
            constexpr int iterations = (packed_rank + 31) / 32;
            const device T* normalized_row = normalized
                + size_t(batch_row) * size_t(HC * HIDDEN);
            const device T* active = activation + size_t(batch_row) * size_t(RANK);
            device T* output = mixed + size_t(batch_row) * size_t(HIDDEN);
            const uint mask = (1u << BITS) - 1u;
            float stream_sum = 0.0f;

            for (int stream = 0; stream < HC; ++stream) {
                const size_t weight_row = size_t(stream * HIDDEN + int(column));
                const size_t weight_base = weight_row * size_t(packed_rank);
                const size_t group_base = weight_row * size_t(groups_per_row);
                float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    const int packed_index = int(lane) + 32 * iteration;
                    if (packed_index < packed_rank) {
                        const uint word = up_weight[weight_base + size_t(packed_index)];
                        const int input_base = packed_index * values_per_word;
                        const int group = input_base / GROUP_SIZE;
                        const float scale = float(up_scales[group_base + size_t(group)]);
                        const float bias = float(up_biases[group_base + size_t(group)]);
                        for (int offset = 0; offset < values_per_word; offset += 4) {
                            const uint packed = word >> (offset * BITS);
                            for (int component = 0; component < 4; ++component) {
                                const float weight = float(
                                    (packed >> (component * BITS)) & mask) * scale + bias;
                                accumulators[component] += float(
                                    active[input_base + offset + component]) * weight;
                            }
                        }
                    }
                }
                const float total = simd_sum(
                    (accumulators[0] + accumulators[1])
                        + (accumulators[2] + accumulators[3]));
                const T rounded = T(total);
                const T gate = T(1.0f / (1.0f + exp(-float(rounded))));
                stream_sum += float(T(float(gate) * float(
                    normalized_row[stream * HIDDEN + int(column)])));
            }
            if (lane == 0) {
                output[column] = T(float(T(stream_sum)) / float(HC));
            }
        """)

    private static func chainPlan(for key: ChainKey) -> ChainPlan {
        chainPlanLock.withLock {
            if let plan = chainPlans[key] {
                return plan
            }

            let normalizedKernel = key.hasPending
                ? normalizePendingKernel : normalizeKernel
            let normalizedConfiguration = normalizedKernel.prepare(
                template: [
                    ("T", key.dtype), ("HC", key.hcCount),
                    ("HIDDEN", key.hiddenSize),
                    ("HAS_INJECT", key.hasInject),
                    ("MATCH_FUSED_INJECTION", key.matchFusedInjection),
                    ("QUANTIZED_INJECT", key.injectBits > 0),
                    ("INJECT_BITS", max(1, key.injectBits)),
                    ("INJECT_GROUP_SIZE", max(1, key.injectGroupSize)),
                ],
                grid: (256 * key.hcCount, key.rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: key.hasPending
                    ? [
                        [key.rows, key.hcCount * key.hiddenSize],
                        [key.rows, key.hcCount * key.hcCount],
                        [key.rows, key.hcCount * key.hiddenSize],
                    ]
                    : [
                        [key.rows, key.hcCount * key.hiddenSize],
                        [key.rows, key.hcCount * key.hcCount],
                    ],
                outputDTypes: key.hasPending
                    ? [key.dtype, .float32, key.dtype]
                    : [key.dtype, .float32])
            let downConfiguration = downKernel.prepare(
                template: [
                    ("T", key.dtype), ("HC", key.hcCount),
                    ("HIDDEN", key.hiddenSize), ("RANK", key.rank),
                    ("BITS", key.bits), ("GROUP_SIZE", key.groupSize),
                    ("HAS_INJECT", key.hasInject),
                ],
                grid: (
                    256,
                    key.rank + (key.hasInject ? key.hcCount : 0),
                    key.rows),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [key.rows, key.rank], [key.rows, key.hcCount],
                ],
                outputDTypes: [key.dtype, key.dtype])
            let upConfiguration = upKernel.prepare(
                template: [
                    ("T", key.dtype), ("HC", key.hcCount),
                    ("HIDDEN", key.hiddenSize), ("RANK", key.rank),
                    ("BITS", key.bits), ("GROUP_SIZE", key.groupSize),
                ],
                grid: (32, key.hiddenSize, key.rows),
                threadGroup: (32, 8, 1),
                outputShapes: [[key.rows, key.hiddenSize]],
                outputDTypes: [key.dtype])

            var normalizedInputs: [MLXFast.MetalKernelChain.Input] = [
                .external(ChainExternalInput.input.rawValue),
                .external(ChainExternalInput.normWeight.rawValue),
                .external(ChainExternalInput.injectWeight.rawValue),
                .external(ChainExternalInput.epsilon.rawValue),
            ]
            if key.hasPending {
                normalizedInputs.append(contentsOf: [
                    .external(ChainExternalInput.pendingOutput.rawValue),
                    .external(ChainExternalInput.pendingWeights.rawValue),
                ])
            }
            normalizedInputs.append(contentsOf: [
                .external(ChainExternalInput.injectScales.rawValue),
                .external(ChainExternalInput.injectBiases.rawValue),
            ])
            let stages = [
                MLXFast.MetalKernelChain.Stage(
                    kernel: normalizedKernel,
                    configuration: normalizedConfiguration,
                    inputs: normalizedInputs),
                MLXFast.MetalKernelChain.Stage(
                    kernel: downKernel,
                    configuration: downConfiguration,
                    inputs: [
                        .stageOutput(stage: 0, output: 0),
                        .external(ChainExternalInput.downWeight.rawValue),
                        .external(ChainExternalInput.downScales.rawValue),
                        .external(ChainExternalInput.downBiases.rawValue),
                        .stageOutput(stage: 0, output: 1),
                    ]),
                MLXFast.MetalKernelChain.Stage(
                    kernel: upKernel,
                    configuration: upConfiguration,
                    inputs: [
                        .stageOutput(stage: 0, output: 0),
                        .stageOutput(stage: 1, output: 0),
                        .external(ChainExternalInput.upWeight.rawValue),
                        .external(ChainExternalInput.upScales.rawValue),
                        .external(ChainExternalInput.upBiases.rawValue),
                    ]),
            ]
            var outputs = [
                MLXFast.MetalKernelChain.Output(stage: 2, output: 0),
                MLXFast.MetalKernelChain.Output(stage: 1, output: 1),
            ]
            if key.hasPending {
                outputs.append(MLXFast.MetalKernelChain.Output(stage: 0, output: 2))
            }
            let plan = ChainPlan(
                chain: MLXFast.MetalKernelChain(stages: stages, outputs: outputs),
                epsilon: key.epsilon)
            chainPlans[key] = plan
            return plan
        }
    }

    // Follow MLX's FP32 row-reduction geometry and rounding for the native
    // grouped norm. Four adjacent reads per thread, then two SIMD reductions.
    private static let nativeQuantizedNormalizeKernel = MLXFast.metalKernel(
        name: "qwen4_exp_hc_native_quantized_normalize",
        inputNames: ["x_in", "norm_weight", "epsilon", "pending_output", "pending_weights"],
        outputNames: ["normalized", "next_stream"],
        source: """
            #pragma clang fp contract(off)
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd_group = simdgroup_index_in_threadgroup;
            const uint stream = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            constexpr int blocks = (HIDDEN + THREADS * 4 - 1) / (THREADS * 4);
            threadgroup float partials[32];
            const size_t row_base = size_t(row) * size_t(HC * HIDDEN);
            const int stream_base = int(stream) * HIDDEN;
            float values[blocks * 4];
            float total = 0.0f;
            for (int block = 0; block < blocks; ++block) {
                for (int component = 0; component < 4; ++component) {
                    const int index = int(tid) * 4 + block * THREADS * 4 + component;
                    float value = 0.0f;
                    if (index < HIDDEN) {
                        const size_t offset = row_base + stream_base + index;
                        T stored = x_in[offset];
                        if (HAS_PENDING) {
                            const float delta = float(pending_output[size_t(row) * HIDDEN + index])
                                * float(pending_weights[size_t(row) * HC + stream]);
                            stored = MATCH_FUSED_INJECTION
                                ? T(float(stored) + delta)
                                : T(float(stored) + float(T(delta)));
                            next_stream[offset] = stored;
                        }
                        value = float(stored);
                    }
                    values[block * 4 + component] = value;
                    const float squared = value * value;
                    total = squared + total;
                }
            }
            total = simd_sum(total);
            if (lane == 0) partials[simd_group] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float group_total = tid < uint(THREADS / 32) ? partials[tid] : 0.0f;
            const float reduced = simd_sum(group_total);
            if (tid == 0) partials[0] = reduced;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // MLX backend/common/compiled.h prints float constants with
            // digits10 + 1 significant digits. Its traced 1/2048 literal is
            // 0.0004882812. Eager mean uses the exact reciprocal instead.
            // Keep the multiply separate from the epsilon add (no FMA).
            const float reciprocal = COMPILED_MEAN ? 0.0004882812f : 1.0f / float(HIDDEN);
            const float average = partials[0] * reciprocal;
            const float inverse_rms = precise::rsqrt(average + epsilon);
            for (int block = 0; block < blocks; ++block) {
                for (int component = 0; component < 4; ++component) {
                    const int index = int(tid) * 4 + block * THREADS * 4 + component;
                    if (index < HIDDEN) {
                        const int column = stream_base + index;
                        const float normed = values[block * 4 + component] * inverse_rms;
                        const float gamma = float(T(float(norm_weight[column]) + 1.0f));
                        normalized[row_base + column] = T(normed * gamma);
                    }
                }
            }
        """)

    /// Quantized HC grouped normalization, kept separate so exact native
    /// normalization parity can be tested before projection/gate rounding.
    static func normalizeQuantizedRows(
        input: MLXArray, normWeight: MLXArray, hcCount: Int, hiddenSize: Int,
        epsilon: Float, pendingOutput: MLXArray? = nil,
        pendingWeights: MLXArray? = nil, matchFusedInjection: Bool = false,
        compiledMean: Bool = false
    ) -> (normalized: MLXArray, stream: MLXArray) {
        let rows = input.size / (hcCount * hiddenSize)
        let hasPending = pendingOutput != nil && pendingWeights != nil
        let threads = hiddenSize <= 512 ? 32 : hiddenSize <= 1024 ? 128
            : min(1024, ((hiddenSize + 127) / 128) * 32)
        let result = nativeQuantizedNormalizeKernel(
            [input, normWeight, MLXArray(epsilon), pendingOutput ?? input, pendingWeights ?? normWeight],
            template: [
                ("T", input.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
                ("THREADS", threads), ("HAS_PENDING", hasPending),
                ("MATCH_FUSED_INJECTION", matchFusedInjection), ("COMPILED_MEAN", compiledMean),
            ],
            grid: (threads * hcCount, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, hcCount * hiddenSize], [rows, hcCount * hiddenSize]],
            outputDTypes: [input.dtype, input.dtype], cacheConfiguration: true)
        return (result[0].reshaped(input.shape),
                (hasPending ? result[1] : input).reshaped(input.shape))
    }

    static func call(
        input: MLXArray,
        normWeight: MLXArray,
        down: Linear,
        up: Linear,
        inject: Linear?,
        hcCount: Int,
        hiddenSize: Int,
        epsilon: Float,
        pendingOutput: MLXArray? = nil,
        pendingWeights: MLXArray? = nil,
        matchFusedInjection: Bool = false,
        allowExtendedRows: Bool = false,
        allowQuantizedInjectionForTesting: Bool = false,
        verificationPolicy: MTPVerificationPolicy? = .strictSingletonEquivalent
    ) -> Qwen4ExpHyperConnectionFusionOutput? {
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              input.ndim >= 2,
              input.dtype == .bfloat16 || input.dtype == .float16,
              input.dim(-1) == hcCount * hiddenSize,
              hiddenSize.isMultiple(of: 256),
              hcCount > 0, hcCount <= 8,
              let quantizedDown = down as? QuantizedLinear,
              let quantizedUp = up as? QuantizedLinear,
              quantizedDown.mode == .affine,
              quantizedUp.mode == .affine,
              quantizedDown.bits == quantizedUp.bits,
              quantizedDown.groupSize == quantizedUp.groupSize,
              [2, 4, 8].contains(quantizedDown.bits),
              quantizedDown.biases != nil,
              quantizedUp.biases != nil,
              normWeight.dtype == input.dtype
        else { return nil }

        // Some native checkpoints quantize this small projection as well as
        // down/up. The experimental fused path reads its original affine
        // representation without expanding or requantizing model weights.
        let quantizedInject = inject as? QuantizedLinear
        // The quantized injection fusion changes projection reductions and
        // regresses native Qwen Next tool decisions. Preserve the existing
        // fallback, including the established residual-injection kernel.
        // Keep the experimental path explicitly opt-in for numerical work.
        if quantizedInject != nil, !allowQuantizedInjectionForTesting,
           !quantizedInjectionEnabled {
            return nil
        }
        let injectBits = quantizedInject?.bits ?? 0
        let injectGroupSize = quantizedInject?.groupSize ?? 0
        let injectWeight: MLXArray
        if let inject {
            guard inject.bias == nil else { return nil }
            if let quantizedInject {
                // The down kernel covers eight SIMD groups in 32-word steps.
                // Do not newly enable its truncated-tail geometry merely
                // because the injection representation is now supported.
                let packedDownColumns = hcCount * hiddenSize / (32 / quantizedDown.bits)
                guard quantizedInject.mode == .affine,
                      packedDownColumns.isMultiple(of: 256),
                      [2, 4, 8].contains(injectBits), injectGroupSize > 0,
                      (hcCount * hiddenSize).isMultiple(of: injectGroupSize),
                      quantizedInject.weight.dtype == .uint32,
                      quantizedInject.scales.dtype == input.dtype,
                      quantizedInject.biases?.dtype == input.dtype,
                      quantizedInject.shape == (hcCount, hcCount * hiddenSize)
                else { return nil }
            } else if inject.weight.dtype != input.dtype {
                return nil
            }
            injectWeight = inject.weight
        } else {
            // The final model-level mixer has no block-injection projection.
            // Keep the same kernel signature with an inert, shape-safe input;
            // HAS_INJECT compiles all reads and reductions of it away.
            injectWeight = normWeight
        }

        let rows = input.size / input.dim(-1)
        let rank = quantizedDown.shape.0
        let bits = quantizedDown.bits
        let groupSize = quantizedDown.groupSize
        let valuesPerWord = 32 / bits
        guard rows > 0, rows <= (allowExtendedRows ? 32 : maximumRows),
              rank.isMultiple(of: valuesPerWord),
              (hcCount * hiddenSize).isMultiple(of: groupSize),
              rank.isMultiple(of: groupSize),
              quantizedDown.shape == (rank, hcCount * hiddenSize),
              quantizedUp.shape == (hcCount * hiddenSize, rank),
              (inject == nil || quantizedInject != nil
                  || injectWeight.shape == [hcCount, hcCount * hiddenSize]),
              normWeight.shape == [hcCount * hiddenSize]
        else { return nil }

        let hasPending = pendingOutput != nil || pendingWeights != nil
        if hasPending {
            guard let pendingOutput, let pendingWeights,
                  pendingOutput.dtype == input.dtype,
                  pendingWeights.dtype == input.dtype,
                  pendingOutput.size == rows * hiddenSize,
                  pendingWeights.size == rows * hcCount
            else { return nil }
        }

        if let quantizedInject {
            // Preserve MLX's quantized projection reductions. Their custom
            // fused replacements change native-checkpoint tool decisions.
            // Only fuse grouped normalization and the final stream mix.
            let normalizedResult = normalizeQuantizedRows(
                input: input, normWeight: normWeight, hcCount: hcCount,
                hiddenSize: hiddenSize, epsilon: epsilon,
                pendingOutput: pendingOutput, pendingWeights: pendingWeights,
                // The qualified quantized fallback calls injectKernel for
                // these row counts, including ordinary AR: it rounds once
                // after addition. Preserve that contract for pending reads.
                matchFusedInjection: true)
            let normalized = normalizedResult.normalized.reshaped(1, rows, hcCount * hiddenSize)
            func projection(_ layer: QuantizedLinear, _ values: MLXArray) -> MLXArray {
                if verificationPolicy == .strictSingletonEquivalent {
                    return VerifyWidthLinear.call(layer, values,
                        verificationPolicy: .strictSingletonEquivalent,
                        role: .hyperConnection, exactAcceleratorEnabled: false)
                }
                // Preserve the caller's ordinary/batched projection geometry,
                // including its selected QMM path. Singleton reductions are
                // not equivalent to the qualified batched fallback.
                return qwen4ExpVerificationLinear(layer, values,
                    verificationPolicy: verificationPolicy, role: .hyperConnection)
            }
            let projectedDown = projection(quantizedDown, normalized)
            let projectedUp = projection(quantizedUp, silu(projectedDown / Float(hcCount)))
            let mixed: MLXArray
            if input.dtype == .bfloat16 {
                mixed = prefillMixKernel(
                    [projectedUp, normalized, sigmoidTableBF16, MLXArray(Int32(rows))],
                    template: [("T", input.dtype), ("HC", hcCount),
                               ("HIDDEN", hiddenSize)],
                    grid: (rows * hiddenSize, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, hiddenSize]], outputDTypes: [input.dtype],
                    cacheConfiguration: true)[0]
            } else {
                mixed = (sigmoid(projectedUp).reshaped(rows, hcCount, hiddenSize)
                    * normalized.reshaped(rows, hcCount, hiddenSize)).mean(axis: -2)
            }
            let injection = 2 * sigmoid(projection(quantizedInject, normalized) / Float(hcCount))
            let leading = Array(input.shape.dropLast())
            return Qwen4ExpHyperConnectionFusionOutput(
                mixed: mixed.reshaped(leading + [hiddenSize]),
                injection: injection.reshaped(leading + [hcCount]),
                stream: normalizedResult.stream.reshaped(input.shape))
        }

        if nativeChainEnabled {
            let key = ChainKey(
                rows: rows,
                hcCount: hcCount,
                hiddenSize: hiddenSize,
                rank: rank,
                bits: bits,
                groupSize: groupSize,
                dtype: input.dtype,
                epsilon: epsilon,
                hasInject: inject != nil,
                hasPending: hasPending,
                matchFusedInjection: matchFusedInjection,
                injectBits: injectBits,
                injectGroupSize: injectGroupSize)
            let plan = chainPlan(for: key)
            let chained = plan.chain([
                input,
                normWeight,
                injectWeight,
                plan.epsilon,
                quantizedDown.weight,
                quantizedDown.scales,
                quantizedDown.biases!,
                quantizedUp.weight,
                quantizedUp.scales,
                quantizedUp.biases!,
                pendingOutput ?? input,
                pendingWeights ?? input,
                quantizedInject?.scales ?? normWeight,
                quantizedInject?.biases ?? normWeight,
            ])
            let leadingShape = Array(input.shape.dropLast())
            return Qwen4ExpHyperConnectionFusionOutput(
                mixed: chained[0].reshaped(leadingShape + [hiddenSize]),
                injection: chained[1].reshaped(leadingShape + [hcCount]),
                stream: (hasPending ? chained[2] : input).reshaped(input.shape))
        }

        let epsilonArray = MLXArray(epsilon)
        let normalizedResult: [MLXArray]
        if let pendingOutput, let pendingWeights {
            normalizedResult = normalizePendingKernel(
                [input, normWeight, injectWeight, epsilonArray, pendingOutput, pendingWeights,
                 quantizedInject?.scales ?? normWeight, quantizedInject?.biases ?? normWeight],
                template: [
                    ("T", input.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
                    ("HAS_INJECT", inject != nil),
                    ("MATCH_FUSED_INJECTION", matchFusedInjection),
                    ("QUANTIZED_INJECT", quantizedInject != nil),
                    ("INJECT_BITS", max(1, injectBits)),
                    ("INJECT_GROUP_SIZE", max(1, injectGroupSize)),
                ],
                grid: (256 * hcCount, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [rows, hcCount * hiddenSize],
                    [rows, hcCount * hcCount],
                    [rows, hcCount * hiddenSize],
                ],
                outputDTypes: [input.dtype, .float32, input.dtype],
                cacheConfiguration: true)
        } else {
            normalizedResult = normalizeKernel(
                [input, normWeight, injectWeight, epsilonArray,
                 quantizedInject?.scales ?? normWeight, quantizedInject?.biases ?? normWeight],
                template: [
                    ("T", input.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
                    ("HAS_INJECT", inject != nil),
                    ("QUANTIZED_INJECT", quantizedInject != nil),
                    ("INJECT_BITS", max(1, injectBits)),
                    ("INJECT_GROUP_SIZE", max(1, injectGroupSize)),
                ],
                grid: (256 * hcCount, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [rows, hcCount * hiddenSize],
                    [rows, hcCount * hcCount],
                ],
                outputDTypes: [input.dtype, .float32],
                cacheConfiguration: true)
        }

        let downResult = downKernel(
            [
                normalizedResult[0], quantizedDown.weight,
                quantizedDown.scales, quantizedDown.biases!, normalizedResult[1],
            ],
            template: [
                ("T", input.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
                ("RANK", rank), ("BITS", bits), ("GROUP_SIZE", groupSize),
                ("HAS_INJECT", inject != nil),
            ],
            grid: (256, rank + (inject == nil ? 0 : hcCount), rows),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, rank], [rows, hcCount]],
            outputDTypes: [input.dtype, input.dtype],
            cacheConfiguration: true)

        let mixed = upKernel(
            [
                normalizedResult[0], downResult[0], quantizedUp.weight,
                quantizedUp.scales, quantizedUp.biases!,
            ],
            template: [
                ("T", input.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
                ("RANK", rank), ("BITS", bits), ("GROUP_SIZE", groupSize),
            ],
            grid: (32, hiddenSize, rows),
            threadGroup: (32, 8, 1),
            outputShapes: [[rows, hiddenSize]],
            outputDTypes: [input.dtype],
            cacheConfiguration: true)[0]

        let leadingShape = Array(input.shape.dropLast())
        return Qwen4ExpHyperConnectionFusionOutput(
            mixed: mixed.reshaped(leadingShape + [hiddenSize]),
            injection: downResult[1].reshaped(leadingShape + [hcCount]),
            stream: (normalizedResult.count == 3 ? normalizedResult[2] : input)
                .reshaped(input.shape))
    }

    static func inject(
        output: MLXArray,
        residual: MLXArray,
        weights: MLXArray,
        hcCount: Int,
        hiddenSize: Int,
        allowExtendedRows: Bool = false
    ) -> MLXArray? {
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              residual.dtype == output.dtype,
              residual.dtype == weights.dtype,
              residual.dim(-1) == hcCount * hiddenSize,
              output.dim(-1) == hiddenSize,
              weights.dim(-1) == hcCount
        else { return nil }

        let rows = residual.size / residual.dim(-1)
        guard rows > 0, rows <= (allowExtendedRows ? 32 : maximumRows),
              output.size == rows * hiddenSize,
              weights.size == rows * hcCount
        else { return nil }

        return injectKernel(
            [residual, output, weights],
            template: [
                ("T", residual.dtype), ("HC", hcCount), ("HIDDEN", hiddenSize),
            ],
            grid: (hcCount * hiddenSize, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, hcCount * hiddenSize]],
            outputDTypes: [residual.dtype],
            cacheConfiguration: true)[0].reshaped(residual.shape)
    }
}
