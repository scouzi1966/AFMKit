// Adapted from David Dalcu's mlx-serve (MIT), transformer.zig at
// 1ec580a8b7f5f051daef892310660bb62b2ece6c: verifyQmmSource and
// verifyQmmMsgSource. Underlying MTPLX verify_kernels.py (Apache-2.0),
// Copyright 2026 Youssof Altoukhi. See NOTICE-verify-qmm,
// LICENSE-mlx-serve and LICENSE-APACHE-2.0 in this package.
// Changes: Swift code generation, q4-only bounded dispatch, no global scalar
// cache, no NAX lane. This changes reduction order and is NOT an exact-AR
// verifier. Only the opt-in batched Qwen Next experiment may call it.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
#if canImport(Metal)
import Metal
#endif

enum Qwen4ExpBatchedQuantizedProjection {
    static let enabled = QwenMTPExecutionProfile.environment["AFM_QWEN_VERIFY_QMM"] == "1"

    // Immutable, bounded family. Literal row names and accumulator indices
    // are important: runtime-indexed Vec8 arrays spill at verification widths.
    private static let splitK = (2...7).map { makeKernel(rows: $0, wide: false) }
    private static let wideN = (2...7).map { makeKernel(rows: $0, wide: true) }

    static func call(_ linear: Linear, _ input: MLXArray) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu,
              input.ndim >= 2,
              input.dtype == .bfloat16 || input.dtype == .float16,
              let q = linear as? QuantizedLinear,
              q.mode == .affine, q.bits == 4,
              [32, 64, 128].contains(q.groupSize), q.bias == nil,
              q.weight.ndim == 2, q.weight.dtype == .uint32,
              q.scales.dtype == input.dtype,
              let biases = q.biases, biases.dtype == input.dtype
        else { return nil }
        let k = input.dim(-1)
        let n = q.weight.dim(0)
        guard input.dim(-1) > 0 else { return nil }
        let rows = input.size / input.dim(-1)
        let outputShape = Array(input.shape.dropLast()) + [n]
        guard k > 0, k % 64 == 0, k % q.groupSize == 0,
              n >= 512, n % 4 == 0,
              q.weight.shape == [n, k / 8],
              q.scales.shape == [n, k / q.groupSize],
              biases.shape == q.scales.shape
        else { return nil }
        guard (2...7).contains(rows) else { return nil }
        let wide = n >= 100_000
        let columns = rows <= 6 ? 4 : 2
        let groups = wide ? 8 : (n >= 4096 ? 2 : 4)
        let tiles = wide ? (n + columns * groups - 1) / (columns * groups) : n / columns
        // K/N are scalar arguments, not specializations, so changing model
        // geometry does not grow the compiled source family or retain models.
        return (wide ? wideN[rows - 2] : splitK[rows - 2])(
            [contiguous(input), contiguous(q.weight), contiguous(q.scales),
             contiguous(biases), MLXArray(Int32(k)), MLXArray(Int32(n))],
            template: [("T", input.dtype), ("GS", q.groupSize), ("GROUPS", groups)],
            grid: (32 * groups, tiles, 1), threadGroup: (32 * groups, 1, 1),
            outputShapes: [outputShape], outputDTypes: [input.dtype]
        )[0]
    }

    private static func makeKernel(rows: Int, wide: Bool) -> MLXFast.MLXFastKernel {
        let columns = rows <= 6 ? 4 : 2
        let accumulators = rows * columns
        let loads = (0..<rows).map {
            "Vec8 v\($0) = xv[(\($0) * K + k_base) / 8];"
        }.joined(separator: "\n")
        let weights = (0..<columns).map {
            "uint32_t p\($0) = w_q[(n0 + \($0)) * K_by_p + pack];"
        }.joined(separator: "\n")
        let scales = (0..<columns).map {
            "float s\($0) = float(scales[(n0 + \($0)) * K_by_gs + gi]); "
            + "float b\($0) = float(biases[(n0 + \($0)) * K_by_gs + gi]);"
        }.joined(separator: "\n")
        let chains = (0..<columns).map { column in
            let updates = (0..<rows).map {
                "acc[\(column * rows + $0)] += float(v\($0)[ki]) * wv;"
            }.joined(separator: "\n")
            return """
                {
                    float sj = s\(column); float bj = b\(column);
                    for (int ki = 0; ki < 8; ++ki) {
                        float wv = float((p\(column) >> (ki * 4)) & 0xFu) * sj + bj;
                        \(updates)
                    }
                }
                """
        }.joined(separator: "\n")
        let initialize = (0..<accumulators).map { "acc[\($0)] = 0.0f;" }.joined(separator: "\n")
        let reduce = (0..<accumulators).map { "acc[\($0)] = simd_sum(acc[\($0)]);" }.joined(separator: "\n")
        let bounds = wide ? """
            int n0 = (int(tg_n) * GROUPS + int(part)) * \(columns);
            if (n0 + \(columns - 1) >= N) { return; }
            int p_start = 0;
            int p_end = K_by_p;
            """ : """
            int n0 = int(tg_n) * \(columns);
            int per_part = K_by_p / GROUPS;
            int p_start = int(part) * per_part;
            int p_end = (int(part) == GROUPS - 1) ? K_by_p : p_start + per_part;
            """
        let finish = wide ? """
            if (lane < \(accumulators)) {
                int j = int(lane) / \(rows);
                int row = int(lane) - j * \(rows);
                y[row * N + n0 + j] = T(acc[int(lane)]);
            }
            """ : """
            threadgroup float partials[GROUPS * \(accumulators)];
            if (lane == 0) {
                _Pragma("unroll")
                for (int i = 0; i < \(accumulators); ++i) {
                    partials[int(part) * \(accumulators) + i] = acc[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (part == 0) {
                for (int i = int(lane); i < \(accumulators); i += 32) {
                    float total = 0.0f;
                    _Pragma("unroll")
                    for (int p = 0; p < GROUPS; ++p) {
                        total += partials[p * \(accumulators) + i];
                    }
                    int j = i / \(rows);
                    int row = i - j * \(rows);
                    y[row * N + n0 + j] = T(total);
                }
            }
            """
        return MLXFast.metalKernel(
            name: "qwen_next_verify_q4_\(wide ? "wide" : "splitk")_m\(rows)",
            inputNames: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputNames: ["y"],
            source: """
                auto part = simdgroup_index_in_threadgroup;
                auto lane = thread_index_in_simdgroup;
                auto tg_n = threadgroup_position_in_grid.y;
                int K = int(K_size);
                int N = int(N_size);
                int K_by_p = K / 8;
                int K_by_gs = K / GS;
                \(bounds)
                float acc[\(accumulators)];
                \(initialize)
                using Vec8 = vec<T, 8>;
                const device Vec8 *xv = (const device Vec8*)x;
                for (int pack = p_start + int(lane); pack < p_end; pack += 32) {
                    int k_base = pack * 8;
                    int gi = k_base / GS;
                    \(loads)
                    \(weights)
                    \(scales)
                    \(chains)
                }
                \(reduce)
                \(finish)
                """)
    }
}

func qwen4ExpVerificationLinear(
    _ linear: Linear, _ input: MLXArray,
    verificationPolicy: MTPVerificationPolicy?,
    role: VerifyWidthLinear.Role = .other,
    communityDecode: Bool = false
) -> MLXArray {
    if communityDecode, verificationPolicy == nil,
       let projected = Qwen4SingletonProjection.call(linear, input) {
        return projected
    }
    if verificationPolicy == .batched,
       Qwen4ExpBatchedQuantizedProjection.enabled,
       let output = Qwen4ExpBatchedQuantizedProjection.call(linear, input)
    {
        return output
    }
    return VerifyWidthLinear.call(
        linear, input, verificationPolicy: verificationPolicy, role: role)
}

// The MLX affine QMV fast path computes four rows per SIMD group. For
// singleton Qwen4 projections, trade some reuse for more independent groups.
// Keep its 16-element lanes and the BF16 four-element sum before conversion.
// Arithmetic adapted from MLX quantized.h, copyright © 2023 Apple Inc.
// See vendor/MLX/mlx-swift/Source/Cmlx/mlx/LICENSE (MIT).
enum Qwen4SingletonProjection {
    private static let enabled = ProcessInfo.processInfo.environment["AFM_QWEN4_SINGLETON_QMV"] != "0"

    private static func dot4(unroll: String = "") -> String {
        """
            float total = 0.0f;
            #pragma unroll\(unroll)
            for (uint k = lane * 16; k < K; k += 512) {
                float sum = 0.0f;
                float4 v[4];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint p = k + 4 * j;
                    sum += x[p] + x[p+1] + x[p+2] + x[p+3];
                    v[j] = float4(float(x[p]), float(x[p+1]), float(x[p+2]), float(x[p+3]))
                         * float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                }
                const ushort4 words = ((const device ushort4*)w)[row * (K/16) + k/16];
                float acc = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const ushort bits = words[j];
                    acc += v[j].x * (bits & 15) + v[j].y * (bits & 240)
                        + v[j].z * (bits & 3840) + v[j].w * (bits & 61440);
                }
                const uint g = row * (K/64) + k/64;
                total += float(scales[g]) * acc + sum * float(biases[g]);
            }
            total = simd_sum(total);
        """
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_singleton_qmv",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            \(dot4())
            if (lane == 0) result[row] = T(total);
        """)

    private static let byteKernel = MLXFast.metalKernel(
        name: "qwen4_singleton_qmv8",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            const device uchar* bytes = (const device uchar*)w + row * K;
            float total = 0.0f;
            #pragma unroll
            for (uint k = lane * 8; k < K; k += 256) {
                float sum = 0.0f, dot = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    const float a = float(x[k + j]);
                    sum += a;
                    dot += a * bytes[k + j];
                }
                const uint g = row * (K / 64) + k / 64;
                total += float(scales[g]) * dot + sum * float(biases[g]);
            }
            total = simd_sum(total);
            if (lane == 0) result[row] = T(total);
        """)

    private static func projection(_ linear: Linear, _ x: MLXArray) -> QuantizedLinear? {
        guard enabled, x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1,
              x.dtype == .bfloat16, x.dim(2) == 2048 || x.dim(2) == 4096,
              let q = linear as? QuantizedLinear, type(of: q) == QuantizedLinear.self,
              q.mode == .affine, q.groupSize == 64, (q.bits == 4 || q.bits == 8), q.bias == nil,
              q.weight.dtype == .uint32, q.weight.ndim == 2, q.weight.dim(1) == x.dim(2) / (32 / q.bits),
              let biases = q.biases, biases.dtype == x.dtype, q.scales.dtype == x.dtype,
              q.scales.shape == [q.weight.dim(0), x.dim(2) / 64], biases.shape == q.scales.shape,
              Device.defaultDevice().deviceType == .gpu else { return nil }
        return q
    }

    static func call(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard let q = projection(linear, x), let biases = q.biases else { return nil }
        let k = x.dim(2), n = q.weight.dim(0)
        guard (k == 2048 && (n == 8192 || n == 4096 || n == 512)) ||
              (k == 4096 && n == 2048) else { return nil }
        return (q.bits == 8 ? byteKernel : kernel)([x, q.weight, q.scales, biases],
            template: [("T", x.dtype), ("K", k)],
            grid: (32 * n, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, 1, n]], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }

    private static let gatedOutputEnabled: Bool = {
        if let override = ProcessInfo.processInfo.environment["AFM_QWEN4_GDN_OUTPUT"] {
            return override == "1"
        }
        #if canImport(Metal)
        return MTLCreateSystemDefaultDevice()?.name == "Apple M3 Ultra"
        #else
        return false
        #endif
    }()

    // Reconstruct one 128-wide gated head per SIMD group in local memory.
    // After the barrier the same 32 groups project 32 independent rows.
    // Keep the two BF16 rounding points in the existing gate implementation.
    private static let gatedOutput = MLXFast.metalKernel(
        name: "qwen4_gdn_output",
        inputNames: ["values", "gate", "weight", "epsilon", "w", "scales", "biases"],
        outputNames: ["result"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            threadgroup T x[4096];
            {
                const uint row = 0;
                const uint head = simdgroup_index_in_threadgroup;
                constexpr uint HEADS = 32;
                \(Qwen4ExpGatedNormFusion.normSource(destination: "x"))
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row = thread_position_in_grid.x / 32;
            constexpr int K = 4096;
            \(dot4(unroll: " 2"))
            if (lane == 0) result[row] = T(total);
        """)

    static func gatedProjection(
        _ linear: Linear, values: MLXArray, gate: MLXArray, weight: MLXArray,
        epsilon: Float, sigmoidGate: Bool, enabledForTesting: Bool? = nil
    ) -> MLXArray? {
        guard enabledForTesting ?? gatedOutputEnabled, Qwen4ExpGatedNormFusion.enabled,
              values.shape == [1, 1, 32, 128], gate.shape == values.shape, gate.dtype == values.dtype,
              weight.shape == [128], weight.dtype == values.dtype,
              let q = projection(linear, values.reshaped(1, 1, 4096)),
              q.weight.dim(0) == 2048, q.bits == 4, let biases = q.biases
        else { return nil }
        return gatedOutput(
            [values, gate, weight, MLXArray(epsilon), q.weight, q.scales, biases],
            template: [("T", values.dtype), ("SIGMOID_GATE", sigmoidGate ? 1 : 0)],
            grid: (2048 * 32, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[1, 1, 2048]], outputDTypes: [values.dtype], cacheConfiguration: true)[0]
    }

}
