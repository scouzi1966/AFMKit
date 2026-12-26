import MLX

/// Reuse the same weights for adjacent calls to one expert. This schedule
/// covers verification blocks with too few routes per expert for a 16-row tile.
enum V41ExpertRuns {
    private static let kernel = MLXFast.metalKernel(
        name: "afm_v41_mx4_runs",
        inputNames: ["x", "w", "scales", "ids"], outputNames: ["y"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint route = tid / (N / 2 * 32);
            uint expert = ids[route];
            if (route && ids[route-1] == expert) return;
            uint count = 1;
            while (route + count < uint(ids_shape[0]) && ids[route+count] == expert) ++count;
            uint channel = (tid / 32 % (N / 2)) * 2;
            uint index = expert * N + channel;
            auto matrix = w + index * (K / 8);
            auto scale = scales + index * (K / 32);
            for (uint base = 0; base < count; base += 4) {
                auto v = reinterpret_cast<const device bfloat4*>(x) + (route + base) * (K / 4);
                auto out = y + (route + base) * N + channel;
                switch (min(4u, count - base)) {
                case 1: afm_run_mx4<1, K, N>(v, matrix, scale, out, tid & 31); break;
                case 2: afm_run_mx4<2, K, N>(v, matrix, scale, out, tid & 31); break;
                case 3: afm_run_mx4<3, K, N>(v, matrix, scale, out, tid & 31); break;
                case 4: afm_run_mx4<4, K, N>(v, matrix, scale, out, tid & 31); break;
                }
            }
            """,
        header: """
            template<uint Batch, uint K, uint N>
            inline void afm_run_mx4(
                const device bfloat4* x, const device uint* matrix,
                const device uchar* scale, device bfloat* y, uint lane
            ) {
                float sum[Batch][2] = {};
                for (uint i = lane; i < K / 8; i += 32) {
                    float4 a[Batch], b[Batch];
                    #pragma unroll
                    for (uint j = 0; j < Batch; ++j) {
                        a[j] = float4(x[j * K / 4 + i * 2]);
                        b[j] = float4(x[j * K / 4 + i * 2 + 1]);
                    }
                    #pragma unroll
                    for (uint r = 0; r < 2; ++r) {
                        uint p = matrix[r * K / 8 + i];
                        uint e = uint(scale[r * K / 32 + i / 4]);
                        float s = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                        float4 lo, hi;
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            uint q = p >> (4 * j);
                            uint h = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
                            float2 pair = float2(as_type<half2>(h) * half(16384));
                            lo[j] = pair.x;
                            hi[j] = pair.y;
                        }
                        #pragma unroll
                        for (uint j = 0; j < Batch; ++j)
                            sum[j][r] += (dot(a[j], lo) + dot(b[j], hi)) * s;
                    }
                }
                #pragma unroll
                for (uint j = 0; j < Batch; ++j) {
                    #pragma unroll
                    for (uint r = 0; r < 2; ++r) {
                        float total = simd_sum(sum[j][r]);
                        if (lane == 0) y[j * N + r] = bfloat(total);
                    }
                }
            }

            """)

    static func project(_ x: MLXArray, ids: MLXArray, weight: MLXArray, scales: MLXArray) -> MLXArray {
        let k = x.dim(-1), n = weight.dim(1)
        precondition(ids.ndim == 1 && x.shape == [ids.size, 1, k])
        precondition(k.isMultiple(of: 32) && n.isMultiple(of: 2))
        precondition(x.dtype == .bfloat16 && weight.dtype == .uint32 && scales.dtype == .uint8)
        precondition(weight.dim(2) == k / 8 && scales.shape == [weight.dim(0), n, k / 32])
        return kernel(
            [x, weight, scales, ids], template: [("K", k), ("N", n)],
            grid: (ids.size * n / 2 * 32, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[ids.size, 1, n]], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }
}
