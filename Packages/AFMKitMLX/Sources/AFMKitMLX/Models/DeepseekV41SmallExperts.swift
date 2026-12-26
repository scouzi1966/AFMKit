import MLX

/// Keep token order while grouping at most four routes sharing one expert.
/// The first route owns the work for its group; the others have a zero mask.
struct V41SmallExperts {
    private let ids: MLXArray
    private let groups: MLXArray

    private static let groupIDs = MLXFast.metalKernel(
        name: "afm_v41_small_groups",
        inputNames: ["ids"], outputNames: ["groups"],
        source: """
            uint route = thread_position_in_grid.x;
            uint expert = ids[route];
            // Bound each group even if a malformed route repeats within a row.
            uint rank = 0;
            for (uint i = 0; i < route; ++i) rank += ids[i] == expert;
            // Each byte holds a one-based route index. Zero marks an
            // unused byte, so the number of leading zeros gives the size.
            uint mask = 0;
            if (rank % MaxGroup == 0) {
                uint count = 0;
                for (uint i = route; i < Size && count < MaxGroup; ++i) {
                    if (ids[i] == expert) {
                        mask |= (i + 1) << (count * 8);
                        ++count;
                    }
                }
            }
            groups[route] = mask;
            """)

    init(_ ids: MLXArray) {
        precondition(ids.ndim == 2 && [3, 6].contains(ids.dim(1)) && (2...6).contains(ids.dim(0)))
        precondition(ids.dtype == .uint32)
        self.ids = ids
        self.groups = Self.groupIDs(
            [ids], template: [("Size", ids.size), ("MaxGroup", min(4, ids.dim(0)))],
            grid: (ids.size, 1, 1), threadGroup: (ids.size, 1, 1),
            outputShapes: [[ids.size]], outputDTypes: [.uint32], cacheConfiguration: true)[0]
    }

    private static let project = MLXFast.metalKernel(
        name: "afm_v41_small_groups_mm",
        inputNames: ["x", "w", "scales", "u", "us", "ids", "groups"], outputNames: ["y"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint route = tid / (N / Rows * 32);
            uint mask = groups[route];
            if (!mask) return;
            uint channel = (tid / 32 % (N / Rows)) * Rows;
            uint expert = ids[route];
            uint index = expert * N + channel;
            auto v = reinterpret_cast<const device bfloat4*>(x);
            auto matrix = w + index * (K / 8);
            auto scale = scales + index * (K / 32);
            auto matrixU = u + index * (K / 8);
            auto scaleU = us + index * (K / 32);
            uint count = 4 - clz(mask) / 8;
            switch (count) {
            case 1: afm_small_mx4<1,K,N,Rows,Routes,Pair>(v, matrix, scale, matrixU, scaleU, y+channel, mask, tid & 31); break;
            case 2: afm_small_mx4<2,K,N,Rows,Routes,Pair>(v, matrix, scale, matrixU, scaleU, y+channel, mask, tid & 31); break;
            case 3: if constexpr (MaxGroup >= 3) afm_small_mx4<3,K,N,Rows,Routes,Pair>(v, matrix, scale, matrixU, scaleU, y+channel, mask, tid & 31); break;
            case 4: if constexpr (MaxGroup >= 4) afm_small_mx4<4,K,N,Rows,Routes,Pair>(v, matrix, scale, matrixU, scaleU, y+channel, mask, tid & 31); break;
            }
            """,
        header: """
            template<uint Batch, uint K, uint N, uint Rows, uint Routes, bool Pair>
            inline void afm_small_mx4(
                const device bfloat4* x, const device uint* w, const device uchar* scales,
                const device uint* up, const device uchar* us, device bfloat* y, uint mask, uint lane
            ) {
                constexpr uint Banks = Pair ? 2 : 1;
                uint slots[Batch];
                #pragma unroll
                for (uint j = 0; j < Batch; ++j)
                    slots[j] = ((mask >> (8 * j)) & 255) - 1;
                float sum[Batch][Banks][Rows] = {};
                for (uint i = lane; i < K / 8; i += 32) {
                    float4 a[Batch], b[Batch];
                    #pragma unroll
                    for (uint j = 0; j < Batch; ++j) {
                        uint offset = (Pair ? slots[j] / Routes : slots[j]) * (K / 4) + i * 2;
                        a[j] = float4(x[offset]);
                        b[j] = float4(x[offset + 1]);
                    }
                    #pragma unroll
                    for (uint bank = 0; bank < Banks; ++bank) {
                        #pragma unroll
                        for (uint r = 0; r < Rows; ++r) {
                            uint p = (bank ? up : w)[r * K / 8 + i];
                            uint e = uint((bank ? us : scales)[r * K / 32 + i / 4]);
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
                                sum[j][bank][r] += (dot(a[j], lo) + dot(b[j], hi)) * s;
                        }
                    }
                }
                #pragma unroll
                for (uint j = 0; j < Batch; ++j) {
                    #pragma unroll
                    for (uint bank = 0; bank < Banks; ++bank) {
                        #pragma unroll
                        for (uint r = 0; r < Rows; ++r) {
                            float total = simd_sum(sum[j][bank][r]);
                            if (lane == 0) y[(slots[j] * Banks + bank) * N + r] = bfloat(total);
                        }
                    }
                }
            }

            """)

    func callAsFunction(_ x: MLXArray, weight: MLXArray, scales: MLXArray,
                        up: MLXArray? = nil, upScales: MLXArray? = nil) -> MLXArray {
        let k = x.dim(-1), n = weight.dim(1)
        let pair = up != nil, rows = pair ? 1 : 2
        precondition(k.isMultiple(of: 32) && n.isMultiple(of: rows))
        precondition(x.dtype == .bfloat16 && weight.dtype == .uint32 && scales.dtype == .uint8)
        precondition(weight.dim(2) == k / 8 && scales.shape == [weight.dim(0), n, k / 32])
        precondition(x.shape == [ids.dim(0), pair ? 1 : ids.dim(1), 1, k])
        if pair {
            precondition(up?.shape == weight.shape && upScales?.shape == scales.shape)
            precondition(up?.dtype == .uint32 && upScales?.dtype == .uint8)
        }
        return Self.project(
            [x, weight, scales, up ?? weight, upScales ?? scales, ids, groups],
            template: [("K", k), ("N", n), ("Rows", rows), ("Routes", ids.dim(1)),
                       ("Pair", pair), ("MaxGroup", min(4, ids.dim(0)))],
            grid: (ids.size * n / rows * 32, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [ids.shape + [1, pair ? 2 * n : n]], outputDTypes: [.bfloat16],
            cacheConfiguration: true)[0]
    }
}
