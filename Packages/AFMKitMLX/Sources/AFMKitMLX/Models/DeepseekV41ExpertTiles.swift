import MLX

/// Sorted top-six rows for the 384-expert Flash backbone. Tiles never cross
/// expert boundaries. All three projections share one device-side plan.
struct V41ExpertTiles {
    private let rowGroups: Int
    private let compactOperand: Bool
    private let plan: MLXArray
    private let order: MLXArray

    private static let makePlan = MLXFast.metalKernel(
        name: "afm_v41_mx4_plan",
        inputNames: ["ids"], outputNames: ["jobs"],
        source: """
            threadgroup atomic_uint cursor;
            uint expert = thread_position_in_grid.x;
            if (!expert) atomic_store_explicit(&cursor, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint start = 0, limit = Count;
            while (start < limit) {
                uint mid = (start + limit) / 2;
                if (ids[mid] < expert) start = mid + 1;
                else limit = mid;
            }
            uint stop = start;
            limit = Count;
            while (stop < limit) {
                uint mid = (stop + limit) / 2;
                if (ids[mid] <= expert) stop = mid + 1;
                else limit = mid;
            }
            uint tiles = (stop - start + Tile - 1) / Tile;
            uint job = atomic_fetch_add_explicit(&cursor, tiles, memory_order_relaxed);
            for (; start < stop; start += Tile, ++job) {
                jobs[3 * job] = expert;
                jobs[3 * job + 1] = start;
                jobs[3 * job + 2] = min(uint(Tile), stop - start);
            }
            """)

    init(sortedIDs: MLXArray, order: MLXArray, experts: Int, wide: Bool = false, short: Bool = false) {
        precondition(sortedIDs.ndim == 1 && sortedIDs.size == order.size)
        precondition(experts > 0 && experts <= 384)
        self.order = order
        // With 512 tokens and six routes the mean load is eight rows per expert.
        rowGroups = short ? 1 : (wide ? 3 : 2)
        compactOperand = wide || short
        let tile = rowGroups * 8
        // One extra partial tile per expert is a strict upper bound.
        self.plan = Self.makePlan(
            [sortedIDs], template: [("Count", sortedIDs.size), ("Tile", tile)],
            grid: (experts, 1, 1), threadGroup: (experts, 1, 1),
            outputShapes: [[3 * (sortedIDs.size / tile + experts)]],
            outputDTypes: [.uint32], initValue: 0, cacheConfiguration: true)[0]
    }

    // Each SIMD group computes 16 or 24 token rows by 32 output channels.
    // Load 32 packed E2M1 values from each weight row and reuse the
    // associated E8M0 scale for four consecutive matrix products.
    private static let multiply = MLXFast.metalKernel(
        name: "afm_v41_mx4_prefill",
        inputNames: ["x", "w", "scales", "plan", "order"], outputNames: ["y"],
        source: """
            uint threadID = thread_position_in_grid.x;
            uint tile = threadID / 32;
            uint job = tile / (N / 32);
            uint count = plan[job * 3 + 2];
            if (!count) return;
            uint expert = plan[job * 3];
            uint start = plan[job * 3 + 1];
            // Row and paired column of this lane in an 8x8 SIMD matrix.
            uint lane = threadID & 31;
            uint r = ((lane / 4) & 4) + ((lane / 2) & 3);
            uint c = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
            uint channel = (tile % (N / 32)) * 32 + c;
            auto matrix = w + size_t(expert * N + channel) * (K / 8);
            auto sc = scales + size_t(expert * N + channel) * (K / 32);
            auto input = reinterpret_cast<const device bfloat2*>(x) + c / 2;
            using Pair = metal::vec<Operand, 2>;
            uint rows[RowGroups];
            for (uint m = 0; m < RowGroups; ++m) {
                uint route = start + min(r + m * 8, count - 1);
                rows[m] = Down ? route : uint(order[route]) / 6;
            }
            float2 acc[RowGroups][4] = {};
            for (uint k = 0; k < K; k += 32) {
                uint4 words[4];
                float2 factors[4];
                #pragma unroll
                for (uint n = 0; n < 4; ++n) {
                    auto e = sc + n * 8 * (K / 32) + k / 32;
                    uint2 exponent(e[0], e[K / 32]);
                    factors[n] = as_type<float2>(metal::max(exponent << 23, uint2(0x400000u)));
                    auto b = matrix + n * K + k / 8;
                    uint4 lo = *reinterpret_cast<const device uint4*>(b);
                    uint4 hi = *reinterpret_cast<const device uint4*>(b + K / 8);
                    words[n] = ((lo >> (4 * r)) & 15u) | ((hi >> (4 * r)) << 16);
                }
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    Pair a[RowGroups];
                    #pragma unroll
                    for (uint m = 0; m < RowGroups; ++m)
                        a[m] = Pair(input[(rows[m] * K + k) / 2 + 4 * j]);
                    #pragma unroll
                    for (uint n = 0; n < 4; ++n) {
                        uint pair = words[n][j];
                        uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
                        Pair weight = Pair(float2(as_type<half2>(bits) * half(16384)) * factors[n]);
                        #pragma unroll
                        for (uint m = 0; m < RowGroups; ++m) {
                            metal::simdgroup_float8x8 add, out;
                            metal::simdgroup_matrix<Operand, 8, 8> left, right;
                            left.thread_elements()[0] = a[m].x;
                            left.thread_elements()[1] = a[m].y;
                            right.thread_elements()[0] = weight.x;
                            right.thread_elements()[1] = weight.y;
                            add.thread_elements()[0] = acc[m][n].x;
                            add.thread_elements()[1] = acc[m][n].y;
                            simdgroup_multiply_accumulate(out, left, right, add);
                            acc[m][n] = float2(out.thread_elements()[0], out.thread_elements()[1]);
                        }
                    }
                }
            }
            for (uint m = 0; m < RowGroups; ++m) {
                if (m * 8 + r >= count) continue;
                uint route = start + m * 8 + r;
                uint row = Down ? uint(order[route]) : route;
                for (uint n = 0; n < 4; ++n) {
                    uint off = row * N + channel + n * 8;
                    y[off] = bfloat(acc[m][n].x);
                    y[off + 1] = bfloat(acc[m][n].y);
                }
            }
            """, header: "#include <metal_simdgroup_matrix>\n")

    func project(_ x: MLXArray, weight: MLXArray, scales: MLXArray, down: Bool = false) -> MLXArray {
        let k = x.dim(-1), n = weight.dim(1)
        precondition(k.isMultiple(of: 32) && n.isMultiple(of: 32))
        precondition(x.dtype == .bfloat16 && weight.dtype == .uint32 && scales.dtype == .uint8)
        precondition(x.size / k * (down ? 1 : 6) == order.size)
        precondition(weight.dim(2) == k / 8 && scales.shape == [weight.dim(0), n, k / 32])
        return Self.multiply(
            [x, weight, scales, plan, order], template: [("K", k), ("N", n), ("Down", down),
                ("RowGroups", rowGroups), ("Operand", compactOperand ? DType.bfloat16 : DType.float32)],
            grid: (plan.size / 3 * n, 1, 1), threadGroup: (compactOperand ? 64 : 128, 1, 1),
            outputShapes: [[order.size, 1, n]], outputDTypes: [.bfloat16],
            cacheConfiguration: true)[0]
    }
}
