import Foundation
import MLX

/// Exact 512-way score selection for the Metal V4.1 indexer. Resolve
/// ties by the original bank index, then emit in increasing index order.
enum V41IndexSelection {
    private static let enabled = ProcessInfo.processInfo.environment["AFM_V41_SELECT"] == "1"

    static func positions(_ scores: MLXArray, topK: Int, radix: Bool = enabled) -> MLXArray {
        guard radix, topK == 512, scores.ndim == 2, scores.dtype == .float32,
              scores.dim(0) > 0, (512...32768).contains(scores.dim(1)) else {
            let ids = argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
            return sorted(ids.asType(.int32), axis: -1)
        }
        return kernel(
            [scores], grid: (256, scores.dim(0), 1), threadGroup: (256, 1, 1),
            outputShapes: [[scores.dim(0), 512]], outputDTypes: [.int32], cacheConfiguration: true)[0]
    }

    // One threadgroup per row. Rank by successively refining the byte
    // containing the 512th score. Never allocate or sort all candidate IDs.
    private static let kernel = MLXFast.metalKernel(
        name: "afm_v41_select_512",
        inputNames: ["scores"], outputNames: ["out"],
        source: """
            uint row = thread_position_in_grid.y;
            uint width = scores_shape[1];
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 31;
            uint group = tid >> 5;
            threadgroup atomic_uint hist[256];
            threadgroup uint carry[8];
            threadgroup uint state[3];
            uint prefix = 0;
            uint mask = 0;
            uint needed = 512;
            auto data = scores + row * width;
            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < width; i += 256) {
                    uint x = score_key(data[i]);
                    if ((x & mask) == prefix) {
                        uint bin = 255u - ((x >> shift) & 255u);
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint freq = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                uint groupCount = simd_sum(freq);
                if (!lane) carry[group] = groupCount;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint prev = simd_prefix_exclusive_sum(freq) + simd_sum(lane < group ? carry[lane] : 0u);
                if (prev < needed && prev + freq >= needed) {
                    state[0] = prefix | ((255u - tid) << shift);
                    state[1] = needed - prev;
                    state[2] = freq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = state[0];
                needed = state[1];
                mask |= 255u << shift;
                // The entire cut bucket fits. Lower bits cannot affect membership.
                if (needed == state[2]) break;
            }

            // Scan consecutive spans in bank order. Each half of the packed
            // count fits the 32K context limit, so one prefix sum handles
            // both strictly better scores and ties at the threshold.
            uint count = (width + 255) / 256;
            uint start = tid * count, end = min(start + count, width);
            uint both = 0;
            for (uint i = start; i < end; i++) {
                uint x = score_key(data[i]);
                both += uint(x > prefix) + (uint(x == prefix) << 16);
            }
            uint total = simd_sum(both);
            if (!lane) carry[group] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint prev = simd_prefix_exclusive_sum(both) + simd_sum(lane < group ? carry[lane] : 0u);
            uint seen = prev >> 16;
            uint dst = row * 512 + (prev & 65535u) + min(needed, seen);
            for (uint i = start; i < end; i++) {
                uint x = score_key(data[i]);
                if (x > prefix || (x == prefix && seen < needed)) out[dst++] = i;
                seen += uint(x == prefix);
            }
            """, header: """
            // Larger keys win. Metal's float comparison treats subnormals
            // and either sign of zero alike. NaNs follow negative infinity.
            inline uint score_key(float v) {
                uint x = as_type<uint>(v);
                uint magnitude = x & 0x7fffffffu;
                if (magnitude < 0x00800000u) return 0x80000000u;
                if (magnitude > 0x7f800000u) return 1u;
                return x >> 31 ? ~x : (x ^ 0x80000000u);
            }

            """)
}
