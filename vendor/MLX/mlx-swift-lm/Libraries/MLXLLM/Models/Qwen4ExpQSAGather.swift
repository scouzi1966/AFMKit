// Copyright © 2026 Apple Inc. and the mlx-swift-lm authors.

import Foundation
import MLX
import MLXFast

// The selector below is adapted from ddalcu/mlx-serve, src/transformer.zig,
// QSA_SELECT_KERNEL_SOURCE, commit 1ec580a8b7f5f051daef892310660bb62b2ece6c.
// https://github.com/ddalcu/mlx-serve
//
// MIT License
// Copyright (c) 2026 David Dalcu
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

/// Exact bounded-window QSA selection in one dispatch, already sorted by index.
/// The caller supplies the existing biased scores: this experiment changes the
/// selection schedule, not the scoring arithmetic. Equal scores choose the
/// lower index deterministically. Bounds and block count remain runtime data;
/// growing context never creates a new Metal specialization.
enum Qwen4ExpQSAVerifyRadixSelection {
    private static let narrowRowUpperBound = 63
    private static let mediumRowUpperBound = 255
    private static let narrowThreadGroupWidth = 1_024
    private static let mediumThreadGroupWidth = 512
    private static let wideThreadGroupWidth = 256

    // Qualified against the stable arg-partition oracle from 17 through
    // 1,061 blocks and across the complete 8K-64K production context curve.
    // This path is deterministic and is part of the default Qwen Next runtime.
    static let enabled = true
    fileprivate static let byteDigitsEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_BYTE_RADIX"] != "0"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_verify_radix_select",
        inputNames: ["scores", "bounds"],
        outputNames: ["ids"],
        source: """
            constexpr uint TGN   = (uint)TGS;
            constexpr uint SIMDW = 32u;
            constexpr uint NSIMD = TGN / SIMDW;
            constexpr uint BINS  = BYTE_PASS ? 256u : 2048u;
            constexpr uint KTOP  = (uint)K;
            constexpr int  SENTINEL = 2147483647;

            threadgroup metal::atomic_uint hist[BINS];
            threadgroup uint sgs[2u * NSIMD];
            threadgroup uint sh[4];

            const uint row  = threadgroup_position_in_grid.y;
            const uint tid  = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;

            // nb rides the SHAPE, never a template arg: it grows every `ratio`
            // tokens of a generation, and a template value would JIT a fresh
            // specialization per decode step.
            const uint nb = (uint)scores_shape[2];
            const int  vbi = bounds[row];
            const uint vb  = (vbi > 0) ? (uint)vbi : 0u;
            // MLX binds inputs smaller than eight elements as constant, not
            // device memory. Infer that address space; selection is unchanged.
            const auto* sc = scores + (ulong)row * (ulong)nb;
            device int* outp = ids + (ulong)row * (ulong)KTOP;

            if (vb <= KTOP) {
              // Fewer visible blocks than the budget: every one of them is a pick.
              for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < vb) ? int(i) : SENTINEL;
              return;
            }

            uint pref = 0u;   // ordinal bits fixed so far, right-aligned
            uint fixed = 0u;  // how many bits that is
            uint need = KTOP; // still to take from within the prefix bucket
            uint T = 0u;
            uint need_eq = 0u;

            for (uint lv = 0u; lv < (BYTE_PASS ? 4u : 3u); ++lv) {
              const uint width = BYTE_PASS ? 8u : ((lv == 2u) ? 10u : 11u);
              const uint nbins = 1u << width;
              const uint shift = 32u - fixed - width;
              // Clamped: at level 0 nothing is fixed and `32u - fixed` would be an
              // out-of-range shift. The `fixed != 0u` guard below is what actually
              // skips it; the clamp keeps the expression well-defined regardless.
              const uint hi    = (fixed == 0u) ? 31u : (32u - fixed);

              for (uint b = tid; b < nbins; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
              if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = 0u; }
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);

              // Run-length coalescing: a relu score row is mostly exact zeros, which
              // all land in ONE bin. Folding a thread's consecutive equal digits into
              // a single atomic keeps that bin from serializing the whole pass.
              uint last_d = 0xFFFFFFFFu;
              uint run = 0u;
              for (uint i = tid; i < vb; i += TGN) {
                const uint u = msv_qsa_ord(sc[i]);
                if (fixed != 0u && (u >> hi) != pref) continue;
                const uint d = (u >> shift) & (nbins - 1u);
                if (d == last_d) { run += 1u; continue; }
                if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                last_d = d;
                run = 1u;
              }
              if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);

              // One simdgroup scans the bins from the TOP down: lane 0 owns the
              // highest chunk, so the exclusive prefix over lanes IS the count of
              // elements above that lane's chunk.
              if (sg == 0u) {
                const uint chunk = nbins / SIMDW;
                const uint base  = nbins - (lane + 1u) * chunk;
                uint tot = 0u;
                for (uint j = 0u; j < chunk; ++j) tot += metal::atomic_load_explicit(&hist[base + j], metal::memory_order_relaxed);
                const uint pre = metal::simd_prefix_exclusive_sum(tot);
                if (pre < need && need <= pre + tot) {
                  uint acc = pre;
                  for (uint jj = chunk; jj > 0u; --jj) {
                    const uint bidx = base + jj - 1u;
                    const uint c = metal::atomic_load_explicit(&hist[bidx], metal::memory_order_relaxed);
                    if (acc + c >= need) { sh[0] = bidx; sh[1] = acc; sh[2] = c; break; }
                    acc += c;
                  }
                }
              }
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);
              const uint d_sel   = sh[0];
              const uint above_w = sh[1];
              const uint cnt_d   = sh[2];
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);

              need = need - above_w;
              pref = (pref << width) | d_sel;
              fixed += width;
              // `cnt_d == need` means the whole bucket is taken: the threshold can be
              // the bucket's FLOOR (low bits zero) and `need_eq` covers however many
              // sit exactly on it — gt + eq is still exactly K either way.
              if (cnt_d == need || fixed >= 32u) {
                T = (fixed >= 32u) ? pref : (pref << (32u - fixed));
                need_eq = need;
                break;
              }
            }

            // Pre-fill with the sentinel: the compaction is proven to write exactly
            // KTOP slots, and a slot left unwritten must read as "no block" rather
            // than as whatever the allocator handed us.
            for (uint i = tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
            threadgroup_barrier(metal::mem_flags::mem_device);

            uint run_gt = 0u;
            uint run_eq = 0u;
            for (uint base = 0u; base < vb; base += TGN) {
              const uint i = base + tid;
              uint g = 0u;
              uint e = 0u;
              if (i < vb) {
                const uint u = msv_qsa_ord(sc[i]);
                g = (u > T) ? 1u : 0u;
                e = (u == T) ? 1u : 0u;
              }
              const uint pg = metal::simd_prefix_exclusive_sum(g);
              const uint pe = metal::simd_prefix_exclusive_sum(e);
              const uint sg_g = metal::simd_sum(g);
              const uint sg_e = metal::simd_sum(e);
              if (lane == 0u) { sgs[sg] = sg_g; sgs[NSIMD + sg] = sg_e; }
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);
              uint off_g = 0u, off_e = 0u, tot_g = 0u, tot_e = 0u;
              for (uint j = 0u; j < NSIMD; ++j) {
                const uint a = sgs[j];
                const uint b = sgs[NSIMD + j];
                if (j < sg) { off_g += a; off_e += b; }
                tot_g += a;
                tot_e += b;
              }
              const uint gb = run_gt + off_g + pg;
              const uint eb = run_eq + off_e + pe;
              if (i < vb) {
                // Slot = the number of SELECTED elements with a smaller index, so
                // the row is written already ascending. `gt + min(eq, need_eq)` is
                // exactly KTOP by construction; the bound is belt-and-braces so a
                // miscount can never scribble into the next row.
                if (g != 0u) {
                  const uint pos = gb + metal::min(eb, need_eq);
                  if (pos < KTOP) outp[pos] = int(i);
                } else if (e != 0u && eb < need_eq) {
                  const uint pos = gb + eb;
                  if (pos < KTOP) outp[pos] = int(i);
                }
              }
              run_gt += tot_g;
              run_eq += tot_e;
              threadgroup_barrier(metal::mem_flags::mem_threadgroup);
              if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
            }
            """,
        header: """
            // Monotone f32 -> uint32: ascending order preserved, NaN above every
            // number, -0.0 and +0.0 the SAME key (torch compares them equal, and a
            // relu sum can produce either).
            inline uint msv_qsa_ord(float v) {
              if (metal::isnan(v)) { return 0xFFFFFFFFu; }
              if (v == 0.0f) { return 0x80000000u; }
              uint u = as_type<uint>(v);
              return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
            }

            """,
        ensureRowContiguous: true)

    static func call(
        scores: MLXArray, visibleBlockCounts: [Int], topK: Int,
        decodeByteDigits: Bool = false, forceEnabledForTesting: Bool = false
    ) -> MLXArray? {
        guard enabled || forceEnabledForTesting,
              Device.defaultDevice().deviceType == .gpu,
              scores.ndim == 3, scores.dtype == .float32,
              scores.dim(0) == 1, scores.dim(1) > 0,
              scores.dim(2) > 0,
              visibleBlockCounts.count == scores.dim(1),
              visibleBlockCounts.allSatisfy({ $0 >= 0 && $0 <= scores.dim(2) }),
              topK > 0, topK <= scores.dim(2)
        else { return nil }
        let rows = scores.dim(1)
        // Wider prefill sheets have enough independent rows to trade per-row
        // occupancy for more resident selector threadgroups. This follows the
        // adaptive schedule in ddalcu/mlx-serve's MIT-licensed QSA selector.
        let threadGroupWidth = if rows <= narrowRowUpperBound {
            narrowThreadGroupWidth
        } else if rows <= mediumRowUpperBound {
            mediumThreadGroupWidth
        } else {
            wideThreadGroupWidth
        }
        // One short decode row benefits from scanning 256 bins in four
        // passes. Prefill and verification retain the wider 11/11/10 digits.
        let bytePass = byteDigitsEnabled && decodeByteDigits && rows == 1
        let bounds = MLXArray(visibleBlockCounts.map(Int32.init))
        return kernel(
            [scores, bounds],
            template: [("TGS", threadGroupWidth), ("K", topK), ("BYTE_PASS", bytePass)],
            grid: (threadGroupWidth, rows, 1),
            threadGroup: (threadGroupWidth, 1, 1),
            outputShapes: [[1, scores.dim(1), topK]],
            outputDTypes: [.int32],
            cacheConfiguration: true)[0]
    }

    /// Bounded compiled-graph entry point. Row bounds remain device inputs;
    /// clamping prevents out-of-bounds score reads without a CPU evaluation.
    /// Normal callers retain the host-validated path above.
    static func callWithRuntimeBounds(
        scores: MLXArray, visibleBlockCounts: MLXArray, topK: Int
    ) -> MLXArray? {
        guard enabled, Device.defaultDevice().deviceType == .gpu,
              scores.ndim == 3, scores.dtype == .float32, scores.dim(0) == 1,
              (2...8).contains(scores.dim(1)), scores.dim(2) > 0,
              visibleBlockCounts.dtype == .int32,
              visibleBlockCounts.shape == [scores.dim(1)],
              topK > 0, topK <= scores.dim(2)
        else { return nil }
        let bounds = minimum(maximum(visibleBlockCounts, MLXArray(Int32(0))),
                             MLXArray(Int32(scores.dim(2))))
        return kernel([scores, bounds],
            template: [("TGS", narrowThreadGroupWidth), ("K", topK), ("BYTE_PASS", false)],
            grid: (narrowThreadGroupWidth, scores.dim(1), 1),
            threadGroup: (narrowThreadGroupWidth, 1, 1),
            outputShapes: [[1, scores.dim(1), topK]], outputDTypes: [.int32],
            cacheConfiguration: true)[0]
    }
}

/// Bounded verifier mask expansion. The caller supplies sorted, nonnegative
/// block IDs, with Int32.max sentinels, as produced by the QSA selectors.
/// Binary-searching the small index row avoids scatter/repeat/pad/range
/// intermediates. This changes neither block selection nor attention math.
enum Qwen4ExpQSAVerifyMask {
    private static let enabled = ProcessInfo.processInfo.environment[
        "AFM_QWEN_VERIFY_FUSED_MASK"
    ] == "1"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_verify_mask",
        inputNames: ["blocks", "length"], outputNames: ["mask"],
        source: """
            const uint token = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const uint batch = thread_position_in_grid.z;
            const uint kv = uint(length[0]);
            const uint rows = uint(blocks_shape[1]);
            const uint count = uint(blocks_shape[2]);
            if (token >= kv) return;
            const uint end = kv - rows + row + 1;
            bool visible = false;
            if (token < end) {
                const uint tail = (end / uint(RATIO)) * uint(RATIO);
                if (token >= tail) {
                    visible = true;
                } else {
                    const int wanted = int(token / uint(RATIO));
                    const auto* ids = blocks + (batch * rows + row) * count;
                    uint lo = 0, hi = count;
                    while (lo < hi) {
                        const uint mid = lo + (hi - lo) / 2;
                        if (ids[mid] < wanted) lo = mid + 1;
                        else hi = mid;
                    }
                    visible = lo < count && ids[lo] == wanted;
                }
            }
            mask[(batch * rows + row) * kv + token] = visible;
        """)

    static func call(
        sortedBlocks: MLXArray, keyLength: Int, compressionRatio: Int,
        forceEnabledForTesting: Bool = false
    ) -> MLXArray? {
        guard enabled || forceEnabledForTesting,
              Device.defaultDevice().deviceType == .gpu,
              sortedBlocks.dtype == .int32, sortedBlocks.ndim == 3,
              sortedBlocks.dim(0) > 0,
              sortedBlocks.dim(1) > 1, sortedBlocks.dim(1) <= 8,
              sortedBlocks.dim(2) > 0, sortedBlocks.dim(2) <= 1024,
              keyLength >= sortedBlocks.dim(1), keyLength < Int(Int32.max),
              compressionRatio > 0
        else { return nil }
        return kernel(
            [sortedBlocks, MLXArray([Int32(keyLength)])],
            template: [("RATIO", compressionRatio)],
            grid: (keyLength, sortedBlocks.dim(1), sortedBlocks.dim(0)),
            threadGroup: (256, 1, 1),
            outputShapes: [[sortedBlocks.dim(0), 1, sortedBlocks.dim(1), keyLength]],
            outputDTypes: [.bool], cacheConfiguration: true)[0]
    }
}

/// Direct-index QSA attention for long Qwen Next prefill chunks.
///
/// The ordinary array-mask SDPA path materializes work proportional to the
/// complete KV length even though QSA selects a bounded number of blocks per
/// query. This kernel consumes those block indices directly and reads only the
/// selected K/V rows plus the query's incomplete causal tail.
enum Qwen4ExpQSAGather {
    private static let headDimension = 256
    private static let blockTile = 32
    private static let SIMDWidth = 32
    private static let minimumQueryLength = 16
    private static let minimumKeyLength = 8_192
    private static let maximumGQAHeads = 64
    static let directPrefill =
        ProcessInfo.processInfo.environment["AFM_QWEN4_DIRECT_PREFILL"] == "1"
    private static let profileQSA =
        ProcessInfo.processInfo.environment["AFM_QWEN_PROFILE_QSA"] == "1"

    static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN_QSA_GATHER"] != "0"

    static func shouldSelectBlocks(
        batch: Int,
        queryLength: Int,
        keyLength: Int,
        dtype: DType
    ) -> Bool {
        enabled
            && Device.defaultDevice().deviceType == .gpu
            && batch > 0
            && queryLength >= minimumQueryLength
            && keyLength >= minimumKeyLength
            && dtype == .bfloat16
    }

    /// Expand a block selection into the exact dense boolean mask used by the
    /// original QSA implementation. This is a correctness fallback for any
    /// geometry declined by the direct gather kernel, not the performance arm.
    static func maskFromBlocks(
        _ selectedBlocks: MLXArray,
        keyLength: Int,
        compressionRatio: Int
    ) -> MLXArray {
        precondition(selectedBlocks.ndim == 3)
        precondition(keyLength > 0 && compressionRatio > 0)

        let batch = selectedBlocks.dim(0)
        let queryLength = selectedBlocks.dim(1)
        let completeBlocks = keyLength / compressionRatio
        let valid = selectedBlocks .< completeBlocks
        let safe = MLX.where(valid, selectedBlocks, MLXArray(completeBlocks))
        var blockMask = MLXArray.zeros(
            [batch, queryLength, completeBlocks + 1], dtype: .bool)
        blockMask = putAlong(
            blockMask, safe, values: MLXArray(true), axis: -1)
        blockMask = blockMask[0..., 0..., ..<completeBlocks]

        var tokenMask = repeated(
            blockMask, count: compressionRatio, axis: -1)
        if tokenMask.dim(-1) < keyLength {
            tokenMask = concatenated([
                tokenMask,
                MLXArray.zeros(
                    [batch, queryLength, keyLength - tokenMask.dim(-1)],
                    dtype: .bool),
            ], axis: -1)
        }

        let firstQueryPosition = keyLength - queryLength
        let queryEnds = MLX.arange(
            firstQueryPosition + 1, keyLength + 1, dtype: .int32)
            .reshaped(1, queryLength, 1)
        let tailStarts = queryEnds.floorDivide(compressionRatio)
            * compressionRatio
        // Build the range as a lazy MLX operation, not an O(context) Swift
        // Sequence-to-Array conversion on every verification layer/round.
        // Integer positions and the causal-tail mask remain unchanged.
        let keyPositions = MLX.arange(keyLength, dtype: .int32)
            .reshaped(1, 1, keyLength)
        let tail = (keyPositions .>= tailStarts) .&& (keyPositions .< queryEnds)
        return (tokenMask .|| tail).expandedDimensions(axis: 1)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_direct_gather_256",
        inputNames: ["queries", "keys", "values", "scale", "blocks"],
        outputNames: ["output"],
        source: """
            constexpr int dimension = 256;
            constexpr int keyTile = KEY_TILE;
            constexpr int keyStride = keyTile + 8;
            constexpr int valueStride = dimension + 8;
            constexpr int threads = 32 * SIMD_GROUPS;
            constexpr int fragmentsPerTile = keyTile / 8;

            const int queryLength = queries_shape[2];
            const int keyLength = keys_shape[2];
            const int queryHeads = queries_shape[1];
            const int keyHeads = keys_shape[1];
            const int groupedQueryHeads = queryHeads / keyHeads;
            const int selectedBlockCapacity = blocks_shape[2];

            const int queryIndex = int(threadgroup_position_in_grid.x);
            const int keyHead = int(threadgroup_position_in_grid.y);
            const int batch = int(threadgroup_position_in_grid.z);
            const ushort lane = ushort(thread_index_in_simdgroup);
            const ushort simdGroup = ushort(simdgroup_index_in_threadgroup);
            const int threadIndex = int(thread_index_in_threadgroup);

            const float scaledLog2E = scale * 1.44269504088896340736f;
            const int absolutePosition = keyLength - queryLength + queryIndex;
            const int completeBlocks = (absolutePosition + 1) / COMPRESSION_RATIO;
            const int selectedBlocks = metal::min(
                completeBlocks, selectedBlockCapacity);
            const int selectedTokenCount = selectedBlocks * COMPRESSION_RATIO;
            const int tailStart = completeBlocks * COMPRESSION_RATIO;
            const int visibleLength = selectedTokenCount
                + absolutePosition + 1 - tailStart;

            const device int* selected = blocks
                + (long)batch * blocks_strides[0]
                + (long)queryIndex * blocks_strides[1];
            const device T* keyBase = keys
                + (long)batch * keys_strides[0]
                + (long)keyHead * keys_strides[1];
            const device T* valueBase = values
                + (long)batch * values_strides[0]
                + (long)keyHead * values_strides[1];

            threadgroup T sharedStorage[DIRECT ? 1 : keyStride * dimension];
            threadgroup T* sharedKeys = sharedStorage;
            threadgroup T* sharedValues = sharedStorage;

            const short2 coordinate = qsa_fragment_coordinate(lane);
            const short fragmentColumn = coordinate.x;
            const short fragmentRow = coordinate.y;
            const short rowBase = 8 * short(simdGroup);
            const int keyOffset = fragmentRow * keyStride + fragmentColumn;
            const int valueOffset = fragmentRow * valueStride + fragmentColumn;
            const int localQueryHead = rowBase + fragmentRow;
            const bool validQueryHead = localQueryHead < groupedQueryHeads;

            float2 queryFragment[dimension / 8];
            if (validQueryHead) {
                const device T* queryRow = queries
                    + (long)batch * queries_strides[0]
                    + (long)(keyHead * groupedQueryHeads + localQueryHead)
                        * queries_strides[1]
                    + (long)queryIndex * queries_strides[2];
                for (int element = 0; element < dimension / 8; ++element) {
                    const vec<T, 2> pair = *((const device vec<T, 2>*)
                        (queryRow + element * 8 + fragmentColumn));
                    queryFragment[element] = float2(
                        float(pair.x), float(pair.y));
                }
            } else {
                for (int element = 0; element < dimension / 8; ++element) {
                    queryFragment[element] = float2(0.0f);
                }
            }

            float2 outputFragment[dimension / 8];
            for (int element = 0; element < dimension / 8; ++element) {
                outputFragment[element] = float2(0.0f);
            }
            float runningMaximum = -3.0e38f;
            float runningSum = 0.0f;

            for (int tileStart = 0; tileStart < visibleLength;
                 tileStart += keyTile) {
                const int rowsInTile = metal::min(
                    keyTile, visibleLength - tileStart);

                // Eight query heads fit in a single SIMD group. The group's
                // fragment rows then cover eight KV positions. Load their
                // packed pairs directly and transpose K in registers.
                long keyRows[fragmentsPerTile];
                long valueRows[fragmentsPerTile];
                if (DIRECT) {
                    for (int f = 0; f < fragmentsPerTile; ++f) {
                        const int row = f * 8 + fragmentRow;
                        // Padded lanes are masked to -inf below. Reuse a
                        // visible row in this tile so we never read outside
                        // the selection, even before the first complete block.
                        const int pos = qsa_cache_position(
                            selected, tileStart + (row < rowsInTile ? row : 0),
                            selectedTokenCount, tailStart, COMPRESSION_RATIO);
                        keyRows[f] = long(pos) * keys_strides[2] + fragmentColumn;
                        valueRows[f] = long(pos) * values_strides[2] + fragmentColumn;
                    }
                } else {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    for (int index = threadIndex;
                         index < keyTile * (dimension / 8);
                         index += threads) {
                        const int row = index >> 5;
                        const int packedColumn = index & 31;
                        uint4 packed = uint4(0);
                        if (row < rowsInTile) {
                            const int position = qsa_cache_position(
                                selected, tileStart + row, selectedTokenCount,
                                tailStart, COMPRESSION_RATIO);
                            packed = *((const device uint4*)
                                (keyBase + (long)position * keys_strides[2])
                                + packedColumn);
                        }
                        thread T* unpacked = (thread T*)&packed;
                        const int column = packedColumn * 8;
                        for (int element = 0; element < 8; ++element) {
                            sharedKeys[(column + element) * keyStride + row]
                                = unpacked[element];
                        }
                    }
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                float2 scores[fragmentsPerTile];
                for (int tileFragment = 0;
                     tileFragment < fragmentsPerTile; ++tileFragment) {
                    scores[tileFragment] = float2(0.0f);
                }
                for (int depth = 0; depth < dimension / 8; ++depth) {
                    const float2 queryValue = queryFragment[depth];
                    const int base = keyOffset + depth * 8 * keyStride;
                    for (int tileFragment = 0;
                         tileFragment < fragmentsPerTile; ++tileFragment) {
                        float2 keyValue;
                        if (DIRECT) {
                            // Invert qsa_fragment_coordinate for (row=column,
                            // column=row rounded down to a pair). Adjacent
                            // rows of the transposed fragment are two lanes apart.
                            const ushort src = (fragmentColumn / 4) * 16
                                + (fragmentColumn % 4) * 2
                                + (fragmentRow / 4) * 8 + ((fragmentRow / 2) % 2);
                            const uint pair = *((const device uint*)
                                (keyBase + keyRows[tileFragment] + depth * 8));
                            const uint lo = metal::simd_shuffle(pair, src);
                            const uint hi = metal::simd_shuffle(pair, ushort(src + 2));
                            keyValue = float2(
                                float(as_type<vec<T, 2>>(lo)[fragmentRow % 2]),
                                float(as_type<vec<T, 2>>(hi)[fragmentRow % 2]));
                        } else {
                            keyValue = float2(
                                float(sharedKeys[base + tileFragment * 8]),
                                float(sharedKeys[base + tileFragment * 8 + 1]));
                        }
                        qsa_matrix_accumulate(
                            scores[tileFragment], queryValue, keyValue);
                    }
                }
                for (int tileFragment = 0;
                     tileFragment < fragmentsPerTile; ++tileFragment) {
                    scores[tileFragment] *= scaledLog2E;
                    if (tileFragment * 8 + fragmentColumn >= rowsInTile) {
                        scores[tileFragment].x = -INFINITY;
                    }
                    if (tileFragment * 8 + fragmentColumn + 1 >= rowsInTile) {
                        scores[tileFragment].y = -INFINITY;
                    }
                }

                if (!DIRECT) {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    for (int index = threadIndex;
                         index < keyTile * (dimension / 8);
                         index += threads) {
                        const int row = index >> 5;
                        const int packedColumn = index & 31;
                        uint4 packed = uint4(0);
                        if (row < rowsInTile) {
                            const int position = qsa_cache_position(
                                selected, tileStart + row, selectedTokenCount,
                                tailStart, COMPRESSION_RATIO);
                            packed = *((const device uint4*)
                                (valueBase + (long)position * values_strides[2])
                                + packedColumn);
                        }
                        *((threadgroup uint4*)
                            (sharedValues + row * valueStride) + packedColumn) = packed;
                    }
                }

                float newMaximum = runningMaximum;
                for (int tileFragment = 0;
                     tileFragment < fragmentsPerTile; ++tileFragment) {
                    newMaximum = metal::max(
                        newMaximum, qsa_row_maximum(scores[tileFragment]));
                }
                float rowSum = 0.0f;
                for (int tileFragment = 0;
                     tileFragment < fragmentsPerTile; ++tileFragment) {
                    scores[tileFragment] = metal::exp2(
                        scores[tileFragment] - newMaximum);
                    rowSum += qsa_row_sum(scores[tileFragment]);
                }
                const float previousScale = metal::exp2(
                    runningMaximum - newMaximum);
                runningMaximum = newMaximum;
                runningSum = runningSum * previousScale + rowSum;
                for (int element = 0; element < dimension / 8; ++element) {
                    outputFragment[element] *= previousScale;
                }

                if (!DIRECT) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                for (int outputElement = 0;
                     outputElement < dimension / 8; ++outputElement) {
                    const int base = valueOffset + outputElement * 8;
                    for (int tileFragment = 0;
                         tileFragment < fragmentsPerTile; ++tileFragment) {
                        float2 value;
                        if (DIRECT) {
                            value = float2(*((const device vec<T, 2>*)
                                (valueBase + valueRows[tileFragment] + outputElement * 8)));
                        } else {
                            value = float2(
                                float(sharedValues[base + tileFragment * 8 * valueStride]),
                                float(sharedValues[base + tileFragment * 8 * valueStride + 1]));
                        }
                        qsa_matrix_accumulate(
                            outputFragment[outputElement],
                            scores[tileFragment], value);
                    }
                }
            }

            if (validQueryHead) {
                const float inverseSum = 1.0f / runningSum;
                device T* destination = output
                    + (((long)batch * queryHeads
                        + keyHead * groupedQueryHeads + localQueryHead)
                        * (long)queryLength + queryIndex) * dimension
                    + fragmentColumn;
                for (int element = 0; element < dimension / 8; ++element) {
                    destination[element * 8]
                        = T(outputFragment[element].x * inverseSum);
                    destination[element * 8 + 1]
                        = T(outputFragment[element].y * inverseSum);
                }
            }
        """,
        header: """
            #include <metal_simdgroup_matrix>

            inline short2 qsa_fragment_coordinate(ushort lane) {
                const short quad = lane / 4;
                const short row = (quad & 4) + ((lane / 2) % 4);
                const short column = (quad & 2) * 2 + (lane % 2) * 2;
                return short2(column, row);
            }

            inline void qsa_matrix_accumulate(
                thread float2& destination, float2 lhs, float2 rhs) {
                metal::simdgroup_float8x8 d, a, b, c;
                a.thread_elements()[0] = lhs.x;
                a.thread_elements()[1] = lhs.y;
                b.thread_elements()[0] = rhs.x;
                b.thread_elements()[1] = rhs.y;
                c.thread_elements()[0] = destination.x;
                c.thread_elements()[1] = destination.y;
                simdgroup_multiply_accumulate(d, a, b, c);
                destination.x = d.thread_elements()[0];
                destination.y = d.thread_elements()[1];
            }

            inline float qsa_row_maximum(float2 value) {
                float result = metal::max(value.x, value.y);
                result = metal::max(
                    result, metal::simd_shuffle_xor(result, ushort(1)));
                result = metal::max(
                    result, metal::simd_shuffle_xor(result, ushort(8)));
                return result;
            }

            inline float qsa_row_sum(float2 value) {
                float result = value.x + value.y;
                result += metal::simd_shuffle_xor(result, ushort(1));
                result += metal::simd_shuffle_xor(result, ushort(8));
                return result;
            }

            inline int qsa_cache_position(
                const device int* selected, int virtualIndex,
                int selectedTokenCount, int tailStart, int ratio) {
                const int block = virtualIndex / ratio;
                return virtualIndex < selectedTokenCount
                    ? selected[block] * ratio
                        + virtualIndex - block * ratio
                    : tailStart + virtualIndex - selectedTokenCount;
            }
        """,
        ensureRowContiguous: false)

    static func call(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        selectedBlocks: MLXArray,
        compressionRatio: Int, direct: Bool = false
    ) -> MLXArray? {
        if profileQSA {
            print(
                "[qwen4-qsa-prof] gather-candidate "
                    + "q=\(queries.shape):\(queries.dtype) "
                    + "k=\(keys.shape):\(keys.dtype) "
                    + "v=\(values.shape):\(values.dtype) "
                    + "blocks=\(selectedBlocks.shape):\(selectedBlocks.dtype) "
                    + "ratio=\(compressionRatio) enabled=\(enabled)")
        }
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              queries.ndim == 4,
              keys.ndim == 4,
              values.ndim == 4,
              selectedBlocks.ndim == 3,
              queries.dtype == .bfloat16,
              keys.dtype == .bfloat16,
              values.dtype == .bfloat16,
              selectedBlocks.dtype == .int32,
              queries.dim(3) == headDimension,
              keys.dim(3) == headDimension,
              values.dim(3) == headDimension,
              queries.dim(0) == keys.dim(0),
              keys.shape == values.shape,
              keys.dim(2) >= minimumKeyLength,
              keys.dim(2) >= queries.dim(2),
              keys.dim(1) > 0,
              queries.dim(1).isMultiple(of: keys.dim(1)),
              queries.dim(1) / keys.dim(1) <= maximumGQAHeads,
              selectedBlocks.dim(0) == queries.dim(0),
              selectedBlocks.dim(1) == queries.dim(2),
              selectedBlocks.dim(2) > 0,
              compressionRatio > 0
        else { return nil }

        let groupedQueryHeads = queries.dim(1) / keys.dim(1)
        let simdGroups = (groupedQueryHeads + 7) / 8
        let scaleArray = MLXArray(scale)
        let outputs = kernel(
            [queries, keys, values, scaleArray, selectedBlocks],
            template: [
                ("T", queries.dtype),
                ("SIMD_GROUPS", simdGroups),
                ("KEY_TILE", blockTile),
                ("DIRECT", direct && groupedQueryHeads == 8 && compressionRatio == 4),
                ("COMPRESSION_RATIO", compressionRatio),
            ],
            grid: (
                queries.dim(2) * SIMDWidth,
                keys.dim(1) * simdGroups,
                queries.dim(0)),
            threadGroup: (SIMDWidth, simdGroups, 1),
            outputShapes: [queries.shape],
            outputDTypes: [queries.dtype],
            cacheConfiguration: true)
        let output = outputs[0]
        if profileQSA {
            let started = Date.timeIntervalSinceReferenceDate
            eval(output)
            let elapsed = (Date.timeIntervalSinceReferenceDate - started) * 1_000
            let formattedElapsed = String(format: "%.2f", elapsed)
            print(
                "[qwen4-qsa-prof] gather S=\(queries.dim(2)) kv=\(keys.dim(2)) "
                    + "blocks=\(selectedBlocks.dim(2)) "
                    + "ms=\(formattedElapsed)")
        }
        return output
    }
}

/// Vector-width sparse QSA attention for one-token Qwen Next decode.
///
/// The execution topology follows MLX's MIT-licensed `sdpa_vector` kernel:
/// one 32-SIMD-group threadgroup per query head, with every SIMD group owning
/// a strided subset of keys and a final cross-group online-softmax reduction.
/// Unlike the stock bool-mask arm, virtual key indices map directly through
/// QSA's selected compressed blocks, so decode reads only the fixed 2,048-token
/// budget plus the incomplete causal tail instead of scanning the full cache.
enum Qwen4ExpQSADecodeAttention {
    private static let headDimension = 256
    private static let SIMDWidth = 32
    private static let SIMDGroups = 32
    private static let minimumKeyLength = 2_049

    static let enabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_QSA_DECODE_ATTENTION"
        ] != "0"

    static func shouldSelectBlocks(
        batch: Int,
        keyLength: Int,
        dtype: DType
    ) -> Bool {
        enabled
            && Device.defaultDevice().deviceType == .gpu
            && batch > 0
            && keyLength >= minimumKeyLength
            && dtype == .bfloat16
    }

    private static func updateChain(key: String, value: String) -> String {
        """
            float score = 0.0f;
            for (int element = 0; element < values_per_lane; ++element) {
                score += query_fragment[element] * float(\(key)[element]);
            }
            score = metal::simd_sum(score);

            const float new_maximum = metal::max(maximum, score);
            const float previous_factor = metal::fast::exp(
                maximum - new_maximum);
            const float score_factor = metal::fast::exp(
                score - new_maximum);
            maximum = new_maximum;
            exponential_sum = exponential_sum * previous_factor
                + score_factor;
            for (int element = 0; element < values_per_lane; ++element) {
                output_fragment[element] = output_fragment[element]
                    * previous_factor + score_factor * float(\(value)[element]);
            }
        """
    }

    private static let accumulateToken = """
                const device T* key = key_base
                    + (long)position * keys_strides[2]
                    + (long)lane * values_per_lane;
                const device T* value = value_base
                    + (long)position * values_strides[2]
                    + (long)lane * values_per_lane;
                \(updateChain(key: "key", value: "value"))
            """

    // Preserve the original 32 strided softmax chains per head. In the split
    // path, adjacent SIMD groups at the same sparse address share a KV head.
    // Dispatch neighboring chains together to keep adjacent rows in cache.
    // Both paths process keys in the same order.
    private static let attentionSource = """
            constexpr int dimension = 256;
            constexpr int simd_groups = 32;
            constexpr int values_per_lane = dimension / 32;

            const int query_head = PAIRED
                ? int(thread_position_in_grid.y) : int(threadgroup_position_in_grid.x);
            const int batch = int(threadgroup_position_in_grid.z);
            const ushort lane = ushort(thread_index_in_simdgroup);
            const ushort simd_group = PAIRED
                ? ushort(thread_position_in_grid.x / 32) : ushort(thread_position_in_grid.y);

            const int query_heads = queries_shape[1];
            const int key_heads = keys_shape[1];
            const int grouped_query_heads = query_heads / key_heads;
            const int key_head = query_head / grouped_query_heads;
            const int key_length = keys_shape[2];
            const int selected_blocks = blocks_shape[2];
            const int tail_start = (key_length / COMPRESSION_RATIO)
                * COMPRESSION_RATIO;
            const int selected_tokens = selected_blocks * COMPRESSION_RATIO;
            const int visible_tokens = selected_tokens
                + key_length - tail_start;

            const device T* query = queries
                + (long)batch * queries_strides[0]
                + (long)query_head * queries_strides[1]
                + (long)lane * values_per_lane;
            const device T* key_base = keys
                + (long)batch * keys_strides[0]
                + (long)key_head * keys_strides[1];
            const device T* value_base = values
                + (long)batch * values_strides[0]
                + (long)key_head * values_strides[1];
            const device int* selected = blocks
                + (long)batch * blocks_strides[0];

            float query_fragment[values_per_lane];
            float output_fragment[values_per_lane];
            for (int element = 0; element < values_per_lane; ++element) {
                query_fragment[element] = float(scale[0])
                    * float(query[element]);
                output_fragment[element] = 0.0f;
            }

            float maximum = -3.0e38f;
            float exponential_sum = 0.0f;
            int virtual_index = int(simd_group);
            // Stage four independent KV reads per chain before consuming any.
            // Keep the BF16 fragments in registers. Every FP32 softmax update
            // stays in its original order, including the uncompressed tail.
            if constexpr (PAIRED) {
                constexpr int width = 4;
                for (; virtual_index + (width - 1) * simd_groups < selected_tokens;
                     virtual_index += width * simd_groups) {
                    T staged_keys[width][values_per_lane];
                    T staged_values[width][values_per_lane];
                    #pragma unroll
                    for (int j = 0; j < width; ++j) {
                        const int index = virtual_index + j * simd_groups;
                        const int position = selected[index / COMPRESSION_RATIO]
                            * COMPRESSION_RATIO + index % COMPRESSION_RATIO;
                        const device T* key = key_base + (long)position * keys_strides[2]
                            + (long)lane * values_per_lane;
                        const device T* value = value_base + (long)position * values_strides[2]
                            + (long)lane * values_per_lane;
                        #pragma unroll
                        for (int i = 0; i < values_per_lane; ++i) {
                            staged_keys[j][i] = key[i];
                            staged_values[j][i] = value[i];
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < width; ++j) {
                        \(updateChain(key: "staged_keys[j]", value: "staged_values[j]"))
                    }
                }
            }
            for (;
                 virtual_index < visible_tokens;
                 virtual_index += simd_groups) {
                const int position = virtual_index < selected_tokens
                    ? selected[virtual_index / COMPRESSION_RATIO]
                        * COMPRESSION_RATIO
                        + virtual_index % COMPRESSION_RATIO
                    : tail_start + virtual_index - selected_tokens;
                \(accumulateToken)
            }

        """

    private static let partialKernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_decode_partial_256",
        inputNames: ["queries", "keys", "values", "scale", "blocks"],
        outputNames: ["output"],
        source: attentionSource + """
            const uint base = (batch * query_heads + query_head) * 32 * 258;
            if (lane == 0) {
                output[base + simd_group] = maximum;
                output[base + 32 + simd_group] = exponential_sum;
            }
            for (int e = 0; e < values_per_lane; ++e) {
                output[base + 64 + simd_group * dimension + lane * values_per_lane + e]
                    = output_fragment[e];
            }
        """,
        ensureRowContiguous: false)

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_decode_attention_256",
        inputNames: ["queries", "keys", "values", "scale", "blocks"],
        outputNames: ["output"],
        source: attentionSource + """
            threadgroup float partial_outputs[32 * 32];
            threadgroup float partial_maxima[32];
            threadgroup float partial_sums[32];
            if (lane == 0) {
                partial_maxima[simd_group] = maximum;
                partial_sums[simd_group] = exponential_sum;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            maximum = partial_maxima[lane];
            const float global_maximum = metal::simd_max(maximum);
            const float group_factor = metal::fast::exp(
                maximum - global_maximum);
            exponential_sum = metal::simd_sum(
                partial_sums[lane] * group_factor);

            for (int element = 0; element < values_per_lane; ++element) {
                partial_outputs[(long)lane * 32 + simd_group]
                    = output_fragment[element];
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                output_fragment[element] = metal::simd_sum(
                    partial_outputs[(long)simd_group * 32 + lane]
                        * group_factor);
                output_fragment[element] = exponential_sum == 0.0f
                    ? output_fragment[element]
                    : output_fragment[element] / exponential_sum;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            if (lane == 0) {
                device T* destination = output
                    + (((long)batch * query_heads + query_head)
                        * dimension)
                    + (long)simd_group * values_per_lane;
                for (int element = 0; element < values_per_lane; ++element) {
                    destination[element] = T(output_fragment[element]);
                }
            }
        """,
        ensureRowContiguous: false)

    private static let splitEnabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_SPLIT_QSA"] != "0"

    // Per head: 32 maxima, 32 exponential sums, then 32 x 256 unrounded
    // output values. Each SIMD reduction reads the same lanes as the
    // threadgroup-memory transpose in the original single-pass kernel.
    private static let mergeKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_reduce_chains",
        inputNames: ["parts"], outputNames: ["result"],
        source: """
            const uint head = thread_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint column = thread_position_in_grid.x / 32;
            const device float* p = parts + head * 32 * 258;
            const float m = p[lane];
            const float factor = metal::fast::exp(m - metal::simd_max(m));
            const float denom = metal::simd_sum(p[32 + lane] * factor);
            for (uint e = 0; e < 8; ++e) {
                const float v = metal::simd_sum(p[64 + lane * 256 + column * 8 + e] * factor);
                if (lane == 0) result[head * 256 + column * 8 + e] = T(denom == 0.0f ? v : v / denom);
            }
        """)

    static func call(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        selectedBlocks: MLXArray,
        compressionRatio: Int,
        splitForTesting: Bool? = nil
    ) -> MLXArray? {
        guard enabled,
              Device.defaultDevice().deviceType == .gpu,
              queries.ndim == 4,
              keys.ndim == 4,
              values.ndim == 4,
              selectedBlocks.ndim == 3,
              queries.dtype == .bfloat16,
              keys.dtype == .bfloat16,
              values.dtype == .bfloat16,
              selectedBlocks.dtype == .int32,
              queries.dim(2) == 1,
              queries.dim(3) == headDimension,
              keys.dim(3) == headDimension,
              values.dim(3) == headDimension,
              queries.dim(0) == keys.dim(0),
              keys.shape == values.shape,
              keys.dim(2) >= minimumKeyLength,
              keys.dim(1) > 0,
              queries.dim(1).isMultiple(of: keys.dim(1)),
              selectedBlocks.dim(0) == queries.dim(0),
              selectedBlocks.dim(1) == 1,
              selectedBlocks.dim(2) > 0,
              compressionRatio > 0
        else { return nil }

        let scaleArray = MLXArray([scale])
        let split = (splitForTesting ?? splitEnabled)
            && queries.dim(0) == 1 && queries.dim(1) == 16
            && keys.dim(1) == 2 && compressionRatio == 4 && selectedBlocks.dim(2) == 512
        let run = split ? partialKernel : kernel
        let partials = run(
            [queries, keys, values, scaleArray, selectedBlocks],
            template: [
                ("T", queries.dtype),
                ("COMPRESSION_RATIO", compressionRatio),
                ("PAIRED", split ? 1 : 0),
            ],
            grid: split
                ? (SIMDGroups * SIMDWidth, queries.dim(1), queries.dim(0))
                : (queries.dim(1) * SIMDWidth, SIMDGroups, queries.dim(0)),
            threadGroup: (SIMDWidth, split ? 2 : SIMDGroups, 1),
            outputShapes: [split ? [16, 32 * 258] : queries.shape],
            outputDTypes: [split ? .float32 : queries.dtype],
            cacheConfiguration: true)[0]
        guard split else { return partials }
        return mergeKernel(
            [partials], template: [("T", queries.dtype)],
            grid: (1024, 16, 1), threadGroup: (128, 1, 1),
            outputShapes: [queries.shape],
            outputDTypes: [queries.dtype],
            cacheConfiguration: true)[0]
    }
}

/// Decode-width QSA selection fused into sparse attention.
///
/// This keeps QSA's fixed 2,048-token read budget while eliminating the
/// standalone `argPartition + sorted` graph. Each attention threadgroup uses
/// its already-resident 32 SIMD groups to rank the short compressed score row,
/// publishes selected block IDs in cache order, and immediately consumes them.
/// The ranking and tie rule are identical to the reference selector.
enum Qwen4ExpQSAFusedDecodeAttention {
    private static let headDimension = 256
    private static let SIMDWidth = 32
    private static let SIMDGroups = 32
    private static let minimumKeyLength = 2_049
    private static let maximumVisibleBlocks = 256

    static let enabled =
        ProcessInfo.processInfo.environment[
            "AFM_QWEN_QSA_FUSED_DECODE_ATTENTION"
        ] == "1"

    static func shouldSelectScores(
        batch: Int,
        keyLength: Int,
        compressionRatio: Int,
        dtype: DType
    ) -> Bool {
        enabled
            && Device.defaultDevice().deviceType == .gpu
            && batch > 0
            && keyLength >= minimumKeyLength
            && compressionRatio > 0
            && keyLength / compressionRatio <= maximumVisibleBlocks
            && dtype == .bfloat16
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_qsa_fused_decode_attention_256",
        inputNames: ["queries", "keys", "values", "scale", "scores"],
        outputNames: ["output"],
        source: """
            constexpr int dimension = 256;
            constexpr int simd_groups = 32;
            constexpr int values_per_lane = dimension / 32;

            const int query_head = int(threadgroup_position_in_grid.x);
            const int batch = int(threadgroup_position_in_grid.z);
            const ushort lane = ushort(thread_index_in_simdgroup);
            const ushort simd_group = ushort(simdgroup_index_in_threadgroup);
            const uint linear_thread = uint(simd_group) * 32u + uint(lane);

            const int query_heads = queries_shape[1];
            const int key_heads = keys_shape[1];
            const int grouped_query_heads = query_heads / key_heads;
            const int key_head = query_head / grouped_query_heads;
            const int key_length = keys_shape[2];
            const int visible_blocks = scores_shape[1];
            const int tail_start = (key_length / COMPRESSION_RATIO)
                * COMPRESSION_RATIO;
            const int selected_tokens = TOP_K * COMPRESSION_RATIO;
            const int visible_tokens = selected_tokens
                + key_length - tail_start;

            threadgroup uint picked[256];
            threadgroup int selected[256];
            if (linear_thread < 256u) {
                picked[linear_thread] = 0u;
                selected[linear_thread] = 0;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const long score_base = (long)batch * scores_strides[0];
            for (int block = int(simd_group);
                 block < visible_blocks;
                 block += simd_groups) {
                const float current = float(scores[
                    score_base + (long)block * scores_strides[1]
                ]) - float(block) * 1.0e-7f;
                int higher = 0;
                for (int index = int(lane);
                     index < visible_blocks;
                     index += 32) {
                    const float candidate = float(scores[
                        score_base + (long)index * scores_strides[1]
                    ]) - float(index) * 1.0e-7f;
                    higher += candidate > current
                        || (candidate == current && index < block);
                }
                higher = metal::simd_sum(higher);
                if (lane == 0) picked[block] = higher < TOP_K;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int block = int(simd_group);
                 block < visible_blocks;
                 block += simd_groups) {
                if (picked[block] != 0u) {
                    int output_index = 0;
                    for (int index = int(lane); index < block; index += 32) {
                        output_index += int(picked[index]);
                    }
                    output_index = metal::simd_sum(output_index);
                    if (lane == 0) selected[output_index] = block;
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const device T* query = queries
                + (long)batch * queries_strides[0]
                + (long)query_head * queries_strides[1]
                + (long)lane * values_per_lane;
            const device T* key_base = keys
                + (long)batch * keys_strides[0]
                + (long)key_head * keys_strides[1];
            const device T* value_base = values
                + (long)batch * values_strides[0]
                + (long)key_head * values_strides[1];

            float query_fragment[values_per_lane];
            float output_fragment[values_per_lane];
            for (int element = 0; element < values_per_lane; ++element) {
                query_fragment[element] = float(scale[0])
                    * float(query[element]);
                output_fragment[element] = 0.0f;
            }

            float maximum = -3.0e38f;
            float exponential_sum = 0.0f;
            for (int virtual_index = int(simd_group);
                 virtual_index < visible_tokens;
                 virtual_index += simd_groups) {
                const int position = virtual_index < selected_tokens
                    ? selected[virtual_index / COMPRESSION_RATIO]
                        * COMPRESSION_RATIO
                        + virtual_index % COMPRESSION_RATIO
                    : tail_start + virtual_index - selected_tokens;
                const device T* key = key_base
                    + (long)position * keys_strides[2]
                    + (long)lane * values_per_lane;
                float score = 0.0f;
                for (int element = 0; element < values_per_lane; ++element) {
                    score += query_fragment[element] * float(key[element]);
                }
                score = metal::simd_sum(score);

                const float new_maximum = metal::max(maximum, score);
                const float previous_factor = metal::fast::exp(
                    maximum - new_maximum);
                const float score_factor = metal::fast::exp(
                    score - new_maximum);
                maximum = new_maximum;
                exponential_sum = exponential_sum * previous_factor
                    + score_factor;

                const device T* value = value_base
                    + (long)position * values_strides[2]
                    + (long)lane * values_per_lane;
                for (int element = 0; element < values_per_lane; ++element) {
                    output_fragment[element] = output_fragment[element]
                        * previous_factor + score_factor * float(value[element]);
                }
            }

            threadgroup float partial_outputs[32 * 32];
            threadgroup float partial_maxima[32];
            threadgroup float partial_sums[32];
            if (lane == 0) {
                partial_maxima[simd_group] = maximum;
                partial_sums[simd_group] = exponential_sum;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            maximum = partial_maxima[lane];
            const float global_maximum = metal::simd_max(maximum);
            const float group_factor = metal::fast::exp(
                maximum - global_maximum);
            exponential_sum = metal::simd_sum(
                partial_sums[lane] * group_factor);

            for (int element = 0; element < values_per_lane; ++element) {
                partial_outputs[(long)lane * 32 + simd_group]
                    = output_fragment[element];
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                output_fragment[element] = metal::simd_sum(
                    partial_outputs[(long)simd_group * 32 + lane]
                        * group_factor);
                output_fragment[element] = exponential_sum == 0.0f
                    ? output_fragment[element]
                    : output_fragment[element] / exponential_sum;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            if (lane == 0) {
                device T* destination = output
                    + (((long)batch * query_heads + query_head)
                        * dimension)
                    + (long)simd_group * values_per_lane;
                for (int element = 0; element < values_per_lane; ++element) {
                    destination[element] = T(output_fragment[element]);
                }
            }
        """,
        ensureRowContiguous: false)

    static func call(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        scores: MLXArray,
        blockTopK: Int,
        compressionRatio: Int,
        forceEnabledForTesting: Bool = false
    ) -> MLXArray? {
        guard (enabled || forceEnabledForTesting),
              Device.defaultDevice().deviceType == .gpu,
              queries.ndim == 4,
              keys.ndim == 4,
              values.ndim == 4,
              scores.ndim == 2,
              queries.dtype == .bfloat16,
              keys.dtype == .bfloat16,
              values.dtype == .bfloat16,
              scores.dtype == .float32,
              queries.dim(2) == 1,
              queries.dim(3) == headDimension,
              keys.dim(3) == headDimension,
              values.dim(3) == headDimension,
              queries.dim(0) == keys.dim(0),
              keys.shape == values.shape,
              keys.dim(2) >= minimumKeyLength,
              keys.dim(1) > 0,
              queries.dim(1).isMultiple(of: keys.dim(1)),
              scores.dim(0) == queries.dim(0),
              scores.dim(1) > blockTopK,
              scores.dim(1) <= maximumVisibleBlocks,
              blockTopK > 0,
              compressionRatio > 0
        else { return nil }

        let scaleArray = MLXArray([scale])
        return kernel(
            [queries, keys, values, scaleArray, scores],
            template: [
                ("T", queries.dtype),
                ("TOP_K", blockTopK),
                ("COMPRESSION_RATIO", compressionRatio),
            ],
            grid: (
                queries.dim(1) * SIMDWidth,
                SIMDGroups,
                queries.dim(0)),
            threadGroup: (SIMDWidth, SIMDGroups, 1),
            outputShapes: [queries.shape],
            outputDTypes: [queries.dtype],
            cacheConfiguration: true)[0]
    }
}

/// One row of complete four-token blocks. Keep contiguous keys in each
/// thread so a single prefix scan emits the picks in ascending cache order.
enum Qwen4CompactSelection {
    private static let wideRows =
        ProcessInfo.processInfo.environment["AFM_QWEN4_WIDE_SELECTION"] == "1"
    private static let enabled =
        ProcessInfo.processInfo.environment["AFM_QWEN4_COMPACT_QSA"] != "0"
    private static let threads = 1024
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_compact_selection",
        inputNames: ["scores"], outputNames: ["ids"],
        source: """
            constexpr uint bins = 256;
            constexpr uint groups = 32;
            threadgroup atomic_uint hist[bins];
            threadgroup uint totals[groups];
            threadgroup uint2 pick[4];
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint n = scores_shape[1];
            const uint first = tid * ITEMS;
            uint keys[ITEMS];
            #pragma unroll
            for (uint j = 0; j < ITEMS; ++j) {
                uint i = first + j;
                float v = i < n ? scores[i] : 0.0f;
                // Preserve the FP32 multiply rounding before subtracting,
                // as in the two eager MLX operations.
                volatile float offset = float(i) * 1.0e-7f;
                v -= offset;
                uint u = as_type<uint>(v);
                uint key = isnan(v) ? 0xffffffffu : (v == 0.0f ? 0x80000000u :
                    ((u >> 31) ? ~u : (u | 0x80000000u)));
                keys[j] = i < n ? key : 0u;
            }
            // Scan most significant byte first. Only the bucket containing
            // the 512th key contributes to the next pass.
            uint need = 512u, prefix = 0u, mask = 0u;
            for (uint pass = 0; pass < 4; ++pass) {
                const uint shift = 24u - pass * 8u;
                if (tid < bins) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j = 0; j < ITEMS; ++j) {
                    const uint key = keys[j];
                    if (first + j < n && (key & mask) == prefix) {
                        const uint d = (key >> shift) & (bins - 1);
                        atomic_fetch_add_explicit(&hist[d], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    constexpr uint chunk = bins / 32;
                    uint counts[chunk], sum = 0;
                    #pragma unroll
                    for (uint j = 0; j < chunk; ++j) {
                        uint b = bins - 1 - lane * chunk - j;
                        uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        counts[j] = cnt;
                        sum += cnt;
                    }
                    uint above = simd_prefix_exclusive_sum(sum);
                    #pragma unroll
                    for (uint j = 0; j < chunk; ++j) {
                        if (above < need && need <= above + counts[j])
                            pick[pass] = uint2(bins - 1 - lane * chunk - j, need - above);
                        above += counts[j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint2 p = pick[pass];
                prefix |= p.x << shift;
                mask |= (bins - 1) << shift;
                need = p.y;
            }
            // The low half counts keys above the cutoff, the high half
            // counts ties. At most 16384 keys means no carry between halves.
            uint packed = 0;
            #pragma unroll
            for (uint j = 0; j < ITEMS; ++j)
                packed += keys[j] > prefix ? 1u : (keys[j] == prefix ? 65536u : 0u);
            uint prev = simd_prefix_exclusive_sum(packed);
            uint total = simd_sum(packed);
            if (!lane) totals[sg] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint partial = lane < groups && lane < sg ? totals[lane] : 0u;
            prev += simd_sum(partial);
            #pragma unroll
            for (uint j = 0; j < ITEMS; ++j) {
                uint gt = prev & 65535u, eq = prev >> 16;
                uint pos = gt + min(eq, need);
                if (keys[j] > prefix || (keys[j] == prefix && eq < need)) {
                    if (pos < 512) ids[pos] = int(first + j);
                }
                prev += keys[j] > prefix ? 1u : (keys[j] == prefix ? 65536u : 0u);
            }
        """)

    static func call(_ scores: MLXArray, wide: Bool = wideRows) -> MLXArray? {
        // Bound register use to 16 keys per lane. Larger histories retain
        // the general radix fallback. Keep the input width a runtime value.
        let limit = wide ? 16 * threads : 4 * threads
        guard enabled, Qwen4ExpQSAVerifyRadixSelection.byteDigitsEnabled,
              scores.ndim == 2, scores.dim(0) == 1, (513...limit).contains(scores.dim(1)),
              scores.dtype == .float32, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let items = (scores.dim(1) + threads - 1) / threads
        return kernel([scores], template: [("ITEMS", items)],
            grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1, 1, 512]], outputDTypes: [.int32], cacheConfiguration: true)[0]
    }
}
