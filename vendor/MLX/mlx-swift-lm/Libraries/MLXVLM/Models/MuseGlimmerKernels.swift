// Copyright © 2023-2026 Apple Inc.
// See ../../../../mlx-swift/Source/Cmlx/mlx/LICENSE for the MIT license.
// Adapted from MLX 0.33.0 (MIT), backend/metal/kernels/quantized.h,
// steel/attn/kernels/steel_attention.h, sdpa_vector.h and unary_ops.h.
// Keep these inference paths local to Muse until the vendored MLX is updated.

import MLX
import MLXLMCommon
import MLXNN

/// Glimmer 30B on M3 Ultra. Rounding in the packed affine bias correction,
/// sigmoid and partial attention reductions can change greedy sampling.
enum MuseGlimmerKernels {
    static let supported: Bool = {
        #if canImport(Metal)
        return HardwareInfo.isModelOwnedCompiledDecodeSupported
            && GPU.deviceInfo().architecture == "applegpu_g15d"
        #else
        return false
        #endif
    }()

    private static let gateKernel = MLXFast.metalKernel(
        name: "muse_gate", inputNames: ["gate", "values"], outputNames: ["result"],
        source: """
            uint i = thread_position_in_grid.x;
            T x = gate[i];
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            T s = (x < 0) ? y : 1 - y;
            T g = SiLU ? T(x * s) : s;
            result[i] = g * values[i];
            """)

    static func gate(_ g: MLXArray, _ values: MLXArray, swish: Bool, inference: Bool) -> MLXArray {
        guard inference, supported, g.dtype == .bfloat16, values.dtype == g.dtype,
              g.shape == values.shape, g.size > 0, Device.defaultDevice().deviceType == .gpu
        else { return (swish ? silu(g) : sigmoid(g)) * values }
        return gateKernel(
            [g, values], template: [("T", g.dtype), ("SiLU", swish)],
            grid: (g.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [g.shape], outputDTypes: [g.dtype])[0]
    }

    static func linear(_ layer: Linear, _ x: MLXArray, inference: Bool) -> MLXArray {
        guard inference, supported, x.dim(1) <= 16,
              type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
              q.bias == nil, q.mode == .affine,
              let y = project(x, q.weight, q.scales, q.biases, q.groupSize, q.bits)
        else { return layer(x) }
        return y
    }

    static func project(
        _ x: MLXArray, _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray?,
        _ groupSize: Int, _ bits: Int
    ) -> MLXArray? {
        guard supported, bits == 4, groupSize == 64, let biases,
              x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16, w.dtype == .uint32,
              scales.dtype == x.dtype, biases.dtype == x.dtype, w.ndim == 2,
              Device.defaultDevice().deviceType == .gpu else { return nil }
        let m = x.dim(1), k = x.dim(2), n = w.dim(0)
        guard k >= 4096, k.isMultiple(of: 512), n > 0, n.isMultiple(of: 8),
              w.dim(1) == k / 8, scales.shape == [n, k / 64], biases.shape == scales.shape
        else { return nil }
        if m == 1 {
            let rows = k == 6656 || k == 4096 ? 2 : 4
            return decode(
                [x, w, scales, biases], template: [("K", k), ("Rows", rows)],
                grid: (64, n / (2 * rows), 1), threadGroup: (64, 1, 1),
                outputShapes: [[1, m, n]], outputDTypes: [x.dtype])[0]
        }
        guard (4...16).contains(m), n >= 4096, n.isMultiple(of: 16) else { return nil }
        // For a single 8-row tile, reuse each loaded input across four
        // groups of eight output columns. Keep the reduction order intact.
        let columns = m <= 8 && n.isMultiple(of: 32) ? 32 : 16
        return smallBatch(
            [x, w, scales, biases], template: [("T", x.dtype), ("TM", m > 8 ? 2 : 1), ("BN", columns)],
            grid: (32 * (n / columns), 4, 1), threadGroup: (32, 4, 1),
            outputShapes: [[1, m, n]], outputDTypes: [x.dtype])[0]
    }

    // Two or four output rows per simdgroup. Convert each input *before* the
    // four-way addition. Adding in BF16 loses bits in the bias term.
    private static let decode = MLXFast.metalKernel(
        name: "muse_qmv", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint row = Rows * (2 * threadgroup_position_in_grid.y + simdgroup_index_in_threadgroup);
            float result[Rows] = {};
            for (int block = 0; block < K; block += 512) {
                int j = block + 16 * lane;
                float v[16], sum = 0;
                for (int i = 0; i < 16; i += 4) {
                    sum += float(x[j+i]) + float(x[j+i+1]) + float(x[j+i+2]) + float(x[j+i+3]);
                    v[i] = x[j+i];
                    v[i+1] = x[j+i+1] / 16.0f;
                    v[i+2] = x[j+i+2] / 256.0f;
                    v[i+3] = x[j+i+3] / 4096.0f;
                }
                for (int r = 0; r < Rows; ++r) {
                    auto p = (const device ushort*)(w + (row+r) * (K/8) + j/8);
                    int g = (row+r) * (K/64) + j/64;
                    float dot = 0;
                    for (int t = 0; t < 4; ++t) {
                        dot += v[t*4] * (p[t] & 15) + v[t*4+1] * (p[t] & 240)
                             + v[t*4+2] * (p[t] & 3840) + v[t*4+3] * (p[t] & 61440);
                    }
                    result[r] += float(scales[g]) * dot + sum * float(biases[g]);
                }
            }
            for (int r = 0; r < Rows; ++r) {
                float total = simd_sum(result[r]);
                if (!lane) y[row+r] = bfloat16_t(total);
            }
            """)

    // Four simdgroups reduce the K dimension of a 16- or 32-column output tile.
    private static let steel = "#include <mlx/steel_attention.h>\n"
    private static let smallBatch = MLXFast.metalKernel(
        name: "muse_affine_mma", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"], source: """
            constexpr int bits = 4, group_size = 64, WK = 4;
            const int M = x_shape[1], K = x_shape[2], N = w_shape[0];
            using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
            using frag_t = typename Frag::frag_type;
            constexpr int BK = 128;
            constexpr short TN = BN / 8;
            // The lane's 32 values take bits words
            constexpr short words = bits;

            const short2 coord = Frag::get_coord(thread_index_in_simdgroup);
            const short fn = coord.x;
            const short fm = coord.y;
            const int row_bytes = K / 8 * bits;
            const int row_scales = K / group_size;

            const int y_col = threadgroup_position_in_grid.x * BN;
            auto wl = (const device uint8_t*)w +
                (y_col + fm) * static_cast<int64_t>(row_bytes) + 2 * fn * bits;
            const int64_t s_off =
                (y_col + fm) * static_cast<int64_t>(row_scales) + 16 * fn / group_size;
            scales += s_off;
            biases += s_off;
            x += fn * static_cast<int64_t>(K) + 16 * fm;

            bool x_rows[TM][2];
            frag_t C[TN][TM];
            STEEL_PRAGMA_UNROLL
            for (short mt = 0; mt < TM; mt++) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < 2; j++) {
                x_rows[mt][j] = 8 * mt + fn + j < M;
              }
              STEEL_PRAGMA_UNROLL
              for (short t = 0; t < TN; t++) {
                C[t][mt] = frag_t(0);
              }
            }

            for (int k = simdgroup_index_in_threadgroup * BK; k < K; k += WK * BK) {
              vec<T, 8> xs[TM][2][2];
              STEEL_PRAGMA_UNROLL
              for (short mt = 0; mt < TM; mt++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 2; j++) {
                  const device T* xr = x + (8 * mt + j) * static_cast<int64_t>(K) + k;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<T, 8>*)(xr + 8 * h)
                                                 : vec<T, 8>(0);
                  }
                }
              }
              uint ws[TN][words];
              float sc[TN];
              float bs[TN];
              STEEL_PRAGMA_UNROLL
              for (short t = 0; t < TN; t++) {
                const device uint8_t* wt =
                    wl + 8 * t * static_cast<int64_t>(row_bytes) + k / 8 * bits;
                {
                  STEEL_PRAGMA_UNROLL
                  for (short l = 0; l < words; l += 4) {
                    const uint4 v = *(const device uint4*)(wt + 4 * l);
                    ws[t][l] = v.x;
                    ws[t][l + 1] = v.y;
                    ws[t][l + 2] = v.z;
                    ws[t][l + 3] = v.w;
                  }
                }
                const int64_t si =
                    8 * t * static_cast<int64_t>(row_scales) + k / group_size;
                sc[t] = float(scales[si]);
                bs[t] = float(biases[si]);
              }

              STEEL_PRAGMA_UNROLL
              for (short g = 0; g < 4; g++) {
                frag_t b[4][TM];
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 4; i++) {
                  const short f = 4 * g + i;
                  STEEL_PRAGMA_UNROLL
                  for (short mt = 0; mt < TM; mt++) {
                    b[i][mt] = frag_t(
                        float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
                  }
                }
                STEEL_PRAGMA_UNROLL
                for (short t = 0; t < TN; t++) {
                  // p[i] holds weights 4g+i and 16+4g+i of the lane. With 0x6400 set
                  // each half reads as 1024 + q, and taking 1024 off again is exact.
                  uint p[4];
                  {
                    const uint lo = ws[t][g / 2];
                    const uint hi = ws[t][2 + g / 2];
                    const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16)
                                                : (lo >> 16) | (hi & 0xffff0000);
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < 4; i++) {
                      p[i] = (q >> (4 * i)) & 0x000f000f;
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short i = 0; i < 4; i++) {
                    const half2 v = as_type<half2>(p[i] | 0x64006400) - half2(1024.0h);
                    frag_t a(
                        fma(float(v.x), sc[t], bs[t]), fma(float(v.y), sc[t], bs[t]));
                    STEEL_PRAGMA_UNROLL
                    for (short mt = 0; mt < TM; mt++) {
                      Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
                    }
                  }
                }
              }
            }

            constexpr int tile_elems = TN * TM * 2;
            threadgroup float Ps[(WK - 1) * tile_elems * 32];
            if (simdgroup_index_in_threadgroup > 0) {
              threadgroup float* p = Ps + (simdgroup_index_in_threadgroup - 1) * tile_elems * 32 + thread_index_in_simdgroup;
              STEEL_PRAGMA_UNROLL
              for (short t = 0; t < TN; t++) {
                STEEL_PRAGMA_UNROLL
                for (short mt = 0; mt < TM; mt++) {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < 2; j++) {
                    p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
                  }
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simdgroup_index_in_threadgroup == 0) {
              for (int s = 0; s < WK - 1; s++) {
                const threadgroup float* p = Ps + s * tile_elems * 32 + thread_index_in_simdgroup;
                STEEL_PRAGMA_UNROLL
                for (short t = 0; t < TN; t++) {
                  STEEL_PRAGMA_UNROLL
                  for (short mt = 0; mt < TM; mt++) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 2; j++) {
                      C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
                    }
                  }
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short mt = 0; mt < TM; mt++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 2; j++) {
                  if (x_rows[mt][j]) {
                    device T* yr =
                        y + (8 * mt + fn + j) * static_cast<int64_t>(N) + y_col + fm;
                    STEEL_PRAGMA_UNROLL
                    for (short t = 0; t < TN; t++) {
                      yr[8 * t] = static_cast<T>(C[t][mt][j]);
                    }
                  }
                }
              }
            }
            """, header: steel)

    // With 16 query heads per KV head, 3...8 query tokens exceed MLX 0.32's
    // vector limit. Split the cached keys as in MLX 0.33 and reduce in FP32.
    static func attention(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float, sliding: Bool = false
    ) -> MLXArray? {
        guard supported, Device.defaultDevice().deviceType == .gpu, q.dtype == .bfloat16,
              k.dtype == q.dtype, v.dtype == q.dtype, q.ndim == 4, k.ndim == 4,
              q.shape == [1, 32, q.dim(2), 128], (3...8).contains(q.dim(2)),
              k.shape == [1, 2, k.dim(2), 128], k.dim(2) >= 128, k.shape == v.shape,
              !sliding || k.dim(2) <= 2047 + q.dim(2)
        else { return nil }
        let m = q.dim(2), rows = (m * 16 + 31) / 32
        let tiles = (k.dim(2) + 31) / 32
        let target = 160 / (2 * rows)
        let span = (tiles + target - 1) / target
        let blocks = (tiles + span - 1) / span
        let shape = [1, 32, m, blocks]
        let parts = split(
            [q, k, v, MLXArray(scale), MLXArray(Int32(span))], template: [("T", q.dtype), ("Sliding", sliding)],
            grid: (32 * blocks * rows, 16, 1), threadGroup: (32, 8, 1),
            outputShapes: [shape + [128], shape, shape],
            outputDTypes: [.float32, .float32, .float32])
        return reduce(
            parts + [MLXArray(Int32(blocks))], template: [("T", q.dtype)],
            grid: (32 * m, 32, 1), threadGroup: (32, 1, 1),
            outputShapes: [q.shape], outputDTypes: [q.dtype])[0]
    }

    private static let split = MLXFast.metalKernel(
        name: "muse_split", inputNames: ["Q", "K", "V", "scaleIn", "split_blocks"],
        outputNames: ["O", "sums", "maxs"], source: """
            using AccumType = float;
            constexpr int BQ = 32, BK = 32, BD = 128, WM = 4, WN = 2;
            const int kL = K_shape[2];
            constexpr short kFragSize = 8;
            constexpr int BV = BD;
            static_assert(WN == 1 || WN == 2, "A row tile spans one or two simdgroups");
            static_assert(BQ == WM * kFragSize, "Each simdgroup takes one row tile");

            const int qL = Q_shape[2];
            const int gqa = 16;
            const int n_rows = gqa * qL;
            const int row_blocks = (n_rows + BQ - 1) / BQ;

            const int split = threadgroup_position_in_grid.x / row_blocks;
            const int blocks = threadgroups_per_grid.x / row_blocks;
            const int tq = BQ * (threadgroup_position_in_grid.x % row_blocks);
            const int kv_head = threadgroup_position_in_grid.y;
            const int batch = threadgroup_position_in_grid.z;

            constexpr short padK = 16 / sizeof(T);
            constexpr short padV = 16 / sizeof(T);
            constexpr short LDK_tgp = BK + padK;
            constexpr short LDV_tgp = BV + padV;
            constexpr short tgp_mem_0 = (BK + padK) * (BD);
            constexpr short tgp_mem_1 = BK * (BV + padV);
            constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;

            threadgroup T KV_smem[tgp_mem_s];
            threadgroup T* Ks = KV_smem;
            threadgroup T* Vs = KV_smem;

            const int kb_start = split * split_blocks;
            const int kb_end = min(kb_start + split_blocks, ((kL + BK - 1) / BK));

            K += batch * K_strides[0] + kv_head * K_strides[1] +
                int64_t(kb_start) * BK * K_strides[2];
            V += batch * V_strides[0] + kv_head * V_strides[1] +
                int64_t(kb_start) * BK * V_strides[2];

            constexpr short kThreads = WM * WN * 32;
            constexpr short kLoadThreads =
                kThreads >= 256 ? 256 : (kThreads >= 128 ? 128 : kThreads);
            const bool loads =
                kThreads == kLoadThreads || simdgroup_index_in_threadgroup * 32 < kLoadThreads;

            using KBlockLoader = BlockLoaderT<
                /* typename T = */ T,
                /* short BROWS = */ BK,
                /* short BCOLS = */ BD,
                /* short kDstStrRow = */ 1,
                /* short kDstStrCol = */ LDK_tgp,
                /* short reduction_dim = */ 0,
                /* short tgp_size = */ kLoadThreads>;

            using VBlockLoader = BlockLoaderT<
                /* typename T = */ T,
                /* short BROWS = */ BK,
                /* short BCOLS = */ BV,
                /* short kDstStrRow = */ LDV_tgp,
                /* short kDstStrCol = */ 1,
                /* short reduction_dim = */ 0,
                /* short tgp_size = */ kLoadThreads>;

            KBlockLoader loader_k(
                K, K_strides[2], Ks, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            VBlockLoader loader_v(
                V, V_strides[2], Vs, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);

            const AccumType scale = scaleIn * M_LOG2E_F;

            using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
            using MMAFrag_in_t = BaseMMAFrag<T, kFragSize, kFragSize>;

            constexpr int TK = BK / kFragSize;
            constexpr int TD = BD / kFragSize;
            constexpr int TDh = TD / WN;
            constexpr int BDh = BD / WN;
            constexpr int TVh = BV / (kFragSize * WN);
            constexpr int BVh = BV / WN;

            MMATile<T, 1, TK, MMAFrag_in_t> Ktile;
            MMATile<AccumType, 1, TK, MMAFrag_acc_t> Stile;
            MMATile<T, 1, 1, MMAFrag_in_t> Vtile;
            MMATile<AccumType, 1, TVh, MMAFrag_acc_t> Otile;
            MMATile<T, 1, 1, MMAFrag_in_t> Qtiles[TDh];

            Otile.clear();

            const short2 simd_coord = MMAFrag_acc_t::get_coord(thread_index_in_simdgroup);
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short row_group = simdgroup_index_in_threadgroup / WN;
            const short d_half = simdgroup_index_in_threadgroup % WN;
            const short tm = kFragSize * row_group;

            const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
            const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
            constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

            const int row = tq + tm + sm;
            const int r = row % qL;
            const int q_pos = (kL - qL) + r;
            const bool row_valid = row < n_rows;
            const device T* q_src = Q + batch * Q_strides[0] +
                (kv_head * gqa + row / qL) * Q_strides[1] +
                r * Q_strides[2] + d_half * BDh + sn;
            STEEL_PRAGMA_UNROLL
            for (short dd = 0; dd < TDh; dd++) {
              if (row_valid) {
                MMAFrag_in_t::load(
                    Qtiles[dd].frag_at(0, 0),
                    q_src + dd * kFragSize,
                    Q_strides[2],
                    Int<1>{});
              } else {
                Qtiles[dd].frag_at(0, 0) = typename MMAFrag_in_t::frag_type(0);
              }
            }

            AccumType max_score = Limits<AccumType>::finite_min;
            AccumType sum_score = 0;

            for (int kb = kb_start; kb < kb_end; kb++) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (loads) {
                if ((kL % BK != 0) && kb == ((kL / BK))) {
                  loader_k.load_safe(short2(BD, (kL % BK)));
                } else {
                  loader_k.load_unsafe();
                }
              }

              Stile.clear();

              threadgroup_barrier(mem_flags::mem_threadgroup);

              STEEL_PRAGMA_UNROLL
              for (short dd = 0; dd < TDh; dd++) {
                simdgroup_barrier(mem_flags::mem_none);
                Ktile.template load<T, 1, 1, LDK_tgp, 1>(
                    &Ks[Ks_offset + dd * Ks_tile_stride]);
                simdgroup_barrier(mem_flags::mem_none);
                tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
              }

              if constexpr (WN == 2) {
                constexpr int s_xchg_stride = decltype(Stile)::kElemsPerTile * 32;
                constexpr int s_xchg_size = WM * WN * s_xchg_stride;
                static_assert(
                    s_xchg_size * sizeof(AccumType) <= tgp_mem_s * sizeof(T),
                    "The score exchange must fit in KV_smem");

                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup AccumType* s_xchg =
                    reinterpret_cast<threadgroup AccumType*>(KV_smem);
                threadgroup AccumType* slot =
                    s_xchg + (row_group * WN + d_half) * s_xchg_stride;
                const short base = short(thread_index_in_simdgroup) * decltype(Stile)::kElemsPerTile;

                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
                  slot[base + ii] = Stile.elems()[ii];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const threadgroup AccumType* peer =
                    s_xchg + (row_group * WN + 1 - d_half) * s_xchg_stride;
                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
                  Stile.elems()[ii] += peer[base + ii];
                }
              }

              STEEL_PRAGMA_UNROLL
              for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
                Stile.elems()[ii] *= scale;
              }

              using stile_t = decltype(Stile);
              constexpr auto neg_inf = Limits<AccumType>::finite_min;

              if ((kL % BK != 0) && kb == ((kL / BK))) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < stile_t::kTileCols; j++) {
                  short col_pos = sn + (j * stile_t::kFragCols);
                  STEEL_PRAGMA_UNROLL
                  for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
                    if ((col_pos + jj) >= (kL % BK)) {
                      Stile.frag_at(0, j)[jj] = neg_inf;
                    }
                  }
                }
              }

              // A rotating cache keeps at most 2047 previous tokens.
              // Only the first tile can have expired keys in an 8-row block.
              if ((kb + 1) * BK > (kL - qL) + 1 || (Sliding && kb == 0 && kL > 2048)) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < stile_t::kTileCols; j++) {
                  const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
                  STEEL_PRAGMA_UNROLL
                  for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
                    if (q_pos < (col_pos + jj) || (Sliding && q_pos >= col_pos + jj + 2048)) {
                      Stile.frag_at(0, j)[jj] = neg_inf;
                    }
                  }
                }
              }

              threadgroup_barrier(mem_flags::mem_threadgroup);

              if (loads) {
                if ((kL % BK != 0) && kb == ((kL / BK))) {
                  loader_v.load_safe(short2(BV, (kL % BK)));
                } else {
                  loader_v.load_unsafe();
                }
              }

              AccumType new_max = max_score;
              Stile.template row_reduce<MaxOp>(&new_max);
              Stile.template row_bin_op<ExpSubOp>(&new_max);
              AccumType factor = fast::exp2(max_score - new_max);
              max_score = new_max;

              AccumType sum_score_tmp = 0;
              Stile.template row_reduce<SumOp>(&sum_score_tmp);
              sum_score = sum_score * factor + sum_score_tmp;

              Otile.template row_bin_op<MulOp>(&factor);

              threadgroup_barrier(mem_flags::mem_threadgroup);

              STEEL_PRAGMA_UNROLL
              for (short id = 0; id < TVh; id++) {
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < TK; ik++) {
                  simdgroup_barrier(mem_flags::mem_none);
                  Vtile.template load<T, 1, 1, LDV_tgp, 1>(
                      &Vs[Vs_offset + ik * kFragSize * LDV_tgp + id * kFragSize]);
                  simdgroup_barrier(mem_flags::mem_none);
                  MMAFrag_acc_t::mma(
                      Otile.frag_at(0, id),
                      Stile.frag_at(0, ik),
                      Vtile.frag_at(0, 0),
                      Otile.frag_at(0, id));
                }
              }

              loader_k.next();
              loader_v.next();
            }

            AccumType keep = (max_score == Limits<AccumType>::finite_min) ? 0 : 1;
            sum_score *= keep;
            Otile.template row_bin_op<MulOp>(&keep);

            if (!row_valid) {
              return;
            }

            const int64_t idx = (int64_t(batch) * 32 + kv_head * gqa) * qL + row;
            if (d_half == 0 && sn == 0) {
              sums[idx * blocks + split] = sum_score;
              maxs[idx * blocks + split] = max_score * M_LN2_F;
            }

            O += (idx * blocks + split) * BD + d_half * BVh + sn;
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < TVh; id++) {
              STEEL_PRAGMA_UNROLL
              for (short jj = 0; jj < 2; jj++) {
                O[id * kFragSize + jj] = Otile.frag_at(0, id)[jj];
              }
            }
            """, header: steel)

    private static let reduce = MLXFast.metalKernel(
        name: "muse_split_reduce", inputNames: ["partials", "sums", "maxs", "blocks"],
        outputNames: ["out"], source: """
            constexpr int D = 128;
            constexpr int BN = 32;
            constexpr int elem_per_thread = (D + BN - 1) / BN;
            constexpr bool full_lanes = D % BN == 0;
            const int lane_elems = full_lanes
                ? elem_per_thread
                : clamp(D - int(thread_index_in_simdgroup) * elem_per_thread, 0, elem_per_thread);

            typedef float U;

            const int q_seq_idx = threadgroup_position_in_grid.x;
            const int head_idx = threadgroup_position_in_grid.y;
            const int batch_idx = threadgroup_position_in_grid.z;
            const int64_t row =
                (int64_t(batch_idx) * threadgroups_per_grid.y + head_idx) * threadgroups_per_grid.x + q_seq_idx;
            partials += row * blocks * D + thread_index_in_simdgroup * elem_per_thread;
            sums += row * blocks;
            maxs += row * blocks;
            out += row * D + thread_index_in_simdgroup * elem_per_thread;

            U max_score = Limits<U>::finite_min;
            for (int b = thread_index_in_simdgroup; b < blocks; b += BN) {
              max_score = max(max_score, maxs[b]);
            }
            max_score = simd_max(max_score);

            U sum_exp_score = 0;
            for (int b = thread_index_in_simdgroup; b < blocks; b += BN) {
              sum_exp_score += fast::exp(maxs[b] - max_score) * sums[b];
            }
            sum_exp_score = simd_sum(sum_exp_score);

            U o[elem_per_thread] = {0};
            for (int b = 0; b < blocks; b++) {
              U factor = fast::exp(maxs[b] - max_score);
              for (int i = 0; i < elem_per_thread; i++) {
                if (full_lanes || i < lane_elems) {
                  o[i] += factor * static_cast<U>(partials[i]);
                }
              }
              partials += D;
            }

            U scale = sum_exp_score == 0 ? 0 : 1 / sum_exp_score;
            for (int i = 0; i < elem_per_thread; i++) {
              if (full_lanes || i < lane_elems) {
                out[i] = static_cast<T>(o[i] * scale);
              }
            }
            """)
}
