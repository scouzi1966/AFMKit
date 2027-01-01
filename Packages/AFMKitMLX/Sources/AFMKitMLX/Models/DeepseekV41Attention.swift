import Foundation
import MLX
import MLXLLM

/// Per-sequence CED state for DeepSeek-V4.1-Flash. Only the KV producers
/// own compressed tensors. All 40 layers have their own sliding window.
final class V41AttentionCache {
    fileprivate let decodeSplit = ProcessInfo.processInfo.environment["AFM_V41_SPLIT_ONE"] == "1"
    private let tileIndex = ProcessInfo.processInfo.environment["AFM_V41_INDEX_TILE"] == "1"
    private let fuseIndex = ProcessInfo.processInfo.environment["AFM_V41_INDEX"] == "1"
    fileprivate var windows = [Int: MLXArray]()
    fileprivate var pending = [Int: MLXArray]()
    fileprivate var compressed = [Int: MLXArray]()
    fileprivate var indexKeys = [Int: MLXArray]()

    // An index source publishes its selection to the next layers until
    // another source replaces it. These two tensors never cross a chunk.
    fileprivate var selection: V41AttentionMath.Memory?
    fileprivate var candidates: MLXArray?

    // Each encoder chunk has its own selection, even when experts run together.
    struct ChunkSelection {
        fileprivate var memory: V41AttentionMath.Memory?
        fileprivate var candidates: MLXArray?
    }

    func attendChunk(
        _ qkv: V41Projections, input: MLXArray, layer: Int, offset: Int,
        weights: V41Weights, state: inout ChunkSelection
    ) -> MLXArray {
        candidates = state.candidates
        selection = state.memory
        let values = qkv.attend(input, layer: layer, offset: offset, weights: weights, cache: self, grouped: true)
        state.memory = selection
        state.candidates = candidates
        candidates = nil
        selection = nil
        return values
    }

    let frequencies = 1 / DeepseekV4Math.yarnInvFreq(
        dim: 64, base: 160_000, maxPos: 0, origMaxPos: 65_536,
        factor: 16, betaFast: 32, betaSlow: 1)

    // During verification keep the pre-eviction windows and the compressor
    // inputs. A rejected suffix can include half of a pooled pair.
    fileprivate private(set) var verifying = false
    private var trialRows = [Int: MLXArray]()
    private var trialGroups = [Int: (rows: MLXArray, ratio: Int)]()

    func beginVerification() {
        precondition(!verifying)
        verifying = true
    }

    func finishVerification(discard: Int) {
        precondition(verifying && discard >= 0)
        if discard > 0 {
            for (layer, rows) in trialRows {
                let end = rows.dim(0) - discard
                windows[layer] = rows[max(0, end - 127)..<end]
            }
            for (layer, group) in trialGroups {
                let end = group.rows.dim(0) - discard
                let removed = group.rows.dim(0) / group.ratio - end / group.ratio
                let remainder = end % group.ratio
                pending[layer] = remainder == 0 ? nil : group.rows[(end - remainder)..<end]
                if removed > 0, let bank = compressed[layer], let keys = indexKeys[layer] {
                    let keep = bank.dim(0) - removed
                    compressed[layer] = keep == 0 ? nil : bank[..<keep]
                    indexKeys[layer] = keep == 0 ? nil : keys[..<keep]
                }
            }
        }
        trialGroups.removeAll(keepingCapacity: true)
        trialRows.removeAll(keepingCapacity: true)
        candidates = nil
        selection = nil
        verifying = false
    }

    func materialize() {
        selection = nil
        candidates = nil
        let carried = [windows, pending, compressed, indexKeys].flatMap { Array($0.values) }
        if !carried.isEmpty { MLX.eval(carried) }
    }

    /// Keep the 127 preceding tokens. The query itself is the last slot
    /// of its 128-token window, even when it opens a new prefill chunk.
    func appendWindow(
        _ kv: MLXArray, layer: Int, direct: Bool = V41AttentionMath.directPrefill
    ) -> V41AttentionMath.Memory {
        let rows = windows[layer].map { concatenated([$0, kv]) } ?? kv
        if verifying { trialRows[layer] = rows }
        let count = rows.dim(0)
        let length = kv.dim(0)
        windows[layer] = count > 127 ? rows[(count - 127)...] : rows
        let keys = rows.asType(.float32)
        if length == 1 { return .init(keys: keys, visible: nil) }
        if count <= 128 {
            let last = arange(count - length, count).reshaped(length, 1)
            return .init(keys: keys, visible: arange(count) .<= last)
        }
        // The windows overlap by 127 rows. Share their storage so a 512
        // token prefill needs only 639 rows instead of 65,536 per layer.
        let pad = 127 - (count - length)
        let aligned = pad == 0 ? keys : padded(keys, widths: [[pad, 0], 0])
        let dim = rows.dim(-1)
        let view = asStrided(aligned, [length, 128, dim], strides: [dim, dim, 1])
        let mask = pad == 0 ? nil : (arange(128) + arange(length).reshaped(length, 1) .>= pad)
        let source: MLXArray?
        if direct && length >= 128 && dim == 512 && rows.dtype == .bfloat16 {
            source = pad == 0 ? rows : padded(rows, widths: [[pad, 0], 0])
        } else {
            source = nil
        }
        return .init(keys: view, visible: mask, source: source)
    }

    /// Return complete, aligned groups only. Keeping the input of a
    /// partial pair avoids projecting it twice during single-token decode.
    func completeGroups(_ x: MLXArray, layer: Int, ratio: Int) -> MLXArray? {
        let joined = pending.removeValue(forKey: layer).map { concatenated([$0, x]) } ?? x
        if verifying { trialGroups[layer] = (joined, ratio) }
        let count = joined.dim(0)
        let full = count - count % ratio
        if full == count { return joined }
        pending[layer] = joined[full...]
        return full == 0 ? nil : joined[..<full]
    }
}

enum V41AttentionMath {
    static let directPrefill = ProcessInfo.processInfo.environment["AFM_V41_DIRECT_PREFILL"] == "1"

    struct Memory {
        // Either [K, D] shared by all queries or [T, K, D] already
        // gathered in query order. The optional mask has shape [T, K].
        let keys: MLXArray
        let visible: MLXArray?

        // Direct prefill reads the original, much smaller source. The
        // ordinary keys are a lazy fallback and remain unevaluated.
        let source: MLXArray?
        let positions: MLXArray?

        init(keys: MLXArray, visible: MLXArray?, source: MLXArray? = nil, positions: MLXArray? = nil) {
            self.keys = keys
            self.visible = visible
            self.source = source
            self.positions = positions
        }

        func scores(_ q: MLXArray) -> MLXArray {
            let kt = keys.ndim == 2 ? keys.transposed() : keys.transposed(0, 2, 1)
            let logits = matmul(q, kt.asType(.float32))
            guard let visible else { return logits }
            return which(visible.expandedDimensions(axis: 1), logits, -Float.infinity)
        }
    }

    // Preserve MLX's four scalars per lane and two-stage FP32 reduction.
    // Five SIMD groups read the 128 local and 512 selected scores, and
    // one more includes the sink in the denominator. Emit two contiguous
    // probability matrices directly, avoiding the concatenation and slice.
    private static let splitEnabled = ProcessInfo.processInfo.environment["AFM_V41_ATTN"] == "1"

    private static let attentionSoftmax = MLXFast.metalKernel(
        name: "afm_v41_attention_softmax",
        inputNames: ["localScores", "sharedScores", "sinks", "mask"],
        outputNames: ["lp", "gp"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint row = tid / 192;
            uint idx = tid % 192;
            uint lane = idx % 32;
            uint group = idx / 32;
            threadgroup float partial[6];
            float values[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint col = 4 * idx + i;
                if (col < 128) values[i] = localScores[row * 128 + col];
                else if (col < 640 && (!Masked || mask[(row / 64) * 512 + col - 128]))
                    values[i] = sharedScores[row * 512 + col - 128];
                else values[i] = col == 640 ? sinks[row % 64] : -INFINITY;
            }
            float x = metal::max(metal::max(values[0], values[1]), metal::max(values[2], values[3]));
            float blockMax = simd_max(x);
            if (lane == 0) partial[group] = blockMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float maximum = simd_max(lane < 6 ? partial[lane] : -INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0;
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                values[i] = metal::fast::exp(values[i] - maximum);
                sum += values[i];
            }
            float blockSum = simd_sum(sum);
            if (lane == 0) partial[group] = blockSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inverse = 1.0f / simd_sum(lane < 6 ? partial[lane] : 0.0f);
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint col = 4 * idx + i;
                if (col < 128) lp[row * 128 + col] = values[i] * inverse;
                else if (col < 640) gp[row * 512 + col - 128] = values[i] * inverse;
            }
            """)

    private static func normalizeScores(
        _ l: MLXArray, _ g: MLXArray, sinks: MLXArray, mask: MLXArray?
    ) -> [MLXArray] {
        attentionSoftmax(
            [l, g, sinks, mask ?? sinks], template: [("Masked", mask != nil)],
            grid: (l.dim(0) * 64 * 192, 1, 1), threadGroup: (192, 1, 1),
            outputShapes: [l.shape, g.shape], outputDTypes: [.float32, .float32], cacheConfiguration: true)
    }

    static func attendSplit(_ q: MLXArray, local: Memory, shared: Memory, sinks: MLXArray) -> MLXArray {
        let query = q.asType(.float32) * (1 / sqrt(Float(q.dim(-1))))
        let l = local.scores(query)
        let g = Memory(keys: shared.keys, visible: nil).scores(query)
        let probs = normalizeScores(l, g, sinks: sinks, mask: shared.visible)
        let window = matmul(probs[0], local.keys)
        return addMM(window, probs[1], shared.keys).asType(q.dtype)
    }

    // For prefill, read each FP4-rounded BF16 bank directly. The 512
    // selected rows are indexed per query. Local windows are consecutive
    // slices of one padded bank. In both cases accumulate in FP32.
    // Each SIMD group covers 32 heads by 16 output columns.
    private static let prefillKernel = MLXFast.metalKernel(
        name: "afm_v41_prefill_attention",
        inputNames: ["x", "bank", "ids", "window"], outputNames: ["out"],
        source: """
            constexpr uint Width = Score ? Count : 512;
            constexpr uint Depth = Score ? 512 : Count;
            constexpr bool Indexed = Count == 512;
            uint lane = thread_position_in_grid.x % 32;
            uint tile = thread_position_in_grid.x / 32;
            uint h = tile / (Width / 16) * 32;
            uint col = tile % (Width / 16) * 16;
            uint token = thread_position_in_grid.y;
            uint r = ((lane / 4) & 4) + ((lane / 2) & 3);
            uint c = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
            auto input = x + token * 64 * Depth;
            metal::simdgroup_float8x8 acc[4][2];
            uint base[2];
            #pragma unroll
            for (uint n = 0; n < 2; n++) {
                uint pos = col + 8 * n + r;
                if (Score) base[n] = (Indexed ? uint(ids[token * 512 + pos]) : token + pos) * 512;
                #pragma unroll
                for (uint m = 0; m < 4; m++) {
                    acc[m][n] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                }
            }
            for (uint j = 0; j < Depth; j += 8) {
                metal::simdgroup_float8x8 k[2];
                uint offset = 0;
                if (!Score) offset = (Indexed ? uint(ids[token * 512 + j + r]) : token + j + r) * 512;
                #pragma unroll
                for (uint n = 0; n < 2; n++) {
                    uint id = Score ? base[n] + j + c : offset + col + n * 8 + c;
                    k[n].thread_elements()[0] = float(bank[id]);
                    k[n].thread_elements()[1] = float(bank[id + 1]);
                }
                #pragma unroll
                for (uint m = 0; m < 4; m++) {
                    metal::simdgroup_float8x8 a;
                    if (Score) {
                        // K * Q^T, scaling queries by 1/sqrt(512) before the dot.
                        auto elems = input + (h + 8 * m + c) * 512 + j + r;
                        a.thread_elements()[0] = float(elems[0]) * 0.04419417382415922f;
                        a.thread_elements()[1] = float(elems[512]) * 0.04419417382415922f;
                    } else {
                        simdgroup_load(a, reinterpret_cast<const device float*>(input)
                            + (h + 8 * m) * Depth + j, Depth);
                    }
                    #pragma unroll
                    for (uint n = 0; n < 2; n++) {
                        if (Score) simdgroup_multiply_accumulate(acc[m][n], k[n], a, acc[m][n]);
                        else simdgroup_multiply_accumulate(acc[m][n], a, k[n], acc[m][n]);
                    }
                }
            }
            #pragma unroll
            for (uint m = 0; m < 4; m++) {
                #pragma unroll
                for (uint n = 0; n < 2; n++) {
                    uint dst = (token * 64 + h + 8 * m) * Width + col + n * 8;
                    if (Score) {
                        uint id = dst + c * Width + r;
                        out[id] = Out(acc[m][n].thread_elements()[0]);
                        out[id + Width] = Out(acc[m][n].thread_elements()[1]);
                    } else {
                        uint id = dst + r * Width + c;
                        out[id] = Out(acc[m][n].thread_elements()[0] + (Indexed ? float(window[id]) : 0.f));
                        out[id + 1] = Out(acc[m][n].thread_elements()[1] + (Indexed ? float(window[id + 1]) : 0.f));
                    }
                }
            }
            """, header: "#include <metal_simdgroup_matrix>\n")

    private static func prefillProduct(
        _ x: MLXArray, bank: MLXArray, positions: MLXArray?, score: Bool, window: MLXArray? = nil
    ) -> MLXArray {
        let count = positions == nil ? 128 : 512
        let width = score ? count : 512
        let dtype: DType = window == nil ? .float32 : .bfloat16
        return prefillKernel(
            [x, bank, positions ?? bank, window ?? x],
            template: [("Out", dtype), ("Count", count), ("Score", score)],
            grid: (64 * width / 16, x.dim(0), 1), threadGroup: (128, 1, 1),
            outputShapes: [[x.dim(0), 64, width]], outputDTypes: [dtype], cacheConfiguration: true)[0]
    }

    private static func attendPrefill(
        _ q: MLXArray, rows: MLXArray, localMask: MLXArray?,
        bank: MLXArray, positions: MLXArray, sharedMask: MLXArray?, sinks: MLXArray
    ) -> MLXArray {
        let raw = prefillProduct(q, bank: rows, positions: nil, score: true)
        let l = localMask.map { which($0.expandedDimensions(axis: 1), raw, -Float.infinity) } ?? raw
        let g = prefillProduct(q, bank: bank, positions: positions, score: true)
        let probs = normalizeScores(l, g, sinks: sinks, mask: sharedMask)
        let window = prefillProduct(probs[0], bank: rows, positions: nil, score: false)
        return prefillProduct(probs[1], bank: bank, positions: positions, score: false, window: window)
    }

    /// The sink contributes a logit but no value. Keep local and compressed
    /// banks separate to share the latter across layers without re-copying
    /// hundreds of MiB of gathered rows at every layer of a long prefill.
    static func attend(
        _ q: MLXArray, local: Memory, shared: Memory?, sinks: MLXArray,
        decodeSplit: Bool = false
    ) -> MLXArray {
        // Keep the compact 128-key matmul on the first bounded decoder window.
        // Padding it changes the order of the floating point reduction.
        if let shared, let bank = shared.source, let positions = shared.positions,
           q.shape == [128, 64, 512], q.dtype == .bfloat16, sinks.size == 64,
           local.keys.shape == [128, 512], positions.shape == [128, 512] {
            let query = q.asType(.float32) * (1 / sqrt(Float(q.dim(-1))))
            let localScores = local.scores(query)
            let globalScores = prefillProduct(q, bank: bank, positions: positions, score: true)
            let probs = normalizeScores(localScores, globalScores, sinks: sinks, mask: shared.visible)
            let window = matmul(probs[0], local.keys)
            return prefillProduct(probs[1], bank: bank, positions: positions, score: false, window: window)
        }
        if let rows = local.source, let shared, let bank = shared.source, let positions = shared.positions,
           q.dtype == .bfloat16, q.shape == [q.dim(0), 64, 512], sinks.size == 64,
           rows.shape == [q.dim(0) + 127, 512], positions.shape == [q.dim(0), 512] {
            return attendPrefill(q, rows: rows, localMask: local.visible, bank: bank, positions: positions,
                                sharedMask: shared.visible, sinks: sinks)
        }
        // A single fully visible decoder row can reuse the tiled softmax.
        // Early windows, verification and packed requests stay on their own paths.
        if decodeSplit, q.shape == [1, 64, 512], q.dtype == .bfloat16,
           local.keys.shape == [128, 512], local.visible == nil, local.keys.dtype == .float32,
           let shared, shared.keys.shape == [1, 512, 512], shared.visible == nil,
           shared.keys.dtype == .float32, sinks.size == 64, Device.defaultDevice().deviceType == .gpu {
            return attendSplit(q, local: local, shared: shared, sinks: sinks)
        }
        if splitEnabled, q.dim(0) > 1, q.dim(1) == 64, sinks.size == 64,
           local.keys.dim(-2) == 128, let shared, shared.keys.dim(-2) == 512,
           local.keys.dtype == .float32, shared.keys.dtype == .float32 {
            return attendSplit(q, local: local, shared: shared, sinks: sinks)
        }
        return attendReference(q, local: local, shared: shared, sinks: sinks)
    }

    static func attendReference(_ q: MLXArray, local: Memory, shared: Memory?, sinks: MLXArray) -> MLXArray {
        let query = q.asType(.float32) * (1 / sqrt(Float(q.dim(-1))))
        let sink = broadcast(sinks.reshaped(1, -1, 1), to: [q.dim(0), q.dim(1), 1])
        var logits = [local.scores(query)]
        if let shared { logits.append(shared.scores(query)) }
        logits.append(sink.asType(.float32))
        let probs = softmax(concatenated(logits, axis: -1), axis: -1)
        let count = local.keys.dim(-2)
        let window = matmul(probs[.ellipsis, ..<count], local.keys.asType(.float32))
        guard let shared else { return window.asType(q.dtype) }
        let global = matmul(
            probs[.ellipsis, count..<(count + shared.keys.dim(-2))],
            shared.keys.asType(.float32))
        return (window + global).asType(q.dtype)
    }

    /// Rotate only the last 32 adjacent pairs. Where the next operation
    /// consumes FP8, retain the intermediate BF16 rounding but avoid a
    /// separate pass over the entire head and a concatenation.
    private static let rotary = makeRotary(perRow: false)
    private static let rotaryRows = makeRotary(perRow: true)

    private static func makeRotary(perRow: Bool) -> MLXFast.MLXFastKernel {
        // MLX binds one-element inputs as scalars, larger ones as pointers.
        // A packed batch provides absolute token positions for each row.
        let index = perRow ? "int(offset[i / TokenSize])" : "int(i / TokenSize) + int(offset)"
        return MLXFast.metalKernel(
            name: perRow ? "afm_v41_rotary_rows" : "afm_v41_rotary",
            inputNames: ["x", "freqs", "offset"], outputNames: ["y"],
            source: """
                uint i = thread_position_in_grid.x;
                uint channel = i % Width;
                float v = float(x[i]);
                if (channel >= Width - 64) {
                    uint pair = (channel - (Width - 64)) / 2;
                    float inv = Yarn ? 1.0f / float(freqs[pair])
                                     : metal::exp2(-float(pair) * (13.28771237955f / 32.0f));
                    float position = float(\(index)) * (Inverse ? -float(Stride) : float(Stride));
                    float theta = position * inv;
                    float c = metal::fast::cos(theta);
                    float s = metal::fast::sin(theta);
                    float left = float(x[i & ~1u]);
                    float right = float(x[i | 1u]);
                    v = float(static_cast<Out>((i & 1u) ? left * s + right * c : left * c - right * s));
                }
                if (RoundFP8) {
                    \(V41Weights.roundFP8)
                } else {
                    y[i] = static_cast<Out>(v);
                }
                """)
    }

    static func rotate(
        _ x: MLXArray, offset: Int, frequencies: MLXArray?,
        stride: Int = 1, inverse: Bool = false, roundFP8: Bool = false
    ) -> MLXArray {
        rotate(x, position: MLXArray(Int32(offset)), frequencies: frequencies,
               stride: stride, inverse: inverse, roundFP8: roundFP8)
    }

    static func rotate(
        _ x: MLXArray, position: MLXArray, frequencies: MLXArray?,
        stride: Int = 1, inverse: Bool = false, roundFP8: Bool = false
    ) -> MLXArray {
        let width = x.dim(-1)
        precondition(width >= 64 && width.isMultiple(of: 32))
        precondition(position.size == 1 || (position.size == x.dim(0) && stride == 1))
        let kernel = position.size == 1 ? rotary : rotaryRows
        return kernel(
            [x, frequencies ?? x, position],
            template: [("Out", x.dtype), ("Width", width), ("TokenSize", x.size / x.dim(0)),
                       ("Yarn", frequencies != nil), ("Stride", stride), ("Inverse", inverse),
                       ("RoundFP8", roundFP8)],
            grid: (x.size, 1, 1), threadGroup: (min(x.size, 256), 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }

    // Unlike the V4 indexer, there is no Hadamard rotation here. Index
    // keys/queries use E8M0 scales per 32 features, compressed values use
    // E4M3 scales per 16. Both round to the nearest even E2M1 code.
    private static let fp4Kernel = MLXFast.metalKernel(
        name: "afm_v41_attention_fp4",
        inputNames: ["x"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            float v = float(x[i]);
            float peak = metal::abs(v);
            float scale;
            if (E4) {
                for (ushort step = 1; step <= 8; step <<= 1) {
                    peak = metal::max(peak, simd_shuffle_xor(peak, step));
                }
                float raw = metal::clamp(peak / 6.0f, 0.001953125f, 448.0f);
                // E4M3 normals have 3 fraction bits. The subnormal
                // spacing below 2^-6 is fixed at 2^-9.
                uint e = metal::max((as_type<uint>(raw) >> 23), 121u);
                float unit = as_type<float>((e - 3u) << 23);
                scale = metal::rint(raw / unit) * unit;
            } else {
                float raw = metal::max(simd_max(peak), 7.052966104933725e-38f) / 6.0f;
                uint bits = as_type<uint>(raw);
                scale = as_type<float>((bits + 0x7fffffu) & 0x7f800000u);
            }
            float t = metal::abs(v) / scale;
            constexpr float levels[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
            uint code = uint(t > 0.25f) + uint(t >= 0.75f) + uint(t > 1.25f)
                      + uint(t >= 1.75f) + uint(t > 2.5f) + uint(t >= 3.5f)
                      + uint(t > 5.0f);
            y[i] = T((v < 0 ? -scale : scale) * levels[code]);
        """)

    static func fp4(_ x: MLXArray, e4m3: Bool) -> MLXArray {
        precondition(x.dim(-1).isMultiple(of: 32))
        return fp4Kernel(
            [x], template: [("T", x.dtype), ("E4", e4m3)],
            grid: (x.size, 1, 1), threadGroup: (min(256, x.size), 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype], cacheConfiguration: true)[0]
    }

    /// First-stage selection from the layer-20 indexer. The latest block
    /// stays eligible even if its eight positions are only partly filled.
    static func candidateBlocks(_ scores: MLXArray, lengths: MLXArray, limit: Int = 2048) -> MLXArray {
        let width = scores.dim(1)
        let blockCount = (width + 7) / 8
        let pad = blockCount * 8 - width
        let paddedScores = pad == 0 ? scores : padded(
            scores, widths: [0, [0, pad]], value: MLXArray(-Float.infinity))
        var blocks = paddedScores.reshaped(scores.dim(0), blockCount, 8).max(axis: -1)
        let latest = floorDivide(lengths - 1, 8)
        blocks = which(arange(blockCount) .== latest, Float.infinity, blocks)
        let k = min(limit, blockCount)
        let best = argPartition(-blocks, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let visible = takeAlong(blocks, best, axis: -1) .> -Float.infinity
        let keep = putAlong(MLXArray.zeros(blocks.shape, dtype: .bool), best, values: visible, axis: -1)
        return repeated(keep, count: 8, axis: -1)[.ellipsis, ..<width]
    }

    // Preserve MLX's FP32 sum order, one SIMD lane per head. Reading 32
    // adjacent columns before transposing in threadgroup memory keeps the
    // reads coalesced. Padding each row avoids bank conflicts. The 1/64
    // factor is the indexer's 1/sqrt(128 * 32) scale.
    private static let sumScores = MLXFast.metalKernel(
        name: "afm_v41_attention_index",
        inputNames: ["dots", "gates"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            uint width = dots_shape[2];
            uint row = thread_position_in_grid.y;
            uint lane = i & 31;
            uint group = (i >> 5) & 7;
            uint base = (i >> 8) * 32;
            uint col = base + lane;
            threadgroup float tile[32 * 33];
            #pragma unroll
            for (uint h = group; h < 32; h += 8) {
                uint idx = row * 32 + h;
                float x = col < width ? dots[idx * width + col] : 0.0f;
                tile[lane * 33 + h] = metal::max(x, 0.0f) * (float(gates[idx]) * (1.0f / 64.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = group; j < 32; j += 8) {
                float sum = simd_sum(tile[j * 33 + lane]);
                if (lane == 0 && base + j < width) out[row * width + base + j] = sum;
            }
            """)

    // Only convert selected rows to Float32. For a 4-token verification
    // using a 32K bank this avoids expanding 30,720 unused rows per indexer.
    private static let gatherRows = MLXFast.metalKernel(
        name: "afm_v41_attention_rows",
        inputNames: ["bank", "indices"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.y * 512u * 512u + thread_position_in_grid.x;
            uint row = indices[i / 512];
            out[i] = float(bank[row * 512 + i % 512]);
            """)

    // A SIMD group multiplies sixteen stored index rows by the 32 heads
    // of one query. Keep the 16x32 head scores on chip and reduce in the
    // same lane order as sumScores. No [tokens, 32, bank length] buffer.
    private static let indexTile = MLXFast.metalKernel(
        name: "afm_v41_index_tile",
        inputNames: ["q", "bank", "gates"], outputNames: ["out"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;
            uint width = bank_shape[0];
            uint lane = tid % 32;
            uint start = (tid / 32) * 16;
            if (start >= width) return;
            // Row and adjacent column pair of the lane's 8x8 matrix.
            uint r = ((lane / 4) & 4) + ((lane / 2) & 3);
            uint c = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
            metal::simdgroup_float8x8 acc[4][2];
            #pragma unroll
            for (uint m = 0; m < 4; m++) {
                #pragma unroll
                for (uint n = 0; n < 2; n++) {
                    acc[m][n] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                }
            }
            for (uint j = 0; j < 128; j += 8) {
                metal::simdgroup_bfloat8x8 k[2];
                #pragma unroll
                for (uint n = 0; n < 2; n++) {
                    uint id = min(start + r + n * 8, width - 1);
                    auto pair = bank + id * 128 + j + c;
                    k[n].thread_elements()[0] = pair[0];
                    k[n].thread_elements()[1] = pair[1];
                }
                #pragma unroll
                for (uint m = 0; m < 4; m++) {
                    metal::simdgroup_bfloat8x8 query;
                    simdgroup_load(query, q + (token * 32 + m * 8) * 128 + j, 128, ulong2(0), true);
                    #pragma unroll
                    for (uint n = 0; n < 2; n++) {
                        simdgroup_multiply_accumulate(acc[m][n], k[n], query, acc[m][n]);
                    }
                }
            }
            // Each of the four SIMD groups owns an independent tile.
            threadgroup float temp[4 * 16 * 32];
            auto tile = temp + (tid / 32 % 4) * 16 * 32;
            #pragma unroll
            for (uint m = 0; m < 4; m++) {
                #pragma unroll
                for (uint n = 0; n < 2; n++) {
                    uint ix = (r + 8 * n) * 32 + m * 8 + c;
                    tile[ix] = acc[m][n].thread_elements()[0];
                    tile[ix + 1] = acc[m][n].thread_elements()[1];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float g = float(gates[token * 32 + lane]) * (1.f / 64.f);
            #pragma unroll
            for (uint n = 0; n < 16; n++) {
                float score = simd_sum(metal::max(tile[n * 32 + lane], 0.f) * g);
                if (!lane && start + n < width) out[token * width + start + n] = score;
            }
            """, header: "#include <metal_simdgroup_matrix>\n")

    private static func tileScores(_ q: MLXArray, keys: MLXArray, gates: MLXArray) -> MLXArray {
        let length = q.dim(0), width = keys.dim(0)
        return indexTile(
            [q, keys, gates],
            grid: ((width + 63) / 64 * 128, length, 1), threadGroup: (128, 1, 1),
            outputShapes: [[length, width]], outputDTypes: [.float32])[0]
    }

    /// Rectify before summing over the 32 index heads. Splitting the
    /// query axis bounds the intermediate score tensor for long prompts.
    static func indexScores(
        _ q: MLXArray, keys: MLXArray, gates: MLXArray, fused: Bool = false, tiled: Bool = false
    ) -> MLXArray {
        let length = q.dim(0)
        let width = keys.dim(0)
        if tiled, q.dtype == .bfloat16, keys.dtype == .bfloat16, width > 0,
           q.shape == [length, 32, 128], keys.shape == [width, 128], gates.shape == [length, 32] {
            return tileScores(q, keys: keys, gates: gates)
        }
        let step = max(1, 16_777_216 / (width * 32))
        let kt = keys.asType(.float32).transposed()
        let scale = 1 / sqrt(Float(128 * 32))
        var pieces: [MLXArray] = []
        for start in stride(from: 0, to: length, by: step) {
            let chunk = start..<min(length, start + step)
            let queries = q[chunk].reshaped(-1, 128).asType(.float32)
            let dots = matmul(queries, kt).reshaped(chunk.count, 32, width)
            if fused {
                pieces.append(sumScores(
                    [dots, gates[chunk]],
                    grid: ((width + 31) / 32 * 256, chunk.count, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[chunk.count, width]], outputDTypes: [.float32])[0])
            } else {
                let weights = gates[chunk].asType(.float32).reshaped(chunk.count, 32, 1) * scale
                pieces.append((maximum(dots, 0) * weights).sum(axis: 1))
            }
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces)
    }

    static func select(
        _ compressed: MLXArray, scores: MLXArray, lengths: MLXArray?, topK: Int = 512,
        fused: Bool = false, direct: Bool = directPrefill
    ) -> Memory {
        let positions = V41IndexSelection.positions(scores, topK: topK)
        // Convert once at the producer. Both matmuls at every consumer
        // can then reuse the same gathered rows with FP32 accumulation.
        let keys: MLXArray
        if fused && topK == 512 && compressed.dim(-1) == 512 {
            keys = gatherRows(
                [compressed, positions],
                // The flattened grid at 8192 rows is 2^31, one past the
                // signed launch dimension accepted by MLX Swift.
                grid: (512 * 512, positions.dim(0), 1), threadGroup: (256, 1, 1),
                outputShapes: [[scores.dim(0), 512, 512]], outputDTypes: [.float32],
                cacheConfiguration: true)[0]
        } else {
            keys = scores.dim(0) == 1
                ? compressed.take(positions, axis: 0).asType(.float32)
                : compressed.asType(.float32).take(positions, axis: 0)
        }
        let visible = lengths.map { positions .< $0 }
        if direct && topK == 512 && scores.dim(0) >= 128 && compressed.dtype == .bfloat16
            && compressed.shape == [scores.dim(1), 512] {
            return Memory(keys: keys, visible: visible, source: compressed, positions: positions)
        }
        return Memory(keys: keys, visible: visible)
    }
}

extension V41AttentionCache {
    func compress(
        _ x: MLXArray, layer: Int, ratio: Int, offset: Int, weights: V41Weights
    ) {
        guard let aligned = completeGroups(x, layer: layer, ratio: ratio) else { return }
        let prefix = V41Weights.root(layer) + "attn"
        let compressor = "\(prefix).compressor"
        let indexer = "\(prefix).indexer"
        let pooled: MLXArray
        if ratio == 1 {
            pooled = weights.linear(aligned, "\(compressor).wkv")
        } else {
            let input = aligned.asType(.float32)
            let values = weights.linear(input, "\(compressor).wkv").reshaped(-1, ratio, 512)
            let scores = weights.linear(input, "\(compressor).wgate").reshaped(-1, ratio, 512)
            pooled = (values * softmax(scores, axis: 1)).sum(axis: 1).asType(x.dtype)
        }
        let latent = MLXFast.rmsNorm(pooled, weight: weights["\(compressor).norm.weight"], eps: 1e-20)
        let key = MLXFast.rmsNorm(
            weights.linear(latent, "\(indexer).wk"), weight: weights["\(indexer).k_norm.weight"],
            eps: 1e-20)
        func rotate(_ values: MLXArray) -> MLXArray {
            V41AttentionMath.rotate(values, offset: offset / ratio, frequencies: frequencies, stride: ratio)
        }
        let rounded = V41AttentionMath.fp4(rotate(key), e4m3: false)
        // Reuse the exact FP32 expansion across all five decoder indexers.
        let newIndex = fuseIndex && !tileIndex ? rounded.asType(.float32) : rounded
        let newKV = V41AttentionMath.fp4(rotate(latent), e4m3: true)
        indexKeys[layer] = indexKeys[layer].map { concatenated([$0, newIndex]) } ?? newIndex
        compressed[layer] = compressed[layer].map { concatenated([$0, newKV]) } ?? newKV
    }

    // A producer may already have appended later chunks. Keep the original
    // score width as well as the causal mask, including at the top-k boundary.
    static func selectionWidth(_ stored: Int, end: Int, ratio: Int, grouped: Bool) -> Int {
        grouped ? min(stored, end / ratio) : stored
    }

    fileprivate func updateSelection(
        _ x: MLXArray, qr: MLXArray, layer: Int, source: Int,
        offset: Int, layout: AFMDeepseekV41Layout.Layer, weights: V41Weights,
        grouped: Bool = false
    ) {
        guard let bank = compressed[source], let keys = indexKeys[source] else {
            selection = nil
            return
        }
        let length = x.dim(0)
        let width = Self.selectionWidth(bank.dim(0), end: offset + length,
                                        ratio: layout.compressionRatio, grouped: grouped)
        let visibleBank = width == bank.dim(0) ? bank : bank[..<width]
        let visibleKeys = width == keys.dim(0) ? keys : keys[..<width]
        // For a single new token the bank ends at the current position.
        // A partially formed group is still pending, outside this bank.
        let allVisible = length == 1 && width == (offset + 1) / layout.compressionRatio
        let lengths = allVisible ? nil : floorDivide(
            arange(offset + 1, offset + length + 1), layout.compressionRatio).reshaped(length, 1)
        let visible = lengths.map { arange(width) .< $0 }
        // Every completed group fits, so scoring cannot change the set.
        if width <= 512 {
            selection = .init(keys: visibleBank.asType(.float32), visible: visible)
            return
        }
        let prefix = "layers.\(layer).attn.indexer"
        let projected = weights.linear(qr, "\(prefix).wq_b").reshaped(length, 32, 128)
        let rotated = V41AttentionMath.rotate(projected, offset: offset, frequencies: frequencies)
        let q = V41AttentionMath.fp4(rotated, e4m3: false)
        let gates = weights.linear(x, "\(prefix).weights_proj")
        let logits = V41AttentionMath.indexScores(
            q, keys: visibleKeys, gates: gates, fused: fuseIndex, tiled: tileIndex)
        var scores = visible.map { which($0, logits, -Float.infinity) } ?? logits
        if layer == 20 {
            candidates = width > 2048 * 8
                ? V41AttentionMath.candidateBlocks(scores, lengths: lengths ?? MLXArray([Int32(width)], [1, 1])) : nil
        } else if layout.candidateSource != nil, let candidates {
            scores = which(candidates, scores, -Float.infinity)
        }
        selection = V41AttentionMath.select(visibleBank, scores: scores, lengths: lengths, fused: fuseIndex)
    }
}

/// Only the middle of the attention block mutates the request cache.
/// The fixed-shape projections on either side can be traced independently.
struct V41Projections {
    let latent: MLXArray
    let query: MLXArray
    let kv: MLXArray

    static func project(
        _ x: MLXArray, layer: Int, position: MLXArray, frequencies: MLXArray?, weights: V41Weights
    ) -> V41Projections {
        let prefix = V41Weights.root(layer) + "attn"
        let pair = weights.linear(x, "\(prefix).qkv")
        let qr = MLXFast.rmsNorm(
            pair[.ellipsis, ..<1280], weight: weights["\(prefix).q_norm.weight"], eps: 1e-20)
        let q = weights.linear(qr, "\(prefix).wq_b").reshaped(x.dim(0), 64, 512)
        let kv = MLXFast.rmsNorm(
            pair[.ellipsis, 1280...], weight: weights["\(prefix).kv_norm.weight"], eps: 1e-20)
        return V41Projections(
            latent: qr,
            query: V41AttentionMath.rotate(q, position: position, frequencies: frequencies),
            kv: V41AttentionMath.rotate(kv, position: position, frequencies: frequencies, roundFP8: true))
    }

    func attend(
        _ x: MLXArray, layer: Int, offset: Int, weights: V41Weights, cache: V41AttentionCache,
        grouped: Bool = false
    ) -> MLXArray {
        let layout = weights.layout.layers[layer]
        let window = cache.appendWindow(kv, layer: layer)
        if let source = layout.compressedKVSource {
            if layer == source {
                cache.compress(x, layer: layer, ratio: layout.compressionRatio, offset: offset, weights: weights)
            }
            if layout.indexSource == layer {
                cache.updateSelection(
                    x, qr: latent, layer: layer, source: source, offset: offset, layout: layout,
                    weights: weights, grouped: grouped)
            }
        }
        return V41AttentionMath.attend(
            query, local: window, shared: layout.compressedKVSource == nil ? nil : cache.selection,
            sinks: weights["layers.\(layer).attn.attn_sink"],
            decodeSplit: cache.decodeSplit && !cache.verifying)
    }

    static func output(
        _ value: MLXArray, layer: Int, position: MLXArray, frequencies: MLXArray?, weights: V41Weights
    ) -> MLXArray {
        let prefix = V41Weights.root(layer) + "attn"
        let groups = V41AttentionMath.rotate(
            value, position: position, frequencies: frequencies, inverse: true, roundFP8: true
        ).reshaped(value.dim(0), 8, 4096)
        let projected = weights.linearRounded(groups, "\(prefix).wo_a").reshaped(value.dim(0), 8192)
        return weights.linear(projected, "\(prefix).wo_b")
    }
}

/// One instance for one verification pass. Each request appends and rolls
/// back its own state. Only the row-wise attention math is shared.
struct V41PackedAttention {
    typealias Span = (rows: Range<Int>, offset: Int, cache: V41AttentionCache)
    typealias Memory = V41AttentionMath.Memory
    static let enabled = ProcessInfo.processInfo.environment["AFM_V41_PACK_ATTN"] == "1"

    private let spans: [Span]
    private let counts: [Int]
    private var selected: Memory?

    init(spans: [Span]) {
        self.spans = spans
        self.counts = spans.map { $0.rows.count }
    }

    /// A single-row decode may expose a rank-two bank. The packed tensor
    /// always has one independent bank per query, including mask rows.
    static func pack(_ pieces: [Memory], counts: [Int], width: Int) -> Memory? {
        guard pieces.count == counts.count, !pieces.isEmpty else { return nil }
        let masked = pieces.contains { $0.visible != nil }
        var banks = [MLXArray]()
        var masks = [MLXArray]()
        for (piece, count) in zip(pieces, counts) {
            let keys = piece.keys
            guard count > 0, (2...3).contains(keys.ndim), keys.dtype == .float32, keys.dim(-2) == width,
                  keys.dim(-1) == 512 else { return nil }
            if keys.ndim == 2 {
                banks.append(broadcast(keys, to: [count, width, 512]))
            } else if keys.ndim == 3 && keys.dim(0) == count {
                banks.append(keys)
            } else {
                return nil
            }
            if masked {
                if let mask = piece.visible {
                    guard mask.shape == [count, width], mask.dtype == .bool else { return nil }
                    masks.append(mask)
                } else {
                    masks.append(MLXArray.ones([count, width], dtype: .bool))
                }
            }
        }
        return Memory(keys: concatenated(banks), visible: masked ? concatenated(masks) : nil)
    }

    mutating func attend(_ v: [MLXArray], layer: Int, weights: V41Weights) -> MLXArray {
        let layout = weights.layout.layers[layer]
        if !Self.enabled {
            return concatenated(spans.map { span in
                let rows = span.rows
                let qkv = V41Projections(latent: v[4][rows], query: v[5][rows], kv: v[6][rows])
                return qkv.attend(v[0][rows], layer: layer, offset: span.offset,
                                  weights: weights, cache: span.cache)
            })
        }

        var windows = [Memory]()
        for span in spans {
            let cache = span.cache
            windows.append(cache.appendWindow(v[6][span.rows], layer: layer))
            if let source = layout.compressedKVSource, layout.indexSource == layer {
                let x = v[0][span.rows]
                if source == layer {
                    cache.compress(x, layer: layer, ratio: layout.compressionRatio,
                                   offset: span.offset, weights: weights)
                }
                cache.updateSelection(x, qr: v[4][span.rows], layer: layer, source: source,
                                      offset: span.offset, layout: layout, weights: weights)
            }
        }
        // Reuse the packed rows across the consumers of each indexer.
        if layout.indexSource == layer {
            let banks = spans.compactMap { $0.cache.selection }
            selected = Self.pack(banks, counts: counts, width: 512)
        }
        let sinks = weights["layers.\(layer).attn.attn_sink"]
        let compressed = layout.compressedKVSource != nil
        if !compressed || selected != nil,
           let local = Self.pack(windows, counts: counts, width: 128) {
            return V41AttentionMath.attend(v[5], local: local, shared: compressed ? selected : nil, sinks: sinks)
        }
        // Short or partially initialized histories can have different
        // widths. Use the original math without appending any rows twice.
        return concatenated(zip(spans, windows).map { span, local in
            V41AttentionMath.attend(v[5][span.rows], local: local,
                                    shared: compressed ? span.cache.selection : nil, sinks: sinks)
        })
    }
}
