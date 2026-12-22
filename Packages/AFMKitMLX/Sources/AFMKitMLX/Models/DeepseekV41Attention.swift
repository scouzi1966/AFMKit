import Foundation
import MLX
import MLXLLM

/// Per-sequence CED state for DeepSeek-V4.1-Flash. Only the KV producers
/// own compressed tensors. All 40 layers have their own sliding window.
final class V41AttentionCache {
    fileprivate var windows = [Int: MLXArray]()
    fileprivate var pending = [Int: MLXArray]()
    fileprivate var compressed = [Int: MLXArray]()
    fileprivate var indexKeys = [Int: MLXArray]()

    // An index source publishes its selection to the next layers until
    // another source replaces it. These two tensors never cross a chunk.
    fileprivate var selection: V41AttentionMath.Memory?
    fileprivate var candidates: MLXArray?

    let frequencies = 1 / DeepseekV4Math.yarnInvFreq(
        dim: 64, base: 160_000, maxPos: 0, origMaxPos: 65_536,
        factor: 16, betaFast: 32, betaSlow: 1)

    func materialize() {
        selection = nil
        candidates = nil
        let carried = [windows, pending, compressed, indexKeys].flatMap { Array($0.values) }
        if !carried.isEmpty { MLX.eval(carried) }
    }

    /// Keep the 127 preceding tokens. The query itself is the last slot
    /// of its 128-token window, even when it opens a new prefill chunk.
    func appendWindow(_ kv: MLXArray, layer: Int) -> V41AttentionMath.Memory {
        let rows = windows[layer].map { concatenated([$0, kv]) } ?? kv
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
        return .init(keys: view, visible: mask)
    }

    /// Return complete, aligned groups only. Keeping the input of a
    /// partial pair avoids projecting it twice during single-token decode.
    func completeGroups(_ x: MLXArray, layer: Int, ratio: Int) -> MLXArray? {
        if ratio == 1 { return x }
        let joined = pending.removeValue(forKey: layer).map { concatenated([$0, x]) } ?? x
        let count = joined.dim(0)
        let full = count - count % ratio
        if full == count { return joined }
        pending[layer] = joined[full...]
        return full == 0 ? nil : joined[..<full]
    }
}

enum V41AttentionMath {
    struct Memory {
        // Either [K, D] shared by all queries or [T, K, D] already
        // gathered in query order. The optional mask has shape [T, K].
        let keys: MLXArray
        let visible: MLXArray?

        func scores(_ q: MLXArray) -> MLXArray {
            let kt = keys.ndim == 2 ? keys.transposed() : keys.transposed(0, 2, 1)
            let logits = matmul(q, kt.asType(.float32))
            guard let visible else { return logits }
            return which(visible.expandedDimensions(axis: 1), logits, -Float.infinity)
        }
    }

    /// The sink contributes a logit but no value. Keep local and compressed
    /// banks separate to share the latter across layers without re-copying
    /// hundreds of MiB of gathered rows at every layer of a long prefill.
    static func attend(_ q: MLXArray, local: Memory, shared: Memory?, sinks: MLXArray) -> MLXArray {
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
    private static let rotary = MLXFast.metalKernel(
        name: "afm_v41_rotary",
        inputNames: ["x", "freqs", "offset"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            uint channel = i % Width;
            float v = float(x[i]);
            if (channel >= Width - 64) {
                uint pair = (channel - (Width - 64)) / 2;
                float inv = Yarn ? 1.0f / float(freqs[pair])
                                 : metal::exp2(-float(pair) * (13.28771237955f / 32.0f));
                float position = float(int(i / TokenSize) + int(offset)) * (Inverse ? -float(Stride) : float(Stride));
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
        return rotary(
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

    /// Rectify before summing over the 32 index heads. Splitting the
    /// query axis bounds the intermediate score tensor for long prompts.
    static func indexScores(_ q: MLXArray, keys: MLXArray, gates: MLXArray) -> MLXArray {
        let length = q.dim(0)
        let width = keys.dim(0)
        let step = max(1, 16_777_216 / (width * 32))
        let kt = keys.asType(.float32).transposed()
        let scale = 1 / sqrt(Float(128 * 32))
        var pieces: [MLXArray] = []
        for start in stride(from: 0, to: length, by: step) {
            let chunk = start..<min(length, start + step)
            let queries = q[chunk].reshaped(-1, 128).asType(.float32)
            let dots = matmul(queries, kt).reshaped(chunk.count, 32, width)
            let weights = gates[chunk].asType(.float32).reshaped(chunk.count, 32, 1) * scale
            pieces.append((maximum(dots, 0) * weights).sum(axis: 1))
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces)
    }

    static func select(
        _ compressed: MLXArray, scores: MLXArray, lengths: MLXArray?, topK: Int = 512
    ) -> Memory {
        let indices = argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        let positions = sorted(indices.asType(.int32), axis: -1)
        // Convert once at the producer. Both matmuls at every consumer
        // can then reuse the same gathered rows with FP32 accumulation.
        let keys = scores.dim(0) == 1
            ? compressed.take(positions, axis: 0).asType(.float32)
            : compressed.asType(.float32).take(positions, axis: 0)
        return Memory(keys: keys, visible: lengths.map { positions .< $0 })
    }
}

extension V41AttentionCache {
    func compress(
        _ x: MLXArray, layer: Int, ratio: Int, offset: Int, weights: V41Weights
    ) {
        guard let aligned = completeGroups(x, layer: layer, ratio: ratio) else { return }
        let prefix = "layers.\(layer).attn"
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
        let newIndex = V41AttentionMath.fp4(rotate(key), e4m3: false)
        let newKV = V41AttentionMath.fp4(rotate(latent), e4m3: true)
        indexKeys[layer] = indexKeys[layer].map { concatenated([$0, newIndex]) } ?? newIndex
        compressed[layer] = compressed[layer].map { concatenated([$0, newKV]) } ?? newKV
    }

    fileprivate func updateSelection(
        _ x: MLXArray, qr: MLXArray, layer: Int, source: Int,
        offset: Int, layout: AFMDeepseekV41Layout.Layer, weights: V41Weights
    ) {
        guard let bank = compressed[source], let keys = indexKeys[source] else {
            selection = nil
            return
        }
        let width = bank.dim(0)
        let length = x.dim(0)
        // For a single new token the bank ends at the current position.
        // A partially formed group is still pending, outside this bank.
        let allVisible = length == 1 && width == (offset + 1) / layout.compressionRatio
        let lengths = allVisible ? nil : floorDivide(
            arange(offset + 1, offset + length + 1), layout.compressionRatio).reshaped(length, 1)
        let visible = lengths.map { arange(width) .< $0 }
        // Every completed group fits, so scoring cannot change the set.
        if width <= 512 {
            selection = .init(keys: bank.asType(.float32), visible: visible)
            return
        }
        let prefix = "layers.\(layer).attn.indexer"
        let projected = weights.linear(qr, "\(prefix).wq_b").reshaped(length, 32, 128)
        let rotated = V41AttentionMath.rotate(projected, offset: offset, frequencies: frequencies)
        let q = V41AttentionMath.fp4(rotated, e4m3: false)
        let gates = weights.linear(x, "\(prefix).weights_proj")
        let logits = V41AttentionMath.indexScores(q, keys: keys, gates: gates)
        var scores = visible.map { which($0, logits, -Float.infinity) } ?? logits
        if layer == 20 {
            candidates = width > 2048 * 8
                ? V41AttentionMath.candidateBlocks(scores, lengths: lengths ?? MLXArray([Int32(width)], [1, 1])) : nil
        } else if layout.candidateSource != nil, let candidates {
            scores = which(candidates, scores, -Float.infinity)
        }
        selection = V41AttentionMath.select(bank, scores: scores, lengths: lengths)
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
        let prefix = "layers.\(layer).attn"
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
        _ x: MLXArray, layer: Int, offset: Int, weights: V41Weights, cache: V41AttentionCache
    ) -> MLXArray {
        let layout = weights.layout.layers[layer]
        let window = cache.appendWindow(kv, layer: layer)
        if let source = layout.compressedKVSource {
            if layer == source {
                cache.compress(x, layer: layer, ratio: layout.compressionRatio, offset: offset, weights: weights)
            }
            if layout.indexSource == layer {
                cache.updateSelection(
                    x, qr: latent, layer: layer, source: source, offset: offset, layout: layout, weights: weights)
            }
        }
        return V41AttentionMath.attend(
            query, local: window, shared: layout.compressedKVSource == nil ? nil : cache.selection,
            sinks: weights["layers.\(layer).attn.attn_sink"])
    }

    static func output(
        _ value: MLXArray, layer: Int, position: MLXArray, frequencies: MLXArray?, weights: V41Weights
    ) -> MLXArray {
        let prefix = "layers.\(layer).attn"
        let groups = V41AttentionMath.rotate(
            value, position: position, frequencies: frequencies, inverse: true, roundFP8: true
        ).reshaped(value.dim(0), 8, 4096)
        let projected = weights.linearRounded(groups, "\(prefix).wo_a").reshaped(value.dim(0), 8192)
        return weights.linear(projected, "\(prefix).wo_b")
    }
}
