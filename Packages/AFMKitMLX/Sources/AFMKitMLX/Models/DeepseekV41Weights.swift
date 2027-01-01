import Darwin
import Foundation
import MLX

/// Metadata-only pass over the original DeepSeek shards. In particular, the
/// 98 GB Engram embedding tensors must never be materialized by MLX.
struct V41ShardIndex {
    struct Tensor {
        let url: URL
        let offset: UInt64
        let size: Int
        let shape: [Int]
        let dtype: String
    }

    struct Invalid: LocalizedError {
        let detail: String
        init(_ detail: String) { self.detail = detail }
        var errorDescription: String? { "DeepSeek V4.1 checkpoint: \(detail)" }
    }

    private let tensors: [String: Tensor]

    init(directory: URL, draft: Bool = false) throws {
        let paths = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "safetensors" }.sorted { $0.path < $1.path }
        var entries = [String: Tensor]()
        for path in paths {
            try Task.checkCancellation()
            let file = try FileHandle(forReadingFrom: path)
            defer { try? file.close() }
            let fileSize = try file.seekToEnd()
            try file.seek(toOffset: 0)
            guard let prefix = try file.read(upToCount: 8), prefix.count == 8 else {
                throw Invalid("missing header in \(path.lastPathComponent)")
            }
            let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
            guard length > 0, length <= 100_000_000, length <= fileSize - 8,
                  let data = try file.read(upToCount: Int(length)), data.count == length,
                  let header = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw Invalid("invalid header in \(path.lastPathComponent)")
            }
            let base = length + 8
            for (name, item) in header where name.hasPrefix("layers.") || (draft && name.hasPrefix("mtp.")) ||
                ["embed.weight", "head.weight", "norm.weight"].contains(name) {
                guard entries[name] == nil,
                      let metadata = item as? [String: Any],
                      let dtype = metadata["dtype"] as? String,
                      let shape = metadata["shape"] as? [Int],
                      let offsets = metadata["data_offsets"] as? [Int],
                      offsets.count == 2, offsets[0] >= 0, offsets[1] > offsets[0],
                      UInt64(offsets[1]) <= fileSize - base else {
                    throw Invalid("duplicate or invalid tensor \(name) in \(path.lastPathComponent)")
                }
                entries[name] = Tensor(
                    url: path, offset: base + UInt64(offsets[0]), size: offsets[1] - offsets[0],
                    shape: shape, dtype: dtype)
            }
        }
        tensors = entries
    }

    func tensor(_ name: String) throws -> Tensor {
        guard let tensor = tensors[name] else { throw Invalid("missing \(name)") }
        return tensor
    }

    /// This backend is specialized for the Flash backbone. Reject incompatible
    /// shapes and truncated shards before allocating any of the expert banks.
    func validate(layout: AFMDeepseekV41Layout, draft: Bool = false) throws -> [String] {
        var dense = [String]()
        func require(_ name: String, _ shape: [Int], _ dtype: String = "BF16") throws {
            let t = try tensor(name)
            let elementBytes = dtype == "BF16" ? 2 : (dtype == "F32" ? 4 : 1)
            guard t.dtype == dtype, t.shape == shape, t.size == shape.reduce(elementBytes, *) else {
                throw Invalid("\(name) should be \(dtype) \(shape), found \(t.dtype) \(t.shape) (\(t.size) bytes)")
            }
            if !name.contains(".experts.") && !name.contains(".engram.embed.") {
                dense.append(name)
            }
        }
        func fp8(_ prefix: String, _ rows: Int, _ cols: Int) throws {
            try require(prefix + ".weight", [rows, cols], "F8_E4M3")
            try require(prefix + ".scale", [rows / 32, cols / 32], "F8_E8M0")
        }
        guard layout.layers.count == 40 else { throw Invalid("expected 40 Flash backbone layers") }
        try require("embed.weight", [129280, 5120])
        try require("head.weight", [129280, 5120])
        try require("norm.weight", [5120])
        if draft {
            try fp8("mtp.0.main_proj", 5120, 15360)
            try require("mtp.0.main_norm.weight", [5120])
            try require("mtp.2.norm.weight", [5120])
            try require("mtp.2.confidence_head.proj.weight", [1, 5376])
            try require("mtp.2.markov_head.embed.weight", [129280, 256])
            try require("mtp.2.markov_head.head.weight", [129280, 256])
        }
        for i in 0..<(draft ? 43 : 40) {
            let layer = i < 40 ? layout.layers[i] : nil
            let p = V41Weights.root(i)
            let count = i < 40 ? 384 : 128
            for module in ["attn", "ffn"] {
                try require(p + module + "_norm.weight", [5120])
                try require(p + "hc_\(module)_fn", [24, 20480], "F32")
                try require(p + "hc_\(module)_base", [24], "F32")
                try require(p + "hc_\(module)_scale", [3], "F32")
            }
            try require(p + "attn.attn_sink", [64], "F32")
            try require(p + "attn.q_norm.weight", [1280])
            try require(p + "attn.kv_norm.weight", [512])
            try fp8(p + "attn.wq_a", 1280, 5120)
            try fp8(p + "attn.wq_b", 32768, 1280)
            try fp8(p + "attn.wkv", 512, 5120)
            try fp8(p + "attn.wo_a", 8192, 4096)
            try fp8(p + "attn.wo_b", 5120, 8192)
            if layer?.compressedKVSource == i {
                try require(p + "attn.compressor.norm.weight", [512])
                try require(p + "attn.compressor.wkv.weight", [512, 5120])
                if (layer?.compressionRatio ?? 0) > 1 {
                    try require(p + "attn.compressor.wgate.weight", [512, 5120])
                }
                try require(p + "attn.indexer.wk.weight", [128, 512])
                try require(p + "attn.indexer.k_norm.weight", [128])
            }
            if layer?.indexSource == i {
                try require(p + "attn.indexer.weights_proj.weight", [32, 5120])
                try fp8(p + "attn.indexer.wq_b", 4096, 1280)
            }
            if let rows = layer?.engramRows {
                try require(p + "engram.embed.weight", [rows, 256], "F8_E4M3")
                try require(p + "engram.embed.scale", [rows, 8], "F8_E8M0")
                try require(p + "engram.q_weight", [4, 5120])
                try require(p + "engram.k_weight", [4, 5120])
                try fp8(p + "engram.wkv", 25600, 6144)
            }
            try require(p + "ffn.gate.bias", [count], "F32")
            try require(p + "ffn.gate.weight", [count, 5120])
            for (proj, rows, cols) in V41Weights.projections {
                try fp8(p + "ffn.shared_experts." + proj, rows, cols)
                for e in 0..<count {
                    let prefix = p + "ffn.experts.\(e)." + proj
                    try require(prefix + ".weight", [rows, cols / 2], "I8")
                    try require(prefix + ".scale", [rows, cols / 32], "F8_E8M0")
                }
            }
        }
        return dense
    }
}

/// Reads directly into the destination slice. The original shard lays out the
/// experts in lexicographic order. We read in file order and write in numeric
/// order, so every gather uses the actual expert ID as its batch index.
private final class V41TensorReader {
    private var files = [URL: FileHandle]()

    func read(_ tensor: V41ShardIndex.Tensor, into pointer: UnsafeMutableRawPointer) throws {
        let file: FileHandle
        if let existing = files[tensor.url] {
            file = existing
        } else {
            file = try FileHandle(forReadingFrom: tensor.url)
            // The dense weights and expert banks are read once into Metal storage.
            // Keeping hundreds of GiB in the file cache can compress the live banks
            // during loading. Engram uses separate, cacheable descriptors.
            _ = fcntl(file.fileDescriptor, F_NOCACHE, 1)
            files[tensor.url] = file
        }
        var done = 0
        while done < tensor.size {
            try Task.checkCancellation()
            let count = Darwin.pread(
                file.fileDescriptor, pointer.advanced(by: done), min(16 << 20, tensor.size - done),
                off_t(tensor.offset) + off_t(done))
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else {
                let reason = count < 0 ? String(cString: strerror(errno)) : "unexpected EOF"
                throw V41ShardIndex.Invalid("\(tensor.url.lastPathComponent) at \(tensor.offset)+\(done): \(reason)")
            }
            done += count
        }
    }

    func dense(_ tensor: V41ShardIndex.Tensor) throws -> MLXArray {
        var shape = tensor.shape
        let dtype: DType
        switch tensor.dtype {
        case "BF16": dtype = .bfloat16
        case "F32": dtype = .float32
        case "F8_E8M0": dtype = .uint8
        case "F8_E4M3":
            guard shape.count == 2, shape[1].isMultiple(of: 4) else {
                throw V41ShardIndex.Invalid("invalid packed MXFP8 shape \(shape)")
            }
            shape[1] /= 4
            dtype = .uint32
        default: throw V41ShardIndex.Invalid("unsupported dense type \(tensor.dtype)")
        }
        guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }),
              shape.reduce(dtype.size, { $0 <= tensor.size / $1 ? $0 * $1 : 0 }) == tensor.size else {
            throw V41ShardIndex.Invalid("invalid dense dimensions \(shape) for \(tensor.size) bytes")
        }
        try Task.checkCancellation()
        var data = Data(count: tensor.size)
        try data.withUnsafeMutableBytes { try read(tensor, into: $0.baseAddress!) }
        try Task.checkCancellation()
        return MLXArray(data, shape, dtype: dtype)
    }

    func banks(index: V41ShardIndex, layer: Int, scales: Bool) throws -> [MLXArray] {
        try Task.checkCancellation()
        let count = layer < 40 ? 384 : 128
        let projections = V41Weights.projections
        let suffix = scales ? "scale" : "weight"
        let bytes = 5120 * 2304 / (scales ? 32 : 2)
        // The large malloc zone can keep several GiB of empty staging
        // buffers resident after load. Map only this bank and release it
        // as soon as MLX has copied all three projections, also on error.
        let stride = count * bytes
        let size = projections.count * stride
        guard let storage = mmap(nil, size, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANON, -1, 0), storage != MAP_FAILED else {
            throw V41ShardIndex.Invalid("cannot map expert staging buffers: \(String(cString: strerror(errno)))")
        }
        defer { munmap(storage, size) }
        let buffers = projections.indices.map { i in
            UnsafeMutableRawBufferPointer(start: storage.advanced(by: i * stride), count: stride)
        }
        var reads = [(tensor: V41ShardIndex.Tensor, projection: Int, expert: Int)]()
        for (p, (name, _, _)) in projections.enumerated() {
            for e in 0..<count {
                let tensor = try index.tensor(V41Weights.root(layer) + "ffn.experts.\(e).\(name).\(suffix)")
                reads.append((tensor, p, e))
            }
        }
        reads.sort { $0.tensor.offset < $1.tensor.offset }
        for (tensor, projection, expert) in reads {
            let dest = buffers[projection].baseAddress!.advanced(by: bytes * expert)
            try read(tensor, into: dest)
        }
        // On a warm cache F_NOCACHE alone can leave a second copy of
        // hundreds of GiB resident. The packed buffers now own these bytes.
        for (url, entries) in Dictionary(grouping: reads, by: { $0.tensor.url }) {
            guard let file = files[url] else { continue }
            V41ExpertCache.discard(entries.map { $0.tensor }, file: file)
        }
        return try zip(buffers, projections).map { buffer, projection in
            try Task.checkCancellation()
            let (_, rows, cols) = projection
            let ptr = UnsafeRawBufferPointer(buffer)
            if scales {
                return MLXArray(ptr, [count, rows, cols / 32], type: UInt8.self)
            }
            return MLXArray(ptr, [count, rows, cols / 8], type: UInt32.self)
        }
    }
}

/// Best-effort eviction of clean file pages after reading an expert bank.
/// Only coalesce adjacent ranges from one shard. Never invalidate a partial
/// page shared with other tensors or touch the sparse Engram tables.
enum V41ExpertCache {
    // The reader supplies a single shard in file order.
    static func pageRanges(_ tensors: [V41ShardIndex.Tensor]) -> [Range<UInt64>] {
        guard let first = tensors.first else { return [] }
        let page = UInt64(getpagesize())
        var ranges = [Range<UInt64>]()
        func appendPages(_ start: UInt64, _ end: UInt64) {
            let aligned = (start + page - 1) / page * page
            let limit = end / page * page
            if limit > aligned { ranges.append(aligned..<limit) }
        }

        var start = first.offset
        var end = start + UInt64(first.size)
        for tensor in tensors.dropFirst() {
            if tensor.offset != end {
                appendPages(start, end)
                start = tensor.offset
            }
            end = tensor.offset + UInt64(tensor.size)
        }
        appendPages(start, end)
        return ranges
    }

    static func discard(_ tensors: [V41ShardIndex.Tensor], file: FileHandle) {
        for range in pageRanges(tensors) {
            let size = range.count
            guard let address = mmap(nil, size, PROT_READ, MAP_SHARED, file.fileDescriptor,
                                     off_t(range.lowerBound)), address != MAP_FAILED else { continue }
            defer { munmap(address, size) }
            _ = msync(address, size, MS_INVALIDATE)
        }
    }
}

final class V41Weights {
    fileprivate static let projections = [("w1", 2304, 5120), ("w2", 5120, 2304), ("w3", 2304, 5120)]
    let layout: AFMDeepseekV41Layout
    private let index: V41ShardIndex
    private let dense: [String: MLXArray]
    private let tiled: [String: V41DenseTile]
    private let experts: [[Projection]]
    private let groupedOutput: Bool
    private let singleDense: Bool
    let promptTiles: Bool
    private let routedDown: Bool
    private let pairedDecode: Bool
    private let narrowPair: Bool

    struct Projection {
        let weight: MLXArray
        let scales: MLXArray

        func callAsFunction(_ x: MLXArray, _ ids: MLXArray, sorted: Bool) -> MLXArray {
            gatherQuantizedMM(x, weight, scales: scales, biases: nil, rhsIndices: ids,
                              groupSize: 32, bits: 4, mode: .mxfp4, sortedIndices: sorted)
        }
    }

    static func root(_ layer: Int) -> String {
        layer < 40 ? "layers.\(layer)." : "mtp.\(layer - 40)."
    }

    init(directory: URL, layout: AFMDeepseekV41Layout, draft: Bool = false) throws {
        self.layout = layout
        self.singleDense = !draft && ProcessInfo.processInfo.environment["AFM_V41_SINGLE_DENSE"] == "1"
        self.promptTiles = !draft && ProcessInfo.processInfo.environment["AFM_V41_PROMPT_TILE"] == "8"
        self.routedDown = !draft && ProcessInfo.processInfo.environment["AFM_V41_ROUTED_DOWN"] == "1"
        self.narrowPair = !draft && ProcessInfo.processInfo.environment["AFM_V41_NARROW_PAIR"] == "1"
        self.pairedDecode = !draft && ProcessInfo.processInfo.environment["AFM_V41_PAIRED_DECODE"] == "1"
        self.groupedOutput = !draft && ProcessInfo.processInfo.environment["AFM_V41_GROUPED_OUTPUT"] == "1"
        let index = try V41ShardIndex(directory: directory, draft: draft)
        let denseNames = try index.validate(layout: layout, draft: draft)
        self.index = index
        let reader = V41TensorReader()
        var dense = [String: MLXArray]()
        for name in denseNames {
            let t = try index.tensor(name)
            var value = try reader.dense(t)
            if t.dtype == "F8_E8M0" {
                // DeepSeek uses a 32x32 scale tile. MLX expects [row, K/32].
                value = contiguous(repeated(value, count: 32, axis: 0))
            }
            if name.contains(".attn.wo_a.") {
                value = value.reshaped(8, 1024, -1)
            }
            if name.hasSuffix(".gate.weight") {
                value = value.asType(.float32)
            }
            value.eval()
            dense[name] = value
        }
        // Each pair consumes exactly the same rounded activation. Stack
        // their packed rows and matching scale rows once, without requantizing.
        for layer in 0..<(draft ? 43 : 40) {
            try Task.checkCancellation()
            let root = Self.root(layer)
            for (first, second, pair) in [
                ("attn.wq_a", "attn.wkv", "attn.qkv"),
                ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.gate_up")
            ] {
                for suffix in [".weight", ".scale"] {
                    guard let a = dense.removeValue(forKey: root + first + suffix),
                          let b = dense.removeValue(forKey: root + second + suffix) else {
                        throw V41ShardIndex.Invalid("missing paired projection at layer \(layer)")
                    }
                    let packed = concatenated([a, b], axis: 0)
                    packed.eval()
                    dense[root + pair + suffix] = packed
                }
            }
        }
        self.dense = dense
        var tiled = [String: V41DenseTile]()
        if ProcessInfo.processInfo.environment["AFM_V41_TILE_DENSE"] == "1" {
            for (name, scale) in dense where name.hasSuffix(".scale") {
                try Task.checkCancellation()
                let key = String(name.dropLast(6))
                guard let weight = dense[key + ".weight"], weight.dtype == .uint32 else { continue }
                tiled[key] = V41DenseTile(weight: weight, scale: scale)
            }
        }
        self.tiled = tiled
        var experts = [[Projection]]()
        for layer in 0..<(draft ? 43 : 40) {
            try Task.checkCancellation()
            let scales = try reader.banks(index: index, layer: layer, scales: true)
            let weights = try reader.banks(index: index, layer: layer, scales: false)
            experts.append(zip(weights, scales).map { Projection(weight: $0, scales: $1) })
            FileHandle.standardError.write(Data("[V4.1] loaded MXFP4 layer \(layer + 1)/\(draft ? 43 : 40)\n".utf8))
        }
        self.experts = experts
    }

    func location(_ name: String) throws -> (url: URL, offset: UInt64, size: Int) {
        let t = try index.tensor(name)
        return (t.url, t.offset, t.size)
    }

    subscript(_ name: String) -> MLXArray {
        // The complete Flash schema is validated before the first allocation.
        guard let value = dense[name] else { preconditionFailure("Unknown V4.1 tensor \(name)") }
        return value
    }

    /// E4M3FN round-trip with one power-of-two scale per SIMD group. The
    /// smallest representable step is scale * 2^-9. For normal elements keep
    /// three explicit mantissa bits and round ties to even.
    static let roundFP8 = """
            float a = metal::max(simd_max(metal::abs(v)), 1.0e-4f);
            float block = as_type<float>(as_type<uint>(a) & 0x7f800000u);
            float scale = block * ((a > block * 1.75f) ? (1.0f / 128.0f) : (1.0f / 256.0f));
            float exponent = as_type<float>(as_type<uint>(v) & 0x7f800000u);
            float step = metal::max(exponent * 0.125f, scale * (1.0f / 512.0f));
            y[i] = static_cast<Out>(metal::rint(v / step) * step);
            """

    private static let activation = MLXFast.metalKernel(
        name: "afm_v41_activation_fp8",
        inputNames: ["x"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            float v = float(x[i]);
            \(roundFP8)
            """
    )

    static func fp8(_ x: MLXArray) -> MLXArray {
        precondition(x.dim(-1).isMultiple(of: 32))
        return activation(
            [x], template: [("Out", x.dtype)], grid: (x.size, 1, 1),
            threadGroup: (min(256, x.size), 1, 1), outputShapes: [x.shape], outputDTypes: [x.dtype],
            cacheConfiguration: true)[0]
    }

    /// Round to BF16 before computing the per-block FP8 scale, just as
    /// in the unfused model. Each selected route has its own multiplier.
    private static let expertActivation = MLXFast.metalKernel(
        name: "afm_v41_swiglu_fp8",
        inputNames: ["gate", "up", "scores"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            uint j = Paired ? i + (i / Width) * Width : i;
            float g = metal::min(float(gate[j]), 10.0f);
            float u = metal::clamp(float(up[Paired ? j + Width : j]), -10.0f, 10.0f);
            float s = 1.0f / (1.0f + metal::exp(metal::abs(g)));
            float product = (g * (g < 0.0f ? s : 1.0f - s)) * u;
            if (Routed) product *= float(scores[i / Width]);
            float v = float(static_cast<Out>(product));
            \(roundFP8)
            """
    )

    static func expertHidden(_ gate: MLXArray, _ up: MLXArray? = nil, scores: MLXArray? = nil) -> MLXArray {
        let width = up == nil ? gate.dim(-1) / 2 : gate.dim(-1)
        let count = up == nil ? gate.size / 2 : gate.size
        let shape = Array(gate.shape.dropLast()) + [width]
        precondition(width.isMultiple(of: 32) && gate.dim(-1) == width * (up == nil ? 2 : 1))
        if let up { precondition(up.shape == gate.shape) }
        if let scores { precondition(scores.size == count / width) }
        return expertActivation(
            [gate, up ?? gate, scores ?? gate],
            template: [("Out", DType.bfloat16), ("Width", width), ("Routed", scores != nil), ("Paired", up == nil)],
            grid: (count, 1, 1), threadGroup: (min(256, count), 1, 1),
            outputShapes: [shape], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

    /// One SIMD group per vocabulary entry. Read the original BF16 weights
    /// once without expanding a second 1.23 GiB per token. Keep FP32 logits.
    private static let head = MLXFast.metalKernel(
        name: "afm_v41_head",
        inputNames: ["x", "weight"], outputNames: ["out"],
        source: """
            uint row = thread_position_in_grid.x / 32;
            uint lane = thread_position_in_grid.x % 32;
            auto input = reinterpret_cast<const device float4*>(x);
            auto w = reinterpret_cast<const device bfloat4*>(weight) + row * 1280;
            float4 accum[Batch];
            for (uint j = 0; j < Batch; ++j) accum[j] = 0.0f;
            for (uint i = lane; i < 1280; i += 32) {
                float4 v = float4(w[i]);
                for (uint j = 0; j < Batch; ++j)
                    accum[j] = metal::fma(input[j * 1280 + i], v, accum[j]);
            }
            for (uint j = 0; j < Batch; ++j) {
                float4 a = accum[j];
                float total = simd_sum((a.x + a.y) + (a.z + a.w));
                if (lane == 0) out[j * Vocab + row] = total;
            }
            """
    )

    static func projectHead(_ x: MLXArray, weight: MLXArray) -> MLXArray {
        let batch = x.size / 5120
        precondition((1...6).contains(batch) && x.size == 5120 * batch && weight.ndim == 2 && weight.dim(1) == 5120 && weight.dtype == .bfloat16)
        let rows = weight.dim(0)
        return head([x.asType(.float32), weight], template: [("Batch", batch), ("Vocab", rows)], grid: (32 * rows, 1, 1),
                    threadGroup: (256, 1, 1), outputShapes: [[1, batch, rows]], outputDTypes: [.float32],
                    cacheConfiguration: true)[0]
    }

    func linear(_ x: MLXArray, _ prefix: String) -> MLXArray {
        let weight = self[prefix + ".weight"]
        guard dense[prefix + ".scale"] != nil else {
            return matmul(x, weight.transposed())
        }
        return linearRounded(Self.fp8(x), prefix)
    }

    func linearRounded(_ x: MLXArray, _ prefix: String) -> MLXArray {
        // Only wo_a uses the grouped [8, 1024, 4096] projection. The
        // activation is already rounded by the inverse rotary kernel.
        if groupedOutput, x.ndim == 3, x.shape == [1, 8, 4096], x.dtype == .bfloat16,
           prefix.hasSuffix(".attn.wo_a"), Device.defaultDevice().deviceType == .gpu {
            return V41DecodeMetal.groupedOutput(
                x, weight: self[prefix + ".weight"], scale: self[prefix + ".scale"])
        }
        if singleDense, x.ndim == 2, x.dim(0) == 1, x.dtype == .bfloat16,
           x.dim(1).isMultiple(of: 256), Device.defaultDevice().deviceType == .gpu {
            let w = self[prefix + ".weight"]
            if w.ndim == 2, w.dim(0).isMultiple(of: 32) {
                return V41DecodeMetal.singleDense(x, weight: w, scale: self[prefix + ".scale"])
            }
        }
        // At six rows and below, direct FP8 matvec avoids the cost of a full tile.
        if x.dtype == .bfloat16, (7...24).contains(x.dim(0)), let tile = tiled[prefix] {
            return tile(x)
        }
        return Self.projectRounded(x, weight: self[prefix + ".weight"], scale: self[prefix + ".scale"])
    }

    static func projectFP8(_ x: MLXArray, weight: MLXArray, scale: MLXArray) -> MLXArray {
        projectRounded(fp8(x), weight: weight, scale: scale)
    }

    // Independent switches permit matched A/B runs against the stock MLX paths.
    private static let multiColumn = ProcessInfo.processInfo.environment["AFM_V41_MULTI"] == "1"
    private static let useDenseBlock = ProcessInfo.processInfo.environment["AFM_V41_MX8"] == "1"
    // Larger SIMD batches increase register pressure sharply above 12.
    private static let denseBlockLimit = ProcessInfo.processInfo.environment["AFM_V41_MX8_WIDE"] == "1" ? 12 : 6
    private static let usePrefillTiles = ProcessInfo.processInfo.environment["AFM_V41_MX_PREFILL"] == "1"
    private static let runMinimum = ProcessInfo.processInfo.environment["AFM_V41_SMALL_RUNS"] == "1" ? 3 : 7
    private static let useSmallExperts = ProcessInfo.processInfo.environment["AFM_V41_MX_SMALL"] == "1"
    private static let useSmallDown = ProcessInfo.processInfo.environment["AFM_V41_MX_SMALL_DOWN"] == "1"
    private static let useExpertRuns = ProcessInfo.processInfo.environment["AFM_V41_MX_RUNS"] == "1"
    private static let usePairedExperts = ProcessInfo.processInfo.environment["AFM_V41_MX4"] == "1"

    private static func projectRounded(_ input: MLXArray, weight: MLXArray, scale: MLXArray) -> MLXArray {
        if useDenseBlock, input.dtype == .bfloat16, input.ndim == weight.ndim,
           (2...denseBlockLimit).contains(input.dim(0)) {
            var columns = 1
            if multiColumn && input.dim(0) <= 6 {
                // The grouped output projection has the same 32x32 exponent
                // tiling as the dense banks. Keep each group independent.
                if weight.ndim == 3 && weight.dim(1) == 1024 {
                    columns = input.dim(0) <= 4 ? 4 : 2
                } else if weight.ndim == 2 && weight.dim(0) >= 4096 {
                    let wide = weight.dim(0) >= 32768 || weight.dim(1) == 8192 / 4
                    columns = wide && input.dim(0) <= 5 ? 4 : 2
                }
            }
            return V41DecodeMetal.project(input, weight: weight, scale: scale, columns: columns)
        }
        if weight.ndim == 3 {
            // Block-diagonal wo_a: eight independent [1024,4096] projections.
            let grouped = input.transposed(1, 0, 2)
            return quantizedMM(grouped, weight, scales: scale, biases: nil,
                               groupSize: 32, bits: 8, mode: .mxfp8).transposed(1, 0, 2)
        }
        return quantizedMM(input, weight, scales: scale, biases: nil,
                           groupSize: 32, bits: 8, mode: .mxfp8)
    }

    // A single SIMD group picks the six experts for each token. Preserve
    // the stable sort's low-ID tie break. Bias never enters the output score.
    private static let topSix = MLXFast.metalKernel(
        name: "afm_v41_top_six",
        inputNames: ["raw", "bias"], outputNames: ["ids", "scores"],
        source: """
            uint row = thread_position_in_grid.x / 32;
            uint lane = thread_position_in_grid.x % 32;
            float values[12];
            uint ranked[12];
            for (uint j = 0; j < 12; ++j) {
                uint id = j * 32 + lane;
                float value = raw[row * 384 + id];
                bool valid = (as_type<uint>(value) & 0x7fffffffu) < 0x7f800000u;
                values[j] = valid ? value : 0.0f;
                // Sort IEEE floats by unsigned key so even a nonfinite row has
                // a unique in-bounds winner. Key 1 ranks invalid data last and
                // key 0 removes a winner. Treat both signed zeros as equal.
                uint bits = as_type<uint>(value + bias[id]);
                uint magnitude = bits & 0x7fffffffu;
                uint key = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                if (magnitude == 0u) key = 0x80000000u;
                ranked[j] = valid && magnitude < 0x7f800000u ? key : 1u;
            }
            float score = 0.0f;
            for (uint k = 0; k < 6; ++k) {
                uint best = 0;
                for (uint j = 1; j < 12; ++j) {
                    if (ranked[j] > ranked[best]) best = j;
                }
                uint peak = simd_max(ranked[best]);
                uint id = simd_min(ranked[best] == peak ? best * 32 + lane : 384u);
                float winner = simd_shuffle(values[best], ushort(id % 32));
                if (lane == k) {
                    ids[row * 6 + k] = id;
                    score = winner;
                }
                if (lane == id % 32) ranked[best] = 0u;
            }
            float total = simd_sum(score);
            if (lane < 6) scores[row * 6 + lane] = (score / (total + 1e-20f)) * 1.5f;
            """
    )

    static func route(_ logits: MLXArray, bias: MLXArray, count: Int = 6) -> (ids: MLXArray, scores: MLXArray) {
        let raw = sqrt(logAddExp(logits, 0))
        if count == 6, raw.ndim == 2, raw.dim(1) == 384, bias.shape == [384] {
            let rows = raw.dim(0)
            let result = topSix(
                [raw, bias], grid: (rows * 32, 1, 1), threadGroup: (min(256, rows * 32), 1, 1),
                outputShapes: [[rows, 6], [rows, 6]], outputDTypes: [.uint32, .float32],
                cacheConfiguration: true)
            return (result[0], result[1])
        }
        let ids = argPartition(-(raw + bias), kth: count - 1, axis: -1)[.ellipsis, 0..<count]
        let scores = takeAlong(raw, ids, axis: -1)
        return (ids, (scores / (scores.sum(axis: -1, keepDims: true) + 1e-20)) * 1.5)
    }

    static func swiglu(_ gate: MLXArray, _ up: MLXArray) -> MLXArray {
        let g = minimum(gate.asType(.float32), 10)
        let u = clip(up.asType(.float32), min: -10, max: 10)
        return (g * sigmoid(g)) * u
    }

    /// Accumulate the six routed outputs in FP32 before adding the
    /// shared expert. Avoid two full-size cast buffers and a reduction.
    private static let combineExperts = MLXFast.metalKernel(
        name: "afm_v41_combine_experts",
        inputNames: ["routed", "shared"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            uint start = (i / Width) * (6 * Width) + i % Width;
            float sum = 0;
            for (uint j = 0; j < 6; ++j) sum += float(routed[start + j * Width]);
            out[i] = bfloat(sum + float(shared[i]));
            """)

    static func combine(_ routed: MLXArray, shared: MLXArray) -> MLXArray {
        precondition(routed.size == shared.size * 6)
        return combineExperts(
            [routed, shared], template: [("Width", shared.dim(-1))], grid: (shared.size, 1, 1),
            threadGroup: (min(256, shared.size), 1, 1), outputShapes: [shared.shape],
            outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

    // Preserve the BF16 rounding point between the six-expert reduction
    // and the FP32 four-stream residual update.
    private static let combineExpand = MLXFast.metalKernel(
        name: "afm_v41_combine_expand",
        inputNames: ["routed", "shared", "residual", "post", "comb"], outputNames: ["out"],
        source: """
            uint d = thread_position_in_grid.x;
            float sum = 0;
            for (uint j = 0; j < 6; ++j) sum += float(routed[j * D + d]);
            float block = float(bfloat(sum + float(shared[d])));
            for (uint dst = 0; dst < 4; ++dst) {
                float value = block * post[dst];
                for (uint src = 0; src < 4; ++src)
                    value += comb[4 * src + dst] * float(residual[src * D + d]);
                out[dst * D + d] = bfloat(value);
            }
            """)

    static func combineAndExpand(_ routed: MLXArray, shared: MLXArray,
                                 residual: MLXArray, post: MLXArray, comb: MLXArray) -> MLXArray {
        precondition(routed.size == 6 * 5120 && shared.size == 5120)
        precondition(residual.shape == [1, 4, 5120] && residual.dtype == .bfloat16)
        precondition(post.size == 4 && comb.size == 16)
        return combineExpand(
            [routed, shared, residual, post.asType(.float32), comb.asType(.float32)],
            template: [("D", 5120)], grid: (5120, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [residual.shape], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

    func moe(_ x: MLXArray, layer: Int, grouped: Bool = false,
             expand: (residual: MLXArray, post: MLXArray, comb: MLXArray)? = nil) -> MLXArray {
        let p = Self.root(layer) + "ffn."
        // Keep the gate and shared projections at their original GEMM shape.
        // Their rounding affects later routing even when the selected experts agree.
        func split(_ input: MLXArray, _ op: (MLXArray) -> MLXArray) -> MLXArray {
            if !grouped { return op(input) }
            return concatenated(stride(from: 0, to: input.dim(0), by: 512).map { i in
                op(input[i..<(i + 512)])
            }, axis: 0)
        }
        let logits = split(x) { linear($0.asType(.float32), p + "gate") }
        let routes = layer < 40 ? 6 : 3
        let (ids, scores) = Self.route(logits, bias: self[p + "gate.bias"], count: routes)
        let projections = experts[layer]
        // Below 256 tokens the backing gather still dispatches one vector
        // at a time. Reuse packed weights for equal expert IDs instead.
        let small = Self.useSmallExperts && (routes == 6 || routes == 3) && x.dtype == .bfloat16 && (2...6).contains(x.dim(0))
            ? V41SmallExperts(ids) : nil
        let runs = small == nil && Self.useExpertRuns && routes == 6 && x.dtype == .bfloat16
            && (Self.runMinimum..<256).contains(x.dim(0))
        let sorted = runs || ids.size >= 64
        let selected, inputs, factors: MLXArray
        let inverse: MLXArray?
        var tiles: V41ExpertTiles?
        let rounded = Self.fp8(x)
        if sorted {
            // Group prompt rows by expert, including the score used before
            // the down projection. Restore token order before reducing.
            let order = argSort(ids.flattened())
            selected = ids.flattened()[order]
            factors = scores.flattened()[order].reshaped(-1, 1, 1)
            let short = promptTiles && (256...512).contains(x.dim(0)) && Device.defaultDevice().deviceType == .gpu
            if routes == 6, rounded.dtype == .bfloat16,
               short || grouped || (Self.usePrefillTiles && x.dim(0) >= 2048) {
                // Gather input rows and scatter down projections in the tile kernel.
                // A wider tile amortizes dequantization on long prompts.
                // Inputs are BF16 and each MXFP4 weight times its power-of-two
                // scale is representable in BF16. Accumulate in FP32.
                let wide = (grouped && !short) || (DeepseekV41Model.widePrefill && x.dim(0) >= 4096)
                tiles = V41ExpertTiles(sortedIDs: selected, order: order, experts: 384, wide: wide, short: short)
                inputs = rounded
                inverse = nil
            } else {
                inputs = rounded[order.floorDivide(routes)].reshaped(-1, 1, 5120)
                inverse = argSort(order)
            }
        } else {
            selected = ids
            inputs = rounded.reshaped(-1, 1, 1, 5120)
            factors = scores.reshaped(-1, routes, 1, 1)
            inverse = nil
        }
        func project(_ index: Int, _ input: MLXArray) -> MLXArray {
            let bank = projections[index]
            if let tiles {
                return tiles.project(input, weight: bank.weight, scales: bank.scales, down: index == 1)
            }
            if index == 1, routedDown, !sorted, routes == 6, input.shape == [1, 6, 1, 2304],
               input.dtype == .bfloat16, selected.dtype == .uint32, Device.defaultDevice().deviceType == .gpu {
                return V41DecodeMetal.routedDown(input, ids: selected, weight: bank.weight, scale: bank.scales)
            }
            if index == 1, let small, Self.useSmallDown {
                return small(input, weight: bank.weight, scales: bank.scales)
            }
            if runs {
                return V41ExpertRuns.project(input, ids: selected, weight: bank.weight, scales: bank.scales)
            }
            return bank(input, selected, sorted: sorted)
        }
        let hidden: MLXArray
        if let small {
            let gate = projections[0], up = projections[2]
            let pair = small(inputs, weight: gate.weight, scales: gate.scales,
                             up: up.weight, upScales: up.scales)
            hidden = Self.expertHidden(pair, scores: factors)
        } else if pairedDecode, routes == 6, inputs.shape == [1, 1, 1, 5120],
                  inputs.dtype == .bfloat16, selected.dtype == .uint32, Device.defaultDevice().deviceType == .gpu {
            let gate = projections[0], up = projections[2]
            let pair = V41DecodeMetal.routedPair(
                inputs, ids: selected, gate: gate.weight, gateScale: gate.scales,
                up: up.weight, upScale: up.scales, narrow: narrowPair)
            hidden = Self.expertHidden(pair, scores: factors)
        } else if Self.usePairedExperts, !sorted, inputs.dtype == .bfloat16 {
            let gate = projections[0], up = projections[2]
            let pair = V41DecodeMetal.gateUp(
                inputs, ids: selected, gate: gate.weight, gateScale: gate.scales,
                up: up.weight, upScale: up.scales)
            hidden = Self.expertHidden(pair, scores: factors)
        } else {
            let gate = project(0, inputs)
            let up = project(2, inputs)
            hidden = Self.expertHidden(gate, up, scores: factors)
        }
        var routed = project(1, hidden)
        if let inverse { routed = routed[inverse] }
        let shared = p + "shared_experts."
        let sharedOutput = split(rounded) { rows in
            let sharedHidden = Self.expertHidden(linearRounded(rows, shared + "gate_up"))
            return linearRounded(sharedHidden, shared + "w2")
        }
        if routes == 3 {
            let result = routed.reshaped(-1, 3, 5120).asType(.float32).sum(axis: 1)
            return (result + sharedOutput.asType(.float32)).asType(.bfloat16)
        }
        if let expand {
            return Self.combineAndExpand(routed, shared: sharedOutput, residual: expand.residual,
                                         post: expand.post, comb: expand.comb)
        }
        return Self.combine(routed, shared: sharedOutput)
    }
}
