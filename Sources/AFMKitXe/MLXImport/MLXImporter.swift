import Foundation
import Glibc

/// Offline, CPU-only import. No GPU initialization or model code execution.
public enum XeMLXImporter {
    public enum Format: String, Sendable {
        /// Repack affine codes and store a pair of FP16 coefficients per 32 values.
        case q4_1
        /// Expand affine weights with FP16 multiply and add, as in MLX CPU dequantization.
        case f16
    }

    /// Convert a trusted local checkpoint directory. The output must be a new file.
    /// This performs synchronous I/O. Call off the UI thread and keep the source stable.
    public static func convert(checkpoint: URL, to output: URL, format: Format = .q4_1) throws {
        #if _endian(big)
        throw ImportFailure("MLX import requires a little-endian host.")
        #endif
        guard checkpoint.isFileURL, output.isFileURL, !output.hasDirectoryPath,
              !checkpoint.path.utf8.contains(0), !output.path.utf8.contains(0) else {
            throw ImportFailure("Expected a local checkpoint directory and output file.")
        }
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw ImportFailure("Output already exists: \(output.path)")
        }
        try Task.checkCancellation()
        let config = try MLXConfig.read(from: checkpoint)
        var tensors = try SafeTensors.read(from: checkpoint)
        let plan = try config.plan(tensors: &tensors, format: format)
        guard tensors.isEmpty else {
            throw ImportFailure("Unexpected tensor: \(tensors.keys.sorted().first ?? "")")
        }
        var header = config.metadata(format: format)
        try header.addTokenizer(from: checkpoint, vocabularySize: config.vocabSize, modelType: config.modelType)
        try writeNewFile(output) { file in
            try header.write(plan, to: file)
        }
    }

    // A sibling temporary file keeps incomplete imports invisible. link(2) also
    // refuses to replace an existing name if another writer won the race.
    static func writeNewFile(_ output: URL, body: (FileHandle) throws -> Void) throws {
        let temporary = output.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).partial")
        let fd = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { try? FileManager.default.removeItem(at: temporary) }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try body(file)
        try file.synchronize()
        try file.close()
        try Task.checkCancellation()
        guard link(temporary.path, output.path) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }
}

struct ImportFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct SafeTensors {
    struct Tensor {
        let dtype: String
        let shape: [Int]
        let bytes: Data
    }

    private struct Index: Decodable {
        let weight_map: [String: String]
    }

    private struct Entry: Decodable {
        let dtype: String?
        let shape: [Int]?
        let data_offsets: [Int]?
    }

    static func read(from directory: URL) throws -> [String: Tensor] {
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        let map = FileManager.default.fileExists(atPath: index.path)
            ? try JSONDecoder().decode(Index.self, from: Data(contentsOf: index)).weight_map : nil
        let files = map.map { Set($0.values) } ?? ["model.safetensors"]
        var tensors = [String: Tensor]()
        for name in files.sorted() {
            try Task.checkCancellation()
            guard name.hasSuffix(".safetensors"), !name.contains("/"), !name.utf8.contains(0) else {
                throw ImportFailure("Invalid shard name: \(name)")
            }
            let data = try Data(contentsOf: directory.appendingPathComponent(name), options: .alwaysMapped)
            let shard = try parse(data)
            for (key, tensor) in shard {
                guard tensors[key] == nil, map == nil || map?[key] == name else {
                    throw ImportFailure("Duplicate or incorrectly indexed tensor: \(key)")
                }
                tensors[key] = tensor
            }
        }
        if let map, map.count != tensors.count { throw ImportFailure("Incomplete safetensors index.") }
        return tensors
    }

    static func parse(_ data: Data) throws -> [String: Tensor] {
        guard data.count >= 8 else { throw ImportFailure("Truncated safetensors file.") }
        let length = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length <= 100_000_000, length <= data.count - 8 else {
            throw ImportFailure("Invalid safetensors header size.")
        }
        let start = data.startIndex + 8
        let base = start + Int(length)
        var entries = try JSONDecoder().decode([String: Entry].self, from: data[start..<base])
        entries.removeValue(forKey: "__metadata__")
        var tensors = [String: Tensor]()
        var cursor = 0
        let ordered = entries.sorted { ($0.value.data_offsets?.first ?? -1) < ($1.value.data_offsets?.first ?? -1) }
        for (key, entry) in ordered {
            guard let dtype = entry.dtype, ["U32", "F16", "F32", "BF16"].contains(dtype),
                  let shape = entry.shape, (1...2).contains(shape.count),
                  let offsets = entry.data_offsets, offsets.count == 2, offsets[0] == cursor,
                  offsets[1] > cursor, offsets[1] <= data.endIndex - base else {
                throw ImportFailure("Unsupported or invalid safetensors entry: \(key)")
            }
            var size = dtype == "F16" || dtype == "BF16" ? 2 : 4
            for dimension in shape {
                guard dimension > 0, dimension <= (offsets[1] - cursor) / size else {
                    throw ImportFailure("Invalid tensor dimensions: \(key)")
                }
                size *= dimension
            }
            guard size == offsets[1] - cursor else { throw ImportFailure("Wrong byte count: \(key)") }
            tensors[key] = Tensor(dtype: dtype, shape: shape, bytes: data[(base + cursor)..<(base + offsets[1])])
            cursor = offsets[1]
        }
        guard cursor == data.endIndex - base else { throw ImportFailure("Unclaimed safetensors bytes.") }
        return tensors
    }
}
