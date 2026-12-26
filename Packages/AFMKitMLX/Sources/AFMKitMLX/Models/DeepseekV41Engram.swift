import CryptoKit
import Darwin
import Foundation
import MLX
import os

enum V41EngramError: LocalizedError {
    case invalidVocabulary(String)
    case invalidTable(String)
    case invalidToken(Int)
    var errorDescription: String? {
        switch self {
        case .invalidVocabulary(let detail): "Invalid V4.1 Engram vocabulary: \(detail)"
        case .invalidTable(let detail): "Invalid V4.1 Engram table: \(detail)"
        case .invalidToken(let token): "Invalid V4.1 Engram token: \(token)"
        }
    }
}

/// The hash input for each token is its normalized vocabulary ID, not its BPE ID.
enum V41EngramVocabulary {
    private struct Tokenizer: Decodable {
        struct BPE: Decodable { let vocab: [String: Int] }
        struct Added: Decodable { let id: Int; let content: String }
        let model: BPE
        let added_tokens: [Added]
    }

    /// Inverse of the ByteLevel tokenizer's mapping from bytes to printable code points.
    private static let byteMap: [UInt32: UInt8] = {
        var table = [UInt32: UInt8]()
        var extra: UInt32 = 256
        for b in UInt8.min...UInt8.max {
            switch b {
            case 33...126, 161...172, 174...255: table[UInt32(b)] = b
            default:
                table[extra] = b
                extra += 1
            }
        }
        return table
    }()

    static func normalizedKey(_ raw: String) -> String {
        var bytes = [UInt8]()
        for scalar in raw.unicodeScalars {
            guard let byte = byteMap[scalar.value] else {
                // A special token outside the ByteLevel alphabet is decoded verbatim.
                return normalize(raw)
            }
            bytes.append(byte)
        }
        let decoded = String(decoding: bytes, as: UTF8.self)
        // Tokens ending partway through a multibyte sequence must remain distinct.
        return decoded.unicodeScalars.contains("\u{fffd}") ? raw : normalize(decoded)
    }

    private static func normalize(_ text: String) -> String {
        let decomposed = text.precomposedStringWithCompatibilityMapping.decomposedStringWithCanonicalMapping
        var normalized = ""
        var wasSpace = false
        for c in decomposed.unicodeScalars where ![.nonspacingMark, .spacingMark, .enclosingMark].contains(c.properties.generalCategory) {
            switch c {
            case " ", "\t", "\r", "\n":
                if !wasSpace { normalized.append(" ") }
                wasSpace = true
            default:
                normalized += c.properties.lowercaseMapping
                wasSpace = false
            }
        }
        if normalized == " " { return normalized }
        let trimmed = normalized.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? text : trimmed.replacingOccurrences(of: "\u{e000}", with: " ")
    }

    static func build(at file: URL) throws -> [Int64] {
        let tokenizer = try JSONDecoder().decode(Tokenizer.self, from: Data(contentsOf: file))
        var byID = [String?](repeating: nil, count: 129_280)
        for (token, id) in tokenizer.model.vocab {
            guard byID.indices.contains(id), byID[id] == nil else {
                throw V41EngramError.invalidVocabulary("invalid or repeated ID \(id)")
            }
            byID[id] = token
        }
        for token in tokenizer.added_tokens {
            guard byID.indices.contains(token.id), byID[token.id] == nil || byID[token.id] == token.content else {
                throw V41EngramError.invalidVocabulary("conflicting added ID \(token.id)")
            }
            byID[token.id] = token.content
        }
        // Match Rust byte equality, even for canonically equivalent Unicode strings.
        var ids = [[UInt8]: Int64]()
        var result = [Int64]()
        result.reserveCapacity(byID.count)
        for (id, raw) in byID.enumerated() {
            guard let raw else { throw V41EngramError.invalidVocabulary("missing ID \(id)") }
            let key = Array(normalizedKey(raw).utf8)
            if let mapped = ids[key] {
                result.append(mapped)
            } else {
                let next = Int64(ids.count)
                ids[key] = next
                result.append(next)
            }
        }
        // Every later ID shifts after a single missed normalization. Check the complete
        // little-endian UInt32 map against 1214's Rust tokenizer, not just its size.
        let checksum = result.map { UInt32($0).littleEndian }.withUnsafeBytes {
            SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
        }
        guard ids.count == 99_092, checksum == "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481" else {
            throw V41EngramError.invalidVocabulary("compressed IDs differ from DeepSeek V4.1 Flash 1214")
        }
        return result
    }
}

/// The two embedding tables total about 203 GB. Keep only the selected rows
/// in memory and use positional reads so workers never share a file cursor.
final class V41EngramStorage: Sendable {
    typealias Location = (url: URL, offset: UInt64, size: Int)

    private struct Region: Sendable {
        let file: FileHandle
        let offset: off_t

        init(_ location: Location, bytes: Int) throws {
            let file = try FileHandle(forReadingFrom: location.url)
            let end = try file.seekToEnd()
            guard location.size == bytes, end >= UInt64(bytes), location.offset <= end - UInt64(bytes) else {
                throw V41EngramError.invalidTable("unexpected tensor size or offset in \(location.url.lastPathComponent)")
            }
            self.file = file
            self.offset = off_t(location.offset)
            // Lookups are sparse over the entire file. Retain the OS page cache
            // but avoid pulling in consecutive blocks that will not be used.
            _ = fcntl(file.fileDescriptor, F_RDAHEAD, 0)
        }

        func read(_ row: Int, count: Int, into destination: UnsafeMutableRawPointer) throws {
            let start = offset + off_t(row * count)
            var done = 0
            while done < count {
                let n = pread(file.fileDescriptor, destination + done, count - done, start + off_t(done))
                guard n > 0 else {
                    if n < 0 && errno == EINTR { continue }
                    if n == 0 { throw V41EngramError.invalidTable("unexpected EOF at row \(row)") }
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                done += n
            }
        }
    }

    // Direct-mapped immutable checkpoint rows, independent of the prompt
    // and KV caches. Exact tags make collisions misses. Keep disk I/O out
    // of the critical sections and publish only fully read rows.
    private struct RowCache {
        var tags: [Int]
        var bytes: Data

        init(capacity: Int) {
            tags = Array(repeating: -1, count: capacity)
            bytes = Data(count: capacity * 264)
        }
    }
    private let cache: OSAllocatedUnfairLock<RowCache>?
    private let values: Region
    private let scales: Region
    private let rowCount: Int

    init(values: Location, scales: Location, rowCount: Int, cacheRows: Int = 0) throws {
        guard rowCount > 0, rowCount <= Int(Int32.max) else {
            throw V41EngramError.invalidTable("invalid row count")
        }
        let capacity = min(rowCount, cacheRows, 524288)
        cache = capacity > 0 ? OSAllocatedUnfairLock(initialState: RowCache(capacity: capacity)) : nil
        self.rowCount = rowCount
        self.values = try Region(values, bytes: rowCount * 256)
        self.scales = try Region(scales, bytes: rowCount * 8)
    }

    func gather(_ rows: [Int]) throws -> Data {
        guard !rows.isEmpty, rows.allSatisfy({ (0..<rowCount).contains($0) }) else {
            throw V41EngramError.invalidTable("invalid row index")
        }
        guard let cache else { return try readRows(rows) }
        var misses = [Int]()
        var destinations = [Int]()
        var packed = Data(count: rows.count * 264)
        packed.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
            cache.withLockUnchecked { table in
                table.bytes.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                    for (i, row) in rows.enumerated() {
                        let slot = row % table.tags.count
                        if table.tags[slot] == row {
                            memcpy(dst.baseAddress! + i * 264, src.baseAddress! + slot * 264, 264)
                        } else {
                            misses.append(row)
                            destinations.append(i)
                        }
                    }
                }
            }
        }
        if misses.isEmpty { return packed }
        let fetched = try readDistinct(misses)
        fetched.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            packed.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                cache.withLockUnchecked { table in
                    table.bytes.withUnsafeMutableBytes { (store: UnsafeMutableRawBufferPointer) in
                        for (i, row) in misses.enumerated() {
                            let slot = row % table.tags.count
                            table.tags[slot] = row
                            memcpy(store.baseAddress! + slot * 264, src.baseAddress! + i * 264, 264)
                            memcpy(dst.baseAddress! + destinations[i] * 264, src.baseAddress! + i * 264, 264)
                        }
                    }
                }
            }
        }
        return packed
    }

    // One chunk can refer to the same immutable embedding hundreds of times.
    // Read each cold value and scale once, retaining occurrence order even
    // when two distinct IDs map to the same cache slot.
    private func readDistinct(_ rows: [Int]) throws -> Data {
        guard rows.count >= 512 else { return try readRows(rows) }
        var slots = [Int: Int]()
        var unique = [Int]()
        var offsets = [Int]()
        offsets.reserveCapacity(rows.count)
        for row in rows {
            if let index = slots[row] {
                offsets.append(index)
            } else {
                slots[row] = unique.count
                offsets.append(unique.count)
                unique.append(row)
            }
        }
        let fetched = try readRows(unique)
        if rows.count == unique.count { return fetched }
        var packed = Data(count: rows.count * 264)
        fetched.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            packed.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                for (i, index) in offsets.enumerated() {
                    memcpy(dst.baseAddress! + i * 264, src.baseAddress! + index * 264, 264)
                }
            }
        }
        return packed
    }

    private func readRows(_ rows: [Int]) throws -> Data {
        let values = self.values
        let scales = self.scales
        let failure = OSAllocatedUnfairLock<(any Error)?>(initialState: nil)
        var packed = Data(count: rows.count * 264)
        packed.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
            // concurrentPerform joins inside this scope. Each work item owns
            // exactly one disjoint 264-byte span in the destination.
            nonisolated(unsafe) let base = buffer.baseAddress!
            DispatchQueue.concurrentPerform(iterations: rows.count) { i in
                do {
                    let block = base + i * 264
                    try values.read(rows[i], count: 256, into: block)
                    try scales.read(rows[i], count: 8, into: block + 256)
                } catch {
                    failure.withLock { $0 = error }
                }
            }
        }
        if let error = failure.withLock({ $0 }) { throw error }
        return packed
    }

    /// E4M3 values have one unsigned E8M0 exponent per 32 channels.
    static func dequantize(_ packed: Data) -> MLXArray {
        let raw = MLXArray(packed, [packed.count / 264, 264], dtype: .uint8)
        let values = MLX.fromFP8(raw[0..., 0..<256]).reshaped([-1, 8, 32])
        let exponents = raw[0..., 256..<264].asType(.float32)
        let scales = MLX.pow(Float(2), exponents - 127)
        return (values * scales.expandedDimensions(axis: -1)).asType(.bfloat16).reshaped([-1, 256])
    }
}

final class V41Engram {
    // Official NumPy default_rng(10007 * layer) integers below
    // (Int64.max / 99092) / 2, doubled and incremented to keep them odd.
    private static let multipliers: [Int: [Int64]] = [
        1: [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391],
        14: [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591]
    ]

    private let weights: V41Weights
    private let tokenMap: [Int64]
    private let tables: [Int: V41EngramStorage]

    init(directory: URL, weights: V41Weights) throws {
        self.weights = weights
        self.tokenMap = try V41EngramVocabulary.build(at: directory.appendingPathComponent("tokenizer.json"))
        var tables = [Int: V41EngramStorage]()
        for (layer, config) in weights.layout.layers.enumerated() {
            guard let table = config.engram else { continue }
            guard Self.multipliers[layer] != nil, table.heads == 8, table.buckets.count == 24 else {
                throw V41EngramError.invalidTable("unsupported layout at layer \(layer)")
            }
            let prefix = "layers.\(layer).engram.embed"
            tables[layer] = try V41EngramStorage(
                values: weights.location("\(prefix).weight"),
                scales: weights.location("\(prefix).scale"),
                rowCount: table.rows,
                cacheRows: ProcessInfo.processInfo.environment["AFM_V41_ROWS"] == "1" ? 262144 : 0)
        }
        self.tables = tables
    }

    /// History contains raw token IDs in chronological order, newest last.
    /// Only the final three IDs can contribute to the next 4-gram.
    static func rowIndices(
        table: AFMDeepseekV41Layout.EngramTable, layer: Int, tokenMap: [Int64],
        tokens: [Int], history: [Int]
    ) throws -> [Int] {
        guard let factors = multipliers[layer], tokenMap.count > 2 else {
            throw V41EngramError.invalidTable("missing hash parameters")
        }
        func compressed(_ id: Int) throws -> Int64 {
            guard tokenMap.indices.contains(id) else { throw V41EngramError.invalidToken(id) }
            return tokenMap[id]
        }
        var recent: [Int64?] = try history.suffix(3).reversed().map { try compressed($0) }
        var rows = [Int]()
        rows.reserveCapacity(tokens.count * table.buckets.count)
        for token in tokens {
            recent.insert(try compressed(token), at: 0)
            rows += try table.hashRows(recentTokens: recent, padding: tokenMap[2], multipliers: factors)
            if recent.count == 4 { recent.removeLast() }
        }
        return rows
    }

    // Only positional reads and the immutable-row cache run off-thread.
    // MLX tensors stay on the model executor. One task per Engram layer,
    // bounded by the current prompt chunk, with no state shared across requests.
    struct Read {
        private let group = DispatchGroup()
        private let result = OSAllocatedUnfairLock<Result<Data, Error>?>(initialState: nil)

        init(_ storage: V41EngramStorage, rows: [Int]) {
            let box = result
            DispatchQueue.global(qos: .userInitiated).async(group: group) {
                let fetched = Result { try storage.gather(rows) }
                box.withLock { $0 = fetched }
            }
        }

        func get() throws -> Data {
            group.wait()
            guard let fetched = result.withLock({ $0 }) else {
                throw V41EngramError.invalidTable("missing Engram read")
            }
            return try fetched.get()
        }
    }

    static let pipeline = ProcessInfo.processInfo.environment["AFM_V41_PIPELINE"] == "1"
    private static let readAhead = ProcessInfo.processInfo.environment["AFM_V41_READ_AHEAD"] == "1"
    func prefetch(tokens: [Int], history: [Int]) throws -> [Int: Read] {
        guard tokens.count >= 128, Self.readAhead else { return [:] }
        var reads = [Int: Read]()
        for layer in tables.keys.sorted() {
            guard let table = weights.layout.layers[layer].engram, let storage = tables[layer] else { continue }
            let rows = try Self.rowIndices(
                table: table, layer: layer, tokenMap: tokenMap, tokens: tokens, history: history)
            reads[layer] = Read(storage, rows: rows)
        }
        return reads
    }

    func apply(_ x: MLXArray, layer: Int, tokens: [Int], history: [Int], read: Read? = nil) throws -> MLXArray {
        if let read { return project(x, packed: try read.get(), layer: layer) }
        guard let storage = tables[layer], let table = weights.layout.layers[layer].engram else { return x }
        let rows = try Self.rowIndices(
            table: table, layer: layer, tokenMap: tokenMap, tokens: tokens, history: history)
        return try projectRows(x, rows: rows, storage: storage, layer: layer)
    }

    func applyPacked(_ x: MLXArray, layer: Int, tokens: [[Int]], histories: [[Int]]) throws -> MLXArray {
        guard tokens.count == histories.count, !tokens.isEmpty, tokens.allSatisfy({ !$0.isEmpty }),
              tokens.reduce(0, { $0 + $1.count }) == x.dim(0) else {
            throw V41EngramError.invalidTable("inconsistent Engram batch")
        }
        guard let storage = tables[layer], let table = weights.layout.layers[layer].engram else { return x }
        if !V41PackedAttention.enabled {
            var start = 0
            return concatenated(try zip(tokens, histories).map { ids, history in
                let range = start..<(start + ids.count)
                start += ids.count
                return try apply(x[range], layer: layer, tokens: ids, history: history)
            })
        }
        // Hash independently before packing so no n-gram crosses a request.
        var rows = [Int]()
        rows.reserveCapacity(x.dim(0) * table.buckets.count)
        for (ids, history) in zip(tokens, histories) {
            rows += try Self.rowIndices(
                table: table, layer: layer, tokenMap: tokenMap, tokens: ids, history: history)
        }
        return try projectRows(x, rows: rows, storage: storage, layer: layer)
    }

    private func projectRows(
        _ x: MLXArray, rows: [Int], storage: V41EngramStorage, layer: Int
    ) throws -> MLXArray {
        project(x, packed: try storage.gather(rows), layer: layer)
    }

    private func project(_ x: MLXArray, packed: Data, layer: Int) -> MLXArray {
        let embedded = V41EngramStorage.dequantize(packed)
        let prefix = "layers.\(layer).engram"
        let kv = weights.linear(embedded.reshaped([x.dim(0), 6144]), "\(prefix).wkv")
        return Self.gatedResidual(
            x, kv: kv, qWeight: weights["\(prefix).q_weight"], kWeight: weights["\(prefix).k_weight"])
    }

    /// Normalize each of the four copies independently. They share the last
    /// value vector but have different keys and learned gate weights.
    static func gatedResidual(_ x: MLXArray, kv: MLXArray, qWeight: MLXArray, kWeight: MLXArray) -> MLXArray {
        let width = x.dim(-1)
        let split = x.dim(-2) * width
        let key = kv[0..., 0..<split].reshaped(x.shape).asType(.float32)
        let value = kv[0..., split...].asType(.float32).expandedDimensions(axis: 1)
        let h = x.asType(.float32)
        let weight = qWeight.asType(.float32) * kWeight.asType(.float32)
        let hInv = rsqrt(h.square().mean(axis: -1) + Float(1e-20))
        let kInv = rsqrt(key.square().mean(axis: -1) + Float(1e-20))
        let dot = (h * weight * key).sum(axis: -1) * (hInv * kInv) / Float(width).squareRoot()
        let magnitude = sqrt(maximum(dot.abs(), Float(1e-6)))
        let gate = sigmoid(which(dot .< 0, -magnitude, magnitude))
        return (h + gate.expandedDimensions(axis: -1) * value).asType(x.dtype)
    }
}
