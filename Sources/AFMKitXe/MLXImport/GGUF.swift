import Foundation

// GGUF v3, little-endian. Keep metadata in memory and stream aligned tensor payloads.
private extension Data {
    mutating func number<T: FixedWidthInteger>(_ value: T) {
        Swift.withUnsafeBytes(of: value.littleEndian) { append(contentsOf: $0) }
    }

    mutating func string(_ text: String) {
        number(UInt64(text.utf8.count))
        append(contentsOf: text.utf8)
    }
}

struct GGUFHeader {
    private enum Kind: UInt32 {
        case uint32 = 4, int32 = 5, float32 = 6, bool = 7, string = 8, array = 9
    }

    private var fields = Data()
    private var count: UInt64 = 0

    private mutating func key(_ name: String, _ type: Kind) {
        fields.string(name)
        fields.number(type.rawValue)
        count += 1
    }

    mutating func set(_ name: String, _ value: String) {
        key(name, .string)
        fields.string(value)
    }

    mutating func set(_ name: String, _ value: Int) {
        key(name, .uint32)
        fields.number(UInt32(value))
    }

    mutating func set(_ name: String, _ value: Float) {
        key(name, .float32)
        fields.number(value.bitPattern)
    }

    mutating func set(_ name: String, _ value: Bool) {
        key(name, .bool)
        fields.append(value ? 1 : 0)
    }

    mutating func set(_ name: String, _ values: [String]) {
        key(name, .array)
        fields.number(Kind.string.rawValue)
        fields.number(UInt64(values.count))
        for value in values { fields.string(value) }
    }

    mutating func set(_ name: String, _ values: [Int32]) {
        key(name, .array)
        fields.number(Kind.int32.rawValue)
        fields.number(UInt64(values.count))
        for value in values { fields.number(value) }
    }

    func write(_ plan: [GGUFTensor], to file: FileHandle) throws {
        var header = Data("GGUF".utf8)
        header.number(UInt32(3))
        header.number(UInt64(plan.count))
        header.number(count)
        header.append(fields)
        var offset: UInt64 = 0
        for tensor in plan {
            header.string(tensor.name)
            header.number(UInt32(tensor.dimensions.count))
            for dimension in tensor.dimensions { header.number(UInt64(dimension)) }
            header.number(tensor.type.rawValue)
            header.number(offset)
            offset += UInt64(tensor.size + tensor.padding)
        }
        header.append(Data(count: (32 - header.count % 32) % 32))
        try file.write(contentsOf: header)
        for tensor in plan {
            try Task.checkCancellation()
            try tensor.write(file)
            if tensor.padding != 0 { try file.write(contentsOf: Data(count: tensor.padding)) }
        }
        guard try file.offset() == UInt64(header.count) + offset else {
            throw ImportFailure("Incorrect GGUF payload length.")
        }
    }
}

struct GGUFTensor {
    enum Kind: UInt32 { case f32 = 0, f16 = 1, q4_1 = 3 }

    let name: String
    let dimensions: [Int] // contiguous dimension first
    let type: Kind
    let write: (FileHandle) throws -> Void

    var size: Int {
        let n = dimensions.reduce(1, *)
        switch type {
        case .f32: return n * 4
        case .f16: return n * 2
        case .q4_1: return n / 32 * 20
        }
    }
    var padding: Int { (32 - size % 32) % 32 }
}
