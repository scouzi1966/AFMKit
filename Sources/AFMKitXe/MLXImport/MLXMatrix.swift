import Foundation

/// All shapes and byte ranges are checked by the checkpoint reader and model plan.
struct MLXMatrix {
    let weights, scales, biases: Data
    let bfloat: Bool
    let rows, columns, group: Int
    let headWidth: Int?

    // GGML Llama rotary coordinates are interleaved. MLX stores two halves per Q/K head.
    func sourceRow(_ row: Int) -> Int {
        guard let width = headWidth else { return row }
        let local = row % width
        return row - local + local / 2 + (local % 2) * (width / 2)
    }

    func tensor(_ name: String, format: XeMLXImporter.Format) -> GGUFTensor {
        GGUFTensor(name: name, dimensions: [columns, rows], type: format == .q4_1 ? .q4_1 : .f16) { file in
            try weights.withUnsafeBytes { w in
                try scales.withUnsafeBytes { s in
                    try biases.withUnsafeBytes { b in
                        try write(w, s, b, format: format, to: file)
                    }
                }
            }
        }
    }

    private func coefficient(_ bytes: UnsafeRawBufferPointer, _ offset: Int) -> Float16 {
        let bits = bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
        return bfloat ? Float16(Float(bitPattern: UInt32(bits) << 16)) : Float16(bitPattern: bits)
    }

    private func write(_ w: UnsafeRawBufferPointer, _ s: UnsafeRawBufferPointer, _ b: UnsafeRawBufferPointer,
                       format: XeMLXImporter.Format, to file: FileHandle) throws {
        let groups = columns / group
        let groupBytes = format == .q4_1 ? group / 32 * 20 : group * 2
        let rowBytes = groupBytes * groups
        let batch = min(rows, max(1, 4 * 1024 * 1024 / rowBytes))
        var buffer = Data(count: batch * rowBytes)
        var lookup = [Float16](repeating: 0, count: 16)
        for first in stride(from: 0, to: rows, by: batch) {
            try Task.checkCancellation()
            let n = min(rows - first, batch)
            try buffer.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
                for row in 0..<n {
                    let base = sourceRow(first + row) * groups
                    for j in 0..<groups {
                        let src = (base + j) * (group / 2)
                        let dst = row * rowBytes + j * groupBytes
                        let offset = (base + j) * 2
                        let scale = coefficient(s, offset)
                        let bias = coefficient(b, offset)
                        guard scale.isFinite, bias.isFinite else { throw ImportFailure("Non-finite MLX coefficient.") }
                        switch format {
                        case .q4_1:
                            // Each 20-byte block has d, m and 16 bytes pairing q[i] with q[i+16].
                            // MLX pairs adjacent codes and shares d, m across the entire group.
                            for block in 0..<(group / 32) {
                                let input = src + block * 16
                                let output = dst + block * 20
                                out.storeBytes(of: scale, toByteOffset: output, as: Float16.self)
                                out.storeBytes(of: bias, toByteOffset: output + 2, as: Float16.self)
                                for k in 0..<8 {
                                    let lo = w[input + k]
                                    let hi = w[input + k + 8]
                                    out[output + 4 + 2 * k] = (lo & 15) | (hi << 4)
                                    out[output + 5 + 2 * k] = (lo >> 4) | (hi & 0xf0)
                                }
                            }
                        case .f16:
                            for code in 0..<16 { lookup[code] = Float16(code) * scale + bias }
                            for k in 0..<(group / 2) {
                                let pair = w[src + k]
                                let low = lookup[Int(pair & 15)]
                                let high = lookup[Int(pair >> 4)]
                                guard low.isFinite, high.isFinite else { throw ImportFailure("FP16 weight overflow.") }
                                out.storeBytes(of: low, toByteOffset: dst + 4 * k, as: Float16.self)
                                out.storeBytes(of: high, toByteOffset: dst + 4 * k + 2, as: Float16.self)
                            }
                        }
                    }
                }
            }
            try file.write(contentsOf: buffer.prefix(n * rowBytes))
        }
    }
}
