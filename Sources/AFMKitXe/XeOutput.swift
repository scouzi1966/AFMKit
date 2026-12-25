import Foundation

/// Token boundaries can split a Unicode scalar or a stop sequence. Never emit a partial match.
struct XeOutput {
    private var pending = Data()
    private let stops: [Data]
    private(set) var stopped = false

    init(stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }.map { Data($0.utf8) }
    }

    mutating func append(_ bytes: [UInt8]) -> String {
        guard !stopped else { return "" }
        pending.append(contentsOf: bytes)
        if let end = stops.compactMap({ pending.range(of: $0)?.lowerBound }).min() {
            stopped = true
            let result = String(decoding: pending[..<end], as: UTF8.self)
            pending.removeAll()
            return result
        }
        var held = 0
        for stop in stops {
            var n = min(stop.count - 1, pending.count)
            while n > held {
                if pending.suffix(n).elementsEqual(stop.prefix(n)) { held = n; break }
                n -= 1
            }
        }
        let ready = pending.dropLast(held)
        // The last scalar may need up to three additional continuation bytes.
        var count = ready.count
        if let start = ready.suffix(3).lastIndex(where: { $0 & 0xc0 != 0x80 }) {
            let first = ready[start]
            let width = first >= 0xf0 ? 4 : first >= 0xe0 ? 3 : first >= 0xc0 ? 2 : 1
            if ready.endIndex - start < width { count = start - ready.startIndex }
        }
        let result = String(decoding: pending.prefix(count), as: UTF8.self)
        pending.removeFirst(count)
        return result
    }

    mutating func finish() -> String {
        defer { pending.removeAll() }
        return String(decoding: pending, as: UTF8.self)
    }
}
