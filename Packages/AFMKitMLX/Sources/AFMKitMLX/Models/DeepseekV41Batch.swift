import Foundation
import MLX
import MLXNN
@preconcurrency import MLXLMCommon

extension V41Sequence {
    func decodeError(for id: Int) -> Error? {
        if let failure { return failure }
        guard (0..<129280).contains(id), offset < DeepseekV41Model.contextLimit else {
            return MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
        }
        return nil
    }

    func alreadyVerified(_ token: Int) -> Bool {
        verified != nil && consumed < block.count && block[consumed] == token
    }
}

extension DeepseekV41Model {
    /// Only projections and feed-forward layers are packed. Each sequence
    /// owns its attention, speculation, Engram history and sampling state.
    static let alignDrafts = ProcessInfo.processInfo.environment["AFM_V41_ALIGN"] == "1"

    struct Block {
        let index: Int
        let sequence: V41Sequence
        let ids: [Int]
        let verify: Bool
        let range: Range<Int>
    }

    func decodeBatch(tokens: [Int], sequences: [V41Sequence]) throws -> [MLXArray] {
        precondition(tokens.count == sequences.count)
        var result = [Int: MLXArray]()
        var blocks = [Block]()
        var rows = 0
        func flush() throws {
            if blocks.count > 1 {
                try decodePacked(blocks, rows: rows, into: &result)
            } else if let b = blocks.first {
                let s = b.sequence
                let start = s.offset, history = s.history
                let logits = try forward(b.ids, sequence: s, logits: true, verify: b.verify)
                result[b.index] = b.verify
                    ? finishSpeculation(logits, sequence: s, start: start, history: history) : logits
            }
            blocks.removeAll(keepingCapacity: true)
            rows = 0
        }
        let plans = try planBatchSpeculation(tokens, sequences: sequences)
        for (index, s) in sequences.enumerated() {
            let plan = plans[index]
            let group: [Int]
            let verify: Bool
            switch plan {
            case .ready(let logits):
                result[index] = logits
                continue
            case .plain(let plain): (group, verify) = (plain, false)
            case .verify(let proposals): (group, verify) = (proposals, true)
            }
            guard s.offset + group.count <= Self.contextLimit,
                  group.allSatisfy({ (0..<129280).contains($0) }) else {
                throw MLXServiceError.loadFailed("Invalid token or DeepSeek V4.1 context limit exceeded")
            }
            // One long copy must not force every other client down the serial path.
            if rows + group.count > 32 { try flush() }
            blocks.append(Block(index: index, sequence: s, ids: group, verify: verify,
                                range: rows..<(rows + group.count)))
            rows += group.count
        }
        try flush()
        return try tokens.indices.map {
            guard let row = result[$0] else { throw MLXServiceError.loadFailed("Missing V4.1 decode row") }
            return row[0, -1, 0...]
        }
    }

    private func decodePacked(_ blocks: [Block], rows: Int, into result: inout [Int: MLXArray]) throws {
        let embedding = weights["embed.weight"].take(MLXArray(blocks.flatMap(\.ids)), axis: 0)
        var streams = broadcast(embedding.expandedDimensions(axis: 1), to: [rows, 4, Self.width])
        var pre = broadcast(identity, to: [rows, 4])
        let positions = MLXArray(blocks.flatMap { b in b.ids.indices.map { Int32(b.sequence.offset + $0) } })
        let frequencies = blocks[0].sequence.attention.frequencies
        var targets = [MLXArray]()
        var batchAttention = V41PackedAttention(spans: blocks.map {
            (rows: $0.range, offset: $0.sequence.offset, cache: $0.sequence.attention)
        })
        for (i, layer) in weights.layout.layers.enumerated() {
            if layer.engram != nil {
                streams = try engram.applyPacked(streams, layer: i,
                    tokens: blocks.map(\.ids), histories: blocks.map { $0.sequence.history })
            }
            if draftDepth > 0 && i >= 37 { targets.append(streams.mean(axis: 1)) }
            let v = decodeInput[i]([streams, pre, positions, frequencies])
            guard v.count == 7 else { throw MLXServiceError.loadFailed("V4.1 packed projection failed") }
            let values = batchAttention.attend(v, layer: i, weights: weights)
            let out = decodeFFN[i]([streams, values, v[1], v[2], v[3], positions, frequencies])
            guard out.count == 2 else { throw MLXServiceError.loadFailed("V4.1 packed FFN failed") }
            (streams, pre) = (out[0], out[1])
            if i.isMultiple(of: 4) || i == 13 { asyncEval(streams, pre) }
        }
        let norm = MLXFast.rmsNorm(Self.collapse(streams, pre), weight: weights["norm.weight"], eps: Self.epsilon)
        let logits = targetHead(norm)
        for b in blocks {
            let s = b.sequence
            retainTargets(targets.map { $0[b.range] }, sequence: s, logits: true)
            let span = logits[0..., b.range]
            if b.verify {
                result[b.index] = finishSpeculation(span, sequence: s, start: s.offset, history: s.history)
            } else {
                s.offset += b.ids.count
                s.history = Array((s.history + b.ids).suffix(3))
                result[b.index] = span
            }
        }
    }
}
