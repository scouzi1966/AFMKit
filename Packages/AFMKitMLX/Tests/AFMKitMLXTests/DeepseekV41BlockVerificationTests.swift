import MLX
import XCTest

@testable import AFMKitMLX

final class DeepseekV41BlockVerificationTests: XCTestCase {
    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    func testEnumerateJointOutputDistribution() {
        for depth in 1...5 {
            exhaustive(depth, false)
            exhaustive(depth, true)
        }
    }

    func testSequenceCorrectsOnlySubmittedRowsAndPreservesBonus() {
        let sequence = V41Sequence(allowsDraft: true)
        let raw = MLXArray([Float(1), 0, -1, 1, 3, -2], [1, 3, 2])
        sequence.block = [51, 1, 0]
        sequence.distributions = (0..<5).map { i in
            MLXArray([Float(i + 1) / 8, Float(7 - i) / 8], [1, 2])
        }
        let direct = V41BlockVerification.apply(
            target: softmax(raw[0, ..<2], axis: -1),
            draft: concatenated(Array(sequence.distributions.prefix(2)), axis: 0),
            tokens: [1, 0])
        sequence.attention.beginVerification()
        let result = sequence.prepareSampling(raw, enabled: true)
        sequence.verified = result
        sequence.consumed = 1
        XCTAssertTrue(sequence.distributions.isEmpty)
        for i in 0..<2 {
            let row = sequence.row(result, at: i)
            XCTAssertEqual(row.asArray(Float.self), direct[i].asArray(Float.self))
        }
        XCTAssertEqual(sequence.row(result, at: 2).asArray(Float.self), [3, -2])
        sequence.commitVerifiedPrefix()
        sequence.block = [15, 0, 1]
        XCTAssertTrue((sequence.prepareSampling(raw, enabled: true) .== raw).all().item(Bool.self))
    }

    func testIdenticalDistributionsAlwaysAccept() {
        let p = MLXArray([Float(0.5), 0.5, 0, 1], [2, 2])
        let adjusted = V41BlockVerification.apply(target: p, draft: p, tokens: [0, 1])
        XCTAssertEqual(softmax(adjusted, axis: -1).asArray(Float.self), [1, 0, 0, 1])
    }

    // Enumerate every proposed path and every emitted path. Once an ID is
    // rejected the remaining distribution comes from the target. With
    // variable depth only the first proposed token determines the cutoff.
    private func exhaustive(_ depth: Int, _ varying: Bool) {
        let states = 1 << depth
        func dist(_ path: Int, _ i: Int, _ draft: Bool) -> Float {
            let v = (path & ((1 << i) - 1)) * 7 + i * 3
            return draft
                ? [0.13, 0.86, 0.50, 0.31, 0.94][v % 5] : [0.60, 0.32, 0.50, 0.96, 0.15][v % 5]
        }
        var prob = [Float](repeating: 0, count: states)
        var matched: Float = 0
        for d in 0..<states {
            let count = varying && d % 2 == 1 ? min(2, depth) : depth
            if d >= 1 << count { continue }
            let ids = (0..<count).map { (d >> $0) & 1 }
            var weight: Float = 1
            var p = [Float]()
            var q = [Float]()
            for i in 0..<count {
                let a = dist(d, i, false)
                let b = dist(d, i, true)
                p += [a, 1 - a]
                q += [b, 1 - b]
                weight *= ids[i] == 0 ? b : 1 - b
            }
            let logits = V41BlockVerification.apply(
                target: MLXArray(p, [count, 2]), draft: MLXArray(q, [count, 2]), tokens: ids)
            let actual = softmax(logits, axis: -1).asArray(Float.self)
            for y in 0..<states {
                var path = true
                var mass = weight
                var n = 0
                for i in 0..<depth {
                    let bit = (y >> i) & 1
                    if i < count && path {
                        mass *= actual[2 * i + bit]
                        path = ids[i] == bit
                        if path { n += 1 }
                    } else {
                        let a = dist(y, i, false)
                        mass *= bit == 0 ? a : 1 - a
                    }
                }
                prob[y] += mass
                matched += mass * Float(n)
            }
        }
        var error: Float = 0
        for y in 0..<states {
            var expected: Float = 1
            for i in 0..<depth {
                let a = dist(y, i, false)
                expected *= ((y >> i) & 1) == 0 ? a : 1 - a
            }
            XCTAssertTrue(prob[y].isFinite)
            error = max(error, abs(prob[y] - expected))
        }
        XCTAssertLessThan(error, 0.000002)
        XCTAssertGreaterThan(matched, 0)
    }

    func testDraftInverseCDFAtGapsAndGroupEdges() throws {
        var values = [Float](repeating: 0, count: 129280)
        let ids = [0, 7, 8, 255, 256, 4095, 4096, 129279]
        for id in ids { values[id] = 0.125 }
        let q = MLXArray(values).reshaped(1, -1)
        for (index, expected) in ids.enumerated() {
            let lo = Float(index) / 8, hi = Float(index + 1) / 8
            for u in [lo, (lo + hi) / 2, hi.nextDown] {
                let actual = V41DraftCDF.sample(q, uniform: MLXArray([u]))
                XCTAssertEqual(actual.item(Int.self), expected)
            }
        }
    }

    func testDraftInverseCDFMatchesReference() throws {
        let w = (0..<129280).map { i in Float((i * 739) % 193) }
        let q = MLXArray(w) / Float(w.reduce(0.0) { $0 + Double($1) })
        let cumulative = w.reduce(into: [Double]()) { c, x in c.append((c.last ?? 0) + Double(x)) }
        for i in 0..<64 {
            let u = (Float(i) + 0.417) / 64
            let token = V41DraftCDF.sample(q, uniform: MLXArray([u])).item(Int.self)
            XCTAssertTrue(w[token] > 0)
            let upper = cumulative[token] / cumulative.last!
            let lower = (cumulative[token] - Double(w[token])) / cumulative.last!
            XCTAssertLessThanOrEqual(lower, Double(u) + 0.000001)
            XCTAssertGreaterThanOrEqual(upper, Double(u) - 0.000001)
        }
    }
}
