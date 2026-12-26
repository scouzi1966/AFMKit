import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41SmallExpertsTests: XCTestCase {
    func testPairedAndDownPreserveInterleavedRoutesAcrossFourUseBoundary() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let experts = 36, k = 512, n = 256
        let codes: [UInt32] = [0x76543210, 0x89ABCDEF, 0x67A85209]
        func bank(_ rows: Int, _ cols: Int, _ seed: Int) -> V41Weights.Projection {
            let words = (0..<(experts * rows * cols / 8)).map { codes[($0 + seed) % codes.count] }
            let values = arange(experts * rows * cols / 32) + seed
            let scales = (values % 7 + 121).asType(.uint8).reshaped(experts, rows, cols / 32)
            return V41Weights.Projection(weight: MLXArray(words, [experts, rows, cols / 8]), scales: scales)
        }
        let gate = bank(n, k, 0), up = bank(n, k, 1), down = bank(k, n, 2)
        for slots in [3, 6] {
            for count in 2...6 {
                let x = ((arange(count * k).asType(.float32) % 17 - 8) / 16)
                    .reshaped(count, 1, 1, k).asType(.bfloat16)
                let h = ((arange(count * slots * n).asType(.float32) % 13 - 6) / 16)
                    .reshaped(count, slots, 1, n).asType(.bfloat16)
                // Rotate shared experts through both target and draft slots.
                // Five matching rows force an expert into a second four-wide group.
                for shared in [0, slots / 2, slots] {
                    let routes = (0..<(count * slots)).map { i in
                        let row = i / slots, slot = (i % slots + row) % slots
                        return slot < shared ? slot : row * slots + slot
                    }
                    let ids = MLXArray(routes, [count, slots]).asType(.uint32)
                    let plan = V41SmallExperts(ids)
                    let pair = plan(x, weight: gate.weight, scales: gate.scales, up: up.weight, upScales: up.scales)
                    let expected = concatenated([gate(x, ids, sorted: false), up(x, ids, sorted: false)], axis: -1)
                    XCTAssertEqual(pair.shape, expected.shape)
                    XCTAssertTrue((pair .== expected).all().item(Bool.self))
                    let actual = plan(h, weight: down.weight, scales: down.scales)
                    let projected = down(h, ids, sorted: false)
                    XCTAssertEqual(actual.shape, projected.shape)
                    XCTAssertTrue((actual .== projected).all().item(Bool.self))
                }
            }
        }
    }
}
