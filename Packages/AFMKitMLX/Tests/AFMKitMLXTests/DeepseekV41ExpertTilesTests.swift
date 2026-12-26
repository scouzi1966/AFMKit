import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41ExpertTilesTests: XCTestCase {
    func testTiledExpertProjectionHandlesMissingExpertsTailsAndPermutation() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let experts = 32, tokens = 37
        let active = [0, 1, 3, 7, 14, 23, 31]
        let ids = MLXArray((0..<(tokens * 6)).map { active[($0 * 3) % active.count] }).asType(.uint32)
        let order = argSort(ids)
        let sorted = ids[order]
        let tiles = V41ExpertTiles(sortedIDs: sorted, order: order, experts: experts)
        let wide = V41ExpertTiles(sortedIDs: sorted, order: order, experts: experts, wide: true)
        for (k, n, down) in [(512, 128, false), (128, 512, true)] {
            let codes: [UInt32] = [0x76543210, 0x89ABCDEF, 0x67A85209]
            let words = (0..<(experts * n * k / 8)).map { codes[$0 % 3] }
            let weight = MLXArray(words, [experts, n, k / 8])
            let scales = ((arange(experts * n * k / 32) % 7) + 121)
                .asType(.uint8).reshaped(experts, n, k / 32)
            let rows = down ? ids.size : tokens
            let x = ((arange(rows * k).asType(.float32) % 17 - 8) / 16)
                .reshaped(rows, 1, k).asType(.bfloat16)
            let input = down ? x : x[order.floorDivide(6)]
            let bank = V41Weights.Projection(weight: weight, scales: scales)
            let y = bank(input, sorted, sorted: true)
            let expected = down ? y[argSort(order)] : y
            let actual = tiles.project(x, weight: weight, scales: scales, down: down)
            let wideResult = wide.project(x, weight: weight, scales: scales, down: down)
            XCTAssertTrue((wideResult .== expected).all().item(Bool.self))
            XCTAssertEqual(actual.shape, expected.shape)
            XCTAssertEqual(actual.dtype, expected.dtype)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }
    }
}
