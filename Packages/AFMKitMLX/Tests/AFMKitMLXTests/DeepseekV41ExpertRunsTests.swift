import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41ExpertRunsTests: XCTestCase {
    func testVectorReuseHandlesSingletonsTailsAndLongRuns() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let experts = 12
        let lengths = [1, 0, 2, 3, 4, 0, 5, 6, 7, 8, 1, 17]
        let flat = lengths.enumerated().flatMap { index, count in
            [Int](repeating: index, count: count)
        }
        let ids = MLXArray(flat).asType(.uint32)
        for k in [2304, 5120] {
            let n = 128
            let codes: [UInt32] = [0x76543210, 0x89ABCDEF, 0x67A85209]
            let words = (0..<(experts * n * k / 8)).map { codes[$0 % 3] }
            let weight = MLXArray(words, [experts, n, k / 8])
            let scales = ((arange(experts * n * k / 32) % 7) + 121)
                .asType(.uint8).reshaped(experts, n, k / 32)
            let x = ((arange(ids.size * k).asType(.float32) % 17 - 8) / 16)
                .reshaped(ids.size, 1, k).asType(.bfloat16)
            let bank = V41Weights.Projection(weight: weight, scales: scales)
            for count in [1, 23, ids.size] {
                let input = x[..<count], selected = ids[..<count]
                let expected = bank(input, selected, sorted: false)
                let actual = V41ExpertRuns.project(input, ids: selected, weight: weight, scales: scales)
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.dtype, expected.dtype)
                XCTAssertTrue((actual .== expected).all().item(Bool.self))
            }
        }
    }
}
