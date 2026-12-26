import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41HeadTests: XCTestCase {
    func testTiledHeadAgreesWithSeparateBF16CallsIncludingPartialTiles() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let w = MLXRandom.normal([128, 5120]).asType(.bfloat16)
        let head = V41TiledHead(weight: w)
        for count in [3, 5, 8, 9, 15, 20, 32] {
            let x = MLXRandom.normal([count, 5120]).asType(.bfloat16)
            let expected = concatenated((0..<count).map {
                V41Weights.projectHead(x[$0...$0], weight: w)
            }, axis: 1)
            let actual = head(x)
            XCTAssertEqual(actual.shape, [1, count, 128])
            XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 0.002)
        }
    }
}
