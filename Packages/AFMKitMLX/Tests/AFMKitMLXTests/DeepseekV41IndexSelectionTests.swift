import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41IndexSelectionTests: XCTestCase {
    override func setUpWithError() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
    }

    func testRadixPreservesStableTieOrderMasksAndSpecialValues() {
        let pattern: [Float] = [
            .infinity, -.infinity, -0.0, 0, -2, 2, 1, 1, -1, .nan, 3, -3
        ]
        for width in [512, 513, 1_023, 1_984, 2_048, 2_049, 4_095, 4_096, 4_097, 16_385, 32_768] {
            let mixed = MLXArray((0..<width).map { pattern[$0 % pattern.count] })
            let zeros = MLXArray((0..<width).map { $0.isMultiple(of: 2) ? Float(-0.0) : Float(0) })
            let ids = arange(width)
            let masked = which(ids % 11 .== 0, Float(3), -Float.infinity)
            let missing = MLXArray.full([width], values: MLXArray(-Float.infinity))
            let tied = ((ids * 913) % 19).asType(.float32)
            let scores = stacked([mixed, zeros, masked, missing, tied], axis: 0)
            let expected = V41IndexSelection.positions(scores, topK: 512, radix: false)
            let fast = V41IndexSelection.positions(scores, topK: 512, radix: true)
            XCTAssertTrue((fast .== expected).all().item(Bool.self), "width \(width)")
            XCTAssertEqual(fast[1].asArray(Int.self), Array(0..<512))
            XCTAssertEqual(fast[3].asArray(Int.self), Array(0..<512))
        }
    }

    func testRadixRanksRaggedAndNoncontiguousScoreRows() {
        let ids = arange(4_103)
        let rows = arange(67).reshaped(67, 1)
        let values = (((ids + 1) * (rows + 241)) % 1_013).asType(.float32) / 37 - 9
        let scores = which(ids .< rows * 67, values, -Float.infinity)[0..., ..<4_099]
        for k in [127, 512] {
            let expected = V41IndexSelection.positions(scores, topK: k, radix: false)
            let fast = V41IndexSelection.positions(scores, topK: k, radix: true)
            XCTAssertTrue((fast .== expected).all().item(Bool.self))
        }
    }
}
