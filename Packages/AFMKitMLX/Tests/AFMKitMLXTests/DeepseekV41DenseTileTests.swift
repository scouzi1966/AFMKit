import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41DenseTileTests: XCTestCase {
    func testTileScaleAndOutputHeadGrouping() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for g in [1, 8] {
            let w = MLXRandom.normal([g * 128, 1280]).asType(.bfloat16)
            let q = MLX.quantized(w, groupSize: 32, bits: 8, mode: .mxfp8)
            let exponents = q.scales.reshaped(-1, 32, 40)[0..., 0, 0...]
            let scales = contiguous(repeated(exponents, count: 32, axis: 0))
            let weight = g == 1 ? q.wq : q.wq.reshaped(g, 128, 320)
            let tile = V41DenseTile(weight: weight, scale: g == 1 ? scales : scales.reshaped(g, 128, 40))
            for m in [3, 8, 11, 24] {
                let x = V41Weights.fp8(MLXRandom.normal([m, g, 1280]).asType(.bfloat16))
                let ref = quantizedMM(x.transposed(1, 0, 2), q.wq.reshaped(g, 128, 320),
                    scales: scales.reshaped(g, 128, 40), biases: nil, groupSize: 32,
                    bits: 8, mode: .mxfp8).transposed(1, 0, 2)
                let out = tile(g == 1 ? x.reshaped(m, 1280) : x).reshaped(m, g, 128)
                XCTAssertTrue(allClose(out.asType(.float32), ref.asType(.float32),
                                       rtol: 0.009, atol: 0.002).item(Bool.self))
            }
        }
    }
}
