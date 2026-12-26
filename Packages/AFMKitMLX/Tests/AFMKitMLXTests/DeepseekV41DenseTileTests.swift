import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41DenseTileTests: XCTestCase {
    func testTileScaleAndOutputHeadGrouping() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for g in [1, 8] {
            let w = MLXRandom.normal([g * 128, 1280], key: MLXRandom.key(0)).asType(.bfloat16)
            let q = MLX.quantized(w, groupSize: 32, bits: 8, mode: .mxfp8)
            let exponents = q.scales.reshaped(-1, 32, 40)[0..., 0, 0...]
            let scales = contiguous(repeated(exponents, count: 32, axis: 0))
            let weight = g == 1 ? q.wq : q.wq.reshaped(g, 128, 320)
            let tile = V41DenseTile(weight: weight, scale: g == 1 ? scales : scales.reshaped(g, 128, 40))

            // At 24 rows and one group, quantizedMM can select a lower-precision
            // accumulation path on M4. Compare the tile to the actual FP8 operands
            // with independent CPU accumulation across every row and output head.
            let decoded = dequantized(q.wq, scales: scales, biases: nil, groupSize: 32,
                                      bits: 8, mode: .mxfp8, dtype: .float32).asArray(Float.self)
            for m in [3, 8, 11, 24] {
                let input = MLXRandom.normal([m, g, 1280], key: MLXRandom.key(UInt64(1000 + m)))
                let x = V41Weights.fp8(input.asType(.bfloat16))
                let values = x.asType(.float32).asArray(Float.self)
                var expected = [Float]()
                expected.reserveCapacity(m * g * 128)
                for row in 0..<(m * g) {
                    for channel in 0..<128 {
                        let offset = ((row % g) * 128 + channel) * 1280
                        var sum = 0.0
                        for k in 0..<1280 {
                            sum += Double(values[row * 1280 + k]) * Double(decoded[offset + k])
                        }
                        expected.append(Float(sum))
                    }
                }
                let ref = MLXArray(expected).reshaped(m, g, 128)
                let out = tile(g == 1 ? x.reshaped(m, 1280) : x).reshaped(m, g, 128)
                XCTAssertTrue(allClose(out.asType(.float32), ref,
                                       rtol: 0.009, atol: 0.002).item(Bool.self),
                              "groups=\(g), rows=\(m)")
            }
        }
    }
}
