import AFMKitMLX
import Foundation
import MLX
import XCTest
@testable import AFMKitMusicMLX

final class ACEDiTAdapterTests: XCTestCase {
    private let layer = "model.transformer.layers.0.linear_attn.in_proj_a"

    private func matrices(rank: Int = 2) -> [String: MLXArray] {
        [layer + ".lora_A.default.weight": MLXArray(Array(repeating: Float(1), count: 2048 * rank), [rank, 2048]),
         layer + ".lora_B.weight": MLXArray(Array(repeating: Float(2), count: 16 * rank), [16, rank])]
    }

    func testPEFTScalingAndConfigurationIdentity() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let data = try saveToData(arrays: matrices(), metadata: ["alpha": "1"])
        let config = Data(#"{"peft_type":"LORA","lora_alpha":4}"#.utf8)
        let adapter = try ACEDiTAdapter(safetensors: data, configuration: config)
        let softer = try adapter.scaled(to: 0.5)
        XCTAssertEqual(softer.fingerprint, adapter.fingerprint)
        XCTAssertNotEqual(adapter, softer)
        XCTAssertNotEqual(adapter.fingerprint, try ACEDiTAdapter(safetensors: data).fingerprint)
        let key = layer + ".weight"
        let base = MLXArray.ones([16, 2048], dtype: .bfloat16)
        var weights = [key: base]
        try softer.merge(into: &weights)
        XCTAssertEqual(weights[key]?.dtype, .bfloat16)
        XCTAssertEqual(weights[key]?.mean().item(Float.self), 5)
        XCTAssertEqual(base.mean().item(Float.self), 1)
        var wrong = [key: MLXArray.ones([16, 1024])]
        XCTAssertThrowsError(try softer.merge(into: &wrong))
        for strength in [Float.nan, .infinity, 0, -1, 2.1] {
            XCTAssertThrowsError(try adapter.scaled(to: strength))
        }
    }

    func testPerLayerAlphaAndRankStabilization() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let key = "base_model.model.diffusion_model." + layer
        let data = try saveToData(arrays: [
            key + ".lora_down.weight": MLXArray.ones([4, 2048], dtype: .float16),
            key + ".lora_up.weight": MLXArray.ones([16, 4], dtype: .bfloat16),
            key + ".alpha": MLXArray(Float(3))
        ], metadata: ["target": "dit"])
        let adapter = try ACEDiTAdapter(safetensors: data, configuration: Data(#"{"lora_alpha":16,"use_rslora":true}"#.utf8))
        var weights = [layer + ".weight": MLXArray.zeros([16, 2048])]
        try adapter.merge(into: &weights)
        XCTAssertEqual(weights[layer + ".weight"]?.mean().item(Float.self), 6)
    }

    func testInvalidInputsAreRejectedBeforeComposition() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let good = try saveToData(arrays: matrices())
        XCTAssertEqual(try ACEDiTAdapter(safetensors: good).layerCount, 1)
        for config in [#"{"peft_type":"OTHER"}"#, #"{"use_dora":true}"#, #"{"lora_alpha":0}"#,
                       #"{"base_model_name_or_path":"acestep-v15-turbo"}"#] {
            XCTAssertThrowsError(try ACEDiTAdapter(safetensors: good, configuration: Data(config.utf8)))
        }
        for meta in [["target": "lm"], ["alpha": "NaN"], ["lora_scale": "-1"]] {
            let data = try saveToData(arrays: matrices(), metadata: meta)
            XCTAssertThrowsError(try ACEDiTAdapter(safetensors: data))
        }
        let a = layer + ".lora_A.default.weight"
        let b = layer + ".lora_B.weight"
        var files = [Data(), Data(repeating: 255, count: 32), good.dropLast(), good + Data([0])]
        for changes in [[a: MLXArray.ones([2, 1024])], [b: MLXArray.ones([16, 3])],
                        [b: MLXArray(Array(repeating: Float.nan, count: 32), [16, 2])],
                        ["base_model.model." + a: MLXArray.ones([2, 2048])],
                        ["extra": MLXArray(Float(1))]] {
            files.append(try saveToData(arrays: matrices().merging(changes) { _, next in next }))
        }
        files.append(try saveToData(arrays: [a: MLXArray.ones([2, 2048])]))
        for data in files { XCTAssertThrowsError(try ACEDiTAdapter(safetensors: data)) }
    }

    // A projection-level fitting check only. There is no music dataset or audio encoder here.
    func testMLXFittedResidualSurvivesSafetensorsRoundTrip() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let x = MLXArray.ones([1, 2048]) / 2048
        let target = MLXArray((0..<16).map { Float($0 - 8) / 256 }, [1, 16])
        let loss = valueAndGrad({ (p: [MLXArray]) -> [MLXArray] in
            let error = matmul(matmul(x, p[0].T), p[1].T) - target
            return [(error * error).mean()]
        }, argumentNumbers: [0, 1])
        var factors = [MLXArray.ones([1, 2048]), MLXArray.zeros([16, 1])]
        let initial = loss(factors).0[0].item(Float.self)
        for _ in 0..<32 {
            let (_, gradients) = loss(factors)
            factors = zip(factors, gradients).map { $0 - $1 }
            try checkedEval(factors)
        }
        let encoded = try saveToData(arrays: [layer + ".lora_A.weight": factors[0], layer + ".lora_B.weight": factors[1]])
        let fitted = try ACEDiTAdapter(safetensors: encoded)
        let key = layer + ".weight"
        let base = MLXArray.ones([16, 2048]) / 128
        var weights = [key: base]
        try fitted.merge(into: &weights)
        let residual = matmul(x, try XCTUnwrap(weights[key]).T) - matmul(x, base.T) - target
        XCTAssertLessThan((residual * residual).mean().item(Float.self), initial / 1000)
    }

    /// A synthetic low-rank update tests routing, not the musical quality of any particular adapter.
    @MainActor
    func testLocalFlashAdapterIsReversible() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFMKIT_TEST_ACE_ADAPTER_ROOT"] else {
            throw XCTSkip("Set AFMKIT_TEST_ACE_ADAPTER_ROOT to a local Flash 8-bit checkpoint.")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let adapter = try ACEDiTAdapter(safetensors: saveToData(arrays: matrices(rank: 1)), strength: 0.01)
        func take(_ adapter: ACEDiTAdapter?) async throws -> NativeACEMusic.Performance {
            let engine = try NativeACEMusic(modelDirectory: URL(fileURLWithPath: path), bits: 8,
                                            memoryPolicy: .staged, ditAdapter: adapter)
            let render = try await engine.performance(prompt: "Jazz quartet, piano, saxophone, upright bass and brushes.",
                                                       duration: 6, seed: 881, retainForRetake: false)
            await engine.unload()
            Memory.clearCache()
            XCTAssertFalse(render.samples.isEmpty)
            XCTAssertTrue(render.samples.allSatisfy(\.isFinite))
            return render
        }
        let before = try await take(nil)
        let changed = try await take(adapter)
        let after = try await take(nil)
        XCTAssertEqual(before.tokenCount, changed.tokenCount)
        XCTAssertEqual(before.samples.count, changed.samples.count)
        XCTAssertFalse(before.samples.elementsEqual(changed.samples))
        XCTAssertTrue(before.samples.elementsEqual(after.samples))
    }
}
