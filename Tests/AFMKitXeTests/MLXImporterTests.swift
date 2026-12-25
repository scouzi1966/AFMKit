import Foundation
import XCTest
@testable import AFMKitXe

final class MLXImporterTests: XCTestCase {
    private func inDirectory(_ test: (URL) throws -> Void) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        try test(dir)
    }

    private func safetensors(_ metadata: [String: Any], _ bytes: Data) throws -> Data {
        let json = try JSONSerialization.data(withJSONObject: metadata)
        let size = UInt64(json.count).littleEndian
        return withUnsafeBytes(of: size) { Data($0) } + json + bytes
    }

    func testMalformedRangesAndOverflow() throws {
        XCTAssertThrowsError(try SafeTensors.parse(Data(repeating: 255, count: 8)))
        for offsets in [[-1, 1], [0, 4], [1, 2], [0, 1], [0, 0], [0]] {
            let bad = try safetensors(["x": ["dtype": "F16", "shape": [1], "data_offsets": offsets]], Data(count: 2))
            XCTAssertThrowsError(try SafeTensors.parse(bad))
        }
        let huge = try safetensors(["x": ["dtype": "U32", "shape": [Int.max, 2], "data_offsets": [0, 4]]], Data(count: 4))
        XCTAssertThrowsError(try SafeTensors.parse(huge))
        let entry: [String: Any] = ["dtype": "F16", "shape": [1], "data_offsets": [0, 2]]
        let overlap = try safetensors(["x": entry, "y": entry], Data(count: 4))
        XCTAssertThrowsError(try SafeTensors.parse(overlap))
    }

    func testShardIndexIsChecked() throws {
        try inDirectory { dir in
            let index = dir.appendingPathComponent("model.safetensors.index.json")
            func writeIndex(_ files: [String: String]) throws {
                try JSONSerialization.data(withJSONObject: ["weight_map": files]).write(to: index)
            }
            for key in ["a", "b"] {
                let data = try safetensors([key: ["dtype": "F16", "shape": [1], "data_offsets": [0, 2]]], Data([1, 2]))
                try data.write(to: dir.appendingPathComponent(key + ".safetensors"))
            }
            try writeIndex(["a": "a.safetensors", "b": "b.safetensors"])
            XCTAssertEqual(try SafeTensors.read(from: dir)["b"]?.bytes, Data([1, 2]))
            try writeIndex(["a": "b.safetensors", "b": "a.safetensors"])
            XCTAssertThrowsError(try SafeTensors.read(from: dir))
            try writeIndex(["a": "../a.safetensors"])
            XCTAssertThrowsError(try SafeTensors.read(from: dir))
        }
    }

    func testImportCannotReplaceAFileOrLeavePartialOutput() throws {
        try inDirectory { dir in
            let target = dir.appendingPathComponent("model.gguf")
            XCTAssertThrowsError(try XeMLXImporter.writeNewFile(target) { file in
                try file.write(contentsOf: Data([1]))
                throw CancellationError()
            })
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [])
            let original = Data([4, 5, 6])
            try original.write(to: target)
            XCTAssertThrowsError(try XeMLXImporter.writeNewFile(target) { _ in })
            XCTAssertEqual(try Data(contentsOf: target), original)
        }
    }

    func testAffineRepackingAndExpansion() throws {
        // Each half-block uses a different pattern, with a negative scale and nonzero bias.
        let codes = (0..<64).map { UInt8(($0 + $0 / 16) % 16) }
        let packed = stride(from: 0, to: 64, by: 2).map { codes[$0] | codes[$0 + 1] << 4 }
        for bf in [false, true] {
            let m = MLXMatrix(weights: Data(packed), scales: Data(bf ? [0, 0xbf] : [0, 0xb8]),
                              biases: Data(bf ? [0x80, 0x3f] : [0, 0x3c]), bfloat: bf,
                              rows: 1, columns: 64, group: 64, headWidth: nil)
            try inDirectory { dir in
                for format in [XeMLXImporter.Format.q4_1, .f16] {
                    let tensor = m.tensor("test", format: format)
                    let target = dir.appendingPathComponent(format.rawValue)
                    try XeMLXImporter.writeNewFile(target, body: tensor.write)
                    let output = try Data(contentsOf: target)
                    XCTAssertEqual(output.count, tensor.size)
                    for i in 0..<64 {
                        if format == .q4_1 {
                            let block = (i / 32) * 20
                            XCTAssertEqual(output[block..<(block + 4)], Data([0, 0xb8, 0, 0x3c]))
                            let byte = output[block + 4 + i % 16]
                            XCTAssertEqual(i % 32 < 16 ? byte & 15 : byte >> 4, codes[i])
                        } else {
                            let value = output.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 2 * i, as: Float16.self) }
                            XCTAssertEqual(value, 1 - Float16(codes[i]) * 0.5)
                        }
                    }
                }
            }
        }
    }

    func testRotaryPermutationStaysWithinEachHead() {
        let m = MLXMatrix(weights: Data(), scales: Data(), biases: Data(), bfloat: false,
                          rows: 8, columns: 64, group: 64, headWidth: 4)
        XCTAssertEqual((0..<8).map(m.sourceRow), [0, 2, 1, 3, 4, 6, 5, 7])
    }

    func testUnsupportedConfigurationFailsBeforeReadingWeights() throws {
        try inDirectory { dir in
            var config: [String: Any] = [
                "model_type": "llama", "hidden_act": "silu", "hidden_size": 64,
                "intermediate_size": 128, "num_hidden_layers": 1, "vocab_size": 256,
                "num_attention_heads": 2, "num_key_value_heads": 1, "max_position_embeddings": 1024,
                "rms_norm_eps": 0.00001, "rope_theta": 500000,
                "quantization": ["bits": 4, "group_size": 64],
            ]
            let path = dir.appendingPathComponent("config.json")
            try JSONSerialization.data(withJSONObject: config).write(to: path)
            XCTAssertNoThrow(try MLXConfig.read(from: dir))
            for (key, invalid) in [
                ("model_type", "qwen3_moe" as Any),
                ("num_attention_heads", 0),
                ("quantization", ["bits": 8, "group_size": 64]),
                ("quantization_config", ["bits": 4, "group_size": 32]),
            ] {
                let original = config.updateValue(invalid, forKey: key)
                try JSONSerialization.data(withJSONObject: config).write(to: path)
                XCTAssertThrowsError(try MLXConfig.read(from: dir)) { XCTAssertTrue($0 is ImportFailure) }
                config[key] = original
            }
        }
    }
}
