import AFMKitMLX
import Foundation
import MLX
import XCTest
@testable import AFMKitMusicMLX

final class ACELanguageModelTests: XCTestCase {
    func testRejectsIncompatibleBackboneBeforeLoadingWeights() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let data = Data("""
            {"model_type":"qwen3_5","text_config":{"hidden_size":2048,"vocab_size":280845,
             "num_hidden_layers":24,"num_attention_heads":8,"num_key_value_heads":2,
             "tie_word_embeddings":false}}
            """.utf8)
        try data.write(to: directory.appendingPathComponent("config.json"))
        XCTAssertThrowsError(try ACELanguageModel(directory: directory)) { error in
            XCTAssertTrue(error.localizedDescription.contains("tied Qwen3.5"))
        }
    }

    func testFlashIncrementalDecodingAndRestrictedHead() throws {
        guard let root = ProcessInfo.processInfo.environment["AFM_ACE_MUSIC_MODELS"],
              !root.isEmpty else {
            throw XCTSkip("Set AFM_ACE_MUSIC_MODELS to the local ACE Music V1 Flash directory.")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let base = URL(fileURLWithPath: root, isDirectory: true)
        let directory = try XCTUnwrap(["lm-mlx-4bit", "lm-mlx-8bit", "lm"].map {
            base.appendingPathComponent($0)
        }.first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path) })
        let model = try ACELanguageModel(directory: directory)
        XCTAssertThrowsError(try model.logits([]))
        XCTAssertThrowsError(try model.logits([-1]))
        XCTAssertThrowsError(try model.logits([0], rows: [280_845]))
        XCTAssertThrowsError(try model.logits(Array(repeating: 0, count: 24_577)))

        let prompt = [248_045, 872, 198, 42, 248_044, 198, 248_045, 77_091, 198]
        // Deliberately interleave music, text and stop IDs to detect sorting by the head.
        let rows = [280_844, 42, 248_044] + Array(stride(from: 248_077, to: 280_844, by: 127))
        func selected(_ ids: [Int]) throws -> [Float] {
            try model.logits(ids, rows: rows).asType(.float32).asArray(Float.self)
        }

        let full = try model.logits(prompt).asType(.float32).asArray(Float.self)
        guard full.count == 280_845 else { return XCTFail("Unexpected Flash vocabulary size.") }
        XCTAssertTrue(full.allSatisfy { $0.isFinite })
        model.reset()
        let restricted = try selected(prompt)
        XCTAssertEqual(restricted.count, rows.count)
        for (score, id) in zip(restricted, rows) {
            XCTAssertEqual(score, full[id], accuracy: 0.25)
        }

        model.reset()
        _ = try selected(Array(prompt.dropLast()))
        let cached = try selected([try XCTUnwrap(prompt.last)])
        XCTAssertEqual(cached.count, rows.count)
        XCTAssertTrue(cached.allSatisfy { $0.isFinite })
        // One-token and prefill kernels round BF16 intermediates differently.
        // Compare the direction of the score vector across both execution paths.
        func dot(_ a: [Float], _ b: [Float]) -> Double {
            zip(a, b).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        }
        let norm = sqrt(dot(cached, cached) * dot(restricted, restricted))
        XCTAssertGreaterThan(norm, 0)
        XCTAssertGreaterThan(dot(cached, restricted) / norm, 0.95)
        model.reset()
        XCTAssertEqual(try selected(prompt), restricted)
    }
}
