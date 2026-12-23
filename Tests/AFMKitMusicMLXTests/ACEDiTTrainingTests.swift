import AFMKitMLX
import Foundation
import MLX
import XCTest
@testable import AFMKitMusicMLX

final class ACEDiTTrainingTests: XCTestCase {
    func testAlignedExamplesAndBounds() throws {
        let frames = Array(repeating: Float(0.01), count: 256)
        let example = try ACEDiTTrainingExample(codes: [0, 32767], latents: frames, caption: "Piano")
        XCTAssertEqual(example.frameCount, 2)
        for codes in [[-1, 0], [0], [1, 32768], [1, 2, 3]] {
            XCTAssertThrowsError(try ACEDiTTrainingExample(codes: codes, latents: frames, caption: "Jazz"))
        }
        XCTAssertThrowsError(try ACEDiTTrainingExample(codes: [0, 1], latents: frames, caption: " \n"))
        XCTAssertThrowsError(try ACEDiTTrainingExample(codes: [0, 1], latents: [.nan] + frames.dropFirst(), caption: "Jazz"))
        try ACEDiTTrainer.Configuration().validate()
        for config in [ACEDiTTrainer.Configuration(rank: 0), .init(rank: 65), .init(steps: 0),
                       .init(learningRate: .nan), .init(learningRate: .infinity), .init(learningRate: -1),
                       .init(excerptFrames: 5), .init(excerptFrames: 1502)] {
            XCTAssertThrowsError(try config.validate())
        }
    }

    func testPublicDetailsAndCompatibility() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        XCTAssertThrowsError(try ACEFlashAgreement(Data()))
        XCTAssertThrowsError(try ACEFlashAgreement(Data(repeating: 0, count: 14_145)))
        let publication = try ACEDiTAdapter.Publication(name: "Blue hour", creator: "Studio")
        for bad in ["", "  ", "two\nlines", "a\u{0}b", String(repeating: "x", count: 161)] {
            XCTAssertThrowsError(try ACEDiTAdapter.Publication(name: bad))
        }
        let key = "model.transformer.layers.23.mlp.down_proj"
        let weights = [key + ".lora_A.weight": MLXArray.ones([2, 6144]),
                       key + ".lora_B.weight": MLXArray.ones([2048, 2])]
        let meta = ACEDiTAdapter.exportMetadata(rank: 2, publication: publication)
        let good = try saveToData(arrays: weights, metadata: meta)
        let loaded = try ACEDiTAdapter(safetensors: good)
        XCTAssertEqual(loaded.publication, publication)
        XCTAssertEqual(loaded.fingerprint, try loaded.scaled(to: 0.5).fingerprint)
        XCTAssertThrowsError(try ACEDiTAdapter(safetensors: good, configuration: Data("{}".utf8)))
        for change in [["target": "lm"], ["base_model": "other"], ["alpha": "3"],
                       ["rank": "4", "alpha": "4"], ["afmkit_format": "v999"]] {
            let bytes = try saveToData(arrays: weights, metadata: meta.merging(change) { _, new in new })
            XCTAssertThrowsError(try ACEDiTAdapter(safetensors: bytes))
        }
    }

    @MainActor
    func testCancellationAndEmptyDataset() async throws {
        let trainer = ACEDiTTrainer()
        let root = FileManager.default.temporaryDirectory
        do {
            _ = try await trainer.train(modelDirectory: root, examples: [])
            XCTFail("An empty dataset must fail")
        } catch is ACEDiTError { }
        let task = Task {
            try await trainer.train(modelDirectory: root, examples: [])
        }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("A cancelled job must stop")
        } catch is CancellationError { }
    }

    @MainActor
    func testLocalFlashMetalTraining() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFMKIT_TEST_ACE_TRAINING_ROOT"] else {
            throw XCTSkip("Set AFMKIT_TEST_ACE_TRAINING_ROOT to a local Flash 8-bit checkpoint.")
        }
        let root = URL(fileURLWithPath: path)
        let prompt = "Jazz quartet, piano, saxophone, upright bass and brushes."
        let details = try ACEDiTAdapter.Publication(name: "Brushed quartet")
        func take(_ adapter: ACEDiTAdapter?) async throws -> NativeACEMusic.Performance {
            var settings = ACEGenerationSettings()
            settings.fixedDuration = true
            let engine = try NativeACEMusic(modelDirectory: root, bits: 8, settings: settings,
                                            memoryPolicy: .staged, ditAdapter: adapter)
            let performance = try await engine.performance(prompt: prompt, duration: 6, seed: 881,
                                                           retainForRetake: false, retainForTraining: adapter == nil)
            await engine.unload()
            XCTAssertTrue(performance.samples.allSatisfy(\.isFinite))
            XCTAssertTrue(performance.samples.contains { abs($0) > 0.01 })
            return performance
        }
        let reference = try await take(nil)
        let example = try reference.trainingExample()
        XCTAssertEqual(example.frameCount, reference.tokenCount)
        let result = try await ACEDiTTrainer().train(
            modelDirectory: root, examples: [example], configuration: .init(rank: 8, steps: 12, excerptFrames: 100),
            publication: details
        ) { progress in
            print("Flash training \(progress)")
        }
        print("Flash selected step \(result.selectedStep), loss \(result.initialProbeLoss) -> \(result.selectedProbeLoss), \(result.safetensors.count) bytes")
        XCTAssertTrue(result.selectedProbeLoss.isFinite)
        XCTAssertFalse(result.usedValidationExamples)
        XCTAssertTrue(result.improved)
        XCTAssertEqual(result.adapter.layerCount, 3)
        XCTAssertEqual(result.adapter.publication, details)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        try result.write(to: file)
        XCTAssertThrowsError(try result.write(to: file))
        let (weights, metadata) = try loadArraysAndMetadata(url: file)
        XCTAssertEqual(metadata, ACEDiTAdapter.exportMetadata(rank: 8, publication: details))
        XCTAssertEqual(weights.count, 6)
        for (key, factor) in weights where key.hasSuffix(".lora_B.weight") {
            XCTAssertGreaterThan(abs(factor).max().item(Float.self), 0)
        }
        let imported = try ACEDiTAdapter(safetensors: Data(contentsOf: file))
        XCTAssertEqual(imported, result.adapter)
        if let license = ProcessInfo.processInfo.environment["AFMKIT_TEST_ACE_AGREEMENT"] {
            let bytes = try Data(contentsOf: URL(fileURLWithPath: license))
            let agreement = try ACEFlashAgreement(bytes)
            let folder = file.deletingPathExtension()
            try result.writeDistribution(to: folder, agreement: agreement)
            defer { try? FileManager.default.removeItem(at: folder) }
            XCTAssertThrowsError(try result.writeDistribution(to: folder, agreement: agreement))
            let contents = try FileManager.default.contentsOfDirectory(atPath: folder.path)
            XCTAssertEqual(Set(contents), ["Sound.safetensors", "LICENSE", "NOTICE", "README.md"])
            XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent("LICENSE")), bytes)
            XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent("Sound.safetensors")), result.safetensors)
            let readme = try String(contentsOf: folder.appendingPathComponent("README.md"), encoding: .utf8)
            XCTAssertTrue(readme.contains(result.adapter.fingerprint))
            XCTAssertFalse(readme.contains(prompt))
        }
        let adapted = try await take(imported)
        XCTAssertThrowsError(try adapted.trainingExample())
        XCTAssertEqual(reference.tokenCount, adapted.tokenCount)
        XCTAssertEqual(reference.samples.count, adapted.samples.count)
        XCTAssertFalse(reference.samples.elementsEqual(adapted.samples))
    }
}
