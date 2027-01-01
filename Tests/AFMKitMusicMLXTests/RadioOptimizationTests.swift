import AFMKitMLX
import Foundation
import MLX
import Metal
import os
import XCTest
@testable import AFMKitMusicMLX

final class RadioOptimizationTests: XCTestCase {
    func testFlash044LimitsCompactWindowsToOfflineM4Pro() {
        for device in ["Apple M4 Pro", "Apple M4", "Apple M5 Max", nil] {
            for offline in [true, false] {
                for (chunk, overlap) in [(128, 32), (224, 32), (128, 16)] {
                    XCTAssertEqual(ACEWaveDecoder.compactGrid(offline: offline, chunk: chunk, overlap: overlap, device: device),
                                   device == "Apple M4 Pro" && offline && chunk == 128 && overlap == 32)
                }
            }
        }
    }

    func testFlash044M4ProDecoderMatchesOriginalSamples() throws {
        guard let directory = ProcessInfo.processInfo.environment["JAMDIAL_TEST_ACE_MODEL"],
              MTLCreateSystemDefaultDevice()?.name == "Apple M4 Pro" else {
            throw XCTSkip("Requires a local Flash decoder and an M4 Pro")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let decoder = try ACEWaveDecoder(assets: URL(fileURLWithPath: directory).appendingPathComponent("decoder"))
        var state: UInt64 = 42
        let values = (0..<(960 * 128)).map { _ -> Float in
            state = state &* 6364136223846793005 &+ 1
            return Float(Int(state >> 48) - 32768) / 16384
        }
        let latent = MLXArray(values, [960, 128])
        // Upstream check_m4_decoder.py lengths cover one window, an
        // end-aligned irregular overlap and several trimmed interior windows.
        for count in [128, 345, 960] {
            let started = Date()
            let reference = try decoder.decode(latent[..<count])
            let middle = Date()
            let emitted = OSAllocatedUnfairLock(initialState: [Int]())
            let compact = try decoder.decode(latent[..<count], offline: true) { stage in
                if case let .decoding(done, _) = stage { emitted.withLock { $0.append(done) } }
            }
            let finished = Date()
            // Prove the compact path actually ran, even when PCM is identical.
            if count > 128 {
                XCTAssertEqual(emitted.withLock { $0.first { $0 > 0 } }, 118)
            }
            XCTAssertEqual(compact.count, count * 1920 * 2)
            XCTAssertTrue(compact.allSatisfy(\.isFinite))
            let equal = reference.withUnsafeBytes { a in compact.withUnsafeBytes { b in a.elementsEqual(b) } }
            print("Flash 0.4.4 \(count) frames, reference \(middle.timeIntervalSince(started)) s, offline \(finished.timeIntervalSince(middle)) s, byte equal \(equal)")
            XCTAssertTrue(equal, "Changed PCM at \(count) latent frames")
        }
    }

    func testFlash044OpeningAndSteadyRadioKeepTheSameDecoder() async throws {
        guard let path = ProcessInfo.processInfo.environment["JAMDIAL_TEST_ACE_MODEL"],
              MTLCreateSystemDefaultDevice()?.name == "Apple M4 Pro" else {
            throw XCTSkip("Requires the local 8-bit Flash model on M4 Pro")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let engine = try NativeACEMusic(modelDirectory: URL(fileURLWithPath: path), bits: 8,
                                       settings: ACEGenerationSettings(), memoryPolicy: .resident)
        let prompt = "Instrumental, upright piano with soft drums, 120 BPM."
        let score = "X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\nCDEF|GABc|cBAG|FEDC|"
        let frames = OSAllocatedUnfairLock(initialState: [Int]())
        let first = try await engine.radioSection(prompt: prompt, score: score, duration: 8, seed: 347) { event in
            if case let .decoding(done, _) = event { frames.withLock { $0.append(done) } }
        }
        let next = try await engine.radioSection(prompt: prompt, score: score, duration: 8, seed: 347)
        await engine.unload()
        // 128 frames minus half the 32-frame overlap. Offline would emit 118.
        XCTAssertEqual(frames.withLock { $0.first { $0 > 0 } }, 112)
        XCTAssertFalse(first.isEmpty)
        XCTAssertTrue(first.elementsEqual(next))
    }

    func testMemoryPolicyPreservesTheSelectedPrecision() throws {
        for gib: UInt64 in [8, 16, 18, 24] {
            XCTAssertEqual(NativeACEMusic.MemoryPolicy.recommended(physicalMemory: gib << 30), .staged)
        }
        for gib: UInt64 in [32, 48, 64] {
            XCTAssertEqual(NativeACEMusic.MemoryPolicy.recommended(physicalMemory: gib << 30), .resident)
        }
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: "8"), "lm-mlx-8bit")
        XCTAssertEqual(ACEWaveDecoder.chunkSize(total: 800, chunk: 128, overlap: 32,
            memory: 64 << 30, available: 16 << 30, staged: true), 128)
    }

    func testStagedCachePreservesHostPolicy() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let original = Memory.cacheLimit
        defer { Memory.cacheLimit = original }
        Memory.cacheLimit = 512 << 20
        ACEBufferPool.begin()
        XCTAssertEqual(Memory.cacheLimit, 512 << 20)
        Memory.cacheLimit = 256 << 20
        ACEBufferPool.end()
        XCTAssertEqual(Memory.cacheLimit, 256 << 20)
    }

    func testTiledAttentionKeepsAllKeysIncludingUnevenFinalTile() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let q = MLXArray((0..<(2 * 65 * 256)).map { Float($0 % 17) / 16 }).reshaped(1, 2, 65, 256)
        let whole = MLXFast.scaledDotProductAttention(queries: q, keys: q, values: q, scale: 0.0625, mask: .none)
        let tiled = try ACEDiTTower.fullAttention(q, q, q, scale: 0.0625, tile: 32)
        XCTAssertEqual(tiled.shape, whole.shape)
        XCTAssertLessThan(abs(whole - tiled).max().item(Float.self), 0.0001)
    }

    /// Opt-in only. Supply the verified checkpoint locally. No network or user projects.
    @MainActor
    func testStagedRenderMatchesResidentAndRetakesSurviveWeightRelease() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFMKIT_TEST_ACE_ROOT"] else {
            throw XCTSkip("Set AFMKIT_TEST_ACE_ROOT for the local 8-bit parity check.")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        var settings = ACEGenerationSettings()
        settings.songMinimum = 5
        settings.songMaximum = 6
        let root = URL(fileURLWithPath: path)
        let prompt = "Jazz quartet, piano, tenor saxophone, upright bass and brushes."
        let initialLimit = Memory.cacheLimit
        let resident = try NativeACEMusic(modelDirectory: root, bits: 8, settings: settings, memoryPolicy: .resident)
        let reference = try await resident.performance(prompt: prompt, duration: 6, seed: 881)
        let referenceTail = try await resident.retakeEnding(of: reference, keeping: 2, seed: 452)
        await resident.unload()
        Memory.clearCache()
        let staged = try NativeACEMusic(modelDirectory: root, bits: 8, settings: settings, memoryPolicy: .staged)
        let cancelled = Task {
            try await staged.performance(prompt: prompt, duration: 6, seed: 881) { phase in
                if phase == .planning { withUnsafeCurrentTask { $0?.cancel() } }
            }
        }
        do {
            _ = try await cancelled.value
            XCTFail("Expected a cancelled render")
        } catch is CancellationError {}
        XCTAssertEqual(Memory.cacheLimit, initialLimit)
        let take = try await staged.performance(prompt: prompt, duration: 6, seed: 881)
        XCTAssertEqual(take.tokenCount, reference.tokenCount)
        XCTAssertTrue(take.samples.elementsEqual(reference.samples))
        let again = try await staged.performance(prompt: prompt, duration: 6, seed: 881)
        XCTAssertTrue(take.samples.elementsEqual(again.samples))
        let tail = try await staged.retakeEnding(of: take, keeping: 2, seed: 452)
        XCTAssertTrue(tail.samples.elementsEqual(referenceTail.samples))
        XCTAssertFalse(tail.samples.elementsEqual(take.samples))
        for invalid in [1e-12, 5.5] {
            do {
                _ = try await staged.retakeEnding(of: take, keeping: invalid, seed: 90)
                XCTFail("Expected invalid retake boundary")
            } catch NativeACEMusic.Failure.invalid {}
        }
        XCTAssertTrue(tail.samples.prefix(192_000).elementsEqual(take.samples.prefix(192_000)))
        XCTAssertEqual(Memory.cacheLimit, initialLimit)
        await staged.unload()
        do {
            _ = try await staged.retakeEnding(of: take, keeping: 2, seed: 452)
            XCTFail("Unloading must invalidate prior performances")
        } catch NativeACEMusic.Failure.invalid {}
    }

    @MainActor
    func testLongVocalRetakeUsesOverlappingWindows() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFMKIT_TEST_ACE_ROOT"] else {
            throw XCTSkip("Set AFMKIT_TEST_ACE_ROOT for the live multi-window test.")
        }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        var settings = ACEGenerationSettings()
        settings.songMinimum = 46
        settings.songMaximum = 50
        settings.followSongForm = true
        let renderer = try NativeACEMusic(modelDirectory: URL(fileURLWithPath: path), bits: 8,
                                         settings: settings, memoryPolicy: .staged)
        let take = try await renderer.performance(prompt: "Soft piano ballad, solo alto singing in English.",
            lyrics: "[Verse]\nThe train pulls in at dawn\nOur bags are on the floor\n[Chorus]\nThe journey is over\nWe are home once more\n[Outro]",
            duration: 48, seed: 451)
        let alternate = try await renderer.retakeEnding(of: take, keeping: 16, seed: 513)
        await renderer.unload()
        let join = 16 * 96_000
        XCTAssertTrue(take.samples.prefix(join).elementsEqual(alternate.samples.prefix(join)))
        XCTAssertFalse(take.samples.dropFirst(join).elementsEqual(alternate.samples.dropFirst(join)))
        XCTAssertEqual(alternate.samples.count, alternate.tokenCount * 3840)
        XCTAssertTrue(alternate.samples.allSatisfy { $0.isFinite && abs($0) <= 1 })
        XCTAssertGreaterThan(alternate.synthesisFrames, 768)
        XCTAssertTrue((46 * 96_000...50 * 96_000).contains(alternate.samples.count))
        XCTAssertLessThan(abs(alternate.samples[join] - take.samples[join]), 1e-6)
    }

    func testRetakeJoinPreservesStereoPrefixAndValidatesBounds() throws {
        let original = (0..<24_000).map { Float($0 % 17) / 18 }
        var new = [Float](repeating: -0.5, count: 20_000)
        try NativeACEMusic.joinEnding(original: original, replacement: &new, at: 4_800)
        XCTAssertEqual(original.prefix(9_602), new.prefix(9_602))
        XCTAssertTrue(new.suffix(802).allSatisfy { $0 == -0.5 })
        XCTAssertLessThan(new[14_400], original[14_400])
        XCTAssertGreaterThan(new[14_400], -0.5)
        for frame in [0, -1, 5_201, Int.max] {
            XCTAssertThrowsError(try NativeACEMusic.joinEnding(original: original, replacement: &new, at: frame))
        }
    }

    func testLocalizedDiffusionNeverProcessesCommittedBody() throws {
        let windows = try ACETail.windows(locked: 5730, end: 6094)
        XCTAssertEqual(windows.count, 1)
        XCTAssertEqual(windows[0].context, 256)
        XCTAssertEqual(windows[0].range, 5474..<6094)
        var cursor = 50
        for w in try ACETail.windows(locked: cursor, end: 15000) {
            XCTAssertEqual(w.range.lowerBound + w.context, cursor)
            XCTAssertLessThanOrEqual(w.range.count, 768)
            XCTAssertLessThanOrEqual(w.context, 256)
            cursor = w.range.upperBound
        }
        XCTAssertEqual(cursor, 15000)
        for (left, right) in [(0,4), (7,12), (4,4), (6,2), (2,15002), (2,3)] {
            XCTAssertThrowsError(try ACETail.windows(locked: left, end: right))
        }
    }

    func testPartialDecodeMatchesFullJoinWithOriginalLoudness() throws {
        let original = (0..<48_000).map { Float($0 % 11) / 20 }
        var full = [Float](repeating: -0.2, count: 60_000)
        var tail = [Float](repeating: -0.1, count: 40_000)
        XCTAssertEqual(try ACETail.applyGain(&tail, scale: 2), 2)
        try NativeACEMusic.joinEnding(original: original, replacement: &tail, at: 12001, offset: 10000)
        try NativeACEMusic.joinEnding(original: original, replacement: &full, at: 12001)
        XCTAssertEqual(tail, full)
        XCTAssertEqual(tail.prefix(24002), original.prefix(24002))
        XCTAssertThrowsError(try NativeACEMusic.joinEnding(original: original, replacement: &tail, at: 1000, offset: 1001))
        var hot: [Float] = [0, 1.9]
        XCTAssertEqual(try ACETail.applyGain(&hot, scale: 2), 0.5, accuracy: 0.0001)
        var hotContext: [Float] = [1.9, -1.9, 0.2, -0.2]
        XCTAssertEqual(try ACETail.applyGain(&hotContext, scale: 1, from: 2), 1)
        XCTAssertEqual(hotContext[2], 0.2)
        for values: [Float] in [[0,0], [.nan,0], [1,.infinity]] {
            var invalid = values
            XCTAssertThrowsError(try ACETail.applyGain(&invalid, scale: 1))
        }
    }

    func testClosingBarsRefreshKeepsSoftWindowAndOldRecipes() throws {
        var settings = ACEGenerationSettings()
        settings.bpm = 94
        settings.meter = 4
        settings.songMinimum = 1
        settings.songMaximum = 216
        func refresh(_ duration: Double = 180, score: Bool = false, vocal: Bool = true) -> Int? {
            ACETokenGenerator.refreshPoint(duration: duration, scored: score, vocal: vocal, settings: settings)
        }
        let legacy = try JSONEncoder().encode(settings)
        XCTAssertNil(refresh())
        XCTAssertNil(try JSONDecoder().decode(ACEGenerationSettings.self, from: legacy).refreshSongContext)
        settings.refreshSongContext = true
        XCTAssertEqual(refresh(), 3990)
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 180, fixed: false, settings: settings), 26...5400)
        XCTAssertNil(refresh(20))
        XCTAssertNil(refresh(180, score: true))
        XCTAssertNil(refresh(.nan))
        settings.meter = 3
        XCTAssertEqual(refresh(vocal: false), 4118)
        XCTAssertEqual(refresh(), 3734)
        settings.meter = 4
        settings.bpm = 120
        XCTAssertEqual(refresh(), 4100)
        settings.bpm = 132
        XCTAssertEqual(refresh(170), 3522)
        XCTAssertEqual(refresh(170, vocal: false), 3886)
        XCTAssertEqual(refresh(45), refresh(45, vocal: false))
        settings.bpm = 126
        XCTAssertEqual(refresh(170), 3488)
        settings.fixedDuration = true
        XCTAssertNil(refresh())
        settings.fixedDuration = false
        settings.followSongForm = true
        XCTAssertNil(refresh())
        settings.followSongForm = nil
        settings.bpm = nil
        XCTAssertNil(refresh())
        settings.bpm = 94
        settings.songMinimum = 216
        XCTAssertNil(refresh(216))
    }

    func testNaturalTimingControlsOnlyOptedInUnscoredSongs() throws {
        var settings = ACEGenerationSettings()
        settings.songMinimum = 1
        settings.songMaximum = 212
        settings.followSongForm = true
        let text = "<think>\ncaption: Choir\nduration: 151\n"
        let words = "[Chorus]\nHome we go\n[Outro]"
        func request() throws -> ACETokenPrompt {
            try ACETokenPrompt(prompt: "Choir", lyrics: words, score: nil, duration: 180, settings: settings)
        }
        XCTAssertNil(try request().continuation(from: text))
        XCTAssertTrue(try request().chat.contains("About 180 seconds"))
        XCTAssertEqual(try request().lyrics, words)
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 180, fixed: false, settings: settings), 26...5300)
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 180, fixed: false, settings: settings, maximum: 180), 26...4500)
        func fallback(_ prediction: String) throws -> String? {
            let prompt = try request()
            let result = try XCTUnwrap(prompt.continuation(from: text.replacingOccurrences(of: "151", with: prediction)))
            return try XCTUnwrap(prompt.metadata(from: result))["duration"]
        }
        settings.songMinimum = 170
        XCTAssertEqual(try fallback("151"), "180")
        settings.songMinimum = 121
        settings.songMaximum = 121
        try settings.validate()
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 121, fixed: false, settings: settings), 3026...3026)
        XCTAssertThrowsError(try ACETokenGenerator.codeWindow(duration: 140, fixed: true, settings: settings))
        settings.songMinimum = nil
        settings.songMaximum = nil
        XCTAssertNil(try request().continuation(from: text))
        XCTAssertTrue(try request().chat.contains("About 180 seconds"))
        for invalid in ["nan", "-5", "4000", "8", "181"] {
            XCTAssertEqual(try fallback(invalid), "180")
        }
        settings.fixedDuration = true
        XCTAssertEqual(try fallback("151"), "180")
        settings.fixedDuration = false
        settings.followSongForm = nil
        XCTAssertEqual(try fallback("151"), "180")
        XCTAssertFalse(try request().chat.contains("About 180 seconds"))
    }

    func testSongWindowKeepsThePlanAndRespectsTokenPairs() throws {
        var settings = ACEGenerationSettings()
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 140, fixed: false, settings: settings), 0...3500)
        settings.songMinimum = 121
        settings.songMaximum = 157
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 140, fixed: false, settings: settings), 3026...3924)
        XCTAssertEqual(try ACETokenGenerator.codeWindow(duration: 140, fixed: true, settings: settings), 3500...3500)
        XCTAssertThrowsError(try ACETokenGenerator.codeWindow(duration: 160, fixed: false, settings: settings))
        settings.songMaximum = 60
        XCTAssertThrowsError(try settings.validate())
    }

    func testInstrumentalScoreKeepsItsCaptionAndGrid() throws {
        let caption = "Tenor replies: \"swing\"\nbpm: 55\nkeyscale: F major"
        let score = "X:1\nM:4/4\nQ:1/4=120\nK:C\nC D E F |"
        let request = try ACETokenPrompt(prompt: caption, lyrics: "", score: score, duration: 32)
        let (text, fields) = try XCTUnwrap(request.scoredPlan)
        XCTAssertEqual(fields, ["bpm": "120", "keyscale": "C major", "duration": "32",
                                "language": "unknown", "timesignature": "4", "caption": caption])
        XCTAssertEqual(request.metadata(from: text), fields)
        XCTAssertNil(request.continuation(from: text))
        XCTAssertTrue(request.musicPrefix(plan: text).hasSuffix("</think>\n<abc>\n\(score)\n</abc>\n\n"))
    }

    func testNoShortcutForSongsOrIncompleteScores() throws {
        for score in [nil, "K:C\nC D |", "M:4/4\nK:C\nC D |", "Q:1/4=120\nK:C\nC D |"] {
            XCTAssertNil(try ACETokenPrompt(prompt: "Trio", lyrics: "", score: score, duration: 32).scoredPlan)
        }
        let vocal = try ACETokenPrompt(prompt: "Trio", lyrics: "Ah", score: "M:4/4\nQ:1/4=120\nK:C\nC D |",
                                       duration: 32)
        XCTAssertNil(vocal.scoredPlan)
    }

    func testGenerationSkipsPlanningOnlyForCompleteInstrumentalScores() throws {
        let full = "M:4/4\nQ:1/4=120\nK:C\nC D |"
        for (score, words, expectedCalls) in [
            (full, "", 0), ("K:C\nC D |", "", 1), (full, "Ah", 1),
            (full + "\n w: La la", "", 1), (full + "\r\nW: La la", "", 1)
        ] {
            let request = try ACETokenPrompt(prompt: "Trio", lyrics: words, score: score, duration: 32)
            var calls = 0
            let result = try ACETokenGenerator.generate(request: request, plan: {
                calls += 1
                return ("<think>\ncaption: Planned\n", ["caption": "Planned"])
            }, sample: { prefix in
                XCTAssertTrue(prefix.contains("<abc>"))
                return [1, 2]
            })
            XCTAssertEqual(calls, expectedCalls, score)
            XCTAssertEqual(result.caption, expectedCalls == 0 ? "Trio" : "Planned")
            if score.contains("La la") {
                XCTAssertEqual(result.lyrics, "La la")
                XCTAssertTrue(request.chat.contains("La la"))
            }
        }
    }

    func testPrecisionSelectionDoesNotSilentlySubstituteWeights() throws {
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: nil), "lm-mlx-4bit")
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: "4"), "lm-mlx-4bit")
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: "8"), "lm-mlx-8bit")
        for bits in [4, 8] {
            let folder = try NativeACEMusic.languageFolder(bits: String(bits))
            XCTAssertNoThrow(try ACELanguageModel.validatePrecision(bits: bits, folder: folder))
            XCTAssertThrowsError(try ACELanguageModel.validatePrecision(bits: 12 - bits, folder: folder))
            XCTAssertThrowsError(try ACELanguageModel.validatePrecision(bits: nil, folder: folder))
        }
        for invalid in ["", "6", "8bit", "../"] {
            XCTAssertThrowsError(try NativeACEMusic.languageFolder(bits: invalid))
        }
    }

    func testOnlyMergeAlignedWindowPairsWithEnoughMemory() {
        func width(_ count: Int, gib: UInt64 = 64, available: UInt64 = 16,
                   chunk: Int = 128, overlap: Int = 32) -> Int {
            ACEWaveDecoder.chunkSize(total: count, chunk: chunk, overlap: overlap,
                                     memory: gib << 30, available: available << 30)
        }
        XCTAssertEqual(width(800), 224)
        XCTAssertEqual(width(224), 224)
        XCTAssertEqual(width(800, gib: 32), 128)
        XCTAssertEqual(width(800, available: 0), 128)
        XCTAssertEqual(width(800, available: 7), 128)
        XCTAssertEqual(width(800, available: 8), 224)
        XCTAssertEqual(width(799), 128)
        XCTAssertEqual(width(801), 128)
        XCTAssertEqual(width(128), 128)
        XCTAssertEqual(width(800, chunk: 64), 64)
        XCTAssertEqual(width(800, overlap: 16), 128)
    }

    func testFrequencyUpsamplingMatchesTransposedConvolutionIncludingEdges() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let channels = 16
        func values(_ shape: [Int]) -> MLXArray {
            let data = (0..<shape.reduce(1, *)).map { Float(($0 * 17) % 41 - 20) / 64 }
            return MLXArray(data, shape).asType(.float16)
        }
        let input = values([2, 5, 7, channels])
        for stride in [2, 4] {
            let kernel = values([channels, 3, 2 * stride, channels])
            let packed = try XCTUnwrap(ACEWaveDecoder.phaseKernel(kernel, stride: stride))
            XCTAssertEqual(packed.shape, [stride * channels, 3, 2, channels])
            let expected = convTransposed2d(input, kernel, stride: [1, stride], padding: [1, stride / 2])
            let actual = ACEWaveDecoder.upsample(input, kernel: packed, stride: (1, stride))
            XCTAssertEqual(actual.shape, [2, 5, 7 * stride, channels])
            let error = abs(expected.asType(.float32) - actual.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(error, 0.002)
        }
        XCTAssertNil(ACEWaveDecoder.phaseKernel(values([channels, 3, 3, channels]), stride: 2))
    }
}

extension RadioOptimizationTests {
}
