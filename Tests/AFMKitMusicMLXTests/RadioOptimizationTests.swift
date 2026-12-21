import AFMKitMLX
import Foundation
import MLX
import XCTest
@testable import AFMKitMusicMLX

final class RadioOptimizationTests: XCTestCase {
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

    func testStagedCacheIsSharedAndRespectsStricterLimits() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let original = Memory.cacheLimit
        defer { Memory.cacheLimit = original }
        let high = ACEBufferPool.limit * 2
        Memory.cacheLimit = high
        ACEBufferPool.begin()
        ACEBufferPool.begin()
        XCTAssertEqual(Memory.cacheLimit, ACEBufferPool.limit)
        ACEBufferPool.end()
        XCTAssertEqual(Memory.cacheLimit, ACEBufferPool.limit)
        ACEBufferPool.end()
        XCTAssertEqual(Memory.cacheLimit, high)

        ACEBufferPool.begin()
        Memory.cacheLimit = 1 << 20
        ACEBufferPool.end()
        XCTAssertEqual(Memory.cacheLimit, 1 << 20)
        ACEBufferPool.begin()
        XCTAssertEqual(Memory.cacheLimit, 1 << 20)
        ACEBufferPool.end()
        XCTAssertEqual(Memory.cacheLimit, 1 << 20)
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
        XCTAssertTrue(tail.samples.prefix(192_000).elementsEqual(take.samples.prefix(192_000)))
        XCTAssertEqual(Memory.cacheLimit, initialLimit)
        await staged.unload()
        do {
            _ = try await staged.retakeEnding(of: take, keeping: 2, seed: 452)
            XCTFail("Unloading must invalidate prior performances")
        } catch NativeACEMusic.Failure.invalid {}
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
        for values: [Float] in [[0,0], [.nan,0], [1,.infinity]] {
            var invalid = values
            XCTAssertThrowsError(try ACETail.applyGain(&invalid, scale: 1))
        }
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
        for invalid in ["nan", "-5", "4000", "8"] {
            XCTAssertTrue(try XCTUnwrap(request().continuation(from: text.replacingOccurrences(of: "151", with: invalid)))
                .contains("duration: 180"))
        }
        settings.fixedDuration = true
        XCTAssertNotNil(try request().continuation(from: text))
        settings.fixedDuration = false
        settings.followSongForm = nil
        XCTAssertNotNil(try request().continuation(from: text))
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
