import AFMKitMLX
import Foundation
import MLX
import XCTest
@testable import AFMKitMusicMLX

final class RadioOptimizationTests: XCTestCase {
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

    func testPrecisionSelectionDoesNotSilentlySubstituteWeights() throws {
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: nil), "lm-mlx-4bit")
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: "4"), "lm-mlx-4bit")
        XCTAssertEqual(try NativeACEMusic.languageFolder(bits: "8"), "lm-mlx-8bit")
        for invalid in ["", "6", "8bit", "../"] {
            XCTAssertThrowsError(try NativeACEMusic.languageFolder(bits: invalid))
        }
    }

    func testOnlyMergeAlignedWindowPairsWithEnoughMemory() {
        func width(_ count: Int, gib: UInt64 = 64, chunk: Int = 128, overlap: Int = 32) -> Int {
            ACEWaveDecoder.chunkSize(total: count, chunk: chunk, overlap: overlap, memory: gib << 30)
        }
        XCTAssertEqual(width(800), 224)
        XCTAssertEqual(width(224), 224)
        XCTAssertEqual(width(800, gib: 32), 128)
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
            let expected = convTransposed2d(input, kernel, stride: [1, stride], padding: [1, stride / 2])
            let actual = ACEWaveDecoder.upsample(input, kernel: packed, stride: (1, stride))
            XCTAssertEqual(actual.shape, [2, 5, 7 * stride, channels])
            let error = abs(expected.asType(.float32) - actual.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(error, 0.002)
        }
        XCTAssertNil(ACEWaveDecoder.phaseKernel(values([channels, 3, 3, channels]), stride: 2))
    }
}
