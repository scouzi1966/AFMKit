import Foundation
import XCTest
@testable import AFMKitMusicMLX

final class NativeMusicTests: XCTestCase {
    func testRequiresLocalModelFiles() throws {
        XCTAssertThrowsError(try NativeACEMusic(modelDirectory: XCTUnwrap(URL(string: "https://example.invalid"))))
        XCTAssertThrowsError(try NativeACEMusic(modelDirectory: FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)))
    }

    func testStereoGainAndMalformedAudio() throws {
        var samples: [Float] = [-1, 0.5, 0.25, 0]
        try ACEAudioOutput.normalize(&samples)
        XCTAssertEqual(samples[0], -2 * samples[1])
        XCTAssertLessThanOrEqual(abs(samples[0]), 0.95)
        for var invalid: [Float] in [[], [0, 0], [.nan, 1], [1, .infinity]] {
            XCTAssertThrowsError(try ACEAudioOutput.normalize(&invalid))
        }
        XCTAssertThrowsError(try StereoWave.encode([0]))
        XCTAssertThrowsError(try StereoWave.encode([.nan, 0]))
    }

    func testRadioTokenPairsCoverTheLastBeat() {
        for bpm in 70...160 {
            for bars in 16...48 {
                let seconds = 240 * Double(bars) / Double(bpm)
                let count = ACETokenGenerator.codeLimit(duration: seconds, scored: true)
                let frames = Int((seconds * 48_000).rounded())
                XCTAssertTrue(count.isMultiple(of: 2))
                XCTAssertTrue((0..<3840).contains(count * 1920 - frames))
            }
        }
        XCTAssertEqual(ACETokenGenerator.codeLimit(duration: 6, scored: false), 150)
    }

    func testPCM24StereoWave() throws {
        let data = try StereoWave.encode([-1, 1, 0, 0])
        XCTAssertEqual(data.count, 56)
        XCTAssertEqual(Array(data[4..<8]), [48, 0, 0, 0])
        XCTAssertEqual(Array(data[22..<28]), [2, 0, 128, 187, 0, 0])
        XCTAssertEqual(Array(data[32..<36]), [6, 0, 24, 0])
        XCTAssertEqual(Array(data[40..<50]), [12, 0, 0, 0, 1, 0, 128, 255, 255, 127])
    }
}
