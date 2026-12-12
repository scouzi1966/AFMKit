import Foundation
import XCTest
@testable import AFMKitMusicMLX

final class ACEAudioOutputTests: XCTestCase {
    private func tone(hz: Int, frames: Int) -> [Float] {
        var samples = [Float]()
        samples.reserveCapacity(frames * 2)
        for i in 0..<frames {
            let sample = Float(0.1 * sin(2 * Double.pi * Double(hz * i) / 48_000))
            samples.append(sample)
            samples.append(-0.5 * sample)
        }
        return samples
    }

    // Expected linear gains from the upstream SciPy track_gain implementation
    // for a 0.1-amplitude sine with inverted, half-level right channel.
    func testReferenceLoudnessAndShortClipPadding() throws {
        for (hz, frames, gain) in [(1000, 48_000, 2.003212), (100, 48_000, 2.474488),
                                  (1000, 4_800, 4.006957)] {
            var samples = tone(hz: hz, frames: frames)
            try ACEAudioOutput.normalize(&samples)
            let index = 2 * (12_000 / hz)
            XCTAssertEqual(samples[index], Float(gain * 0.1), accuracy: 0.00001)
            XCTAssertEqual(samples[index + 1], -samples[index] * 0.5)
        }
    }

    func testGatingIgnoresSilentAndFaintPassages() throws {
        var samples = tone(hz: 1000, frames: 120_000)
        for i in 0..<(24_000 * 2) { samples[i] = 0 }
        for i in (72_000 * 2)..<samples.count { samples[i] *= 0.02 }
        try ACEAudioOutput.normalize(&samples)
        XCTAssertEqual(samples[2 * (24_000 + 12)], 0.22839463, accuracy: 0.00001)
        XCTAssertEqual(samples[2 * (72_000 + 12)], 0.22839463 * 0.02, accuracy: 0.00001)
    }

    func testPeakIncludesPartialHopAndQuietNoiseIsNotAmplified() throws {
        var samples = tone(hz: 1000, frames: 48_000)
        samples.append(contentsOf: [-2, 1])
        try ACEAudioOutput.normalize(&samples)
        XCTAssertEqual(samples[96_000], -0.95, accuracy: 0.000001)
        XCTAssertEqual(samples[96_001], 0.475, accuracy: 0.000001)

        let tiny: [Float] = [1e-7, -1e-7, 1e-7, -1e-7]
        var quiet = tiny
        try ACEAudioOutput.normalize(&quiet)
        XCTAssertEqual(quiet, tiny)
        var faint = tone(hz: 1000, frames: 24_000).map { $0 * 0.01 }
        try ACEAudioOutput.normalize(&faint)
        XCTAssertEqual(faint[24], 0.008, accuracy: 0.000001)
    }

    func testRejectsMalformedAudioBeforeChangingSamples() {
        for var invalid: [Float] in [[], [1], [0, 0], [1, 0, .nan, 1], [1, .infinity]] {
            let before = invalid.map(\.bitPattern)
            XCTAssertThrowsError(try ACEAudioOutput.normalize(&invalid))
            XCTAssertEqual(invalid.map(\.bitPattern), before)
        }
    }
}
