// Adapted from ACE-Music/ACE-Music-V1-Flash, acemusic/audio_output.py (Apache-2.0).
import Foundation

/// Listening level for interleaved 48 kHz stereo. The K-weighting filters only
/// measure loudness. A single gain preserves the original dynamics and panning.
enum ACEAudioOutput {
    private static let hop = 4_800  // 100 ms
    private static let absoluteGate = pow(10.0, (-70.0 + 0.691) / 10.0)
    private static let targetPower = pow(10.0, (-16.0 + 0.691) / 10.0)

    /// BS.1770 shelf followed by the high-pass section, in transposed direct
    /// form II. The two lanes hold independent left and right filter states.
    private struct KWeight {
        var shelf1 = SIMD2<Double>.zero
        var shelf2 = SIMD2<Double>.zero
        var high1 = SIMD2<Double>.zero
        var high2 = SIMD2<Double>.zero

        @inline(__always)
        mutating func power(_ left: Float, _ right: Float) -> Double {
            let input = SIMD2<Double>(Double(left), Double(right))
            let shelf = input * 1.53512485958697 + shelf1
            shelf1 = shelf2 - input * 2.69169618940638 + shelf * 1.69065929318241
            shelf2 = input * 1.19839281085285 - shelf * 0.73248077421585
            let filtered = shelf + high1
            high1 = high2 - shelf * 2.0 + filtered * 1.99004745483398
            high2 = shelf - filtered * 0.99007225036621
            return filtered.x * filtered.x + filtered.y * filtered.y
        }
    }

    @discardableResult
    static func normalize(_ samples: inout [Float]) throws -> Float {
        guard !samples.isEmpty, samples.count.isMultiple(of: 2) else {
            throw NativeACEMusic.Failure.badAudio
        }
        var peak: Float = 0
        var filter = KWeight()
        var hops = [Double]()
        hops.reserveCapacity(samples.count / (2 * hop) + 4)
        for start in stride(from: 0, to: samples.count, by: 2 * hop) {
            try Task.checkCancellation()
            let end = min(start + 2 * hop, samples.count)
            var power = 0.0
            for i in stride(from: start, to: end, by: 2) {
                let left = samples[i], right = samples[i + 1]
                guard left.isFinite, right.isFinite else { throw NativeACEMusic.Failure.badAudio }
                peak = max(peak, max(abs(left), abs(right)))
                power += filter.power(left, right)
            }
            // Pad short clips to 400 ms. For longer tracks the reference uses
            // complete hops for loudness, but the peak check covers the tail.
            if end - start == 2 * hop || samples.count < 8 * hop {
                hops.append(power / Double(hop))
            }
        }
        guard peak > 0 else { throw NativeACEMusic.Failure.badAudio }
        while hops.count < 4 { hops.append(0) }

        var audible = [Double]()
        for i in 3..<hops.count {
            let energy = (hops[i - 3] + hops[i - 2] + hops[i - 1] + hops[i]) * 0.25
            if energy > absoluteGate { audible.append(energy) }
        }
        var gain = 1.0
        if !audible.isEmpty {
            let relativeGate = 0.1 * audible.reduce(0, +) / Double(audible.count)
            let gated = audible.filter { $0 >= relativeGate }
            let average = gated.reduce(0, +) / Double(gated.count)
            gain = (targetPower / average).squareRoot()
        }
        // Keep below-gate material quiet, cap amplification at 8x for very
        // faint takes, and leave headroom for radio joins without waveshaping.
        let scale = Float(min(gain, min(8.0, 0.95 / Double(peak))))
        if scale != 1 {
            for i in samples.indices { samples[i] *= scale }
        }
        return scale
    }
}
