import Foundation
import os

/// Schedules a continuous quartet performance from a sequence of overlapping scores.
public struct MusicRadio: Sendable {
    public enum Event: Sendable {
        case buffering(bpm: Int, seed: UInt32)
        case retry(attempt: Int)
        case adjustment(actual: Double, expected: Double)
        case vamp
        case queued(section: Int, role: String, seconds: Double, renderTime: Duration)
        case playing(muted: Bool)
        case completed(sections: Int, repeats: Int, underruns: Int)
    }

    public enum Failure: LocalizedError {
        case invalidConfiguration, invalidDestination, outputUnavailable, invalidBuffer, recordingLimit

        public var errorDescription: String? {
            switch self {
            case .invalidConfiguration:
                "Expected 70–160 BPM, 16–48 bars, a short prompt and a positive section count if specified."
            case .invalidDestination:
                "Recording requires a finite set of at most two hours and a new local .wav file."
            case .outputUnavailable:
                "Audio output is unavailable or stopped responding. Check your sound output."
            case .invalidBuffer:
                "Radio playback requires nonempty stereo audio at 48 kHz."
            case .recordingLimit:
                "Repeated bars pushed the recording past the three-hour safety limit."
            }
        }
    }

    public static let defaultPrompt = "Late-night jazz club, warm acoustic sound, medium swing"
    private let generator: any MusicGenerating

    public init(generator: any MusicGenerating) {
        self.generator = generator
    }

    /// Validate a proposed set before allocating a generator or opening an audio device.
    public static func validate(prompt: String, bpm: Int, bars: Int, sections: Int?, output: URL?) throws {
        guard (70...160).contains(bpm), (16...48).contains(bars),
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              prompt.utf8.count <= 4096, (sections ?? 1) > 0 else {
            throw Failure.invalidConfiguration
        }
        if let output {
            guard let sections, 240 * Double(bars) / Double(bpm) * Double(sections) <= 7200,
                  output.isFileURL, output.pathExtension.lowercased() == "wav",
                  !FileManager.default.fileExists(atPath: output.path) else {
                throw Failure.invalidDestination
            }
        }
    }

    /// Leave `sections` nil for continuous playback. Cancel the calling task to stop.
    /// A finite recording is committed only after the entire queue has played.
    /// The progress callback runs on the playback or generation task and should return promptly.
    public func play(
        prompt: String = MusicRadio.defaultPrompt,
        bpm: Int = 96,
        bars: Int = 24,
        seed: UInt32? = nil,
        sections: Int? = nil,
        muted: Bool = false,
        output: URL? = nil,
        progress: @escaping @Sendable (Event) -> Void = { _ in }
    ) async throws {
        try Task.checkCancellation()
        try Self.validate(prompt: prompt, bpm: bpm, bars: bars, sections: sections, output: output)
        let base = seed ?? UInt32.random(in: .min ... .max)
        let duration = 240 * Double(bars) / Double(bpm)
        var score = RadioScore(seed: base, bpm: bpm, bars: bars, overlap: RadioStream.overlap)
        var stream = RadioStream(bpm: bpm, bars: bars)
        let player = try RadioPlayer(muted: muted, output: output)
        defer { player.stop() }
        var index = 0
        var playing = false
        var repeats = 0
        progress(.buffering(bpm: bpm, seed: base))
        let roles = ["Tenor sax states the head", "Piano answers with syncopated variations",
                     "Tenor sax develops the motif", "Bass leads a quieter exchange with piano",
                     "Piano and sax trade four-bar phrases", "Quartet returns to the opening theme"]
        while index < (sections ?? Int.max) {
            try Task.checkCancellation()
            while player.pending >= 3 {
                try player.checkOutput()
                try await Task.sleep(for: .milliseconds(200))
            }
            let part = score.next()
            let take = base &+ UInt32(truncatingIfNeeded: index)
            let role = roles[index % roles.count]
            let caption = """
            \(prompt). Instrumental live jazz quartet, tenor sax, acoustic piano, upright bass and brushed drums.
            \(bpm) BPM, 4/4, C major. \(role). Stay in the groove throughout, no intro, ending, fade or applause.
            """
            let began = ContinuousClock.now
            let ready = OSAllocatedUnfairLock(initialState: false)
            // Structured cancellation also stops a render if the output disappears.
            async let rendered = render(prompt: caption, score: part, duration: duration, bpm: bpm,
                                        seed: take, ready: ready, progress: progress)
            // Silence queued sections before waiting for a cancelled renderer to wind down.
            defer { if Task.isCancelled { player.stop() } }
            while !ready.withLock({ $0 }) {
                try await Task.sleep(for: .milliseconds(150))
                if playing {
                    try player.checkOutput()
                    if player.remaining < 1.5 && !ready.withLock({ $0 }) {
                        try player.enqueue(stream.vamp)
                        repeats += 1
                        progress(.vamp)
                    }
                }
            }
            let pcm = try await rendered
            try Task.checkCancellation()
            index += 1
            let last = sections == index
            let audio = try stream.append(pcm, last: last)
            try Task.checkCancellation()
            try player.enqueue(audio)
            let seconds = Double(audio.count) / Double(2 * RadioStream.rate)
            progress(.queued(section: index, role: role, seconds: seconds,
                             renderTime: began.duration(to: .now)))
            if !playing && (index >= 2 || last) {
                try player.start()
                playing = true
                progress(.playing(muted: muted))
            }
        }
        while player.pending > 0 {
            try player.checkOutput()
            try await Task.sleep(for: .milliseconds(150))
        }
        try Task.checkCancellation()
        try player.checkOutput()
        try player.finishRecording()
        progress(.completed(sections: index, repeats: repeats, underruns: player.underruns))
    }

    private func render(
        prompt: String, score: String, duration: Double, bpm: Int, seed: UInt32,
        ready: OSAllocatedUnfairLock<Bool>, progress: @Sendable (Event) -> Void
    ) async throws -> [Float] {
        defer { ready.withLock { $0 = true } }
        var attempt: UInt32 = 0
        while true {
            try Task.checkCancellation()
            do {
                let audio = try await generator.radioSection(
                    prompt: prompt, score: score, duration: duration,
                    seed: seed &+ (attempt &* 0x9e3779b9)
                )
                try Task.checkCancellation()
                let actual = Double(audio.count) / Double(2 * RadioStream.rate)
                guard audio.count.isMultiple(of: 2), actual + 480.0 / Double(bpm) >= duration else {
                    throw ACEMusic.Failure.badAudio
                }
                if abs(actual - duration) > 0.25 {
                    progress(.adjustment(actual: actual, expected: duration))
                }
                return audio
            } catch ACEMusic.Failure.badAudio where attempt < 2 {
                try Task.checkCancellation()
                attempt += 1
                progress(.retry(attempt: Int(attempt)))
            }
        }
    }
}
