import Foundation

/// A song renderer for Swift apps, including headless and in-process engines.
public protocol MusicGenerating: Sendable {
    /// Encoded audio. The native renderer produces 48 kHz stereo PCM WAV.
    func generate(model: String, prompt: String, lyrics: String, duration: Double,
                  seed: UInt32?, format: String) async throws -> Data

    /// Perform a supplied ABC lead sheet and return interleaved L/R samples at 48 kHz.
    func radioSection(prompt: String, score: String, duration: Double, seed: UInt32) async throws -> [Float]
}

extension MusicGenerating {
    /// Render one independent song in memory, without opening an audio device.
    public func song(prompt: String, lyrics: String = "", duration: Double = 30,
                     seed: UInt32? = nil) async throws -> Data {
        try await generate(model: ACEMusic.modelID, prompt: prompt, lyrics: lyrics,
                           duration: duration, seed: seed, format: "wav")
    }
}
