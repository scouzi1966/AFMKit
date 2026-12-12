import AFMKitMusic
import AFMKitMLX
import Foundation
import MLX

/// ACE Music V1 Flash in process. Model files are read only from the supplied directory.
/// Each instance accepts one request at a time and keeps weights warm between sections.
public actor NativeACEMusic: MusicGenerating {
    public enum Failure: LocalizedError {
        case missingAssets, invalid, busy, badAudio

        public var errorDescription: String? {
            switch self {
            case .missingAssets: "Select a local ACE Music V1 Flash directory with the selected MLX language model, dit and decoder."
            case .invalid: "Expected ACE Music V1 Flash, a nonempty prompt, 0.08–180 seconds and WAV output."
            case .busy: "This ACE Music renderer is busy."
            case .badAudio: "Native ACE Music produced invalid audio."
            }
        }
    }

    private let engine: Engine
    private var busy = false

    /// Checks the local asset layout. Weights load on the first request. No downloads.
    public init(modelDirectory: URL) throws {
        let language = try Self.languageFolder(bits: ProcessInfo.processInfo.environment["AFMKIT_MUSIC_BITS"])
        let assets = [
            "\(language)/config.json", "\(language)/model.safetensors",
            "\(language)/tokenizer.json", "\(language)/tokenizer_config.json",
            "\(language)/loop/config.json", "\(language)/loop/weights.safetensors",
            "dit/config.json", "dit/weights.safetensors",
            "dit/tokenizer/tokenizer.json", "dit/tokenizer/tokenizer_config.json",
            "decoder/config.json", "decoder/weights.safetensors"
        ]
        guard modelDirectory.isFileURL, assets.allSatisfy({ name in
            let file = modelDirectory.appendingPathComponent(name)
            return FileManager.default.isReadableFile(atPath: file.path) &&
                (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }) else { throw Failure.missingAssets }
        engine = Engine(root: modelDirectory, language: language)
    }

    private struct ACELanguagePrecisionError: LocalizedError {
        var errorDescription: String? { "AFMKIT_MUSIC_BITS must be 4 or 8." }
    }

    static func languageFolder(bits: String?) throws -> String {
        switch bits {
        case nil, "4": return "lm-mlx-4bit"
        case "8": return "lm-mlx-8bit"
        default: throw ACELanguagePrecisionError()
        }
    }

    /// Drop the loaded models after any in-flight generation finishes.
    public func unload() async { await engine.unload() }

    public func generate(model: String = ACEMusic.modelID, prompt: String, lyrics: String = "",
                         duration: Double = 30, seed: UInt32? = nil, format: String = "wav") async throws -> Data {
        guard model == ACEMusic.modelID, format == "wav" else { throw Failure.invalid }
        let samples = try await render(prompt, lyrics, nil, duration, seed ?? .random(in: .min ... .max))
        try Task.checkCancellation()
        return try StereoWave.encode(samples)
    }

    public func radioSection(prompt: String, score: String, duration: Double, seed: UInt32) async throws -> [Float] {
        guard !score.isEmpty else { throw Failure.invalid }
        do {
            return try await render(prompt, "", score, duration, seed)
        } catch Failure.badAudio {
            throw ACEMusic.Failure.badAudio
        }
    }

    private func render(_ prompt: String, _ lyrics: String, _ score: String?, _ duration: Double,
                        _ seed: UInt32) async throws -> [Float] {
        guard (0.08...180).contains(duration), !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              prompt.utf8.count + lyrics.utf8.count + (score?.utf8.count ?? 0) <= 63_000 else { throw Failure.invalid }
        guard !busy else { throw Failure.busy }
        busy = true
        defer { busy = false }
        do {
            return try await engine.run(prompt, lyrics, score, duration, seed)
        } catch ACETokenError.input, ACETokenError.context {
            throw Failure.invalid
        }
    }
}

// Keep every non-Sendable MLX object on one worker. The public actor can still reject
// overlapping API requests immediately during a long generation.
private actor Engine {
    let root: URL
    private var models: (ACETokenGenerator, ACEDiT, ACEWaveDecoder)?
    private let tracing = ProcessInfo.processInfo.environment["AFMKIT_MUSIC_TRACE"] == "1"
    private let language: String

    init(root: URL, language: String) {
        self.root = root
        self.language = language
    }

    func unload() { models = nil }

    private func trace(_ stage: String) {
        if tracing { FileHandle.standardError.write(Data("ACE Music \(stage)\n".utf8)) }
    }

    func run(_ prompt: String, _ lyrics: String, _ score: String?, _ duration: Double,
             _ seed: UInt32) throws -> [Float] {
        try Task.checkCancellation()
        if models == nil {
            trace("loading local weights from \(language)")
            try MLXMetalLibrary.ensureAvailable(verbose: false)
            let lm = try ACETokenGenerator(directory: root.appendingPathComponent(language))
            let dit = try ACEDiT(directory: root.appendingPathComponent("dit"))
            let decoder = try ACEWaveDecoder(assets: root.appendingPathComponent("decoder"))
            models = (lm, dit, decoder)
        }
        guard let (lm, dit, decoder) = models else { throw NativeACEMusic.Failure.missingAssets }
        trace("composing")
        let plan = try lm.generate(prompt: prompt, lyrics: lyrics, score: score, duration: duration, seed: seed)
        trace("synthesizing \(plan.codes.count) frames")
        let latent = try dit.generate(codes: plan.codes, caption: plan.caption, lyrics: plan.lyrics,
                                      bpm: plan.bpm, key: plan.key, meter: plan.meter, seed: UInt64(seed))
        try Task.checkCancellation()
        trace("decoding")
        var samples = try decoder.decode(latent)
        guard samples.count == plan.codes.count * 1920 * 2 else { throw NativeACEMusic.Failure.badAudio }
        if score != nil {
            // Trim the final partial token pair to the exact beat grid.
            let count = Int((duration * 48_000).rounded()) * 2
            guard samples.count >= count else { throw NativeACEMusic.Failure.badAudio }
            samples.removeLast(samples.count - count)
        }
        try ACEAudioOutput.normalize(&samples)
        trace("rendered \(samples.count / 2) stereo frames")
        return samples
    }
}

enum StereoWave {
    static func encode(_ samples: [Float]) throws -> Data {
        guard !samples.isEmpty, samples.count.isMultiple(of: 2),
              samples.count <= (Int(UInt32.max) - 36) / 3 else { throw NativeACEMusic.Failure.badAudio }
        let size = UInt32(samples.count * 3)
        var data = Data(capacity: 44 + Int(size))
        func text(_ s: String) { data.append(contentsOf: s.utf8) }
        func number<T: FixedWidthInteger>(_ n: T) {
            withUnsafeBytes(of: n.littleEndian) { data.append(contentsOf: $0) }
        }
        text("RIFF")
        number(size + 36)
        text("WAVEfmt ")
        number(UInt32(16))
        number(UInt16(1))
        number(UInt16(2))
        number(UInt32(48_000))
        number(UInt32(288_000))
        number(UInt16(6))
        number(UInt16(24))
        text("data")
        number(size)
        var buffer = [UInt8]()
        buffer.reserveCapacity(49_152)
        for sample in samples {
            guard sample.isFinite else { throw NativeACEMusic.Failure.badAudio }
            let value = Int32((max(-1, min(1, sample)) * 8_388_607).rounded())
            buffer.append(UInt8(truncatingIfNeeded: value))
            buffer.append(UInt8(truncatingIfNeeded: value >> 8))
            buffer.append(UInt8(truncatingIfNeeded: value >> 16))
            if buffer.count == 49_152 {
                try Task.checkCancellation()
                data.append(contentsOf: buffer)
                buffer.removeAll(keepingCapacity: true)
            }
        }
        data.append(contentsOf: buffer)
        return data
    }
}
