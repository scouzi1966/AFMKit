import AFMKitMusic
import AFMKitMLX
import Foundation
import MLX

/// ACE Music V1 Flash in process. Model files are read only from the supplied directory.
/// Each instance accepts one request at a time and can release weights between stages.
public actor NativeACEMusic: MusicGenerating {
    /// Stage counts describe completed units of work. Composition can end before its limit.
    public enum Progress: Sendable, Equatable {
        case loading, planning, normalizing
        case composing(Int, Int), synthesizing(Int, Int), decoding(Int, Int)
    }
    public typealias ProgressHandler = @Sendable (Progress) -> Void

    public enum StopReason: String, Sendable {
        case endToken, tokenLimit, fixedLength
    }

    /// Transient, renderer-scoped continuation. Never serialize a user's token history.
    public struct Performance: Sendable {
        public let samples: [Float]
        public var stopReason: StopReason { plan.stop }
        public var tokenCount: Int { plan.codes.count }
        public var tokenLimit: Int { plan.window.upperBound }
        fileprivate let plan: ACEMusicPlan
        fileprivate let owner: UUID
        /// Work actually sent to the acoustic model, including its locked overlap.
        public let synthesisFrames: Int
        fileprivate let latents: [Float]
        fileprivate let scale: Float
        fileprivate let canRetake, canTrain: Bool

        /// Extract only explicitly retained acoustic context. No audio files are read or written.
        public func trainingExample() throws -> ACEDiTTrainingExample {
            guard canTrain, !latents.isEmpty else { throw ACEDiTError("Render with retainForTraining enabled first.") }
            return try ACEDiTTrainingExample(codes: plan.codes, latents: latents, caption: plan.caption,
                                             lyrics: plan.lyrics, bpm: plan.bpm, key: plan.key, meter: plan.meter)
        }
    }

    public enum Failure: LocalizedError {
        case missingAssets, invalid, busy, badAudio

        public var errorDescription: String? {
            switch self {
            case .missingAssets: "Select a local ACE Music V1 Flash directory with the selected MLX language model, dit and decoder."
            case .invalid: "Check the ACE model, music prompt, duration, timing bounds and WAV format."
            case .busy: "This ACE Music renderer is busy."
            case .badAudio: "Native ACE Music produced invalid audio."
            }
        }
    }

    private let engine: Engine
    private var busy = false

    /// Checks the local asset layout. Weights load on the first request. No downloads.
    public init(modelDirectory: URL) throws {
        let value = ProcessInfo.processInfo.environment["AFMKIT_MUSIC_BITS"]
        engine = try Self.makeEngine(modelDirectory, language: Self.languageFolder(bits: value),
                                     settings: .init(), policy: .resident)
    }

    public init(modelDirectory: URL, bits: Int, settings: ACEGenerationSettings = .init(),
                memoryPolicy: MemoryPolicy = .resident) throws {
        try self.init(modelDirectory: modelDirectory, bits: bits, settings: settings,
                      memoryPolicy: memoryPolicy, ditAdapter: nil)
    }

    /// The adapter applies to acoustic synthesis and retakes, leaving composition unchanged.
    public init(modelDirectory: URL, bits: Int, settings: ACEGenerationSettings = .init(),
                memoryPolicy: MemoryPolicy = .resident, ditAdapter: ACEDiTAdapter?) throws {
        try settings.validate()
        let language = try Self.languageFolder(bits: String(bits))
        engine = try Self.makeEngine(modelDirectory, language: language, settings: settings, policy: memoryPolicy,
                                     ditAdapter: ditAdapter)
    }

    private static func makeEngine(_ modelDirectory: URL, language: String, settings: ACEGenerationSettings,
                                   policy: MemoryPolicy, ditAdapter: ACEDiTAdapter? = nil) throws -> Engine {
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
        return Engine(root: modelDirectory, language: language, settings: settings, policy: policy, ditAdapter: ditAdapter)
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
        guard model == ACEMusic.modelID, format == "wav", duration <= 180 else { throw Failure.invalid }
        let samples = try await render(prompt, lyrics, nil, duration, UInt64(seed ?? .random(in: .min ... .max)))
        try Task.checkCancellation()
        return try StereoWave.encode(samples.samples)
    }

    public func radioSection(prompt: String, score: String, duration: Double, seed: UInt32) async throws -> [Float] {
        try await radioSection(prompt: prompt, score: score, duration: duration, seed: seed, progress: nil)
    }

    /// Opening progress must not switch a stream to offline decoding.
    public func radioSection(prompt: String, score: String, duration: Double, seed: UInt32,
                             progress: ProgressHandler?) async throws -> [Float] {
        guard !score.isEmpty, duration <= 180 else { throw Failure.invalid }
        do {
            return try await render(prompt, "", score, duration, UInt64(seed), progress, offline: false).samples
        } catch Failure.badAudio {
            throw ACEMusic.Failure.badAudio
        }
    }

    /// Generate 48 kHz stereo PCM and keep the context needed for a new ending.
    /// Passing false for retainForRetake avoids retaining the acoustic reference.
    public func performance(prompt: String, lyrics: String = "", score: String? = nil, duration: Double,
                            seed: UInt64, retainForRetake: Bool = true, offline: Bool = true,
                            progress: ProgressHandler? = nil) async throws -> Performance {
        try await render(prompt, lyrics, score, duration, seed, progress, retainForRetake, maximum: 600, offline: offline)
    }

    /// Opt in to training data retention, including exact-length or scored takes.
    /// This does not enable retakes of fixed-length performances.
    public func performance(prompt: String, lyrics: String = "", score: String? = nil, duration: Double,
                            seed: UInt64, retainForRetake: Bool = true, retainForTraining: Bool,
                            progress: ProgressHandler? = nil) async throws -> Performance {
        try await render(prompt, lyrics, score, duration, seed, progress, retainForRetake,
                         maximum: 600, retainForTraining: retainForTraining)
    }

    /// Only flexible performances with retained acoustic context can be retaken.
    /// Fixed or scored takes, expired references and joins without enough room
    /// for continuation throw Failure.invalid.
    /// Keep the first seconds of the original waveform exactly. Continue from
    /// its musical context with a different seed, without another planning pass.
    public func retakeEnding(of original: Performance, keeping seconds: Double, seed: UInt64,
                             progress: ProgressHandler? = nil) async throws -> Performance {
        guard !busy else { throw Failure.busy }
        busy = true
        defer { busy = false }
        do {
            return try await engine.retake(original, keeping: seconds, seed: seed, progress: progress)
        } catch ACETokenError.context, ACETokenError.input {
            throw Failure.invalid
        }
    }

    static func joinEnding(original: [Float], replacement: inout [Float], at frame: Int, offset: Int = 0) throws {
        let blend = 4_800
        guard frame > 0, offset >= 0, offset <= frame, frame <= original.count / 2 - blend,
              frame - offset <= replacement.count / 2 - blend else {
            throw Failure.invalid
        }
        replacement.replaceSubrange(0..<((frame - offset) * 2), with: original.prefix(frame * 2))
        for i in 0..<blend {
            let x = Float(i) / Float(blend - 1)
            let f = x * x * (3 - 2 * x)
            for ch in 0...1 {
                let j = (frame + i) * 2 + ch
                replacement[j] = (1 - f) * original[j] + f * replacement[j]
            }
        }
    }

    private func render(_ prompt: String, _ lyrics: String, _ score: String?, _ duration: Double,
                        _ seed: UInt64, _ progress: ProgressHandler? = nil, _ retainForRetake: Bool = false,
                        maximum: Int = 180, retainForTraining: Bool = false, offline: Bool = true) async throws -> Performance {
        guard (0.08...Double(maximum)).contains(duration), !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              prompt.utf8.count + lyrics.utf8.count + (score?.utf8.count ?? 0) <= 63_000 else { throw Failure.invalid }
        guard !busy else { throw Failure.busy }
        busy = true
        defer { busy = false }
        do {
            return try await engine.run(prompt, lyrics, score, duration, seed, progress, retainForRetake, maximum: maximum,
                                        retainForTraining: retainForTraining, offline: offline)
        } catch ACETokenError.context, ACETokenError.input {
            throw Failure.invalid
        }
    }
}

// Keep every non-Sendable MLX object on one worker. The public actor can still reject
// overlapping API requests immediately during a long generation.
private actor Engine {
    private var identity = UUID()
    let root: URL
    private var models: (ACETokenGenerator, ACEDiT, ACEWaveDecoder)?
    private let policy: NativeACEMusic.MemoryPolicy
    private let language: String

    private let settings: ACEGenerationSettings
    private let ditAdapter: ACEDiTAdapter?

    init(root: URL, language: String, settings: ACEGenerationSettings, policy: NativeACEMusic.MemoryPolicy,
         ditAdapter: ACEDiTAdapter?) {
        self.ditAdapter = ditAdapter
        self.policy = policy
        self.settings = settings
        self.root = root
        self.language = language
    }

    func unload() {
        identity = UUID()
        models = nil
    }

    private func beginRequest() throws {
        try Task.checkCancellation()
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        if policy == .staged { ACEBufferPool.begin() }
        ACEBufferPool.trace("begin \(policy) \(language)")
    }

    private func endRequest() {
        if policy == .staged { ACEBufferPool.end() }
        ACEBufferPool.trace("finished")
    }

    /// The private worker never suspends within a stage. Drain temporary Foundation
    /// objects and cached buffers on success, error or cancellation. Only the small
    /// evaluated result crosses the boundary when weights are staged.
    private func stage<T>(_ name: String, _ operation: () throws -> T) throws -> T {
        try Task.checkCancellation()
        ACEBufferPool.trace("start \(name)")
        defer {
            if policy == .staged { Memory.clearCache() }
            ACEBufferPool.trace("end \(name)")
        }
        return try autoreleasepool(invoking: operation)
    }

    private func languageModel() throws -> ACETokenGenerator {
        try models?.0 ?? ACETokenGenerator(directory: root.appendingPathComponent(language), settings: settings)
    }

    private func diffusionModel() throws -> ACEDiT {
        try models?.1 ?? ACEDiT(directory: root.appendingPathComponent("dit"), staged: policy == .staged, adapter: ditAdapter)
    }

    private func waveDecoder() throws -> ACEWaveDecoder {
        try models?.2 ?? ACEWaveDecoder(assets: root.appendingPathComponent("decoder"))
    }

    func run(_ prompt: String, _ lyrics: String, _ score: String?, _ duration: Double,
             _ seed: UInt64, _ progress: NativeACEMusic.ProgressHandler?, _ retainForRetake: Bool,
             maximum: Int, retainForTraining: Bool, offline: Bool) throws -> NativeACEMusic.Performance {
        let window = try ACETokenGenerator.codeWindow(duration: duration, fixed: score != nil || settings.exactTiming,
                                                      settings: settings, maximum: maximum)
        try beginRequest()
        defer { endRequest() }
        if models == nil {
            progress?(.loading)
            if policy == .resident {
                models = try (languageModel(), diffusionModel(), waveDecoder())
            }
        }
        progress?(.planning)
        let plan = try stage("composition") {
            try languageModel().generate(prompt: prompt, lyrics: lyrics, score: score, duration: duration,
                                         seed: seed, progress: progress, window: window)
        }
        return try synthesize(plan, seed: seed, canRetake: retainForRetake && plan.stop != .fixedLength,
                              canTrain: retainForTraining, offline: offline,
                              exactDuration: score != nil || settings.exactTiming
                                ? duration : nil, progress: progress)
    }

    func retake(_ original: NativeACEMusic.Performance, keeping seconds: Double, seed: UInt64,
                progress: NativeACEMusic.ProgressHandler?) throws -> NativeACEMusic.Performance {
        try Task.checkCancellation()
        guard original.canRetake, original.owner == identity, seconds.isFinite, seconds > 0,
              seconds < Double(original.samples.count / 2) / 48_000 else {
            throw NativeACEMusic.Failure.invalid
        }
        // Commit a little past the PCM blend. Keep another 400 ms of the old
        // musical codes to guide the transition into the new performance.
        let frame = ACETokenGenerator.codeLimit(duration: seconds, scored: true)
        let count = frame + 16
        let join = Int((seconds * 48_000).rounded())
        guard join > 0, join <= original.samples.count / 2 - 4_800,
              original.stopReason != .fixedLength, count < original.tokenCount, count + 2 < original.tokenLimit,
              original.latents.count == original.tokenCount * 128 else { throw NativeACEMusic.Failure.invalid }
        try beginRequest()
        defer { endRequest() }
        let plan = try stage("retake") {
            try languageModel().retake(original.plan, keeping: count, seed: seed, progress: progress)
        }
        let locked = frame + 6
        var latents = Array(original.latents.prefix(locked * 128))
        let windows = try ACETail.windows(locked: locked, end: plan.codes.count)
        for window in windows {
            let part = try stage("tail diffusion \(window.range.count) locked \(window.context)") {
                let reference = MLXArray(Array(latents.suffix(window.context * 128))).reshaped(window.context, 128)
                let result = try diffusionModel().generate(codes: Array(plan.codes[window.range]), caption: plan.caption,
                    lyrics: plan.lyrics, bpm: plan.bpm, key: plan.key, meter: plan.meter,
                    seed: seed &+ UInt64(window.range.lowerBound), reference: reference,
                    songSeconds: (plan.codes.count + 24) / 25, progress: progress)
                try checkedEval(result)
                return result[window.context..., 0...].asArray(Float.self)
            }
            latents.append(contentsOf: part)
        }
        // The decoder sees real context at the seam. It never processes the
        // committed body of the song. Respect the original loudness gain.
        let start = windows[0].range.lowerBound
        let length = plan.codes.count - start
        guard latents.count == plan.codes.count * 128 else { throw NativeACEMusic.Failure.badAudio }
        var samples = try stage("tail decode \(length)") {
            let tail = MLXArray(Array(latents.suffix(length * 128))).reshaped(length, 128)
            return try waveDecoder().decode(tail, staged: policy == .staged, progress: progress)
        }
        guard samples.count == length * 3840 else { throw NativeACEMusic.Failure.badAudio }
        try Task.checkCancellation()
        let scale = try ACETail.applyGain(&samples, scale: original.scale, from: (join - start * 1920) * 2)
        try NativeACEMusic.joinEnding(original: original.samples, replacement: &samples,
                                     at: join, offset: start * 1920)
        try Task.checkCancellation()
        return .init(samples: samples, plan: plan, owner: identity,
                     synthesisFrames: windows.reduce(0) { $0 + $1.range.count }, latents: latents, scale: scale,
                     canRetake: true, canTrain: original.canTrain)
    }

    private func synthesize(_ plan: ACEMusicPlan, seed: UInt64, canRetake: Bool, canTrain: Bool, offline: Bool,
                            exactDuration: Double?, progress: NativeACEMusic.ProgressHandler?) throws -> NativeACEMusic.Performance {
        let latent = try stage("diffusion \(plan.codes.count) \(plan.stop.rawValue)") {
            let result = try diffusionModel().generate(codes: plan.codes, caption: plan.caption, lyrics: plan.lyrics,
                bpm: plan.bpm, key: plan.key, meter: plan.meter, seed: seed, progress: progress)
            if policy == .staged { try checkedEval(result) }
            return result
        }
        var samples = try stage("decode") {
            try waveDecoder().decode(latent, staged: policy == .staged, offline: offline, progress: progress)
        }
        guard samples.count == plan.codes.count * 1920 * 2 else { throw NativeACEMusic.Failure.badAudio }
        if let duration = exactDuration {
            // Trim the final partial token pair to the exact beat grid.
            let count = Int((duration * 48_000).rounded()) * 2
            guard samples.count >= count else { throw NativeACEMusic.Failure.badAudio }
            samples.removeLast(samples.count - count)
        }
        progress?(.normalizing)
        let scale = try ACEAudioOutput.normalize(&samples)
        // Copy only floats, never retain an MLX graph or its model weights.
        let saved = canRetake || canTrain ? latent.asArray(Float.self) : []
        try Task.checkCancellation()
        ACEBufferPool.trace("rendered \(samples.count / 2) stereo frames")
        return .init(samples: samples, plan: plan, owner: identity, synthesisFrames: plan.codes.count,
                     latents: saved, scale: scale, canRetake: canRetake, canTrain: canTrain)
    }
}

enum ACETail {
    struct Window {
        let range: Range<Int>
        let context: Int
    }

    static func windows(locked: Int, end: Int) throws -> [Window] {
        guard locked > 0, locked < end, end <= 15_000, locked.isMultiple(of: 2), end.isMultiple(of: 2)
        else { throw NativeACEMusic.Failure.invalid }
        return stride(from: locked, to: end, by: 512).map { next in
            let context = min(256, next)
            return Window(range: (next - context)..<min(next + 512, end), context: context)
        }
    }

    static func applyGain(_ samples: inout [Float], scale: Float, from start: Int = 0) throws -> Float {
        // Decoder context before the seam is discarded. Its peak must never duck the audible tail.
        guard samples.indices.contains(start) else { throw NativeACEMusic.Failure.invalid }
        var peak: Float = 0
        for x in samples[start...] {
            guard x.isFinite else { throw NativeACEMusic.Failure.badAudio }
            peak = max(peak, abs(x))
        }
        guard peak > 0, scale.isFinite, scale > 0 else { throw NativeACEMusic.Failure.badAudio }
        let gain = min(scale, 0.95 / peak)
        for i in start..<samples.count { samples[i] *= gain }
        return gain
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
