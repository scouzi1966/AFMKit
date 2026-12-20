import Foundation
import AFMKitCore
// AVFoundation audio types (AVAudioPCMBuffer, AVSpeechSynthesizer) aren't Sendable-audited.
@preconcurrency import AVFoundation
import os

public enum SpeechSynthesisError: Error, LocalizedError {
    case platformUnavailable
    case inputTooLong(actualChars: Int, maxChars: Int)
    case emptyInput
    case voiceNotAvailable(String)
    case synthesisTimedOut
    case synthesisFailed(String)
    case unsupportedFormat(String)

    public var errorDescription: String? {
        switch self {
        case .platformUnavailable:
            return "Text-to-speech requires macOS 13.0 or later"
        case .inputTooLong(let actual, let max):
            return "Input text \(actual) characters exceeds the limit of \(max)"
        case .emptyInput:
            return "Input text is empty"
        case .voiceNotAvailable(let name):
            return "Voice '\(name)' is not available on this system"
        case .synthesisTimedOut:
            return "Speech synthesis timed out"
        case .synthesisFailed(let message):
            return "Speech synthesis failed: \(message)"
        case .unsupportedFormat(let format):
            return "Unsupported audio format: \(format). Supported: aac, wav, caf"
        }
    }
}

public enum TTSAudioFormat: String, Sendable, CaseIterable {
    case aac
    case wav
    case caf

    public var contentType: String {
        switch self {
        case .aac: return "audio/aac"
        case .wav: return "audio/wav"
        case .caf: return "audio/x-caf"
        }
    }

    public var fileExtension: String { rawValue }
}

enum OpenAIVoiceName: String, CaseIterable {
    case alloy, echo, fable, nova, onyx, shimmer

    enum Gender { case female, male }

    var gender: Gender {
        switch self {
        case .alloy, .nova, .shimmer: return .female
        case .echo, .fable, .onyx: return .male
        }
    }

    var preferredAppleVoiceNames: [String] {
        switch self {
        case .alloy: return ["Samantha"]
        case .echo: return ["Daniel"]
        case .fable: return ["Tom"]
        case .nova: return ["Karen"]
        case .onyx: return ["Alex"]
        case .shimmer: return ["Ava"]
        }
    }
}

public struct TTSRequestOptions: Sendable {
    public static let maxInputCharacters = 4096
    static let synthesisTimeoutNs: UInt64 = 120_000_000_000
    static let encodeTimeoutNs: UInt64 = 30_000_000_000  // 30s for afconvert

    public let voice: String?
    public let appleVoice: String?
    public let locale: String
    public let speed: Float
    public let format: TTSAudioFormat

    public init(
        voice: String? = "alloy",
        appleVoice: String? = nil,
        locale: String = "en-US",
        speed: Float = 1.0,
        format: TTSAudioFormat = .aac
    ) {
        self.voice = voice
        self.appleVoice = appleVoice
        self.locale = locale
        self.speed = speed
        self.format = format
    }
}

public struct VoiceInfo: Sendable, Codable {
    public let id: String
    public let name: String
    public let locale: String
    public let gender: String
    public let quality: String
    public init(id: String, name: String, locale: String, gender: String, quality: String) {
        self.id = id; self.name = name; self.locale = locale; self.gender = gender; self.quality = quality
    }
}

/// Bridges the `afconvert` process into structured concurrency. The injected
/// start closure keeps timeout/cancellation deterministic and testable without
/// launching a subprocess.
private final class AACEncodingAwaitState: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var resumed = false
    private var cancel: (@Sendable () -> Void)?
    private var continuation: CheckedContinuation<Void, Error>?

    func install(_ continuation: CheckedContinuation<Void, Error>) -> Bool {
        lock.withLock {
            self.continuation = continuation
            guard cancelled else { return false }
            resumed = true
            self.continuation = nil
            return true
        }
    }

    func installCancel(_ cancel: @escaping @Sendable () -> Void) -> Bool {
        lock.withLock {
            self.cancel = cancel
            return cancelled
        }
    }

    func finish() -> CheckedContinuation<Void, Error>? {
        lock.withLock {
            guard !resumed else { return nil }
            resumed = true
            defer { continuation = nil }
            return continuation
        }
    }

    func cancelOperation() -> ((@Sendable () -> Void)?, CheckedContinuation<Void, Error>?) {
        lock.withLock {
            cancelled = true
            guard !resumed, let continuation else { return (cancel, nil) }
            resumed = true
            self.continuation = nil
            return (cancel, continuation)
        }
    }
}

@available(macOS 13.0, *)
func awaitAACEncoding(
    timeoutNanoseconds: UInt64,
    start: @escaping @Sendable (
        @escaping @Sendable (Result<Void, Error>) -> Void
    ) -> (@Sendable () -> Void)
) async throws {
    let state = AACEncodingAwaitState()

    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let cancelledBeforeStart = state.install(continuation)
                    if cancelledBeforeStart {
                        continuation.resume(throwing: CancellationError())
                        return
                    }

                    let cancel = start { result in
                        let savedContinuation = state.finish()
                        savedContinuation?.resume(with: result)
                    }
                    let cancelAfterStart = state.installCancel(cancel)
                    if cancelAfterStart { cancel() }
                }
            } onCancel: {
                let cancellation = state.cancelOperation()
                cancellation.0?()
                cancellation.1?.resume(throwing: CancellationError())
            }
        }
        group.addTask {
            try await Task.sleep(nanoseconds: timeoutNanoseconds)
            throw SpeechSynthesisError.synthesisTimedOut
        }
        _ = try await group.next()!
        group.cancelAll()
    }
}

private final class SpeechSynthesisCompletion: NSObject, AVSpeechSynthesizerDelegate {
    private let onFinish: @Sendable () -> Void

    init(onFinish: @escaping @Sendable () -> Void) {
        self.onFinish = onFinish
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        onFinish()
    }
}

@available(macOS 13.0, *)
public final class SpeechSynthesisService: NSObject, @unchecked Sendable {

    static let speedMinimum: Float = 0.25
    static let speedMaximum: Float = 4.0

    public static func listVoices(locale: String? = nil) -> [VoiceInfo] {
        let voices = AVSpeechSynthesisVoice.speechVoices()
        let filtered: [AVSpeechSynthesisVoice]
        if let locale = locale {
            let prefix = locale.lowercased()
            filtered = voices.filter { $0.language.lowercased().hasPrefix(prefix) }
        } else {
            filtered = voices
        }
        return filtered.map { voice in
            let quality: String
            switch voice.quality {
            case .enhanced: quality = "enhanced"
            case .premium: quality = "premium"
            default: quality = "compact"
            }
            return VoiceInfo(
                id: voice.identifier,
                name: voice.name,
                locale: voice.language,
                gender: voice.gender == .male ? "male" : voice.gender == .female ? "female" : "unspecified",
                quality: quality
            )
        }.sorted {
            if $0.locale != $1.locale { return $0.locale < $1.locale }
            return $0.name < $1.name
        }
    }

    public func synthesize(text: String, options: TTSRequestOptions) async throws -> Data {
        guard !text.isEmpty else {
            throw SpeechSynthesisError.emptyInput
        }
        guard text.count <= TTSRequestOptions.maxInputCharacters else {
            throw SpeechSynthesisError.inputTooLong(
                actualChars: text.count,
                maxChars: TTSRequestOptions.maxInputCharacters
            )
        }
        guard options.speed >= Self.speedMinimum && options.speed <= Self.speedMaximum else {
            throw SpeechSynthesisError.synthesisFailed(
                "Speed must be between \(Self.speedMinimum) and \(Self.speedMaximum)"
            )
        }

        let voice = try resolveVoice(options: options)
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voice
        utterance.rate = clampRate(options.speed)

        let allBuffers = try await Self.collectBuffers(for: utterance) { synthesizer, utterance, receive in
            synthesizer.write(utterance) { receive($0) }
        }

        guard !allBuffers.isEmpty else {
            throw SpeechSynthesisError.synthesisFailed("No audio data generated")
        }

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("afm_tts_\(UUID().uuidString).\(options.format.fileExtension)")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        // Encode collected PCM buffers to the requested format
        try await encodeBuffers(allBuffers, to: tempURL, format: options.format)
        return try Data(contentsOf: tempURL)
    }

    // Keep delegate registration, continuation and cancellation identical
    // for the live synthesizer and tests supplying a specific callback sequence.
    static func collectBuffers(
        for utterance: AVSpeechUtterance,
        timeoutNanoseconds: UInt64 = TTSRequestOptions.synthesisTimeoutNs,
        write: @escaping @Sendable (AVSpeechSynthesizer, AVSpeechUtterance,
                                    @escaping @Sendable (AVAudioBuffer) -> Void) -> Void
    ) async throws -> [AVAudioPCMBuffer] {
        let synthesizer = UncheckedSendable(AVSpeechSynthesizer())
        let utteranceBox = UncheckedSendable(utterance)
        return try await withThrowingTaskGroup(of: UncheckedSendable<[AVAudioPCMBuffer]>.self) { group in
            group.addTask {
                let state = OSAllocatedUnfairLock(initialState: (resumed: false, buffers: [AVAudioPCMBuffer](), continuation: nil as CheckedContinuation<UncheckedSendable<[AVAudioPCMBuffer]>, Error>?))
                let finish: @Sendable () -> Void = {
                    state.withLock { s in
                        guard !s.resumed else { return }
                        s.resumed = true
                        s.continuation?.resume(returning: UncheckedSendable(s.buffers))
                        s.continuation = nil
                    }
                }
                // macOS can call didFinish without sending a zero-frame buffer.
                let completion = SpeechSynthesisCompletion(onFinish: finish)
                synthesizer.value.delegate = completion
                defer { withExtendedLifetime(completion) {} }
                return try await withTaskCancellationHandler {
                    try await withCheckedThrowingContinuation { continuation in
                        let shouldStart = state.withLock { s in
                            guard !s.resumed else { return false }
                            s.continuation = continuation
                            return true
                        }
                        guard shouldStart else {
                            continuation.resume(throwing: CancellationError())
                            return
                        }
                        write(synthesizer.value, utteranceBox.value) { buffer in
                            if let pcm = buffer as? AVAudioPCMBuffer, pcm.frameLength > 0 {
                                state.withLock { s in
                                    if !s.resumed { s.buffers.append(pcm) }
                                }
                            } else {
                                finish()
                            }
                        }
                        if Task.isCancelled {
                            synthesizer.value.stopSpeaking(at: .immediate)
                        }
                    }
                } onCancel: {
                    state.withLock { s in
                        guard !s.resumed else { return }
                        s.resumed = true
                        s.continuation?.resume(throwing: CancellationError())
                        s.continuation = nil
                    }
                    synthesizer.value.stopSpeaking(at: .immediate)
                }
            }
            group.addTask {
                try await Task.sleep(nanoseconds: timeoutNanoseconds)
                throw SpeechSynthesisError.synthesisTimedOut
            }
            let result = try await group.next()!
            group.cancelAll()
            return result.value
        }
    }

    /// Encode PCM buffers to a file. For WAV/CAF, write PCM directly via
    /// AVAudioFile. For AAC, use AVAudioConverter to transcode.
    private func encodeBuffers(
        _ buffers: [AVAudioPCMBuffer],
        to url: URL,
        format: TTSAudioFormat
    ) async throws {
        let inputFormat = buffers[0].format

        switch format {
        case .wav, .caf:
            // PCM output -- write directly
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: inputFormat.sampleRate,
                AVNumberOfChannelsKey: inputFormat.channelCount,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false
            ]
            let outputFile = try AVAudioFile(
                forWriting: url,
                settings: settings,
                commonFormat: .pcmFormatFloat32,
                interleaved: false
            )
            for buffer in buffers {
                try outputFile.write(from: buffer)
            }

        case .aac:
            // AAC encoding: write PCM to temp WAV, then use afconvert CLI.
            // AVSpeechSynthesizer outputs 22050 Hz; AVAudioConverter's AAC
            // encoder doesn't support non-standard sample rates, so we shell
            // out to afconvert which handles resampling transparently.
            let tempWAV = FileManager.default.temporaryDirectory
                .appendingPathComponent("afm_tts_pcm_\(UUID().uuidString).wav")
            defer { try? FileManager.default.removeItem(at: tempWAV) }

            let pcmSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: inputFormat.sampleRate,
                AVNumberOfChannelsKey: inputFormat.channelCount,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false
            ]
            // Scope the AVAudioFile so it closes before afconvert reads the WAV
            do {
                let pcmFile = try AVAudioFile(
                    forWriting: tempWAV,
                    settings: pcmSettings,
                    commonFormat: .pcmFormatFloat32,
                    interleaved: false
                )
                for buffer in buffers {
                    try pcmFile.write(from: buffer)
                }
            } catch {
                throw SpeechSynthesisError.synthesisFailed("Failed to write PCM temp file: \(error.localizedDescription)")
            }

            // Convert WAV → AAC (ADTS format) via afconvert (ships with macOS).
            // Omit bitrate flag — let CoreAudio pick a suitable rate for the
            // source sample rate (22050 Hz mono can't sustain 128 kbps).
            // Run via terminationHandler to avoid blocking the cooperative thread pool.
            let encode = Process()
            encode.executableURL = URL(fileURLWithPath: "/usr/bin/afconvert")
            encode.arguments = [
                tempWAV.path, url.path,
                "-d", "aac", "-f", "adts"
            ]
            let errPipe = Pipe()
            encode.standardError = errPipe
            // Collect stderr asynchronously to avoid blocking the termination handler
            // and prevent potential deadlock if afconvert writes more than the pipe buffer
            let stderrData = OSAllocatedUnfairLock(initialState: Data())
            errPipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                if !chunk.isEmpty {
                    stderrData.withLock { $0.append(chunk) }
                }
            }
            let encodeBox = UncheckedSendable(encode)
            let errorHandleBox = UncheckedSendable(errPipe.fileHandleForReading)
            try await awaitAACEncoding(timeoutNanoseconds: TTSRequestOptions.encodeTimeoutNs) { completion in
                encodeBox.value.terminationHandler = { process in
                    errorHandleBox.value.readabilityHandler = nil
                    if process.terminationStatus != 0 {
                        let errMsg = stderrData.withLock { String(data: $0, encoding: .utf8) ?? "unknown" }
                        completion(.failure(SpeechSynthesisError.synthesisFailed(
                            "AAC encode failed (\(process.terminationStatus)): \(errMsg)"
                        )))
                    } else {
                        completion(.success(()))
                    }
                }
                do {
                    try encodeBox.value.run()
                } catch {
                    errorHandleBox.value.readabilityHandler = nil
                    completion(.failure(SpeechSynthesisError.synthesisFailed(
                        "Failed to launch afconvert: \(error.localizedDescription)"
                    )))
                }
                return {
                    errorHandleBox.value.readabilityHandler = nil
                    if encodeBox.value.isRunning { encodeBox.value.terminate() }
                }
            }
        }
    }

    private func resolveVoice(options: TTSRequestOptions) throws -> AVSpeechSynthesisVoice {
        // 1. Exact Apple voice identifier
        if let appleVoice = options.appleVoice, !appleVoice.isEmpty {
            if let voice = AVSpeechSynthesisVoice(identifier: appleVoice) {
                return voice
            }
            throw SpeechSynthesisError.voiceNotAvailable(appleVoice)
        }

        // 2. OpenAI voice name mapping
        if let voiceName = options.voice,
           let openAIVoice = OpenAIVoiceName(rawValue: voiceName.lowercased()) {
            let voices = AVSpeechSynthesisVoice.speechVoices()
                .filter { $0.language.lowercased().hasPrefix(options.locale.lowercased().prefix(2).description) }

            // Try preferred Apple voice names first
            for preferred in openAIVoice.preferredAppleVoiceNames {
                // Prefer enhanced > premium > compact
                let sorted = voices.filter { $0.name == preferred }
                    .sorted { qualityRank($0) > qualityRank($1) }
                if let found = sorted.first {
                    return found
                }
            }

            // Fallback: match by gender, prefer higher quality
            let genderMatched = voices
                .filter { voiceMatchesGender($0, openAIVoice.gender) }
                .sorted { qualityRank($0) > qualityRank($1) }
            if let found = genderMatched.first {
                return found
            }

            // Last fallback: any voice for the locale
            if let anyVoice = voices.sorted(by: { qualityRank($0) > qualityRank($1) }).first {
                return anyVoice
            }
        }

        // 3. System default for locale
        if let voice = AVSpeechSynthesisVoice(language: options.locale) {
            return voice
        }

        // 4. Absolute fallback
        if let voice = AVSpeechSynthesisVoice(language: "en-US") {
            return voice
        }

        throw SpeechSynthesisError.voiceNotAvailable(options.locale)
    }

    private func qualityRank(_ voice: AVSpeechSynthesisVoice) -> Int {
        switch voice.quality {
        case .enhanced: return 3
        case .premium: return 2
        default: return 1
        }
    }

    private func voiceMatchesGender(_ voice: AVSpeechSynthesisVoice, _ gender: OpenAIVoiceName.Gender) -> Bool {
        switch gender {
        case .female: return voice.gender == .female
        case .male: return voice.gender == .male
        }
    }

    private func clampRate(_ speed: Float) -> Float {
        let minRate = AVSpeechUtteranceMinimumSpeechRate
        let maxRate = AVSpeechUtteranceMaximumSpeechRate
        let defaultRate = AVSpeechUtteranceDefaultSpeechRate

        // Map OpenAI's 0.25-4.0 range to Apple's rate range
        // speed=1.0 maps to defaultRate
        let normalized = speed * defaultRate
        return Swift.min(Swift.max(normalized, minRate), maxRate)
    }
}
