@preconcurrency import AVFoundation
import XCTest
@testable import AFMKitSpeechSynthesis
import os

final class AFMKitSpeechSynthesisTests: XCTestCase {
    func testOptionsAreComposableWithoutLoadingSystemVoices() {
        let options = TTSRequestOptions(
            voice: "nova",
            appleVoice: "com.apple.voice.compact.en-US.Samantha",
            locale: "en-US",
            speed: 1.25,
            format: .wav
        )
        XCTAssertEqual(options.voice, "nova")
        XCTAssertEqual(options.appleVoice, "com.apple.voice.compact.en-US.Samantha")
        XCTAssertEqual(options.locale, "en-US")
        XCTAssertEqual(options.speed, 1.25)
        XCTAssertEqual(options.format, .wav)
        XCTAssertEqual(options.format.contentType, "audio/wav")
        XCTAssertEqual(options.format.fileExtension, "wav")
    }

    func testVoiceInfoCanBeConstructedByConsumers() {
        let voice = VoiceInfo(id: "id", name: "Name", locale: "en-US", gender: "unspecified", quality: "compact")
        XCTAssertEqual(voice.id, "id")
        XCTAssertEqual(voice.quality, "compact")
    }

    func testDelegateFinishesWithoutTerminalBufferAndIgnoresLateCallbacks() async throws {
        let utterance = AVSpeechUtterance(string: "Hello.")
        let timeoutNanoseconds: UInt64 = 2_000_000_000
        let buffers = try await SpeechSynthesisService.collectBuffers(
            for: utterance, timeoutNanoseconds: timeoutNanoseconds
        ) { synthesizer, utterance, receive in
            guard let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1),
                  let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8) else {
                XCTFail("Failed to create speech test buffer")
                return
            }
            pcm.frameLength = pcm.frameCapacity
            receive(pcm)
            // No zero-length buffer. Only didFinish may resume this continuation.
            synthesizer.delegate?.speechSynthesizer?(synthesizer, didFinish: utterance)
            receive(pcm)
            synthesizer.delegate?.speechSynthesizer?(synthesizer, didFinish: utterance)
        }
        XCTAssertEqual(buffers.count, 1)
        XCTAssertEqual(buffers.first?.frameLength, 8)
    }

    func testInstalledVoiceCompletesAndProducesWAV() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["AFMKIT_TEST_SPEECH_SYNTHESIS"] == "1")
        let options = TTSRequestOptions(
            appleVoice: "com.apple.voice.compact.en-US.Samantha",
            format: .wav
        )
        let audio = try await SpeechSynthesisService().synthesize(text: "Hello.", options: options)
        XCTAssertGreaterThan(audio.count, 44)
        XCTAssertEqual(Array(audio.prefix(4)), Array("RIFF".utf8))
        XCTAssertEqual(Array(audio.dropFirst(8).prefix(4)), Array("WAVE".utf8))
    }

    func testAACEncodingCancellationResumesWhenProcessNeverTerminates() async throws {
        let lifecycle = OSAllocatedUnfairLock(initialState: (started: false, cancelled: false))
        let task = Task {
            try await awaitAACEncoding(timeoutNanoseconds: 5_000_000_000) { _ in
                lifecycle.withLock { $0.started = true }
                return { lifecycle.withLock { $0.cancelled = true } }
            }
        }
        while !lifecycle.withLock({ $0.started }) {
            try await Task.sleep(nanoseconds: 100_000)
        }

        task.cancel()
        do {
            try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertTrue(lifecycle.withLock { $0.cancelled })
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
    }

    func testAACEncodingTimeoutCancelsProcess() async throws {
        let cancelled = OSAllocatedUnfairLock(initialState: false)
        do {
            try await awaitAACEncoding(timeoutNanoseconds: 1_000_000) { _ in
                return { cancelled.withLock { $0 = true } }
            }
            XCTFail("Expected timeout")
        } catch SpeechSynthesisError.synthesisTimedOut {
            XCTAssertTrue(cancelled.withLock { $0 })
        } catch {
            XCTFail("Expected synthesis timeout, got \(error)")
        }
    }
}
