import AFMKitCore
import AFMKitInference
import AFMKitXe
import AFMOpenAICompat
import Foundation

private struct Sample: Encodable {
    let model: String
    let backend: String
    let pci: String
    let trial: Int
    let inputTokens: Int
    let outputTokens: Int
    let firstTextMs: Double
    let elapsedMs: Double
    let finish: String
    let text: String
}

/// Measure user-visible streaming after model load. Trial zero primes the GPU and is discarded.
/// Use only public test prompts. The JSONL output contains each generated response.
func benchmark(_ engine: AFMEngine, messages: [Message], backend: XeBackend, config: XeConfiguration) async throws {
    let options = GenerationConfig(temperature: 0, maxTokens: 64)
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    for trial in 0...3 {
        var first: UInt64?
        var rendered = ""
        var usage: (Int, Int)?
        var finish: AFMFinishReason?
        let start = DispatchTime.now().uptimeNanoseconds
        for try await event in engine.streamEvents(to: messages, options) {
            switch event {
            case .text(let action, let text, _):
                if first == nil && !text.isEmpty { first = DispatchTime.now().uptimeNanoseconds }
                if action == .replace { rendered = text } else { rendered += text }
            case .usage(let input, let output, _, _): usage = (input, output)
            case .completed(let reason): finish = reason
            default: break
            }
        }
        let end = DispatchTime.now().uptimeNanoseconds
        guard let first, let usage, let finish, finish == .length || finish == .stop else {
            throw AFMError.generationFailed("Missing visible text, usage or successful completion.")
        }
        if trial == 0 { continue }
        let sample = Sample(model: config.file.lastPathComponent, backend: backend.rawValue,
                            pci: config.pciAddress, trial: trial, inputTokens: usage.0, outputTokens: usage.1,
                            firstTextMs: Double(first - start) / 1e6, elapsedMs: Double(end - start) / 1e6,
                            finish: finish.rawValue, text: rendered)
        print(String(decoding: try encoder.encode(sample), as: UTF8.self))
    }
}
