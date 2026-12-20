import AFMKitCore
import AFMOpenAICompat
import Foundation
import MLXLMCommon

public struct MLXStreamEventTranslator {
    private struct ToolState {
        var id: String
        var name: String
        var arguments = ""
        var completed = false

        var call: AFMToolCall {
            AFMToolCall(id: id, name: name, arguments: arguments)
        }
    }

    private let thinkStartTag: String?
    private let thinkEndTag: String?
    private let maximumResponseTokens: Int?
    private let requestTools: [RequestTool]?
    private var jsonFramer: MLXJSONReasoningFramer?
    private var textBuffer = ""
    private var bufferedTokenCount = 0
    private var insideReasoning = false
    private var tools: [Int: ToolState] = [:]
    private var cachedInputTokens = 0
    private var completionTokens = 0
    private var stoppedBySequence = false
    var responseChannelFormat: AFMMLXResponseChannelFormat = .none
    private enum MuseRecipient { case header, reasoning, commentary, user, tool, done }
    private var museRecipient: MuseRecipient = .header
    var museToolParsingEnabled = true
    private var museToolName: String?
    private var museToolBody = ""
    private var museToolCalls: [ResponseToolCall] = []
    private var oversizedMuseHeader = false

    public init(
        thinkStartTag: String?,
        thinkEndTag: String?,
        maximumResponseTokens: Int?,
        tools: [RequestTool]? = nil,
        preserveReasoningMarkers: Bool
    ) {
        self.thinkStartTag = thinkStartTag
        self.thinkEndTag = thinkEndTag
        self.jsonFramer = preserveReasoningMarkers
            ? .init(startTag: thinkStartTag, endTag: thinkEndTag) : nil
        self.maximumResponseTokens = maximumResponseTokens
        self.requestTools = tools
    }

    // Keep the original initializer available, including references to its
    // four-argument function signature in downstream clients.
    public init(
        thinkStartTag: String?,
        thinkEndTag: String?,
        maximumResponseTokens: Int?,
        tools: [RequestTool]? = nil
    ) {
        self.init(
            thinkStartTag: thinkStartTag,
            thinkEndTag: thinkEndTag,
            maximumResponseTokens: maximumResponseTokens,
            tools: tools,
            preserveReasoningMarkers: false
        )
    }

    public mutating func consume(_ chunk: StreamChunk) -> [AFMGenerationEvent] {
        var events = textEvents(from: chunk)
        if let logprobs = chunk.logprobs, !logprobs.isEmpty {
            events.append(
                .tokenLogprobs(
                    logprobs.map {
                        AFMTokenLogProbability(
                            token: $0.token,
                            tokenID: $0.tokenId,
                            logprob: $0.logprob,
                            topTokens: $0.topTokens.map {
                                AFMTopLogProbability(
                                    token: $0.token,
                                    tokenID: $0.tokenId,
                                    logprob: $0.logprob
                                )
                            }
                        )
                    }
                )
            )
        }
        events.append(contentsOf: toolEvents(from: chunk.toolCallDeltas ?? []))
        events.append(contentsOf: completedToolEvents(from: chunk.toolCalls ?? []))

        if let cachedTokens = chunk.cachedTokens {
            cachedInputTokens = cachedTokens
        }
        if let promptTokens = chunk.promptTokens,
           let completionTokens = chunk.completionTokens {
            self.completionTokens = completionTokens
            events.append(
                .usage(
                    AFMUsage(
                        inputTokens: promptTokens,
                        cachedInputTokens: cachedInputTokens,
                        outputTokens: completionTokens
                    )
                )
            )
        }
        if chunk.stoppedBySequence == true {
            stoppedBySequence = true
        }
        var metadata: [String: AFMJSONValue] = [:]
        if let promptTime = chunk.promptTime {
            metadata["promptTime"] = .number(promptTime)
        }
        if let generateTime = chunk.generateTime {
            metadata["generateTime"] = .number(generateTime)
        }
        if let stoppedBySequence = chunk.stoppedBySequence {
            metadata["stoppedBySequence"] = .bool(stoppedBySequence)
        }
        if !metadata.isEmpty {
            events.append(.metadata(metadata))
        }
        return events
    }

    public mutating func finish() -> [AFMGenerationEvent] {
        var events = responseChannelFormat == .muse ? museEvents(finishing: true) : flushTextBuffer()
        // The runtime normally produces native deltas or completed calls.
        // Recover a raw recipient only when it supplied neither representation.
        if responseChannelFormat == .muse {
            finishMuseTool()
            if tools.isEmpty && !museToolCalls.isEmpty {
                events += completedToolEvents(from: museToolCalls)
            }
            museToolCalls.removeAll()
        }
        if let segments = jsonFramer?.finish() {
            for segment in segments where !segment.isDelimiter {
                append(segment.text, to: &events, reasoning: segment.isReasoning)
            }
        }
        let reason: AFMFinishReason
        if tools.values.contains(where: \.completed) {
            reason = .toolCalls
        } else if stoppedBySequence {
            reason = .stop
        } else if let maximumResponseTokens,
                  completionTokens >= maximumResponseTokens {
            reason = .length
        } else {
            reason = .stop
        }
        events.append(.completed(reason))
        return events
    }

    private mutating func textEvents(from chunk: StreamChunk) -> [AFMGenerationEvent] {
        guard !chunk.text.isEmpty else { return [] }
        let tokenCount = chunk.generatedTokenCountOverride
            ?? max(1, chunk.logprobs?.count ?? 1)
        if responseChannelFormat == .muse {
            textBuffer += chunk.text
            bufferedTokenCount += tokenCount
            return museEvents(finishing: false)
        }
        if let segments = jsonFramer?.consume(chunk.text) {
            bufferedTokenCount += tokenCount
            var events: [AFMGenerationEvent] = []
            for segment in segments where !segment.isDelimiter {
                append(segment.text, to: &events, reasoning: segment.isReasoning)
            }
            return events
        }
        guard let thinkStartTag, let thinkEndTag else {
            return [
                .responseText(action: .append, text: chunk.text, tokenCount: tokenCount)
            ]
        }

        textBuffer += chunk.text
        bufferedTokenCount += tokenCount
        var events: [AFMGenerationEvent] = []
        while !textBuffer.isEmpty {
            let boundary = insideReasoning ? thinkEndTag : thinkStartTag
            if let range = textBuffer.range(of: boundary) {
                let text = String(textBuffer[..<range.lowerBound])
                append(text, to: &events)
                textBuffer = String(textBuffer[range.upperBound...])
                insideReasoning.toggle()
                continue
            }

            let retainedCount = partialSuffixLength(in: textBuffer, matching: boundary)
            let emitCount = textBuffer.count - retainedCount
            guard emitCount > 0 else { break }
            let end = textBuffer.index(textBuffer.startIndex, offsetBy: emitCount)
            append(String(textBuffer[..<end]), to: &events)
            textBuffer = String(textBuffer[end...])
            break
        }
        return events
    }

    // Muse can emit several messages in one generation. The first header
    // starts at "to=" because the prompt already includes the assistant role.
    private mutating func museEvents(finishing: Bool) -> [AFMGenerationEvent] {
        var events: [AFMGenerationEvent] = []
        let boundaries = ["<|eom|>", "<|eot|>", "<|return|>"]
        while !textBuffer.isEmpty {
            switch museRecipient {
            case .done:
                textBuffer = ""
                return events
            case .header:
                let delimiter = "<|message|>"
                guard let header = textBuffer.range(of: delimiter) else {
                    if textBuffer.utf8.count > 512 {
                        oversizedMuseHeader = true
                        textBuffer = String(textBuffer.suffix(delimiter.count - 1))
                    }
                    return events
                }
                let prefix = textBuffer[..<header.lowerBound]
                let address = prefix.split(whereSeparator: \.isWhitespace).last ?? ""
                let name = !oversizedMuseHeader && prefix.utf8.count <= 512
                    && address.hasPrefix("to=") ? String(address.dropFirst(3)) : ""
                oversizedMuseHeader = false
                switch name.lowercased() {
                case "self": museRecipient = .reasoning
                case "commentary": museRecipient = .commentary
                case "user", "assistant": museRecipient = .user
                default:
                    museRecipient = .tool
                    if museToolParsingEnabled,
                       requestTools?.contains(where: { $0.function.name == name }) == true {
                        museToolName = name
                    }
                }
                textBuffer.removeSubrange(..<header.upperBound)
            default:
                let marker = boundaries.compactMap { textBuffer.range(of: $0) }
                    .min { $0.lowerBound < $1.lowerBound }
                let retained = marker == nil && !finishing
                    ? boundaries.map { partialSuffixLength(in: textBuffer, matching: $0) }.max() ?? 0 : 0
                let end = marker?.lowerBound ?? textBuffer.index(textBuffer.endIndex, offsetBy: -retained)
                if museRecipient == .tool {
                    if museToolName != nil { museToolBody += textBuffer[..<end] }
                    // Usage is reported separately by the model. Do not charge
                    // discarded recipient tokens to a subsequent text event.
                    bufferedTokenCount = 0
                    if marker != nil { finishMuseTool() }
                } else {
                    let separator = museRecipient == .commentary && marker != nil ? "\n\n" : ""
                    append(String(textBuffer[..<end]) + separator, to: &events,
                           reasoning: museRecipient == .reasoning)
                }
                guard let marker else {
                    textBuffer.removeSubrange(..<end)
                    return events
                }
                museRecipient = textBuffer[marker] == "<|eom|>" ? .header : .done
                textBuffer.removeSubrange(..<marker.upperBound)
            }
        }
        return events
    }

    private mutating func finishMuseTool() {
        defer {
            museToolBody = ""
            museToolName = nil
        }
        guard let name = museToolName, let requestTools else { return }
        let body = museToolBody.trimmingCharacters(in: .whitespacesAndNewlines)
        let index = museToolCalls.count
        if body.hasPrefix("<atem:function_calls>"), body.hasSuffix("</atem:function_calls>") {
            let (calls, remaining) = ToolCallStreamingRuntime.parseCompletedToolCalls(
                from: body, toolCallParser: "atem", tools: requestTools)
            guard remaining.isEmpty, calls.count == 1, let call = calls.first,
                  call.function.name == name else { return }
            museToolCalls.append(MLXModelService.convertToolCall(
                call, index: index, tools: requestTools))
        } else if let data = body.data(using: .utf8),
                  (try? JSONSerialization.jsonObject(with: data)) is [String: Any] {
            museToolCalls.append(ResponseToolCall(
                index: index, id: "call_" + UUID().uuidString, type: "function",
                function: ResponseToolCallFunction(name: name, arguments: body)))
        }
    }

    private mutating func flushTextBuffer() -> [AFMGenerationEvent] {
        guard !textBuffer.isEmpty else { return [] }
        var events: [AFMGenerationEvent] = []
        append(textBuffer, to: &events)
        textBuffer = ""
        return events
    }

    private mutating func append(
        _ text: String,
        to events: inout [AFMGenerationEvent],
        reasoning: Bool? = nil
    ) {
        guard !text.isEmpty else { return }
        let tokenCount = bufferedTokenCount
        bufferedTokenCount = 0
        if reasoning ?? insideReasoning {
            events.append(
                .reasoningText(action: .append, text: text, tokenCount: tokenCount)
            )
        } else {
            events.append(
                .responseText(action: .append, text: text, tokenCount: tokenCount)
            )
        }
    }

    private func partialSuffixLength(in text: String, matching boundary: String) -> Int {
        let maximum = min(text.count, max(0, boundary.count - 1))
        guard maximum > 0 else { return 0 }
        for length in stride(from: maximum, through: 1, by: -1) {
            if text.suffix(length) == boundary.prefix(length) {
                return length
            }
        }
        return 0
    }

    private mutating func toolEvents(
        from deltas: [StreamDeltaToolCall]
    ) -> [AFMGenerationEvent] {
        var events: [AFMGenerationEvent] = []
        for delta in deltas {
            let existing = tools[delta.index]
            var state = existing ?? ToolState(
                id: delta.id ?? "call_\(delta.index)",
                name: delta.function?.name ?? ""
            )
            if let id = delta.id {
                state.id = id
            }
            if let name = delta.function?.name, !name.isEmpty {
                state.name = name
            }
            if existing == nil {
                events.append(.toolCall(call: state.call, stage: .started))
            }
            if let arguments = delta.function?.arguments, !arguments.isEmpty {
                let combinedArguments = state.arguments + arguments
                let normalizedArguments = normalizedCompleteArguments(
                    combinedArguments,
                    toolName: state.name,
                    index: delta.index,
                    id: state.id
                )
                let emittedArguments: String
                if state.arguments.isEmpty, let normalizedArguments {
                    state.arguments = normalizedArguments
                    emittedArguments = normalizedArguments
                } else {
                    state.arguments = combinedArguments
                    emittedArguments = arguments
                }
                events.append(
                    .toolCall(call: state.call, stage: .argumentsDelta(emittedArguments))
                )
            }
            tools[delta.index] = state
        }
        return events
    }

    private mutating func completedToolEvents(
        from completedCalls: [ResponseToolCall]
    ) -> [AFMGenerationEvent] {
        var events: [AFMGenerationEvent] = []
        for (fallbackIndex, rawCompletedCall) in completedCalls.enumerated() {
            let completedCall = MLXModelService.coerceArgumentTypes(
                rawCompletedCall,
                tools: requestTools,
                repairArguments: false
            )
            let index = completedCall.index ?? fallbackIndex
            let existing = tools[index]
            var state = existing ?? ToolState(
                id: completedCall.id,
                name: completedCall.function.name
            )
            // Keep the identity established by the incremental stream. Some
            // runtimes synthesize a fresh ID for their final aggregate call;
            // replacing the streamed ID makes downstream adapters treat the
            // completion as a second call and resend the full arguments.
            if existing == nil {
                state.id = completedCall.id
            }
            state.name = completedCall.function.name
            if existing == nil {
                events.append(.toolCall(call: state.call, stage: .started))
            }

            let finalArguments = completedCall.function.arguments
            if finalArguments.hasPrefix(state.arguments) {
                let suffix = String(finalArguments.dropFirst(state.arguments.count))
                if !suffix.isEmpty {
                    state.arguments += suffix
                    events.append(
                        .toolCall(call: state.call, stage: .argumentsDelta(suffix))
                    )
                }
            } else if state.arguments != finalArguments {
                events.append(.toolCall(call: state.call, stage: .retracted))
                state.arguments = finalArguments
                events.append(.toolCall(call: state.call, stage: .started))
                if !finalArguments.isEmpty {
                    events.append(
                        .toolCall(
                            call: state.call,
                            stage: .argumentsDelta(finalArguments)
                        )
                    )
                }
            }

            state.completed = true
            events.append(.toolCall(call: state.call, stage: .completed))
            tools[index] = state
        }
        return events
    }

    private func normalizedCompleteArguments(
        _ arguments: String,
        toolName: String,
        index: Int,
        id: String
    ) -> String? {
        guard !toolName.isEmpty,
              let data = arguments.data(using: .utf8),
              (try? JSONSerialization.jsonObject(with: data)) is [String: Any] else {
            return nil
        }
        let call = ResponseToolCall(
            index: index,
            id: id,
            type: "function",
            function: ResponseToolCallFunction(
                name: toolName,
                arguments: arguments
            )
        )
        return MLXModelService.coerceArgumentTypes(
            call,
            tools: requestTools,
            repairArguments: false
        )
            .function.arguments
    }
}
