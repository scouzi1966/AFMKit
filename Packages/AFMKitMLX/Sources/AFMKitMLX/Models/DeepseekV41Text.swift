import Foundation
import Hub
import MLX
@preconcurrency import MLXLMCommon
import Tokenizers

/// The 1214 encoder distinguishes template control tokens from identical
/// substrings in user content. Keep separate tokenizers for these two paths.
struct V41TextProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    private let literal: any Tokenizer
    private let splits: [NSRegularExpression]

    init(configuration: ModelConfiguration) async throws {
        let (config, data) = try await loadTokenizerConfig(configuration: configuration, hub: HubApi())
        tokenizer = try PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: data)
        guard var plain = data.dictionary() else {
            throw MLXServiceError.loadFailed("Missing DeepSeek V4.1 tokenizer data")
        }
        plain.removeValue(forKey: "added_tokens")
        plain.removeValue(forKey: "addedTokens")
        // Apply each isolated split once per span. Repeated String.range
        // searches in the generic pre-tokenizer change punctuation/newline
        // boundaries and are quadratic on large prompts.
        let stages = data["pre_tokenizer"]["pretokenizers"].array(or: [])
        guard let bytes = stages.last, bytes["type"].string() == "ByteLevel",
              bytes["use_regex"].boolean() == false, stages.count == 4 else {
            throw MLXServiceError.loadFailed("Expected DeepSeek V4.1 ByteLevel tokenizer")
        }
        splits = try stages.dropLast().map { stage in
            guard stage["behavior"].string() == "Isolated",
                  let pattern = stage["pattern"]["Regex"].string() else {
                throw MLXServiceError.loadFailed("Invalid DeepSeek V4.1 pre-tokenizer")
            }
            return try NSRegularExpression(pattern: pattern)
        }
        plain["pre_tokenizer"] = bytes
        literal = try PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: Config(plain))
    }

    private func literalIDs(_ text: String) -> [Int] {
        var parts = [text]
        for regex in splits {
            var next = [String]()
            for part in parts {
                let input = part as NSString
                var cursor = 0
                for match in regex.matches(in: part, range: NSRange(location: 0, length: input.length)) {
                    if cursor < match.range.location {
                        next.append(input.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
                    }
                    next.append(input.substring(with: match.range))
                    cursor = NSMaxRange(match.range)
                }
                if cursor < input.length { next.append(input.substring(from: cursor)) }
            }
            parts = next
        }
        // BPE is local to a pre-token. Compare UTF-8 bytes, since distinct
        // normalization forms are different inputs to this tokenizer.
        var memo = [[UInt8]: [Int]]()
        var ids = [Int]()
        for part in parts {
            let key = Array(part.utf8)
            if let known = memo[key] {
                ids += known
            } else {
                let tokens = literal.encode(text: part, addSpecialTokens: false)
                memo[key] = tokens
                ids += tokens
            }
        }
        return ids
    }

    func prepare(input: UserInput) throws -> LMInput {
        guard input.images.isEmpty, input.videos.isEmpty, input.tools?.isEmpty != false else {
            throw MLXServiceError.invalidModel("DeepSeek V4.1 currently supports text chat without tools")
        }
        if case .text(let raw) = input.prompt {
            return LMInput(tokens: MLXArray(tokenizer.encode(text: raw, addSpecialTokens: false)))
        }
        let messages = DefaultMessageGenerator().generate(from: input)
        let ids = try encode(messages, options: input.additionalContext ?? [:])
        return LMInput(tokens: MLXArray(ids))
    }

    private struct Turn {
        let role: String
        var text: String
        let reasoning: String
    }

    static func thinkingEnabled(_ options: [String: any Sendable]) -> Bool {
        // MLXModelService sets this flag for --no-think and guided JSON after
        // merging template defaults with request-specific aliases.
        if (options["enable_thinking"] as? Bool) == false { return false }
        if let mode = options["thinking_mode"] as? String { return mode == "thinking" }
        if let thinking = options["thinking"] as? Bool { return thinking }
        if let enabled = options["enable_thinking"] as? Bool { return enabled }
        let effort = options["reasoning_effort"] as? String
        return effort != "none" && effort != "off"
    }

    func encode(_ messages: [[String: any Sendable]], options: [String: any Sendable]) throws -> [Int] {
        let effort = options["reasoning_effort"] as? String
        let mode = options["thinking_mode"] as? String
        let thinking = Self.thinkingEnabled(options)
        let drop = options["drop_thinking"] as? Bool ?? true
        let budgets = ["none": 75, "off": 75, "minimal": 50, "low": 50, "medium": 75,
                       "high": 75, "xhigh": 75, "max": 100]
        guard mode == nil || mode == "thinking" || mode == "chat",
              let budget = options["reasoning_effort"] as? Int ?? budgets[effort ?? "high"],
              (1...100).contains(budget) else {
            throw MLXServiceError.invalidModel("Invalid DeepSeek V4.1 reasoning settings")
        }
        var turns: [Turn] = []
        for message in messages {
            guard let role = message["role"] as? String,
                  ["system", "user", "assistant"].contains(role),
                  message["tool_calls"] == nil,
                  let text = message["content"] as? String,
                  !text.contains("<｜deepseek_image｜>") else {
                throw MLXServiceError.invalidModel("Expected DeepSeek V4.1 text messages without media or tool calls")
            }
            if role == "user", turns.last?.role == "user" {
                turns[turns.count - 1].text += "\n\n" + text
            } else {
                turns.append(Turn(role: role, text: text, reasoning: message["reasoning_content"] as? String ?? ""))
            }
        }
        guard !turns.isEmpty else { throw MLXServiceError.invalidModel("Empty DeepSeek V4.1 conversation") }
        let lastUser = turns.lastIndex(where: { $0.role == "user" || $0.role == "system" }) ?? -1
        var ids = [Int]()
        var pending = ""
        func flush() {
            if !pending.isEmpty {
                ids += literalIDs(pending)
                pending = ""
            }
        }
        func marker(_ name: String) throws {
            flush()
            guard let id = tokenizer.convertTokenToId(name) else {
                throw MLXServiceError.loadFailed("Missing DeepSeek V4.1 marker \(name)")
            }
            ids.append(id)
        }

        try marker("<｜begin▁of▁sentence｜>")
        if thinking || turns.first?.role == "system" { try marker("<｜System｜>") }
        if thinking {
            pending += "Reasoning Effort: \(budget) (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        }
        for (i, turn) in turns.enumerated() {
            switch turn.role {
            case "system":
                if i > 0 { try marker("<｜System｜>") }
                pending += turn.text
            case "user":
                try marker("<｜User｜>")
                pending += turn.text
            default:
                if thinking && (!drop || i > lastUser) {
                    pending += turn.reasoning
                    try marker("</think>")
                }
                pending += turn.text
                try marker("<｜end▁of▁sentence｜>")
            }
            if (turn.role == "user" || (turn.role == "system" && i > 0)),
               i + 1 == turns.count || turns[i + 1].role == "assistant" {
                try marker("<｜Assistant｜>")
                try marker(thinking && (!drop || i >= lastUser) ? "<think>" : "</think>")
            }
        }
        flush()
        return ids
    }
}
