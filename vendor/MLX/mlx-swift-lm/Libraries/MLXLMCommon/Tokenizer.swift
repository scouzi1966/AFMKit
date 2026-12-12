// Copyright © 2024 Apple Inc.

import Foundation
import Hub
import Tokenizers

struct TokenizerError: Error {
    let message: String
}

public func loadTokenizer(configuration: ModelConfiguration, hub: HubApi) async throws -> Tokenizer
{
    let (tokenizerConfig, tokenizerData) = try await loadTokenizerConfig(
        configuration: configuration, hub: hub)

    return try PreTrainedTokenizer(
        tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData)
}

public func loadTokenizerConfig(configuration: ModelConfiguration, hub: HubApi) async throws -> (
    Config, Config
) {
    // Convert tiktoken.model → tokenizer.json if needed BEFORE creating
    // LanguageModelConfigurationFromHub, which eagerly checks for tokenizer.json
    let modelDir: URL
    switch configuration.id {
    case .id:
        modelDir = configuration.modelDirectory(hub: hub)
    case .directory(let directory):
        modelDir = directory
    }
    if let native = try qwen4TiktokenConfiguration(modelDir) { return native }
    convertTiktokenIfNeeded(modelDirectory: modelDir)

    // from AutoTokenizer.from() -- this lets us override parts of the configuration
    let config: LanguageModelConfigurationFromHub

    switch configuration.id {
    case .id(let id, let revision):
        do {
            // the load can fail (async when we try to use it)
            let loaded = LanguageModelConfigurationFromHub(
                modelName: configuration.tokenizerId ?? id, revision: revision, hubApi: hub)
            _ = try await loaded.tokenizerConfig
            config = loaded
        } catch {
            let nserror = error as NSError
            if nserror.domain == NSURLErrorDomain
                && nserror.code == NSURLErrorNotConnectedToInternet
            {
                // Internet connection appears to be offline -- fall back to loading from
                // the local directory
                config = LanguageModelConfigurationFromHub(
                    modelFolder: configuration.modelDirectory(hub: hub), hubApi: hub)
            } else {
                throw error
            }
        }
    case .directory(let directory):
        config = LanguageModelConfigurationFromHub(modelFolder: directory, hubApi: hub)
    }

    guard var tokenizerConfig = try await config.tokenizerConfig else {
        throw TokenizerError(message: "missing config")
    }
    let tokenizerData = try await config.tokenizerData

    tokenizerConfig = updateTokenizerConfig(tokenizerConfig)

    // If chat_template is missing from tokenizer_config.json, try loading from
    // chat_template.jinja file (newer HF convention used by Qwen3.5, etc.)
    // The file may already be in the model directory, or we may need to download it.
    if tokenizerConfig.chatTemplate == nil || tokenizerConfig.chatTemplate?.string() == nil {
        let jinjaURL = modelDir.appending(path: "chat_template.jinja")
        var jinjaContent: String? = nil

        // Try local file first
        if FileManager.default.fileExists(atPath: jinjaURL.path) {
            jinjaContent = try? String(contentsOf: jinjaURL, encoding: .utf8)
        }

        // If not found locally, try downloading from HF
        if jinjaContent == nil {
            var repoId: String? = nil
            switch configuration.id {
            case .id(let id, _):
                repoId = configuration.tokenizerId ?? id
            case .directory(let directory):
                // Infer repo ID from directory path (e.g. .../mlx-community/ModelName → mlx-community/ModelName)
                let parent = directory.deletingLastPathComponent().lastPathComponent
                let name = directory.lastPathComponent
                if !parent.isEmpty && parent != "/" {
                    repoId = "\(parent)/\(name)"
                }
            }
            if let repoId {
                let repo = Hub.Repo(id: repoId)
                if let downloaded = try? await hub.snapshot(
                    from: repo, matching: "chat_template.jinja")
                {
                    let downloadedJinja = downloaded.appending(path: "chat_template.jinja")
                    jinjaContent = try? String(contentsOf: downloadedJinja, encoding: .utf8)
                    // Also copy to model directory for future loads
                    if let content = jinjaContent {
                        try? content.write(to: jinjaURL, atomically: true, encoding: .utf8)
                    }
                }
            }
        }

        if let jinjaContent, !jinjaContent.isEmpty,
           var dictionary = tokenizerConfig.dictionary()
        {
            dictionary["chat_template"] = .init(jinjaContent)
            tokenizerConfig = Config(dictionary)
        }
    }

    return (tokenizerConfig, tokenizerData)
}

private func updateTokenizerConfig(_ tokenizerConfig: Config) -> Config {
    // Workaround: replacement tokenizers for unhandled values in swift-transformers
    if let tokenizerClass = tokenizerConfig.tokenizerClass?.string(),
        let replacement = replacementTokenizers[tokenizerClass]
    {
        if var dictionary = tokenizerConfig.dictionary() {
            dictionary["tokenizer_class"] = .init(replacement)
            return Config(dictionary)
        }
    }
    return tokenizerConfig
}

public class TokenizerReplacementRegistry: @unchecked Sendable {

    // Note: using NSLock as we have very small (just dictionary get/set)
    // critical sections and expect no contention. this allows the methods
    // to remain synchronous.
    private let lock = NSLock()

    /// overrides for TokenizerModel/knownTokenizers
    private var replacementTokenizers = [
        "InternLM2Tokenizer": "PreTrainedTokenizer",
        "Qwen2Tokenizer": "PreTrainedTokenizer",
        "Qwen3Tokenizer": "PreTrainedTokenizer",
        "Qwen4Tokenizer": "PreTrainedTokenizer",
        "CohereTokenizer": "PreTrainedTokenizer",
        "GPTNeoXTokenizer": "PreTrainedTokenizer",
        "TokenizersBackend": "PreTrainedTokenizer",
        "TikTokenTokenizer": "PreTrainedTokenizer",
    ]

    public subscript(key: String) -> String? {
        get {
            lock.withLock {
                replacementTokenizers[key]
            }
        }
        set {
            lock.withLock {
                replacementTokenizers[key] = newValue
            }
        }
    }
}

public let replacementTokenizers = TokenizerReplacementRegistry()

public protocol StreamingDetokenizer: IteratorProtocol<String> {

    mutating func append(token: Int)

}

public struct NaiveStreamingDetokenizer: StreamingDetokenizer {
    let tokenizer: Tokenizer

    /// Maximum tokens to keep in the decode window.
    /// BPE merges only affect adjacent tokens, so a small window gives
    /// correct results while keeping per-token decode cost O(1).
    private static let maxWindowSize = 16

    var segmentTokens = [Int]()
    var segment = ""

    public init(tokenizer: Tokenizer) {
        self.tokenizer = tokenizer
    }

    mutating public func append(token: Int) {
        segmentTokens.append(token)
    }

    mutating func startNewSegment() {
        let lastToken = segmentTokens.last
        segmentTokens.removeAll()
        if let lastToken {
            segmentTokens.append(lastToken)
            segment = tokenizer.decode(tokens: segmentTokens)
        } else {
            segment = ""
        }
    }

    public mutating func next() -> String? {
        let newSegment = tokenizer.decode(tokens: segmentTokens)
        let new = newSegment.suffix(newSegment.count - segment.count)

        // if the new segment ends with REPLACEMENT CHARACTER this means
        // that the token didn't produce a complete unicode character
        if new.last == "\u{fffd}" {
            return nil
        }

        if new.hasSuffix("\n") {
            startNewSegment()
        } else {
            self.segment = newSegment
            // Trim window to prevent O(n²) decode cost on long segments.
            // After decoding, we know the current full segment text. We can
            // drop old tokens and keep only a small window — the `segment`
            // field tracks the decoded text so the diff logic stays correct.
            if segmentTokens.count > Self.maxWindowSize {
                let keep = Self.maxWindowSize / 2
                let keptTokens = Array(segmentTokens.suffix(keep))
                let keptDecode = tokenizer.decode(tokens: keptTokens)
                segmentTokens = keptTokens
                segment = keptDecode
            }
        }

        return String(new)
    }

}

// MARK: - TikToken → tokenizer.json conversion

// Some Qwen4 exports ship only ranks, added tokens and a Python renderer.
// Build their BPE in memory so a read-only Hub snapshot also works. An explicit
// tokenizer or template supplied by the model always takes precedence.
private func qwen4TiktokenConfiguration(_ directory: URL) throws -> (Config, Config)? {
    let ranks = directory.appendingPathComponent("tiktoken.model")
    guard FileManager.default.fileExists(atPath: ranks.path),
          !FileManager.default.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path)
    else { return nil }
    let configURL = directory.appendingPathComponent("tokenizer_config.json")
    guard let data = try? Data(contentsOf: configURL),
          var config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          config["tokenizer_class"] as? String == "Qwen4Tokenizer",
          let pattern = config["pretokenize_regex"] as? String, !pattern.isEmpty
    else { return nil }
    let tokenizer = try tiktokenDictionary(
        tiktokenURL: ranks, configURL: configURL, splitPattern: pattern)
    if config["chat_template"] == nil {
        let templateURL = directory.appendingPathComponent("chat_template.jinja")
        config["chat_template"] = (try? String(contentsOf: templateURL, encoding: .utf8))
            ?? qwen4ChatTemplate
    }
    return (updateTokenizerConfig(Config(config as [NSString: Any])),
            Config(tokenizer as [NSString: Any]))
}

private let qwen4ChatTemplate = #"""
{%- set effort = reasoning_effort | default('high') -%}
{%- if enable_thinking is defined and not enable_thinking -%}{%- set effort = 'off' -%}{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ effort ~ '.<|im_end|>\n' -}}
{%- if tools -%}
    {{- '<|im_start|>system\n# Tools\n\n<tools>\n' -}}
    {%- for tool in tools -%}{{- tool | tojson -}}{{- '\n' -}}{%- endfor -%}
    {{- '</tools>\nUse <tool_call> with <function=name> and <parameter=name> tags for function calls.<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {{- '<|im_start|>' ~ message.role ~ '\n' -}}
    {%- if message.role == 'assistant' -%}
        {{- '<think>' ~ (message.reasoning_content | default('') | trim) ~ '</think>' -}}
    {%- endif -%}
    {%- if message.content is string -%}{{- message.content -}}
    {%- elif message.content is iterable -%}
        {%- for part in message.content -%}
            {%- if part.type == 'image' or part.type == 'image_url' -%}{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif part.type == 'video' -%}{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif part.type == 'text' -%}{{- part.text -}}{%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.tool_calls -%}
        {%- for entry in message.tool_calls -%}
            {{- '<tool_call>\n<function=' ~ entry.function.name ~ '>\n' -}}
            {%- for key, value in entry.function.arguments.items() -%}
                {{- '<parameter=' ~ key ~ '>\n' -}}
                {%- if value is string -%}{{- value -}}{%- else -%}{{- value | tojson -}}{%- endif -%}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
            {{- '</function>\n</tool_call>' -}}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.role == 'tool' -%}{{- '\n' -}}{%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}
"""#

/// Check if the model directory has tiktoken.model but no tokenizer.json,
/// and auto-convert if needed. This supports models like mlx-community/Kimi-K2.5-3bit
/// that ship with a TikTokenTokenizer instead of a standard HuggingFace tokenizer.
private func convertTiktokenIfNeeded(modelDirectory: URL) {
    let tokenizerJsonURL = modelDirectory.appending(path: "tokenizer.json")
    if FileManager.default.fileExists(atPath: tokenizerJsonURL.path) {
        return  // Already exists
    }

    let tiktokenModelURL = modelDirectory.appending(path: "tiktoken.model")
    guard FileManager.default.fileExists(atPath: tiktokenModelURL.path) else {
        return  // No tiktoken.model either
    }

    // Read tokenizer_config.json for special tokens
    let configURL = modelDirectory.appending(path: "tokenizer_config.json")

    do {
        let tokenizer = try tiktokenDictionary(tiktokenURL: tiktokenModelURL, configURL: configURL)
        let data = try JSONSerialization.data(withJSONObject: tokenizer, options: [.sortedKeys])
        try data.write(to: tokenizerJsonURL, options: .atomic)
    } catch {
        // Non-fatal: if conversion fails, the normal error path will handle it
        print("[MLXLMCommon] tiktoken conversion failed: \(error)")
    }
}

/// Convert a tiktoken.model file to HuggingFace tokenizer.json format.
///
/// tiktoken.model format: each line is "base64_encoded_token rank\n"
/// The output is a standard HuggingFace BPE tokenizer.json with byte-level encoding.
private func tiktokenDictionary(
    tiktokenURL: URL, configURL: URL, splitPattern: String? = nil
) throws -> [String: Any] {
    // 1. Read tiktoken.model: base64_token rank
    let content = try String(contentsOf: tiktokenURL, encoding: .utf8)
    let lines = content.split(whereSeparator: \.isNewline)

    struct TokenEntry {
        let bytes: [UInt8]
        let rank: Int
    }

    var entries: [TokenEntry] = []
    entries.reserveCapacity(lines.count)

    for line in lines {
        let parts = line.split(separator: " ")
        guard parts.count == 2,
            let data = Data(base64Encoded: String(parts[0])),
            let rank = Int(parts[1])
        else { continue }
        entries.append(TokenEntry(bytes: Array(data), rank: rank))
    }

    // Sort by rank (should already be sorted, but ensure)
    entries.sort { $0.rank < $1.rank }

    // 2. Build byte-to-unicode mapping (HuggingFace byte-level BPE standard)
    let byteToUnicode = buildByteToUnicode()

    func bytesToUnicodeStr(_ bytes: [UInt8]) -> String {
        String(bytes.map { byteToUnicode[Int($0)]! })
    }

    // 3. Build vocab dict: unicode_str → rank
    var vocabPairs: [(String, Int)] = []
    vocabPairs.reserveCapacity(entries.count)
    for entry in entries {
        vocabPairs.append((bytesToUnicodeStr(entry.bytes), entry.rank))
    }

    // 4. Reconstruct BPE merges from rank ordering
    // Single-byte tokens are the base vocabulary.
    // Multi-byte tokens are formed by merging two existing tokens.
    var existingTokens = Set<[UInt8]>()
    var merges: [(String, String)] = []
    merges.reserveCapacity(entries.count)

    for entry in entries {
        if entry.bytes.count == 1 {
            existingTokens.insert(entry.bytes)
            continue
        }

        // Qwen4 ranks the merged bytes, so every valid pair producing that
        // token must have its priority. Taking only the first split changes
        // even the role strings "user" and "assistant".
        for i in 1 ..< entry.bytes.count {
            let left = Array(entry.bytes[..<i])
            let right = Array(entry.bytes[i...])
            if existingTokens.contains(left) && existingTokens.contains(right) {
                merges.append((bytesToUnicodeStr(left), bytesToUnicodeStr(right)))
                if splitPattern == nil { break }
            }
        }
        existingTokens.insert(entry.bytes)
    }

    // 5. Read special tokens from tokenizer_config.json
    var addedTokensList: [[String: Any]] = []
    if FileManager.default.fileExists(atPath: configURL.path),
        let configData = try? Data(contentsOf: configURL),
        let config = try? JSONSerialization.jsonObject(with: configData) as? [String: Any],
        let addedTokens = config["added_tokens_decoder"] as? [String: [String: Any]]
    {
        let sorted = addedTokens.sorted { Int($0.key)! < Int($1.key)! }
        for (idStr, info) in sorted {
            guard let id = Int(idStr), let content = info["content"] as? String else { continue }
            addedTokensList.append([
                "id": id,
                "content": content,
                "single_word": info["single_word"] as? Bool ?? false,
                "lstrip": info["lstrip"] as? Bool ?? false,
                "rstrip": info["rstrip"] as? Bool ?? false,
                "normalized": info["normalized"] as? Bool ?? false,
                "special": info["special"] as? Bool ?? true,
            ])
        }
    }

    // 6. Build tokenizer.json
    let vocabDict = Dictionary(vocabPairs, uniquingKeysWith: min)
    guard !vocabDict.isEmpty, vocabDict.count == vocabPairs.count else {
        throw TokenizerError(message: "Malformed tiktoken vocabulary")
    }
    let mergeStrings = merges.map { "\($0.0) \($0.1)" }

    var tokenizerJson: [String: Any] = [
        "version": "1.0",
        "added_tokens": addedTokensList,
        "pre_tokenizer": [
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true,
        ] as [String: Any],
        "decoder": [
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true,
        ] as [String: Any],
        "model": [
            "type": "BPE",
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocabDict,
            "merges": mergeStrings,
        ] as [String: Any],
    ]

    if let splitPattern {
        tokenizerJson["pre_tokenizer"] = [
            "type": "Sequence",
            "pretokenizers": [
                ["type": "Split", "pattern": ["Regex": splitPattern],
                 "behavior": "Isolated", "invert": false] as [String: Any],
                ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false],
            ],
        ] as [String: Any]
    }
    return tokenizerJson
}

/// Build the byte-to-unicode mapping used by HuggingFace byte-level BPE.
/// Maps each byte (0-255) to a unicode character, keeping printable ASCII as-is
/// and mapping control/special bytes to characters above U+0100.
private func buildByteToUnicode() -> [Int: Character] {
    // Printable byte ranges that map to themselves
    var bs: [Int] = []
    bs += Array(Int(UInt8(ascii: "!"))...Int(UInt8(ascii: "~")))  // 33-126
    bs += Array(0xA1...0xAC)  // ¡-¬
    bs += Array(0xAE...0xFF)  // ®-ÿ

    var cs = bs
    var n = 0
    for b in 0..<256 {
        if !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
    }

    var result: [Int: Character] = [:]
    for (b, c) in zip(bs, cs) {
        result[b] = Character(UnicodeScalar(c)!)
    }
    return result
}
