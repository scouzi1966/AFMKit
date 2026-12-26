import Foundation
import CryptoKit
import Darwin
import AFMKitCore
import AFMKitHubDownloads
import AFMOpenAICompat
import CoreImage
import os
import MLX
import MLXLLM
import MLXVLM
// @preconcurrency: MLXLMCommon predates Swift 6 concurrency. Its value types
// (LMInput, ModelContext, UserInput, GenerateParameters) aren't Sendable-audited;
// this downgrades cross-boundary Sendable diagnostics for them to warnings without
// changing runtime behavior. Access is already serialized via ModelContainer.
@preconcurrency import MLXLMCommon
import Tokenizers
import Hub
import HuggingFace

/// Muse uses byte-level BPE. A token can end mid-scalar, so keep those
/// bytes until the next token or flush them with the tokenizer's normal
/// replacement at end of stream. Never diff by Swift grapheme count.
struct MuseStreamDecoder {
    let decode: ([Int]) -> String
    private var pending: [Int] = []

    init(decode: @escaping ([Int]) -> String) { self.decode = decode }

    mutating func append(_ token: Int) -> String {
        pending.append(token)
        let text = decode(pending)
        if text.utf8.isEmpty || text.unicodeScalars.last == "\u{FFFD}" { return "" }
        pending.removeAll(keepingCapacity: true)
        return text
    }

    mutating func finish() -> String {
        guard !pending.isEmpty else { return "" }
        defer { pending.removeAll() }
        return decode(pending)
    }
}

private enum AFMMLXPreflightedMediaContext {
    @TaskLocal static var request: AFMMLXResolvedMediaRequest?
}

enum AFMMLXPromptContext {
    @TaskLocal static var rawPrompt: String?
}

private extension Dictionary where Key == String, Value == AnyCodable {
    var afmIncludeSchemaInPrompt: Bool? {
        guard case .bool(let value)? = self["afm_include_schema_in_prompt"]?.value else {
            return nil
        }
        return value
    }
}

/// Immutable request-scoped handle that keeps an MTP generator paired with
/// the model identity and container it was created for. MLX model objects are
/// not Sendable-audited, but use remains serialized by that ModelContainer.
private enum MTPGeneratorRuntime: @unchecked Sendable {
    case llm(Qwen3_5MoEMTPGenerator)
    case vlm(MTPGenerator)
    case qwenNext(Qwen4ExpMTPGenerator)
    case muse(MuseGlimmerDraftGenerator)
    case glm(GLM5NextMTPGenerator)
    case deepseek(DeepseekV4DSparkGenerator)

    var supportsSampling: Bool {
        if case .qwenNext = self { return true }
        return false
    }

    func generate(
        promptIds: [Int],
        maxTokens: Int,
        eosIds: Set<Int>,
        parameters: GenerateParameters? = nil,
        onPrepared: (() -> Void)? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) -> [Int] {
        switch self {
        case .llm(let generator):
            generator.generate(
                promptIds: promptIds,
                maxTokens: maxTokens,
                eosIds: eosIds,
                onToken: onToken
            )
        case .vlm(let generator):
            generator.generate(
                promptIds: promptIds,
                maxTokens: maxTokens,
                eosIds: eosIds,
                onToken: onToken
            )
        case .muse(let generator):
            generator.generate(promptIds: promptIds, maxTokens: maxTokens, eosIds: eosIds,
                               prefillStepSize: parameters?.prefillStepSize, onPrepared: onPrepared, onToken: onToken)
        case .qwenNext(let generator):
            generator.generate(
                promptIds: promptIds,
                maxTokens: maxTokens,
                eosIds: eosIds,
                temperature: parameters?.temperature ?? 0,
                topP: parameters?.topP ?? 1,
                seed: parameters?.seed,
                prefillStepSize: parameters?.prefillStepSize,
                onToken: onToken
            )
        case .glm(let generator):
            generator.generate(
                promptIds: promptIds,
                maxTokens: maxTokens,
                eosIds: eosIds,
                onToken: onToken
            )
        case .deepseek(let generator):
            generator.generate(
                promptIds: promptIds,
                maxTokens: maxTokens,
                eosIds: eosIds,
                onToken: onToken
            )
        }
    }
}

private final class MTPGeneratorBinding: @unchecked Sendable {
    let modelID: String
    let generator: MTPGeneratorRuntime

    init(modelID: String, generator: MTPGeneratorRuntime) {
        self.modelID = modelID
        self.generator = generator
    }
}

/// Process-global holder for the active EAGLE3 speculative drafter (Gemma4 dense verifier).
///
/// Holds the loaded drafter (immutable weights); a fresh `Gemma4Eagle3Generator` is created per
/// request (its KV cache + seed state are per-sequence). Accessed only inside
/// `ModelContainer.perform` (serialized). Cleared on model unload.
final class Eagle3Runtime: @unchecked Sendable {
    static let shared = Eagle3Runtime()
    private var drafter: Gemma4Eagle3Drafter?
    private let lock = NSLock()

    func install(drafter: Gemma4Eagle3Drafter) { lock.withLock { self.drafter = drafter } }
    func clear() { lock.withLock { drafter = nil } }
    var active: Gemma4Eagle3Drafter? { lock.withLock { drafter } }
}

/// Resolved log probability entry with token strings (ready for API response).
public struct ResolvedLogprob: Sendable {
    public let token: String
    public let tokenId: Int
    public let logprob: Float
    public let topTokens: [(token: String, tokenId: Int, logprob: Float)]

    public init(
        token: String,
        tokenId: Int,
        logprob: Float,
        topTokens: [(token: String, tokenId: Int, logprob: Float)]
    ) {
        self.token = token
        self.tokenId = tokenId
        self.logprob = logprob
        self.topTokens = topTokens
    }
}

/// A chunk of streaming output, optionally carrying per-token log probabilities or tool calls.
public struct StreamChunk: Sendable {
    public let text: String
    public let logprobs: [ResolvedLogprob]?
    public let toolCalls: [ResponseToolCall]?
    public let toolCallDeltas: [StreamDeltaToolCall]?
    public let promptTokens: Int?
    public let completionTokens: Int?
    public let cachedTokens: Int?
    public let promptTime: Double?
    public let generateTime: Double?
    public let stoppedBySequence: Bool?
    let generatedTokenCountOverride: Int?

    public init(text: String, logprobs: [ResolvedLogprob]? = nil, toolCalls: [ResponseToolCall]? = nil, toolCallDeltas: [StreamDeltaToolCall]? = nil, promptTokens: Int? = nil, completionTokens: Int? = nil, cachedTokens: Int? = nil, promptTime: Double? = nil, generateTime: Double? = nil, stoppedBySequence: Bool? = nil) {
        self.text = text
        self.logprobs = logprobs
        self.toolCalls = toolCalls
        self.toolCallDeltas = toolCallDeltas
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedTokens = cachedTokens
        self.promptTime = promptTime
        self.generateTime = generateTime
        self.stoppedBySequence = stoppedBySequence
        self.generatedTokenCountOverride = nil
    }

    init(syntheticText text: String) {
        self.text = text
        self.logprobs = nil
        self.toolCalls = nil
        self.toolCallDeltas = nil
        self.promptTokens = nil
        self.completionTokens = nil
        self.cachedTokens = nil
        self.promptTime = nil
        self.generateTime = nil
        self.stoppedBySequence = nil
        self.generatedTokenCountOverride = 0
    }

    init(copying chunk: StreamChunk, generatedTokenCount: Int) {
        self.text = chunk.text
        self.logprobs = chunk.logprobs
        self.toolCalls = chunk.toolCalls
        self.toolCallDeltas = chunk.toolCallDeltas
        self.promptTokens = chunk.promptTokens
        self.completionTokens = chunk.completionTokens
        self.cachedTokens = chunk.cachedTokens
        self.promptTime = chunk.promptTime
        self.generateTime = chunk.generateTime
        self.stoppedBySequence = chunk.stoppedBySequence
        self.generatedTokenCountOverride = generatedTokenCount
    }
}

/// Buffers enough trailing text to recognize stop sequences split across
/// tokenizer chunks without leaking the matched sequence downstream.
struct MLXStreamingStopBuffer: Sendable {
    private let stopSequences: [String]
    private let maximumStopLength: Int
    private var pending = ""
    private(set) var stopped = false

    init(stopSequences: [String]) {
        self.stopSequences = Array(Set(stopSequences.filter { !$0.isEmpty }))
        self.maximumStopLength = self.stopSequences.map(\.count).max() ?? 0
    }

    mutating func consume(_ text: String) -> (text: String?, stopped: Bool) {
        guard !stopped else { return (nil, true) }
        pending += text

        let firstMatch = stopSequences.compactMap { pending.range(of: $0) }.min {
            $0.lowerBound < $1.lowerBound
        }
        if let firstMatch {
            let visible = String(pending[..<firstMatch.lowerBound])
            pending.removeAll(keepingCapacity: false)
            stopped = true
            return (visible, true)
        }

        guard maximumStopLength > 0, pending.count > maximumStopLength else {
            return (nil, false)
        }
        let flushEnd = pending.index(pending.endIndex, offsetBy: -maximumStopLength)
        let visible = String(pending[..<flushEnd])
        pending = String(pending[flushEnd...])
        return (visible.isEmpty ? nil : visible, false)
    }

    mutating func finish() -> String {
        defer { pending.removeAll(keepingCapacity: false) }
        return stopped ? "" : pending
    }
}

public enum MLXLoadStage: String {
    case checkingCache = "checking cache"
    case downloading = "downloading"
    case resuming = "resuming download"
    case loadingModel = "loading model"
    case ready = "ready"
}

public enum MLXServiceError: Error, LocalizedError {
    case invalidModel(String)
    case modelNotFoundInCache(String)
    case downloadFailed(String)
    case loadFailed(String)
    case noModelLoaded
    case noMetalDevice
    case serviceShuttingDown
    case serverBusy(Int)
    case invalidMediaInput(String)
    case unsupportedMediaInput(model: String, kind: String)
    case visionAssetsUnavailable(model: String, missing: [String])

    public var errorDescription: String? {
        switch self {
        case .invalidModel(let value):
            return "Invalid model identifier: \(value)"
        case .modelNotFoundInCache(let value):
            return "Model not found in cache: \(value)"
        case .downloadFailed(let value):
            return "Failed to download model: \(value)"
        case .loadFailed(let value):
            return "Failed to load model: \(value)"
        case .noModelLoaded:
            return "No MLX model loaded"
        case .noMetalDevice:
            return "No Metal device is available to MLX in this process."
        case .serviceShuttingDown:
            return "MLX service is shutting down"
        case .serverBusy(let max):
            return "Server at capacity (\(max) concurrent requests). Please retry shortly."
        case .invalidMediaInput(let reason):
            return reason
        case .unsupportedMediaInput(let model, let kind):
            return "\(Self.diagnosticModelLabel(model)): \(kind) input is not supported by the loaded MLX model"
        case .visionAssetsUnavailable(let model, let missing):
            let categories = missing.isEmpty ? "unknown" : missing.joined(separator: ", ")
            return "\(Self.diagnosticModelLabel(model)): vision assets are unavailable (missing: \(categories))"
        }
    }

    private static func diagnosticModelLabel(_ model: String) -> String {
        guard model.hasPrefix("/") else { return model }
        return URL(fileURLWithPath: model).lastPathComponent
    }
}

private let debugLogging = ProcessInfo.processInfo.environment["AFM_DEBUG"].map { $0 == "1" } ?? false
private let clearGPUCachePerRequest = ProcessInfo.processInfo.environment["AFM_CLEAR_GPU_CACHE"].map { $0 == "1" } ?? false

func afmDSparkEnabled(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
    guard let rawValue = environment["AFM_DSPARK"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() else {
        return false
    }
    return ["1", "true", "on", "yes"].contains(rawValue)
}

private let _tsFormatter: DateFormatter = {
    let f = DateFormatter()
    f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
    f.locale = Locale(identifier: "en_US_POSIX")
    return f
}()
private func ts() -> String { _tsFormatter.string(from: Date()) }
private let vvCyan = "\u{1B}[38;5;87m"
private let vvReset = "\u{1B}[0m"
/// Module-level trace flag, set by MLXModelService.trace when the service is configured.
/// Used by static parsing/conversion methods that can't access instance properties.
nonisolated(unsafe) private var traceLogging = false
/// Module-level grammar constraint flag — enables cross-parameter dedup in the XML parser.
nonisolated(unsafe) private var grammarConstraintsActive = false

/// Carries values out of the serialized `container.perform` generation closure.
///
/// Swift 6 forbids a `@Sendable` closure from capturing-and-mutating local `var`s.
/// The generation closure runs under the model's serial-access lock and is fully
/// awaited before any of these fields are read, so there is no real concurrency —
/// `@unchecked Sendable` documents that the synchronization is provided externally
/// by `ModelContainer.perform`. This preserves the prior single-sequence behavior
/// exactly while moving the mutable storage into a reference the closure can capture.
private final class NonStreamingScratch: @unchecked Sendable {
    /// Non-Sendable model input, handed to the closure through this box.
    var userInput: UserInput!
    var collectedLogprobs = [TokenLogprobData]()
    var resolvedLogprobs: [ResolvedLogprob]? = nil
    var collectedToolCalls = [ToolCall]()
    var completionInfo: GenerateCompletionInfo? = nil
    var cachedTokenCount = 0
    var stoppedBySequence = false
    var cacheOutcome = "disabled"
    var cacheLookupTime: Double? = nil
    var cacheRestoreTime: Double? = nil
    var cacheTrimTime: Double? = nil
    var cacheTruncateTime: Double? = nil
    var cacheInputTokenCount = 0
    var saveTrimTime: Double? = nil
    var saveTruncateTime: Double? = nil
    var saveInsertTime: Double? = nil
}

/// Streaming counterpart of `NonStreamingScratch`. Holds the non-Sendable model
/// input and the post-generation metric counters that the nested, serialized
/// `container.perform` closure fills in. Same justification for `@unchecked
/// Sendable`: the closure runs under the model lock and is awaited before these
/// fields are read by the metrics observation below it.
private final class StreamingScratch: @unchecked Sendable {
    var userInput: UserInput!
    var streamStatPromptTokens = 0
    var streamStatCompletionTokens = 0
    var streamStatPromptTime = 0.0
    var streamStatGenerateTime = 0.0
    var streamStatStoppedBySequence = false
}

public final class MLXModelService:
    AFMInferenceTelemetryConnecting,
    @unchecked Sendable
{
    /// Shared fallback for MLX callers that omit a per-request output limit.
    public static let defaultMaximumResponseTokens = 8_192
    private struct ConstrainedDecodingSetup {
        let processor: GrammarLogitProcessor
        let mode: String
        let matcherHandle: GrammarMatcherHandle?
    }

    private static let registerModelFactoriesOnce: Void = {
        ModelFactoryRegistry.shared.addTrampoline { LLMModelFactory.shared }
        ModelFactoryRegistry.shared.addTrampoline { VLMModelFactory.shared }
    }()

    private let resolver: MLXCacheResolver
    let telemetryObserver: any AFMInferenceTelemetryObserving
    private let admissionTelemetry: MLXAdmissionTelemetry
    private let registry = MLXModelRegistry()
    private let visionAssetValidator = AFMMLXVisionAssetValidator()
    private let stateLock = NSLock()
    private var currentModelID: String?
    private var currentModelArchitecture: AFMMLXModelArchitecturePreflight?
    private var currentVisionQualification: AFMMLXVisionAssetQualification?
    private var currentModelFactory: AFMMLXModelFactoryKind?
    private var currentRuntimeDescriptor: AFMModelDescriptor?
    private var currentContainer: ModelContainer?
    /// Bound to `currentContainer` and replaced atomically with it. Requests
    /// capture both under `stateLock`, so a concurrent model switch cannot pair
    /// one model's container with another model's MTP generator.
    private var currentMTPBinding: MTPGeneratorBinding?
    private var activeOperations: Int = 0
    private var isShuttingDown = false
    /// Blocks new admissions while a different model/container is being
    /// loaded. Model replacement is deliberately fail-closed when work for
    /// the prior model is still active.
    private var modelSwitchInProgress = false
    private var gpuInitialized = false
    var hasInitializedGPU: Bool { withStateLock { gpuInitialized } }
    private var radixCache: RadixTreeCache?
    private var currentToolCallFormat: ToolCallFormat?
    private(set) var prefillStepSizeIsExplicit = false
    public var prefillStepSize: Int = AFMMLXPrefillPolicy.defaultStepSize {
        didSet { prefillStepSizeIsExplicit = true }
    }
    public var toolCallParser: String?
    public var fixToolArgs: Bool = false
    public var forceVLM: Bool = false
    public var kvBits: Int?
    public var kernelEngine: AFMMLXKernelEngine = .native
    public var qwenNGramResidency: AFMMLXQwenNGramResidency = .mapped
    public var kvEvictionPolicy: String = "none"  // "none" or "streaming"
    public var enablePrefixCaching: Bool = false
    var qwenNGramMmapCompatibilityValue: Bool = false
    /// Retained for source compatibility. Qwen Next checkpoints now load their
    /// declared n-gram sidecar automatically, so this value has no runtime effect.
    @available(*, deprecated, message: "Qwen Next n-gram sidecars are loaded automatically")
    public var qwenNGramMmapEnabled: Bool {
        get { qwenNGramMmapCompatibilityValue }
        set { qwenNGramMmapCompatibilityValue = newValue }
    }
    /// MTP self-speculative decoding (--mtp). Qwen 3.8 heads are cached as
    /// separate model repositories so their weights never enter the base loader.
    public var mtpEnabled: Bool = false
    public var mtpDepth: Int = 3
    public var mtpModelID: String?

    private var resolvedPrefillStepSize: Int {
        AFMMLXPrefillPolicy.resolve(
            configuredStepSize: prefillStepSize,
            isExplicit: prefillStepSizeIsExplicit,
            canonicalModelType: withStateLock {
                currentModelArchitecture?.canonicalModelType
            })
    }
    /// EAGLE3 speculative decoding (--eagle3 <drafter-path>). Activates only when the loaded model
    /// is a dense Gemma4 verifier and a drafter loads from the given path; otherwise falls back to AR.
    public var eagle3DrafterPath: String?
    /// Server-level default JSON schema from `--guided-json` CLI flag.
    /// Applied to requests that don't specify their own response_format. (#97)
    public var defaultGuidedJsonSchema: ResponseFormat?

    /// Resolve the effective response format for an incoming request.
    /// Per-request `response_format` takes precedence over the server-level
    /// `--guided-json` default. (#97)
    public func effectiveResponseFormat(requestFormat: ResponseFormat?) -> ResponseFormat? {
        OpenAIResponseFormatPolicy.effectiveResponseFormat(
            requestFormat: requestFormat,
            serverDefault: defaultGuidedJsonSchema
        )
    }

    public var enableGrammarConstraints: Bool = false { didSet { grammarConstraintsActive = enableGrammarConstraints } }

    public func reasoningRequestValidationError(chatTemplateKwargs: [String: AnyCodable]?) -> String? {
        // Avoid even the state-lock acquisition on ordinary requests.
        guard let effort = Self.explicitReasoningOff(chatTemplateKwargs) else { return nil }
        return Self.reasoningRequestValidationError(
            effort: effort, canonicalModelType: withStateLock { currentModelArchitecture?.canonicalModelType })
    }

    static func explicitReasoningOff(_ kwargs: [String: AnyCodable]?) -> String? {
        guard case .string(let raw)? = kwargs?["reasoning_effort"]?.value else { return nil }
        let effort = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["none", "off"].contains(effort) ? effort : nil
    }

    static func reasoningRequestValidationError(effort: String?, canonicalModelType: String?) -> String? {
        guard canonicalModelType == "glm5_next" || canonicalModelType == "glm5_next_text",
              let effort,
              ["none", "off"].contains(effort.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        else { return nil }
        return "This GLM checkpoint cannot disable reasoning. reasoning_effort accepts low, high, or max; use low to reduce reasoning."
    }
    public var trace: Bool = false { didSet { traceLogging = trace } }
    public var supportsStrictToolGrammar: Bool {
        if let parser = resolvedToolCallParser(logBypass: false) {
            switch parser {
            case "afm_adaptive_xml", "qwen3_xml":
                return true
            default:
                return false
            }
        }

        guard let format = withStateLock({ currentToolCallFormat }) else {
            return false
        }
        switch format {
        case .xmlFunction:
            return true
        default:
            return false
        }
    }

    private static let gemma4WrappedToolCallRegex = try! NSRegularExpression(
        pattern: #"<\|tool_call>\s*(.*?)\s*<tool_call\|>"#,
        options: [.dotMatchesLineSeparators]
    )
    private static let gemma4AdaptiveXMLBypassLog = "Ignoring afm_adaptive_xml for Gemma 4; using native Gemma 4 tool-calling path"

    private static func shouldBypassAdaptiveXMLParser(
        parser: String?,
        format: ToolCallFormat?
    ) -> Bool {
        parser == "afm_adaptive_xml" && format == .gemma4
    }

    private func shouldBypassAdaptiveXMLParserForCurrentModel() -> Bool {
        Self.shouldBypassAdaptiveXMLParser(
            parser: toolCallParser,
            format: withStateLock({ currentToolCallFormat })
        )
    }

    static func effectiveToolCallParser(
        configuredParser: String?,
        detectedFormat: ToolCallFormat?
    ) -> String? {
        if isToolCallParserDisabled(configuredParser) {
            return nil
        }
        if shouldBypassAdaptiveXMLParser(parser: configuredParser, format: detectedFormat) {
            return nil
        }
        if let configuredParser {
            return configuredParser
        }
        switch detectedFormat {
        case .xmlFunction:
            // Qwen's model-owned template already emits this native format. Keep
            // repair/fuzzy behavior behind the explicit compatibility parser.
            return "qwen3_xml"
        default:
            return nil
        }
    }

    public func resolvedToolCallParser(logBypass: Bool = false) -> String? {
        let format = withStateLock({ currentToolCallFormat })
        let parser = Self.effectiveToolCallParser(
            configuredParser: toolCallParser,
            detectedFormat: format
        )
        if parser == nil, Self.shouldBypassAdaptiveXMLParser(parser: toolCallParser, format: format), logBypass {
            print("[\(ts())] [ToolCallParser] \(Self.gemma4AdaptiveXMLBypassLog)")
        }
        return parser
    }

    /// Producer-side early stop after a structured tool call. Stopping while
    /// parallel tool calls are allowed (default) would truncate multi-call
    /// turns, so only stop when the request explicitly disabled them.
    static func shouldStopSerialGenerationAfterStructuredToolCall(
        hasTools: Bool,
        parallelToolCalls: Bool?
    ) -> Bool {
        hasTools && parallelToolCalls == false
    }

    static func effectiveChatTemplateToolCallParser(
        configuredParser: String?,
        detectedFormat: ToolCallFormat?
    ) -> String? {
        if isToolCallParserDisabled(configuredParser) {
            return nil
        }
        if shouldBypassAdaptiveXMLParser(parser: configuredParser, format: detectedFormat) {
            return nil
        }
        if let configuredParser {
            return configuredParser
        }
        switch detectedFormat {
        case .xmlFunction:
            return "qwen3_xml"
        default:
            return nil
        }
    }

    public static func isToolCallParserDisabled(_ parser: String?) -> Bool {
        AFMMLXToolCallPolicy.isToolCallParserDisabled(parser)
    }

    /// `MLXLMCommon.generateTask` treats a nil format as JSON tool parsing.
    /// Explicit raw mode must therefore select its passthrough parser instead
    /// of clearing the inferred format to nil.
    static func generationToolCallFormat(
        configuredParser: String?,
        detectedFormat: ToolCallFormat?
    ) -> ToolCallFormat? {
        isToolCallParserDisabled(configuredParser) ? ToolCallFormat.none : detectedFormat
    }

    /// Raw completions return the generated text verbatim, including tool
    /// markup. Override a value copy: concurrent chat requests must retain the
    /// loaded model's parser, and nil would select the default JSON parser.
    static func generationConfiguration(
        _ configuration: ModelConfiguration,
        rawPrompt: String?,
        hasTools: Bool = true
    ) -> ModelConfiguration {
        guard rawPrompt != nil || !hasTools else { return configuration }
        var rawConfiguration = configuration
        rawConfiguration.toolCallFormat = ToolCallFormat.none
        return rawConfiguration
    }

    static func requiresSerialGeneration(canonicalModelType: String) -> Bool {
        switch canonicalModelType {
        case "cohere2_moe", "muse_glimmer", "deepseek_v41":
            return true
        default:
            return false
        }
    }

    /// Raw mode (`--tool-call-parser none`): every extraction path — streaming
    /// runtime, scheduler runtime, and post-generation fallback — must be gated
    /// on this so tool markup reaches the client as plain content.
    var toolCallParserDisabled: Bool {
        Self.isToolCallParserDisabled(toolCallParser)
    }

    // Affected Qwen2.5 tokenizers literally teach the model to output
    // {{"name": ..., "arguments": ...}}. The extra braces are not valid JSON.
    static func needsHermesTemplate(modelType: String?, template: String?) -> Bool {
        guard modelType == "qwen2", let template else { return false }
        let example = template.replacingOccurrences(of: "\\\"", with: "\"")
        return example.contains(#"{{"name": <function-name>, "arguments": <args-json-object>}}"#)
    }

    func resolvedChatTemplateToolCallParser(logBypass: Bool = false) -> String? {
        let (format, modelType) = withStateLock { (currentToolCallFormat, currentModelArchitecture?.canonicalModelType) }
        if toolCallParser == nil, Self.needsHermesTemplate(
            modelType: modelType, template: nativeTemplates?.selected(override: nil, hasTools: true)
        ) {
            return "hermes"
        }
        let parser = Self.effectiveChatTemplateToolCallParser(
            configuredParser: toolCallParser,
            detectedFormat: format
        )
        if parser == nil, Self.shouldBypassAdaptiveXMLParser(parser: toolCallParser, format: format), logBypass {
            print("[\(ts())] [ToolCallParser] \(Self.gemma4AdaptiveXMLBypassLog)")
        }
        return parser
    }

    private func nativeToolCallRuntimeConfiguration(
        tools: [RequestTool]
    ) -> BatchScheduler.ToolCallRuntimeConfiguration {
        let architecture = withStateLock {
            currentModelArchitecture?.canonicalModelType
        }
        if architecture == "deepseek_v4" {
            return .init(
                startTag: "<｜DSML｜tool_calls>",
                endTag: "</｜DSML｜tool_calls>",
                parser: "deepseek_dsml",
                tools: tools,
                repairToolArguments: fixToolArgs
            )
        }

        let format = withStateLock({ currentToolCallFormat })
        if let format {
            switch format {
            case .glm4:
                return .init(
                    startTag: "<tool_call>", endTag: "</tool_call>",
                    parser: resolvedToolCallParser(logBypass: false) ?? "glm4",
                    tools: tools, repairToolArguments: fixToolArgs)
            case .xmlFunction:
                return .init(
                    startTag: "<tool_call>",
                    endTag: "</tool_call>",
                    parser: resolvedToolCallParser(logBypass: false),
                    tools: tools,
                    repairToolArguments: fixToolArgs
                )
            default:
                let parser = format.createParser()
                return .init(
                    startTag: parser.startTag ?? "<tool_call>",
                    endTag: parser.endTag ?? "</tool_call>",
                    parser: resolvedToolCallParser(logBypass: false),
                    tools: tools,
                    repairToolArguments: fixToolArgs
                )
            }
        }

        return .init(
            startTag: "<tool_call>",
            endTag: "</tool_call>",
            parser: resolvedToolCallParser(logBypass: false),
            tools: tools,
            repairToolArguments: fixToolArgs
        )
    }

    /// Path to write a Metal GPU trace (.gputrace) — captures the first request only, then resets to nil.
    /// Auto-limits max tokens to 5 to keep trace size manageable.
    public var gpuCapturePath: String?
    /// Duration in seconds for xctrace Metal System Trace recording. nil = disabled.
    public var gpuTraceDuration: Int?
    /// Print per-request GPU profiling stats (device info, memory snapshots, bandwidth estimates).
    public var gpuProfile: Bool = false
    /// Also sample DRAM bandwidth via mactop (adds ~5s). Requires `brew install mactop`.
    public var gpuProfileBandwidth: Bool = false
    public var defaultChatTemplateKwargs: [String: Any]?
    public var forceDisableThinking: Bool = false
    public var cacheProfilePath: String?
    /// Detected think start/end tags from the tokenizer vocabulary (e.g., "<think>"/"</think>").
    /// Set after model load. nil if the model doesn't have think tokens.
    public private(set) var thinkStartTag: String?
    public private(set) var thinkEndTag: String?
    /// True when the loaded model uses OpenAI Harmony channel tokens
    /// (`<|channel|>analysis|message|>...<|end|>`) instead of `<think>` tags.
    /// Detected from `model_type == "gpt_oss"` in config.json. (#121)
    public private(set) var harmonyChannels: Bool = false
    /// Response-template channel dialect used by the generated text. Some models
    /// use non-Harmony channels such as Muse's `to=self<|message|>` reasoning
    /// and `to=user<|message|>` visible content.
    public private(set) var responseChannelFormat: AFMMLXResponseChannelFormat = .none
    /// Built-in chat template applied as an override when the model's own
    /// chat_template.jinja cannot be parsed by swift-jinja (e.g. Cohere's
    /// cohere2_moe template uses block-`set`/`namespace`/macros). nil = use the
    /// model's own template. Set at load time from model_type.
    private(set) var builtinChatTemplate: String? = nil
    /// Native chat template patched only to preserve Python/HF `tojson` spacing for tools.
    /// nil = use the model's own template unchanged.
    private(set) var nativeToolJSONChatTemplate: String? = nil
    /// Effective native history template, refreshed on every model load. Cached
    /// here so template-aware defaults require no per-request filesystem access.
    private var nativeTemplates: MLXHistoryTemplatePolicy.NativeTemplates?
    /// Extra stop strings implied by the model's format that aren't its EOS — e.g. Cohere
    /// cohere2_moe ends each answer with the special token `<|END_TEXT|>` (then EOS), which
    /// otherwise leaks into the decoded output. Merged into the request stop list. Set at load.
    private(set) var implicitStopSequences: [String] = []
    /// Structural special tokens the model emits around its answer that are neither think
    /// tags nor stop sequences — e.g. Cohere cohere2_moe wraps the answer in
    /// `<|START_TEXT|>…<|END_TEXT|>` after the thinking block. Stripped from content and
    /// reasoning whenever think extraction is active (left intact in raw-output mode).
    private(set) var structuralStripTags: [String] = []
    /// Force serial generation (no BatchScheduler) for model architectures whose batched
    /// attention path is not yet validated — e.g. cohere2_moe (mixed sliding/full attention
    /// with NoPE on full layers) produces garbled output under batching. Requests still run
    /// concurrently from the client's view but are serialized through `container.perform`.
    private(set) var forceSerialGeneration = false
    private var xgrammarService: XGrammarService?
    /// Concurrent generation scheduler (nil = serial mode via container.perform).
    private var scheduler: BatchScheduler? {
        didSet {
            // All installations/detachments hold stateLock. The bridge reads
            // counters directly, never re-enters this service from a callback.
            if let scheduler {
                scheduler.connectAdmissionTelemetry(admissionTelemetry)
                admissionTelemetry.installBatchReader { [weak scheduler] in
                    guard let scheduler else { return (0, 0) }
                    let pending = scheduler.pendingSlotCount
                    return (max(0, scheduler.activeSlotCount - pending), pending)
                }
            } else {
                admissionTelemetry.installBatchReader(nil)
            }
        }
    }
    /// Exact GLM speculative replay entries; unlike `radixCache`, these include
    /// prompt hidden states required to reseed the embedded NextN head.
    private var glmMTPPromptReplayCache: GLM5NextMTPPromptReplayCache?
    /// Serial Qwen MTP needs complete target, head and recurrent state; AR radix
    /// entries cannot be substituted for a speculative prompt boundary.
    private var qwenSerialMTPPromptReplayCache: ExactPromptReplayCache<Qwen4ExpMTPPromptState>?
    /// Model identity captured by `scheduler`. Kept separately from
    /// `currentModelID` so a stale scheduler can never serve a newly published
    /// container after a model switch.
    private var schedulerModelID: String?
    /// Maximum concurrent generations (0 = serial mode, 2+ = batch mode).
    public var maxConcurrent: Int = 0

    /// Whether the server was started with --concurrent (persistent batch mode).
    private var startedInBatchMode = false

    /// Number of in-flight batch operations (for auto-teardown).
    private let _activeBatchCount = OSAllocatedUnfairLock(initialState: 0)
    private struct SerialAdmissionState {
        var running = 0
        var drainWaiters: [UUID: CheckedContinuation<Void, Never>] = [:]
    }
    private let _serialAdmissionState = OSAllocatedUnfairLock(
        initialState: SerialAdmissionState()
    )
    private let _serialAdmissionWaiting = OSAllocatedUnfairLock(initialState: 0)

    /// Whether a promotion is currently in progress (prevents races).
    private var promotionInProgress = false

    /// Scheduled teardown work item (cancelled if new batch arrives).
    private var teardownWorkItem: DispatchWorkItem?

    static func canUseScheduler(
        schedulerModelID: String?,
        currentModelID: String?,
        modelSwitchInProgress: Bool
    ) -> Bool {
        !modelSwitchInProgress
            && schedulerModelID != nil
            && schedulerModelID == currentModelID
    }

    static func shouldUseStreamingScheduler(
        schedulerAvailable: Bool,
        mtpStreamEligible: Bool,
        schedulerCanPreserveLogprobVisibility: Bool,
        schedulerOwnsGLMMTP: Bool = false,
        schedulerOwnsQwenMTP: Bool = false
    ) -> Bool {
        schedulerAvailable
            && (!mtpStreamEligible || schedulerOwnsGLMMTP || schedulerOwnsQwenMTP)
            && schedulerCanPreserveLogprobVisibility
    }

    static func schedulerPrefixCaching(
        prefixCaching: Bool,
        hasGLMMTPReplayCache: Bool
    ) -> Bool {
        prefixCaching && !hasGLMMTPReplayCache
    }

    static func shouldCreateGLMMTPReplayCache(
        prefixCaching: Bool,
        mtpEnabled: Bool,
        usesEmbeddedMTP: Bool
    ) -> Bool {
        prefixCaching && mtpEnabled && usesEmbeddedMTP
    }

    static func qwenSerialMTPReplayPromptTokenLimit(_ value: String?) -> Int {
        min(16_384, max(0, Int(value ?? "16384") ?? 16_384))
    }

    static func isGreedySpeculationEligible(
        parameters: GenerateParameters,
        hasTools: Bool,
        hasResponseFormat: Bool,
        wantsLogprobs: Bool,
        hasStopSequences: Bool,
        hasMedia: Bool
    ) -> Bool {
        isSpeculationEligible(
            parameters: parameters, supportsSampling: false,
            hasTools: hasTools, hasResponseFormat: hasResponseFormat,
            wantsLogprobs: wantsLogprobs, hasStopSequences: hasStopSequences,
            hasMedia: hasMedia)
    }

    static func isSpeculationEligible(
        parameters: GenerateParameters,
        supportsSampling: Bool,
        hasTools: Bool,
        allowsTools: Bool = false,
        hasResponseFormat: Bool,
        wantsLogprobs: Bool,
        hasStopSequences: Bool,
        hasMedia: Bool
    ) -> Bool {
        parameters.temperature.isFinite && parameters.temperature >= 0
            && (parameters.temperature == 0 || supportsSampling)
            && parameters.topP.isFinite && (0...1).contains(parameters.topP)
            && parameters.repetitionPenalty == nil
            && parameters.presencePenalty == 0
            && parameters.topK == 0
            && parameters.minP == 0
            && !parameters.ignoreEndOfSequence
            && (!hasTools || allowsTools)
            && !hasResponseFormat
            && !wantsLogprobs
            && !hasStopSequences
            && !hasMedia
    }

    /// Atomically reserve an execution slot.
    public func tryReserveSlot() -> Bool {
        withStateLock {
            guard !modelSwitchInProgress else { return false }
            if let scheduler {
                guard Self.canUseScheduler(
                    schedulerModelID: schedulerModelID,
                    currentModelID: currentModelID,
                    modelSwitchInProgress: modelSwitchInProgress)
                else { return false }
                return scheduler.tryReserve()
            }
            // Once promotion starts, new callers must wait for the scheduler.
            // Existing serial work is allowed to drain before installation.
            guard !promotionInProgress else { return false }
            return tryReserveSerialSlot()
        }
    }
    /// Wait for an execution slot with timeout.
    public func waitForSlot(timeout: TimeInterval = 30) async -> Bool {
        if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
        if tryReserveSlot() { return true }

        let deadline = ContinuousClock.now + .seconds(timeout)
        var delay: UInt64 = 10_000_000
        while ContinuousClock.now < deadline {
            if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
            try? await Task.sleep(nanoseconds: delay)
            if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
            // Re-read the current runtime on every attempt. An idle scheduler
            // may be retired while this request waits, and promotion may replace
            // serial admission with a scheduler before capacity becomes free.
            if tryReserveSlot() { return true }
            delay = min(delay * 2, 500_000_000)
        }
        return false
    }
    /// Release a reserved slot (call if request fails before generation starts).
    public func releaseSlot() {
        withStateLock {
            if let scheduler {
                guard Self.canUseScheduler(
                    schedulerModelID: schedulerModelID,
                    currentModelID: currentModelID,
                    modelSwitchInProgress: modelSwitchInProgress)
                else { return }
                scheduler.releaseReservation()
            } else {
                releaseSerialSlot()
            }
        }
    }

    /// Transfers an admitted batch reservation only after scheduler submission
    /// has completed successfully. Setup failures leave release ownership with
    /// the caller's lease.
    static func submittingAdmittedBatchRequest<Result>(
        _ submission: () throws -> Result
    ) rethrows -> Result {
        let result = try submission()
        AFMGenerationContext.admissionLease?.transferReleaseToProvider()
        return result
    }

    public func admissionSnapshot() async -> AFMAdmissionSnapshot {
        let admission = withStateLock { () -> (BatchScheduler?, Bool) in
            let accepts = !isShuttingDown && !modelSwitchInProgress
            let matchingScheduler = Self.canUseScheduler(
                schedulerModelID: schedulerModelID,
                currentModelID: currentModelID,
                modelSwitchInProgress: modelSwitchInProgress)
                ? self.scheduler
                : nil
            return (matchingScheduler, accepts)
        }
        let scheduler = admission.0
        let acceptsNewOperations = admission.1

        if let scheduler {
            let maximumConcurrentOperations = max(1, maxConcurrent)
            let queuedOperations = scheduler.pendingSlotCount
            let activeOperations = max(0, scheduler.activeSlotCount - queuedOperations)
            let availableOperationSlots = max(
                0,
                maximumConcurrentOperations - scheduler.activeSlotCount
            )
            return AFMAdmissionSnapshot(
                executionMode: .concurrent,
                maximumConcurrentOperations: maximumConcurrentOperations,
                activeOperations: activeOperations,
                queuedOperations: queuedOperations,
                availableOperationSlots: availableOperationSlots,
                acceptsNewOperations: acceptsNewOperations && scheduler.acceptsNewRequests,
                metadata: [
                    "runtime": .string("mlx-swift"),
                    "scheduler": .string("batch")
                ]
            )
        }

        let activeOperations = withStateLock { self.activeOperations }
        return AFMAdmissionSnapshot(
            executionMode: .serial,
            maximumConcurrentOperations: 1,
            activeOperations: min(activeOperations, 1),
            queuedOperations: max(0, activeOperations - 1),
            availableOperationSlots: activeOperations == 0 ? 1 : 0,
            acceptsNewOperations: acceptsNewOperations,
            metadata: [
                "runtime": .string("mlx-swift"),
                "scheduler": .string("serial")
            ]
        )
    }

    public func telemetrySnapshot() async -> AFMTelemetrySnapshot {
        let activeOperations = withStateLock { self.activeOperations }
        let loadedModelID = withStateLock { currentModelID }
        let schedulerEnabled = withStateLock { scheduler != nil }
        let prefixCacheEntries = withStateLock { radixCache?.count ?? 0 }
        let batchReferences = _activeBatchCount.withLock { $0 }

        return AFMTelemetrySnapshot(
            activeOperations: activeOperations,
            peakMemoryGib: currentRequestPeakMemoryGib(),
            metadata: [
                "runtime": .string("mlx-swift"),
                "loadedModelID": loadedModelID.map(AFMJSONValue.string) ?? .null,
                "schedulerEnabled": .bool(schedulerEnabled),
                "prefixCachingEnabled": .bool(enablePrefixCaching),
                "prefixCacheEntries": .integer(prefixCacheEntries),
                "activeBatchReferences": .integer(batchReferences),
                "grammarConstraintsEnabled": .bool(enableGrammarConstraints),
                "toolCallParser": toolCallParser.map(AFMJSONValue.string) ?? .null
            ]
        )
    }

    public init(resolver: MLXCacheResolver) {
        _ = Self.registerModelFactoriesOnce
        self.resolver = resolver
        self.telemetryObserver = AFMInferenceTelemetryRelay()
        let serial = _serialAdmissionState
        let waiting = _serialAdmissionWaiting
        self.admissionTelemetry = MLXAdmissionTelemetry(
            observer: self.telemetryObserver,
            serial: { (serial.withLock { $0.running }, 0) },
            admissionWaiters: { waiting.withLock { $0 } })
        self.resolver.applyEnvironment()
    }

    public init(
        resolver: MLXCacheResolver,
        telemetryObserver: any AFMInferenceTelemetryObserving
    ) {
        _ = Self.registerModelFactoriesOnce
        self.resolver = resolver
        self.telemetryObserver = telemetryObserver
        let serial = _serialAdmissionState
        let waiting = _serialAdmissionWaiting
        self.admissionTelemetry = MLXAdmissionTelemetry(
            observer: telemetryObserver,
            serial: { (serial.withLock { $0.running }, 0) },
            admissionWaiters: { waiting.withLock { $0 } })
        self.resolver.applyEnvironment()
    }

    public func connectInferenceTelemetry(
        to observer: any AFMInferenceTelemetryObserving
    ) {
        (telemetryObserver as? AFMInferenceTelemetryRelay)?.connect(to: observer)
        admissionTelemetry.publish(force: true)
    }

    public func admitGeneration(timeout: Duration?) async throws -> AFMGenerationLease {
        let acceptedAt = ProcessInfo.processInfo.systemUptime
        let token = telemetryObserver.requestAccepted(at: acceptedAt)
        _serialAdmissionWaiting.withLock { $0 += 1 }
        publishAdmissionProviderState()

        let timeoutSeconds = timeout.map(Self.timeInterval) ?? 30
        let reserved = await waitForSlot(timeout: timeoutSeconds)
        _serialAdmissionWaiting.withLock { $0 = max(0, $0 - 1) }

        guard reserved else {
            let failureReason: AFMInferenceFailureReason
            let admissionError: AFMGenerationAdmissionError
            if Task.isCancelled {
                failureReason = .cancelled
                admissionError = .cancelled
            } else if withStateLock({ isShuttingDown }) {
                failureReason = .internal
                admissionError = .internalFailure
            } else {
                failureReason = .inference
                admissionError = timeoutSeconds <= 0 ? .capacity : .timedOut
            }
            _ = telemetryObserver.requestFailed(
                token,
                reason: failureReason,
                at: ProcessInfo.processInfo.systemUptime
            )
            publishAdmissionProviderState()
            throw admissionError
        }

        telemetryObserver.requestStarted(token, at: ProcessInfo.processInfo.systemUptime)
        publishAdmissionProviderState()
        return AFMGenerationLease(telemetryToken: token) { [weak self] in
            self?.releaseSlot()
        } onAbandon: { [telemetryObserver] in
            _ = telemetryObserver.requestFailed(
                token,
                reason: .internal,
                at: ProcessInfo.processInfo.systemUptime
            )
        }
    }

    func tryReserveSerialSlot() -> Bool {
        _serialAdmissionState.withLock { state in
            guard state.running == 0 else { return false }
            state.running = 1
            return true
        }
    }

    private func waitForSerialSlot(timeout: TimeInterval) async -> Bool {
        if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
        if tryReserveSerialSlot() { return true }
        guard timeout > 0 else { return false }

        let deadline = ContinuousClock.now + .seconds(timeout)
        var delay: UInt64 = 10_000_000
        while ContinuousClock.now < deadline {
            if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
            try? await Task.sleep(nanoseconds: delay)
            if Task.isCancelled || withStateLock({ isShuttingDown }) { return false }
            if tryReserveSerialSlot() { return true }
            delay = min(delay * 2, 500_000_000)
        }
        return false
    }

    private func releaseSerialSlot() {
        releaseSerialAdmissionState()
        publishAdmissionProviderState()
    }

    func releaseSerialAdmissionState() {
        let waiters = _serialAdmissionState.withLock { state -> [CheckedContinuation<Void, Never>] in
            state.running = max(0, state.running - 1)
            guard state.running == 0 else { return [] }
            let waiters = Array(state.drainWaiters.values)
            state.drainWaiters.removeAll()
            return waiters
        }
        for waiter in waiters { waiter.resume() }
    }

    func waitForSerialAdmissionsToDrain() async throws {
        try Task.checkCancellation()
        let waiterID = UUID()
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let resumeImmediately = _serialAdmissionState.withLock { state in
                    if state.running == 0 || Task.isCancelled {
                        return true
                    }
                    state.drainWaiters[waiterID] = continuation
                    return false
                }
                if resumeImmediately { continuation.resume() }
            }
        } onCancel: {
            let continuation = self._serialAdmissionState.withLock {
                $0.drainWaiters.removeValue(forKey: waiterID)
            }
            continuation?.resume()
        }
        try Task.checkCancellation()
    }

    private static func timeInterval(_ duration: Duration) -> TimeInterval {
        let components = duration.components
        return TimeInterval(components.seconds)
            + TimeInterval(components.attoseconds) / 1_000_000_000_000_000_000
    }

    private func publishAdmissionProviderState() {
        let maximumWorkingSet = GPU.deviceInfo().maxRecommendedWorkingSetSize
        let memoryUsage: Double? = maximumWorkingSet > 0
            ? min(1, Double(Memory.activeMemory) / Double(maximumWorkingSet))
            : nil
        admissionTelemetry.updateResources(
            memoryCacheUsage: memoryUsage, prefixCacheFill: radixCache?.usageFraction)
    }

    /// Configure MLX GPU settings once, before first model load.
    /// Must be called after Metal is available (not during early init).
    private func ensureGPUConfigured(
        for architecture: AFMMLXModelArchitecturePreflight
    ) throws {
        guard !gpuInitialized else { return }
        let schedulingLimits = AFMMLXMetalSchedulingPolicy.applyIfRecommended(
            canonicalModelType: architecture.canonicalModelType)
        guard AFMMLXRuntimeMemoryController.hasMetalDevice else {
            throw MLXServiceError.noMetalDevice
        }
        gpuInitialized = true

        setenv("AFM_MLX_KERNELS", kernelEngine.rawValue, 1)

        let defaults = AFMMLXRuntimeMemoryController.applyDefaults(compileEnabled: nil)
        let cacheMB = defaults.cacheLimitBytes / AFMMLXRuntimeMemoryController.bytesPerMB
        let wiredMB = defaults.wiredLimitBytes / AFMMLXRuntimeMemoryController.bytesPerMB

        print("[\(ts())] MLX GPU: cache=\(cacheMB)MB wired=\(wiredMB)MB (system \(defaults.totalMemoryGB)GB)")
        print("[\(ts())] MLX kernels: \(kernelEngine.rawValue)")
        if let schedulingLimits {
            print(
                "[\(ts())] MLX scheduling: architecture=\(architecture.canonicalModelType) "
                    + "ops=\(schedulingLimits.maxOperationsPerBuffer) "
                    + "mb=\(schedulingLimits.maxMegabytesPerBuffer)"
            )
        }
    }

    // MARK: - GPU Capture & Profiling

    /// Begin GPU capture if a capture path is set. Returns true if capture was started.
    /// Consumes the capture path (sets to nil) so only the first request is captured.
    private func beginGPUCaptureIfNeeded() -> Bool {
        guard let path = gpuCapturePath else { return false }
        gpuCapturePath = nil  // capture first request only
        let url = URL(fileURLWithPath: path)
        GPU.startCapture(url: url)
        print("[\(ts())] [GPU-CAPTURE] Started → \(path)")
        return true
    }

    /// Stop GPU capture.
    private func endGPUCapture(path: String) {
        let url = URL(fileURLWithPath: path)
        GPU.stopCapture(url: url)
        print("[\(ts())] [GPU-CAPTURE] Stopped → \(path)")
        print("[\(ts())] [GPU-CAPTURE] Open in Xcode: open \(path)")
    }

    /// Max tokens override when GPU capture is active (keeps trace files small).
    private static let gpuCaptureMaxTokens = 5

    /// Apply token cap for GPU capture mode. Returns capped value.
    private func capMaxTokensForCapture(_ maxTokens: Int) -> Int {
        if gpuCapturePath != nil {
            let capped = Swift.min(maxTokens, Self.gpuCaptureMaxTokens)
            if capped < maxTokens {
                print("[\(ts())] [GPU-CAPTURE] Capping max_tokens: \(maxTokens) → \(capped) (full trace overhead)")
            }
            return capped
        }
        return maxTokens
    }

    /// Active xctrace Process (launched by beginGPUTrace, stopped by endGPUTrace).
    private var xctraceProcess: Process?
    private var xctraceOutputPath: String?
    private var xctraceNaturalExitDeadline: Date?

    private static var defaultGPUTraceDirectory: URL {
        let applicationSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Library/Application Support", isDirectory: true)
        return applicationSupport
            .appendingPathComponent("AFMKit", isDirectory: true)
            .appendingPathComponent("Traces", isDirectory: true)
    }

    private static var defaultGPUTraceOutputPath: String {
        defaultGPUTraceDirectory.appendingPathComponent("afm-metal.trace").path
    }

    private static var defaultGPUCaptureOutputPath: String {
        defaultGPUTraceDirectory.appendingPathComponent("afm-trace.gputrace").path
    }

    /// Launch xctrace Metal System Trace in background, attaching to our PID.
    /// Returns true if xctrace was launched.
    private func beginGPUTraceIfNeeded() -> Bool {
        guard let duration = gpuTraceDuration else { return false }
        gpuTraceDuration = nil  // trace first request only
        let pid = ProcessInfo.processInfo.processIdentifier
        let outputPath = ProcessInfo.processInfo.environment["AFM_GPU_TRACE_OUTPUT"]
            ?? Self.defaultGPUTraceOutputPath
        try? FileManager.default.createDirectory(
            at: URL(fileURLWithPath: outputPath).deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        // Remove existing trace
        try? FileManager.default.removeItem(atPath: outputPath)
        // Shader profiling is intentionally opt-in: it can create multi-GB traces and
        // Xcode betas have failed to honor its time limit. Routine comparisons use the
        // bounded Metal System Trace template.
        let shaderTemplate = NSString(string: "~/Library/Developer/Xcode/UserData/Instruments/Templates/Metal Shader Profile.tracetemplate").expandingTildeInPath
        let templateArg: String
        if ProcessInfo.processInfo.environment["AFM_GPU_TRACE_TEMPLATE"] == "shader",
           FileManager.default.fileExists(atPath: shaderTemplate) {
            templateArg = shaderTemplate
            print("[\(ts())] [GPU-TRACE] Using Metal Shader Profile template (per-kernel shader names enabled)")
        } else {
            templateArg = "Metal System Trace"
            print("[\(ts())] [GPU-TRACE] Using bounded Metal System Trace")
            print("[\(ts())] [GPU-TRACE]   Set AFM_GPU_TRACE_TEMPLATE=shader for explicit shader profiling")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = [
            "xctrace", "record",
            "--template", templateArg,
            "--attach", "\(pid)",
            "--time-limit", "\(duration)s",
            "--output", outputPath
        ]
        // Suppress xctrace stdout/stderr noise
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            xctraceProcess = process
            xctraceOutputPath = outputPath
            // Let xctrace reach --time-limit and finalize its trace package.
            // Interrupting an attached Metal System Trace early is unreliable
            // on Xcode 27 and can leave a large trace without template metadata.
            // Xcode 27 can spend well over five seconds attaching and can take
            // more than 30 seconds to finalize a short, dispatch-heavy trace.
            // Keep the wait bounded while allowing diagnostic users to tune it.
            let finalizeGrace = Int(
                ProcessInfo.processInfo.environment["AFM_GPU_TRACE_FINALIZE_GRACE_SECONDS"]
                    ?? "120") ?? 120
            xctraceNaturalExitDeadline = Date().addingTimeInterval(
                TimeInterval(duration + max(5, finalizeGrace)))
            print("[\(ts())] [GPU-TRACE] Recording for \(duration)s (PID \(pid))")
            print("[\(ts())] [GPU-TRACE] Output: \(outputPath)")
            // Give xctrace time to attach before we start inference
            Thread.sleep(forTimeInterval: 1.5)
            return true
        } catch {
            print("[\(ts())] [GPU-TRACE] Failed to launch xctrace: \(error.localizedDescription)")
            print("[\(ts())] [GPU-TRACE] Make sure Xcode Command Line Tools are installed")
            return false
        }
    }

    /// Stop xctrace recording (sends SIGINT for graceful stop, then waits).
    private func endGPUTrace() {
        guard let process = xctraceProcess else { return }
        let outputPath = xctraceOutputPath
            ?? ProcessInfo.processInfo.environment["AFM_GPU_TRACE_OUTPUT"]
            ?? Self.defaultGPUTraceOutputPath
        if process.isRunning {
            let naturalDeadline = xctraceNaturalExitDeadline ?? Date().addingTimeInterval(5)
            while process.isRunning, Date() < naturalDeadline {
                Thread.sleep(forTimeInterval: 0.1)
            }
            if process.isRunning {
                print("[\(ts())] [GPU-TRACE] xctrace exceeded its time limit; terminating")
                process.terminate()
                let terminateDeadline = Date().addingTimeInterval(2)
                while process.isRunning, Date() < terminateDeadline {
                    Thread.sleep(forTimeInterval: 0.1)
                }
            }
            if process.isRunning {
                print("[\(ts())] [GPU-TRACE] xctrace ignored SIGTERM; killing")
                Darwin.kill(process.processIdentifier, SIGKILL)
            }
            process.waitUntilExit()
        }
        xctraceProcess = nil
        xctraceOutputPath = nil
        xctraceNaturalExitDeadline = nil
        let fm = FileManager.default
        if fm.fileExists(atPath: outputPath) {
            print("[\(ts())] [GPU-TRACE] Trace saved: \(outputPath)")
            print("[\(ts())] [GPU-TRACE] Open in Instruments: open \(outputPath)")
            print("[\(ts())] [GPU-TRACE] Look at: Shader Timeline, GPU Counters, Performance Limiters")
        } else {
            print("[\(ts())] [GPU-TRACE] Warning: trace file not found at \(outputPath)")
            print("[\(ts())] [GPU-TRACE] xctrace may require running without sandbox or with elevated privileges")
        }
    }

    // MARK: - Native IOReport GPU Monitor (no mactop, no sudo)

    // IOReport C function declarations (linked via -lIOReport)
    @_silgen_name("IOReportCopyChannelsInGroup")
    private static func IOReportCopyChannelsInGroup(_ group: CFString?, _ subgroup: CFString?, _ a: UInt64, _ b: UInt64, _ c: UInt64) -> CFDictionary?
    @_silgen_name("IOReportMergeChannels")
    private static func IOReportMergeChannels(_ a: CFDictionary, _ b: CFDictionary, _ c: UnsafeMutableRawPointer?)
    @_silgen_name("IOReportCreateSubscription")
    private static func IOReportCreateSubscription(_ a: UnsafeMutableRawPointer?, _ channels: CFMutableDictionary, _ buf: UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, _ c: UInt64, _ d: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer?
    @_silgen_name("IOReportCreateSamples")
    private static func IOReportCreateSamples(_ sub: UnsafeMutableRawPointer, _ channels: CFMutableDictionary?, _ b: UnsafeMutableRawPointer?) -> CFDictionary?
    @_silgen_name("IOReportCreateSamplesDelta")
    private static func IOReportCreateSamplesDelta(_ prev: CFDictionary, _ curr: CFDictionary, _ a: UnsafeMutableRawPointer?) -> CFDictionary?
    @_silgen_name("IOReportChannelGetChannelName")
    private static func IOReportChannelGetChannelName(_ ch: CFDictionary) -> Unmanaged<CFString>?
    @_silgen_name("IOReportSimpleGetIntegerValue")
    private static func IOReportSimpleGetIntegerValue(_ ch: CFDictionary, _ idx: Int32) -> Int64
    @_silgen_name("IOReportStateGetCount")
    private static func IOReportStateGetCount(_ ch: CFDictionary) -> Int32
    @_silgen_name("IOReportStateGetResidency")
    private static func IOReportStateGetResidency(_ ch: CFDictionary, _ idx: Int32) -> Int64
    @_silgen_name("IOReportChannelGetUnitLabel")
    private static func IOReportChannelGetUnitLabel(_ ch: CFDictionary) -> Unmanaged<CFString>?

    /// Convert an IOReport energy value to watts using the channel's unit label.
    /// Channels report in mJ, uJ, nJ, or raw (NULL → assume /1e6).
    private static func energyToWatts(_ value: Int64, unit: String?, dt: Double) -> Double {
        guard dt > 0 else { return 0 }
        let rate = Double(value) / dt
        switch unit {
        case "mJ":  return rate / 1e3
        case "uJ":  return rate / 1e6
        case "nJ":  return rate / 1e9
        default:    return rate / 1e6  // mactop default for NULL unit
        }
    }

    /// Snapshot of GPU metrics from IOReport.
    struct IOReportGPUSample {
        let t: Double  // seconds since profile start
        let gpuPowerW: Double
        let gpuActivePercent: Double
        let gpuFreqMHz: Int
        let dramPowerW: Double
    }

    /// IOReport subscription handle for GPU monitoring.
    private var ioReportSub: UnsafeMutableRawPointer?
    private var ioReportSubChannels: Unmanaged<CFMutableDictionary>?
    private var ioReportPrevSample: CFDictionary?
    private var ioReportPrevTime: CFAbsoluteTime = 0
    private var ioReportGPUSamples: [IOReportGPUSample] = []
    private let ioReportLock = NSLock()
    private var ioReportTimer: DispatchSourceTimer?
    private var ioReportStartTime: CFAbsoluteTime = 0
    private var ioReportActive = false

    /// Initialize IOReport subscription for GPU power + utilization.
    /// Call once before inference; then call sampleGPU() repeatedly.
    private func initIOReportGPU() -> Bool {
        // Cleanup any leftover subscription from a previous profile
        if ioReportSub != nil { _ = stopIOReportGPU() }
        guard let energyCh = Self.IOReportCopyChannelsInGroup("Energy Model" as CFString, nil, 0, 0, 0) else { return false }
        // Merge GPU Stats for frequency/active residency
        if let gpuCh = Self.IOReportCopyChannelsInGroup("GPU Stats" as CFString, nil, 0, 0, 0) {
            Self.IOReportMergeChannels(energyCh, gpuCh, nil)
        }
        let mc = NSMutableDictionary(dictionary: energyCh as NSDictionary) as CFMutableDictionary
        var subRef: Unmanaged<CFMutableDictionary>? = nil
        guard let sub = Self.IOReportCreateSubscription(nil, mc, &subRef, 0, nil) else { return false }
        ioReportSub = sub
        ioReportSubChannels = subRef
        ioReportGPUSamples = []
        // Take initial sample
        ioReportStartTime = CFAbsoluteTimeGetCurrent()
        ioReportPrevSample = Self.IOReportCreateSamples(sub, subRef?.takeUnretainedValue(), nil)
        ioReportPrevTime = CFAbsoluteTimeGetCurrent()
        return ioReportPrevSample != nil
    }

    /// Take a GPU sample (call at ~300ms intervals). Returns nil on error.
    private func sampleIOReportGPU() -> IOReportGPUSample? {
        ioReportLock.lock()
        defer { ioReportLock.unlock() }
        guard let sub = ioReportSub, let prev = ioReportPrevSample else { return nil }
        guard let curr = Self.IOReportCreateSamples(sub, ioReportSubChannels?.takeUnretainedValue(), nil) else { return nil }
        let now = CFAbsoluteTimeGetCurrent()
        let dt = now - ioReportPrevTime
        guard dt > 0.01 else { return nil }
        guard let delta = Self.IOReportCreateSamplesDelta(prev, curr, nil),
              let arr = (delta as NSDictionary)["IOReportChannels"] as? [NSDictionary] else { return nil }

        var gpuPowerW: Double = 0
        var dramPowerW: Double = 0
        var gpuActiveResidency: Int64 = 0
        var gpuTotalResidency: Int64 = 0

        for ch in arr {
            let cfCh = ch as CFDictionary
            let name = Self.IOReportChannelGetChannelName(cfCh)?.takeUnretainedValue() as String? ?? ""
            let unit = Self.IOReportChannelGetUnitLabel(cfCh)?.takeUnretainedValue() as String?
            let val = Self.IOReportSimpleGetIntegerValue(cfCh, 0)
            if name == "GPU Energy" {
                gpuPowerW = Self.energyToWatts(val, unit: unit, dt: dt)
            } else if name.hasPrefix("DRAM") {
                dramPowerW += Self.energyToWatts(val, unit: unit, dt: dt)
            } else if name.hasPrefix("GPU ") {
                let stateCount = Self.IOReportStateGetCount(cfCh)
                if stateCount > 1 {
                    for s in 0..<stateCount {
                        let res = Self.IOReportStateGetResidency(cfCh, s)
                        gpuTotalResidency += res
                        if s > 0 { gpuActiveResidency += res }
                    }
                }
            }
        }
        let gpuActivePct = gpuTotalResidency > 0 ? Double(gpuActiveResidency) / Double(gpuTotalResidency) * 100.0 : 0

        ioReportPrevSample = curr
        ioReportPrevTime = now

        let elapsed = now - ioReportStartTime
        let sample = IOReportGPUSample(t: (elapsed * 10).rounded() / 10, gpuPowerW: gpuPowerW, gpuActivePercent: gpuActivePct, gpuFreqMHz: 0, dramPowerW: dramPowerW)
        ioReportGPUSamples.append(sample)
        return sample
    }

    /// Stop IOReport monitoring and return all collected samples.
    private func stopIOReportGPU() -> [IOReportGPUSample] {
        ioReportSub = nil
        ioReportSubChannels = nil
        ioReportPrevSample = nil
        ioReportLock.lock()
        let samples = ioReportGPUSamples
        ioReportGPUSamples = []
        ioReportLock.unlock()
        return samples
    }

    // MARK: - API Profile (X-AFM-Profile header)

    /// Start GPU profiling for an API request. Call before inference.
    public func startAPIProfile() {
        ioReportLock.lock()
        if ioReportActive {
            ioReportLock.unlock()
            return  // Another request is already profiling — skip this one
        }
        ioReportActive = true
        ioReportLock.unlock()

        _ = Self.calibrationOnce
        guard initIOReportGPU() else {
            ioReportLock.lock()
            ioReportActive = false
            ioReportLock.unlock()
            return
        }
        // First sample after 100ms settling, then every 300ms — no blocking sleep
        ioReportTimer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        ioReportTimer?.schedule(deadline: .now() + .milliseconds(100), repeating: .milliseconds(300))
        ioReportTimer?.setEventHandler { [weak self] in
            _ = self?.sampleIOReportGPU()
        }
        ioReportTimer?.resume()
    }

    // DRAM power → bandwidth calibration via GPU memory stress (MLX).
    // Runs a known GPU workload (x + 1 on 1 GiB array) for 1s, measures DRAM power
    // via IOReport, derives GB/s-per-watt from actual GPU→DRAM traffic.
    nonisolated(unsafe) private static var dramIdlePowerW = 0.3
    nonisolated(unsafe) private static var dramGBsPerWatt = 10.5  // fallback if calibration fails
    nonisolated(unsafe) private static var dramCalibrated = false

    /// Thread-safe dispatch_once calibration — runs async on background queue.
    /// Default dramGBsPerWatt (10.5) is used until calibration completes.
    private static let calibrationOnce: Void = {
        DispatchQueue.global(qos: .utility).async {
            calibrateDRAMBandwidthImpl()
        }
    }()

    /// Public entry point — schedules calibration exactly once, returns immediately.
    static func calibrateDRAMBandwidth() {
        _ = calibrationOnce
    }

    /// Calibrate DRAM bandwidth using GPU memory stress via MLX.
    /// Runs ~2s total (0.5s idle + 0.5s warmup + 1s measurement). Call once at startup.
    private static func calibrateDRAMBandwidthImpl() {
        guard let energyCh = IOReportCopyChannelsInGroup("Energy Model" as CFString, nil, 0, 0, 0) else {
            print("[\(ts())] [CALIBRATE] IOReport unavailable — using default \(dramGBsPerWatt) GB/s/W")
            dramCalibrated = true
            return
        }
        let mc = NSMutableDictionary(dictionary: energyCh as NSDictionary) as CFMutableDictionary
        var subRef: Unmanaged<CFMutableDictionary>? = nil
        guard let sub = IOReportCreateSubscription(nil, mc, &subRef, 0, nil) else {
            dramCalibrated = true; return
        }
        let subCh = subRef?.takeUnretainedValue()

        // Step 1: Measure idle DRAM power (0.5s)
        guard let idleS1 = IOReportCreateSamples(sub, subCh, nil) else { dramCalibrated = true; return }
        Thread.sleep(forTimeInterval: 0.5)
        guard let idleS2 = IOReportCreateSamples(sub, subCh, nil) else { dramCalibrated = true; return }
        let idlePower = extractDRAMPower(from: idleS1, to: idleS2, dt: 0.5)
        if idlePower > 0.01 { dramIdlePowerW = idlePower }

        // Step 2: Allocate 1 GiB MLX array on GPU and warm up
        let elemCount = 256 * 1024 * 1024  // 256M float32 = 1 GiB
        let x = MLXArray.ones([elemCount], dtype: .float32)
        MLX.eval(x)
        Stream.gpu.synchronize()
        // Warm up: one full read+write pass
        let w = x + 1
        MLX.eval(w)
        Stream.gpu.synchronize()

        // Step 3: GPU memory stress for 1s — measure DRAM power
        // Each iteration: y = x + 1 → reads 1 GiB, writes 1 GiB = 2 GiB
        guard let loadS1 = IOReportCreateSamples(sub, subCh, nil) else { dramCalibrated = true; return }
        let t0 = CFAbsoluteTimeGetCurrent()
        var totalBytes: Int64 = 0
        let bytesPerIter = Int64(elemCount) * 4 * 2  // float32=4B, read+write
        while CFAbsoluteTimeGetCurrent() - t0 < 1.0 {
            let y = x + 1
            MLX.eval(y)
            Stream.gpu.synchronize()
            totalBytes += bytesPerIter
        }
        let loadDt = CFAbsoluteTimeGetCurrent() - t0
        guard let loadS2 = IOReportCreateSamples(sub, subCh, nil) else { dramCalibrated = true; return }
        let loadPower = extractDRAMPower(from: loadS1, to: loadS2, dt: loadDt)

        // Step 4: Derive calibration constant
        let activePower = loadPower - dramIdlePowerW
        let measuredGBs = Double(totalBytes) / loadDt / 1e9

        if activePower > 0.1 && measuredGBs > 1.0 {
            let candidate = measuredGBs / activePower
            if candidate >= 2.0 && candidate <= 200.0 {
                dramGBsPerWatt = candidate
            } else {
                print("[\(ts())] [CALIBRATE] Out of range (\(String(format: "%.1f", candidate)) GB/s/W) — keeping default \(dramGBsPerWatt)")
            }
            print("[\(ts())] [CALIBRATE] DRAM BW calibrated: \(String(format: "%.1f", dramGBsPerWatt)) GB/s/W (idle: \(String(format: "%.2f", dramIdlePowerW))W, load: \(String(format: "%.2f", loadPower))W, GPU: \(String(format: "%.1f", measuredGBs)) GB/s, \(Int(totalBytes / 1_073_741_824)) GiB in \(String(format: "%.1f", loadDt))s)")
        } else {
            print("[\(ts())] [CALIBRATE] Inconclusive (active=\(String(format: "%.2f", activePower))W) — using default \(dramGBsPerWatt) GB/s/W")
        }
        dramCalibrated = true
    }

    /// Extract DRAM power (watts) from an IOReport sample delta.
    private static func extractDRAMPower(from s1: CFDictionary, to s2: CFDictionary, dt: Double) -> Double {
        guard let delta = IOReportCreateSamplesDelta(s1, s2, nil),
              let arr = (delta as NSDictionary)["IOReportChannels"] as? [NSDictionary] else { return 0 }
        var watts: Double = 0
        for ch in arr {
            let cfCh = ch as CFDictionary
            let name = IOReportChannelGetChannelName(cfCh)?.takeUnretainedValue() as String? ?? ""
            if name.hasPrefix("DRAM") {
                let unit = IOReportChannelGetUnitLabel(cfCh)?.takeUnretainedValue() as String?
                let val = IOReportSimpleGetIntegerValue(cfCh, 0)
                watts += energyToWatts(val, unit: unit, dt: dt)
            }
        }
        return watts
    }

    /// Stop GPU profiling and build an AFMProfile for the API response.
    public func stopAPIProfile(promptTokens: Int, completionTokens: Int, promptTime: Double, generateTime: Double) -> AFMProfile {
        ioReportTimer?.cancel()
        ioReportTimer = nil
        _ = sampleIOReportGPU()
        let gpuSamples = stopIOReportGPU()

        ioReportLock.lock()
        ioReportActive = false
        ioReportLock.unlock()

        let profile = buildProfileSummary(gpuSamples: gpuSamples, promptTokens: promptTokens, completionTokens: completionTokens, promptTime: promptTime, generateTime: generateTime)

        // Log to stderr
        if let avg = profile.gpuPowerAvgW, let peak = profile.gpuPowerPeakW {
            var line = "[\(ts())] [AFM-PROFILE] GPU: peak \(String(format: "%.1f", peak))W avg \(String(format: "%.1f", avg))W (\(gpuSamples.count) samples) | \(profile.chip ?? "unknown")"
            if let bw = profile.estBandwidthGbs {
                line += " | est BW: \(String(format: "%.1f", bw)) GB/s"
            }
            print(line)
        }

        return profile
    }

    private func round1(_ v: Double) -> Double { (v * 10).rounded() / 10 }

    /// Shared helper: build an AFMProfile summary from collected GPU samples.
    private func buildProfileSummary(gpuSamples: [IOReportGPUSample], promptTokens: Int, completionTokens: Int, promptTime: Double, generateTime: Double) -> AFMProfile {
        let snap = Memory.snapshot()
        let info = GPU.deviceInfo()
        let memGB = info.memorySize / (1024 * 1024 * 1024)
        let (theoreticalBW, chipName) = Self.estimateTheoreticalBandwidth(architecture: info.architecture, memoryGB: memGB)
        let gib = 1024.0 * 1024.0 * 1024.0
        let weightsBytes = gpuProfileModelWeightBytes > 0 ? Double(gpuProfileModelWeightBytes) : Double(snap.activeMemory)
        let weightsGiB = weightsBytes / gib
        let kvGiB = Double(Swift.max(0, Int(snap.activeMemory) - gpuProfileModelWeightBytes)) / gib
        let peakGiB = Double(snap.peakMemory) / gib

        let peakPower = gpuSamples.map(\.gpuPowerW).max()
        let avgPower = gpuSamples.isEmpty ? nil : gpuSamples.map(\.gpuPowerW).reduce(0, +) / Double(gpuSamples.count)
        let prefillTokS = promptTime > 0 ? Double(promptTokens) / promptTime : nil
        let decodeTokS = generateTime > 0 ? Double(completionTokens) / generateTime : nil

        // Estimate DRAM bandwidth from DRAM power samples (calibrated)
        let dramPowers = gpuSamples.map(\.dramPowerW).filter { $0 > 0.01 }
        let estBandwidth: Double?
        if !dramPowers.isEmpty && Self.dramCalibrated {
            let avgDramPower = dramPowers.reduce(0, +) / Double(dramPowers.count)
            let activePower = Swift.max(0, avgDramPower - Self.dramIdlePowerW)
            estBandwidth = activePower * Self.dramGBsPerWatt
        } else {
            estBandwidth = nil
        }

        return AFMProfile(
            gpuPowerAvgW: avgPower.map { round1($0) },
            gpuPowerPeakW: peakPower.map { round1($0) },
            gpuSamples: gpuSamples.isEmpty ? nil : gpuSamples.count,
            memoryWeightsGiB: round1(weightsGiB),
            memoryKvGiB: round1(kvGiB),
            memoryPeakGiB: round1(peakGiB),
            prefillTokS: prefillTokS.map { round1($0) },
            decodeTokS: decodeTokS.map { round1($0) },
            chip: chipName,
            theoreticalBwGbs: theoreticalBW,
            estBandwidthGbs: estBandwidth.map { round1($0) }
        )
    }

    /// Stop GPU profiling and build an AFMProfileExtended with time-series samples.
    public func stopAPIProfileExtended(promptTokens: Int, completionTokens: Int, promptTime: Double, generateTime: Double) -> AFMProfileExtended {
        // Collect raw samples before clearing state
        ioReportTimer?.cancel()
        ioReportTimer = nil
        _ = sampleIOReportGPU()
        let rawSamples = stopIOReportGPU()

        ioReportLock.lock()
        ioReportActive = false
        ioReportLock.unlock()

        let summary = buildProfileSummary(gpuSamples: rawSamples, promptTokens: promptTokens, completionTokens: completionTokens, promptTime: promptTime, generateTime: generateTime)

        // Log to stderr
        if let avg = summary.gpuPowerAvgW, let peak = summary.gpuPowerPeakW {
            var line = "[\(ts())] [AFM-PROFILE] GPU: peak \(String(format: "%.1f", peak))W avg \(String(format: "%.1f", avg))W (\(rawSamples.count) samples) | \(summary.chip ?? "unknown")"
            if let bw = summary.estBandwidthGbs { line += " | est BW: \(String(format: "%.1f", bw)) GB/s" }
            print(line)
        }

        // Convert to API samples
        let apiSamples: [AFMProfileSample] = rawSamples.map { s in
            let activePower = Swift.max(0, s.dramPowerW - Self.dramIdlePowerW)
            let bw = Self.dramCalibrated ? activePower * Self.dramGBsPerWatt : nil
            return AFMProfileSample(
                t: s.t,
                bwGbs: bw.map { round1($0) },
                gpuPct: round1(s.gpuActivePercent),
                gpuPowerW: round1(s.gpuPowerW),
                dramPowerW: round1(s.dramPowerW)
            )
        }

        return AFMProfileExtended(summary: summary, samples: apiSamples)
    }

    // MARK: - mactop Bandwidth Monitor

    /// Collected bandwidth samples from mactop during inference.
    private struct BandwidthSample {
        let readGBs: Double
        let writeGBs: Double
        let combinedGBs: Double
    }

    /// Collect bandwidth samples from mactop synchronously (blocks for ~1s).
    /// mactop doesn't flush pipe/file output on kill, so we must let it run to completion.
    /// Uses --count 3 at 300ms = ~0.9s total wait.
    private func collectBandwidthViaMactop() -> [BandwidthSample] {
        let mactopPath = "/opt/homebrew/bin/mactop"
        guard FileManager.default.fileExists(atPath: mactopPath) else { return [] }
        let pipe = Pipe()
        let process = Process()
        process.executableURL = URL(fileURLWithPath: mactopPath)
        process.arguments = ["--headless", "--format", "json", "-i", "300", "--count", "3"]
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            process.waitUntilExit()  // blocks ~0.9s
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            guard let text = String(data: data, encoding: .utf8), !text.isEmpty else { return [] }
            return parseMactopOutput(text)
        } catch {
            return []
        }
    }

    /// Parse mactop JSON output (array or line-delimited) into bandwidth samples.
    private func parseMactopOutput(_ text: String) -> [BandwidthSample] {
        var samples: [BandwidthSample] = []
        // Try parsing as a complete JSON array
        if let arrayData = text.data(using: .utf8),
           let array = try? JSONSerialization.jsonObject(with: arrayData) as? [[String: Any]] {
            for obj in array {
                if let sample = extractBandwidth(from: obj) { samples.append(sample) }
            }
            return samples
        }
        // Fallback: line-by-line parsing (strip JSON array delimiters)
        for line in text.split(separator: "\n") {
            var cleaned = line.trimmingCharacters(in: .whitespaces)
            if cleaned.hasPrefix("[") { cleaned = String(cleaned.dropFirst()) }
            if cleaned.hasPrefix(",") { cleaned = String(cleaned.dropFirst()) }
            if cleaned.hasSuffix(",") { cleaned = String(cleaned.dropLast()) }
            if cleaned == "]" || cleaned.isEmpty { continue }
            if let d = cleaned.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
               let sample = extractBandwidth(from: obj) {
                samples.append(sample)
            }
        }
        return samples
    }

    /// Extract bandwidth fields from a single mactop JSON object.
    private func extractBandwidth(from json: [String: Any]) -> BandwidthSample? {
        guard let soc = json["soc_metrics"] as? [String: Any] else { return nil }
        let read = soc["dram_read_bw_gbs"] as? Double ?? 0
        let write = soc["dram_write_bw_gbs"] as? Double ?? 0
        let combined = soc["dram_bw_combined_gbs"] as? Double ?? 0
        guard combined > 0 else { return nil }
        return BandwidthSample(readGBs: read, writeGBs: write, combinedGBs: combined)
    }

    // MARK: - GPU Profile Reporting

    /// Pre-inference active memory snapshot — set by printGPUProfileHeader, read by footer.
    /// This approximates model weight size (before KV cache allocation).
    private var gpuProfileModelWeightBytes: Int = 0

    /// Print GPU profiling header: device info, current memory state.
    /// Records pre-inference active memory as the model weight size estimate.
    private func printGPUProfileHeader() {
        let info = GPU.deviceInfo()
        let snap = Memory.snapshot()
        gpuProfileModelWeightBytes = snap.activeMemory
        GPU.resetPeakMemory()
        // Emit the exact command line used (for reproducibility / HTML report header)
        let args = ProcessInfo.processInfo.arguments
        let cmd = args.joined(separator: " ")
        let envPrefix = ProcessInfo.processInfo.environment["MACAFM_MLX_MODEL_CACHE"].map { "MACAFM_MLX_MODEL_CACHE=\($0) " } ?? ""
        print("[\(ts())] [GPU-PROFILE] ─── Command ───")
        print("[\(ts())] [GPU-PROFILE]   \(envPrefix)\(cmd)")
        print("[\(ts())] [GPU-PROFILE] ─── Device ───")
        print("[\(ts())] [GPU-PROFILE]   Architecture: \(info.architecture)")
        print("[\(ts())] [GPU-PROFILE]   Memory: \(info.memorySize / (1024*1024*1024)) GB")
        print("[\(ts())] [GPU-PROFILE]   Max buffer: \(info.maxBufferSize / (1024*1024)) MB")
        print("[\(ts())] [GPU-PROFILE]   Max working set: \(info.maxRecommendedWorkingSetSize / (1024*1024*1024)) GB")
        print("[\(ts())] [GPU-PROFILE] ─── Pre-inference Memory ───")
        print("[\(ts())] [GPU-PROFILE]   Active (model weights): \(snap.activeMemory / (1024*1024)) MB")
        print("[\(ts())] [GPU-PROFILE]   Cache: \(snap.cacheMemory / (1024*1024)) MB")
        print("[\(ts())] [GPU-PROFILE]   Peak (reset): 0 MB")
        // Calibrate DRAM bandwidth on first use
        _ = Self.calibrationOnce
        // Start native IOReport GPU monitoring (power + utilization, no mactop needed)
        if initIOReportGPU() {
            print("[\(ts())] [GPU-PROFILE]   IOReport GPU monitor: active")
            // Sample GPU every 300ms in background during inference
            ioReportTimer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
            ioReportTimer?.schedule(deadline: .now() + .milliseconds(300), repeating: .milliseconds(300))
            ioReportTimer?.setEventHandler { [weak self] in
                _ = self?.sampleIOReportGPU()
            }
            ioReportTimer?.resume()
        }
    }

    /// Estimate theoretical memory bandwidth (GB/s) from Apple Silicon architecture string.
    ///
    /// Architecture strings: applegpu_g13x (M1), g14x (M2), g15x (M3), g16x (M4).
    /// Suffix: p=Pro, g=Max, d=Ultra (dual-die), s=standard.
    private static func estimateTheoreticalBandwidth(architecture: String, memoryGB: Int) -> (bandwidth: Double, chipName: String) {
        let arch = architecture.lowercased()
        // Parse generation from "applegpu_gNNx" pattern
        let generation: Int
        if arch.contains("g16") { generation = 4 }       // M4
        else if arch.contains("g15") { generation = 3 }   // M3
        else if arch.contains("g14") { generation = 2 }   // M2
        else if arch.contains("g13") { generation = 1 }   // M1
        else { generation = 0 }
        // Parse die variant
        let isUltra = arch.hasSuffix("d")
        let isMax = arch.hasSuffix("g")
        let isPro = arch.hasSuffix("p")
        // Also infer from memory: >192GB is almost certainly Ultra
        let likelyUltra = isUltra || memoryGB > 192
        let likelyMax = isMax || (!likelyUltra && memoryGB > 36)

        switch (generation, likelyUltra, likelyMax, isPro) {
        case (4, true, _, _):  return (819.2, "M4 Ultra")   // 2x M4 Max
        case (4, _, true, _):  return (546.0, "M4 Max")
        case (4, _, _, true):  return (273.0, "M4 Pro")
        case (4, _, _, _):     return (120.0, "M4")
        case (3, true, _, _):  return (800.0, "M3 Ultra")
        case (3, _, true, _):  return (400.0, "M3 Max")
        case (3, _, _, true):  return (150.0, "M3 Pro")
        case (3, _, _, _):     return (100.0, "M3")
        case (2, true, _, _):  return (800.0, "M2 Ultra")
        case (2, _, true, _):  return (400.0, "M2 Max")
        case (2, _, _, true):  return (200.0, "M2 Pro")
        case (2, _, _, _):     return (100.0, "M2")
        case (1, true, _, _):  return (800.0, "M1 Ultra")
        case (1, _, true, _):  return (400.0, "M1 Max")
        case (1, _, _, true):  return (200.0, "M1 Pro")
        case (1, _, _, _):     return (68.25, "M1")
        default:               return (400.0, "Unknown (\(architecture))")
        }
    }

    /// Print GPU profiling footer: post-inference memory, timing, bandwidth (measured + estimated).
    private func printGPUProfileFooter(promptTokens: Int, completionTokens: Int, promptTime: Double, generateTime: Double) {
        // Stop IOReport timer and collect all GPU metrics
        ioReportTimer?.cancel()
        ioReportTimer = nil
        _ = sampleIOReportGPU()  // one final sample
        let gpuSamples = stopIOReportGPU()

        // Collect bandwidth from mactop if --gpu-profile-bw was specified.
        // mactop has ~5s startup overhead, so bandwidth sampling is opt-in.
        let bwSamples: [BandwidthSample]
        if gpuProfileBandwidth {
            print("[\(ts())] [GPU-PROFILE] Sampling DRAM bandwidth via mactop (~5s)...")
            bwSamples = collectBandwidthViaMactop()
        } else {
            bwSamples = []
        }

        let snap = Memory.snapshot()
        let info = GPU.deviceInfo()
        let modelWeightsMB = gpuProfileModelWeightBytes / (1024 * 1024)
        let modelWeightsGB = Double(gpuProfileModelWeightBytes) / (1024.0 * 1024.0 * 1024.0)
        let kvCacheMB = (snap.activeMemory - gpuProfileModelWeightBytes) / (1024 * 1024)
        print("[\(ts())] [GPU-PROFILE] ─── Post-inference Memory ───")
        print("[\(ts())] [GPU-PROFILE]   Active: \(snap.activeMemory / (1024*1024)) MB (weights: \(modelWeightsMB) MB + KV/runtime: \(Swift.max(0, kvCacheMB)) MB)")
        print("[\(ts())] [GPU-PROFILE]   Cache: \(snap.cacheMemory / (1024*1024)) MB")
        print("[\(ts())] [GPU-PROFILE]   Peak: \(snap.peakMemory / (1024*1024)) MB")
        print("[\(ts())] [GPU-PROFILE] ─── Timing ───")
        let prefillTokS = promptTime > 0 ? String(format: "%.1f", Double(promptTokens) / promptTime) : "n/a"
        let decodeTokS = generateTime > 0 ? String(format: "%.1f", Double(completionTokens) / generateTime) : "n/a"
        print("[\(ts())] [GPU-PROFILE]   Prefill: \(String(format: "%.3f", promptTime))s (\(promptTokens) tokens, \(prefillTokS) tok/s)")
        print("[\(ts())] [GPU-PROFILE]   Decode: \(String(format: "%.3f", generateTime))s (\(completionTokens) tokens, \(decodeTokS) tok/s)")

        let memGB = info.memorySize / (1024 * 1024 * 1024)
        let (theoreticalBW, chipName) = Self.estimateTheoreticalBandwidth(architecture: info.architecture, memoryGB: memGB)

        // Measured bandwidth from mactop (if available)
        if !bwSamples.isEmpty {
            let peakBW = bwSamples.map(\.combinedGBs).max() ?? 0
            let avgBW = bwSamples.map(\.combinedGBs).reduce(0, +) / Double(bwSamples.count)
            let peakRead = bwSamples.map(\.readGBs).max() ?? 0
            let peakWrite = bwSamples.map(\.writeGBs).max() ?? 0
            let measuredUtil = (peakBW / theoreticalBW) * 100
            print("[\(ts())] [GPU-PROFILE] ─── DRAM Bandwidth (mactop, \(bwSamples.count) samples, post-inference) ───")
            print("[\(ts())] [GPU-PROFILE]   Peak:  \(String(format: "%.1f", peakBW)) GB/s (read: \(String(format: "%.1f", peakRead)) + write: \(String(format: "%.1f", peakWrite)))")
            print("[\(ts())] [GPU-PROFILE]   Avg:   \(String(format: "%.1f", avgBW)) GB/s")
            print("[\(ts())] [GPU-PROFILE]   Chip:  \(chipName) (~\(Int(theoreticalBW)) GB/s theoretical)")
            print("[\(ts())] [GPU-PROFILE]   Utilization: \(String(format: "%.1f", measuredUtil))% of theoretical")
            if measuredUtil > 80 {
                print("[\(ts())] [GPU-PROFILE]   Bandwidth-saturated — kernel optimization won't help. Consider speculative decoding or smaller model.")
            } else if measuredUtil < 30 {
                print("[\(ts())] [GPU-PROFILE]   Low utilization — check for CPU-GPU bubbles (--gpu-trace)")
            }
        } else {
            // Fallback: calculated estimate (no mactop)
            if generateTime > 0 && completionTokens > 0 && modelWeightsGB > 0 {
                let tokPerSec = Double(completionTokens) / generateTime
                let bwGBs = modelWeightsGB * tokPerSec
                let utilPct = (bwGBs / theoreticalBW) * 100
                print("[\(ts())] [GPU-PROFILE] ─── Bandwidth Estimate (no mactop — calculated) ───")
                print("[\(ts())] [GPU-PROFILE]   Model weights: \(modelWeightsMB) MB")
                print("[\(ts())] [GPU-PROFILE]   Est. bandwidth: \(String(format: "%.1f", bwGBs)) GB/s (weights × tok/s)")
                print("[\(ts())] [GPU-PROFILE]   Chip: \(chipName) (~\(Int(theoreticalBW)) GB/s theoretical)")
                print("[\(ts())] [GPU-PROFILE]   Est. utilization: \(String(format: "%.1f", utilPct))%")
                if utilPct > 100 {
                    print("[\(ts())] [GPU-PROFILE]   Note: >100% likely means MoE model (only active expert weights read per token)")
                }
                print("[\(ts())] [GPU-PROFILE]   Measured bandwidth: --gpu-profile-bw (requires: brew install mactop)")
            }
        }
        // Native IOReport GPU power + utilization (always available, no mactop)
        if !gpuSamples.isEmpty {
            let peakPower = gpuSamples.map(\.gpuPowerW).max() ?? 0
            let avgPower = gpuSamples.map(\.gpuPowerW).reduce(0, +) / Double(gpuSamples.count)
            let peakActive = gpuSamples.map(\.gpuActivePercent).max() ?? 0
            let avgActive = gpuSamples.map(\.gpuActivePercent).reduce(0, +) / Double(gpuSamples.count)
            print("[\(ts())] [GPU-PROFILE] ─── GPU Power & Utilization (IOReport, \(gpuSamples.count) samples) ───")
            print("[\(ts())] [GPU-PROFILE]   Peak power: \(String(format: "%.1f", peakPower))W | Avg: \(String(format: "%.1f", avgPower))W")
            print("[\(ts())] [GPU-PROFILE]   Peak active: \(String(format: "%.1f", peakActive))% | Avg: \(String(format: "%.1f", avgActive))%")
            // DRAM bandwidth from IOReport power (calibrated at startup)
            let dramPowers = gpuSamples.map(\.dramPowerW).filter { $0 > 0.01 }
            if !dramPowers.isEmpty && Self.dramCalibrated {
                let avgDram = dramPowers.reduce(0, +) / Double(dramPowers.count)
                let peakDram = dramPowers.max() ?? 0
                let avgBW = Swift.max(0, avgDram - Self.dramIdlePowerW) * Self.dramGBsPerWatt
                let peakBW = Swift.max(0, peakDram - Self.dramIdlePowerW) * Self.dramGBsPerWatt
                print("[\(ts())] [GPU-PROFILE]   DRAM power: peak \(String(format: "%.1f", peakDram))W avg \(String(format: "%.1f", avgDram))W")
                print("[\(ts())] [GPU-PROFILE]   Est. DRAM BW: peak \(String(format: "%.1f", peakBW)) GB/s avg \(String(format: "%.1f", avgBW)) GB/s (calibrated: \(String(format: "%.1f", Self.dramGBsPerWatt)) GB/s/W)")
            }
        }

        print("[\(ts())] [GPU-PROFILE] ─── For deeper analysis ───")
        print("[\(ts())] [GPU-PROFILE]   Metal trace: afm mlx -m <model> --gpu-trace 10 -s \"prompt\"")
        print("[\(ts())] [GPU-PROFILE]   GPU capture: afm mlx -m <small-model> --gpu-capture \(Self.defaultGPUCaptureOutputPath)")
    }

    /// Apply StreamingLLM eviction to the given KV cache layers.
    /// Keeps `sinkCount` initial tokens + a sliding window of recent tokens.
    ///
    /// **TODO:** Wire into the context-length check in generate()/generateStreaming()
    /// once the `feature/max-model-len` branch is merged. The integration point is
    /// where `MLXContextLengthError` is thrown — replace the throw with eviction when
    /// `kvEvictionPolicy == "streaming"`. Until then, `--kv-eviction` is accepted but
    /// has no effect.
    func applyStreamingLLMEviction(cache: [KVCache], maxLen: Int) {
        let sinkCount = 4
        let windowSize = Swift.min(maxLen - sinkCount, maxLen * 3 / 4)
        for layer in cache {
            if let simple = layer as? KVCacheSimple {
                simple.evictStreamingLLM(sinkCount: sinkCount, windowSize: windowSize)
            }
        }
        if debugLogging {
            print("[\(ts())] [KVCache] StreamingLLM eviction applied: kept \(sinkCount) sinks + \(windowSize) recent tokens")
        }
    }

    public func normalizeModel(_ raw: String) -> String {
        resolver.normalizedModelID(raw)
    }

    public func revalidateRegistry() throws -> [String] {
        try registry.revalidate(using: resolver)
    }

    private func resolveMTPHead(
        baseModelDirectory: URL,
        progress: (@Sendable (Progress) -> Void)?,
        stage: (@Sendable (MLXLoadStage) -> Void)?,
        allowDownload: Bool = true
    ) async throws -> String? {
        let fileManager = FileManager.default

        // Preserve compatibility with checkpoints that already ship the head.
        if mtpModelID == nil,
           let bundled = AFMMLXSpeculativeRuntimeResourceResolver.mtpSidecarPath(
               modelDirectory: baseModelDirectory
           ) {
            return bundled
        }

        let resource = mtpModelID?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? AFMMLXSpeculativeRuntimeResourceResolver.automaticMTPRepositoryID(
                modelDirectory: baseModelDirectory
            )
        guard let resource, !resource.isEmpty else { return nil }

        let expanded = NSString(string: resource).expandingTildeInPath
        var isDirectory: ObjCBool = false
        if let localURL = resolver.localFilesystemURLIfExists(expanded) {
            let localPath = localURL.path
            fileManager.fileExists(atPath: localPath, isDirectory: &isDirectory)
            if !isDirectory.boolValue {
                guard localURL.pathExtension == "safetensors" else {
                    throw MLXServiceError.loadFailed("MTP override must be a .safetensors file: \(localPath)")
                }
                guard AFMMLXMTPRuntimePolicy.directSidecarHasRequiredMetadata(localURL) else {
                    throw MLXServiceError.loadFailed(
                        "Direct MTP sidecar overrides require a sibling config.json with quantization_config: \(localPath)"
                    )
                }
                print("[\(ts())] [MTP] using local head: \(localPath)")
                return localPath
            }
            guard let sidecar = AFMMLXSpeculativeRuntimeResourceResolver.mtpSidecarPath(
                resourceDirectory: localURL
            ) else {
                throw MLXServiceError.loadFailed("No MTP weights found in \(localPath)")
            }
            print("[\(ts())] [MTP] using local head: \(sidecar)")
            return sidecar
        }

        let resourceDirectory: URL
        if let cached = resolver.localModelDirectory(repoId: resource) {
            resourceDirectory = cached
        } else {
            guard allowDownload else { return nil }
            stage?(.downloading)
            print("[\(ts())] [MTP] downloading matching head: \(resource)")
            try await downloadModel(modelID: resource, progress: progress)
            guard let downloaded = resolver.localModelDirectory(repoId: resource) else {
                throw MLXServiceError.modelNotFoundInCache(resource)
            }
            resourceDirectory = downloaded
        }

        guard let sidecar = AFMMLXSpeculativeRuntimeResourceResolver.mtpSidecarPath(
            resourceDirectory: resourceDirectory
        ) else {
            throw MLXServiceError.loadFailed("MTP repository \(resource) has no model.safetensors or mtp.safetensors")
        }
        print("[\(ts())] [MTP] resolved head \(resource) -> \(sidecar)")
        return sidecar
    }

    private func mtpQuantization(for sidecarPath: String) -> (
        groupSize: Int, bits: Int, mode: QuantizationMode
    ) {
        let directory = URL(fileURLWithPath: sidecarPath).deletingLastPathComponent()
        return mtpQuantization(resourceDirectory: directory)
    }

    private func mtpQuantization(resourceDirectory directory: URL) -> (
        groupSize: Int, bits: Int, mode: QuantizationMode
    ) {
        guard let quantization = AFMMLXSpeculativeRuntimeResourceResolver.mtpQuantization(
            resourceDirectory: directory
        ) else {
            return (64, 4, .affine)
        }

        let mode: QuantizationMode
        switch quantization.mode {
        case "mxfp4": mode = .mxfp4
        case "mxfp8": mode = .mxfp8
        case "nvfp4": mode = .nvfp4
        default: mode = .affine
        }
        return (quantization.groupSize, quantization.bits, mode)
    }

    static func modelConfiguration(
        directory: URL,
        qwenNGramTableURL: URL?,
        qwenNGramResidency: AFMMLXQwenNGramResidency = .mapped
    ) -> ModelConfiguration {
        // The explicit URL is AFM's opt-in override. Automatic resolution must
        // remain enabled because a self-contained Qwen checkpoint may declare
        // `ngram_table.file` as part of its intrinsic weight layout.
        ModelConfiguration(
            directory: directory,
            qwenNGramTableURL: qwenNGramTableURL,
            qwenNGramResidency: QwenNGramResidencyPolicy(
                rawValue: qwenNGramResidency.rawValue) ?? .mapped)
    }

    public func ensureLoaded(
        model rawModel: String,
        progress: (@Sendable (Progress) -> Void)? = nil,
        stage: (@Sendable (MLXLoadStage) -> Void)? = nil,
        countOperation: Bool = true
    ) async throws -> String {
        try QwenMTPExecutionProfile.validate(environment: ProcessInfo.processInfo.environment)
        var didBeginOperation = false
        if countOperation {
            try beginOperation()
            didBeginOperation = true
        }
        defer {
            if didBeginOperation {
                endOperation()
            }
        }

        let modelID = normalizeModel(rawModel)
        guard !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw MLXServiceError.invalidModel(rawModel)
        }
        stage?(.checkingCache)

        if let cached = withStateLock({ () -> (String, ModelContainer)? in
            guard !modelSwitchInProgress,
                  let container = currentContainer,
                  AFMMLXMTPRuntimePolicy.canReuseLoadedModel(
                    loadedModelID: currentModelID,
                    requestedModelID: modelID,
                    mtpEnabled: mtpEnabled,
                    bindingModelID: currentMTPBinding?.modelID
                  ) else { return nil }
            return (modelID, container)
        }) {
            stage?(.ready)
            return cached.0
        }

        // A scheduler permanently captures its model, tokenizer, and processor.
        // Before loading a replacement container, detach the prior scheduler as
        // one atomic admission boundary. Replacing a model with live work would
        // either corrupt routing or retain two large model graphs, so fail with
        // the ordinary capacity signal and let the caller retry after drain.
        let retiringScheduler = try withStateLock { () -> BatchScheduler? in
            guard !modelSwitchInProgress else {
                throw MLXServiceError.serverBusy(max(1, maxConcurrent))
            }
            let hasLoadedRuntime = currentContainer != nil || currentModelID != nil
            if hasLoadedRuntime {
                let schedulerWork = scheduler?.activeSlotCount ?? 0
                let serialWork = _serialAdmissionState.withLock { $0.running }
                guard activeOperations <= 1,
                      schedulerWork == 0,
                      serialWork == 0
                else {
                    throw MLXServiceError.serverBusy(max(1, maxConcurrent))
                }
            }

            modelSwitchInProgress = true
            let retiring = scheduler
            scheduler = nil
            schedulerModelID = nil
            return retiring
        }
        var replacementReady = false
        defer {
            var cacheToInvalidate: RadixTreeCache?
            withStateLock {
                if !replacementReady {
                    // The previous scheduler has already been retired. Leaving
                    // its container published would silently reopen a different
                    // serial runtime after a failed replacement load.
                    currentContainer = nil
                    currentModelID = nil
                    currentModelArchitecture = nil
                    currentVisionQualification = nil
                    currentModelFactory = nil
                    currentRuntimeDescriptor = nil
                    currentToolCallFormat = nil
                    currentMTPBinding = nil
                    scheduler = nil
                    schedulerModelID = nil
                    cacheToInvalidate = radixCache
                    radixCache = nil
                    glmMTPPromptReplayCache?.invalidateAll()
                    glmMTPPromptReplayCache = nil
                    qwenSerialMTPPromptReplayCache?.removeAll()
                    qwenSerialMTPPromptReplayCache = nil
                }
                modelSwitchInProgress = false
            }
            cacheToInvalidate?.invalidateAll()
        }
        if let retiringScheduler {
            await retiringScheduler.shutdown()
        }

        // Loading priority:
        // 1. Absolute/relative path — use directly (no cache or download)
        // 2. Any complete local cache snapshot (AFM or Hugging Face)
        // 3. Hugging Face Hub download/resume when no complete snapshot exists
        let directory: URL
        if modelID.hasPrefix("/") || modelID.hasPrefix("./") || modelID.hasPrefix("..") {
            // Absolute or relative path — resolve directly
            guard let resolved = resolver.localModelDirectory(repoId: modelID) else {
                throw MLXServiceError.modelNotFoundInCache(modelID)
            }
            directory = resolved
        } else if let cached = resolver.localModelDirectory(repoId: modelID) {
            // A complete local snapshot is sufficient. Avoid network validation so
            // app-hosted inference remains fast and works offline after download.
            directory = cached
        } else {
            // No complete local snapshot — go through HubClient to resume/download.
            let parts = modelID.split(separator: "/", maxSplits: 1).map(String.init)
            let hfStyleName = "models--\(parts.count > 1 ? parts[0] : "mlx-community")--\(parts.count > 1 ? parts[1] : modelID)"
            let hfDir = Self.resolveHFHubCache().appendingPathComponent(hfStyleName)
            let isResume = FileManager.default.fileExists(atPath: hfDir.appendingPathComponent("blobs").path)
            stage?(isResume ? .resuming : .downloading)
            try await downloadModel(modelID: modelID, progress: progress)
            guard let resolved = resolver.localModelDirectory(repoId: modelID) else {
                throw MLXServiceError.modelNotFoundInCache(modelID)
            }
            directory = resolved
        }
        print("Model path: \(directory.path)")

        let modelArchitecture = try AFMMLXModelArchitecture.preflightConfiguration(
            in: directory,
            modelID: modelID
        )
        let visionQualification = visionAssetValidator.qualify(
            modelDirectory: directory,
            architecture: modelArchitecture
        )
        try ensureGPUConfigured(for: modelArchitecture)

        // Qwen 3.8 publishes its small MTP head separately from the base model.
        // Explicit MTP resolves synchronously and fails closed. Disabled-MTP
        // startup only checks local resources; a missing sidecar is prefetched
        // asynchronously after the base model is ready.
        // A local DFlash2 directory explicitly overrides an embedded head.
        // Never infer this from a target name or download a drafter implicitly.
        let draftDirectory: URL? = {
            guard mtpEnabled, ["qwen4_moe", "muse_glimmer"].contains(modelArchitecture.canonicalModelType),
                  let id = mtpModelID,
                  let url = resolver.localFilesystemURLIfExists(NSString(string: id).expandingTildeInPath),
                  Qwen4ExpMTPGenerator.isDFlashDirectory(url) else { return nil }
            return url
        }()
        if mtpEnabled, modelArchitecture.canonicalModelType == "muse_glimmer", draftDirectory == nil {
            throw MLXServiceError.loadFailed(
                "Muse requires --mtp-model pointing to a local Muse Glimmer 1.5 DFlash2 assistant directory")
        }
        let usesEmbeddedMTP = draftDirectory == nil && AFMMLXMTPRuntimePolicy.usesEmbeddedHead(
            canonicalModelType: modelArchitecture.canonicalModelType,
            embeddedAssetsPresent: AFMMLXSpeculativeModelCompatibility.hasEmbeddedAssets(
                modelDirectory: directory))
        if mtpEnabled && usesEmbeddedMTP,
           modelArchitecture.canonicalModelType == "glm5_next",
           mtpDepth != 1
        {
            throw MLXServiceError.loadFailed(
                "GLM-5.3 has one qualified NextN predictor; use --mtp-depth 1 (requested \(mtpDepth))"
            )
        }
        let resolvedMTPSidecar: String?
        if let draftDirectory {
            resolvedMTPSidecar = draftDirectory.appendingPathComponent("model.safetensors").path
        } else if usesEmbeddedMTP {
            resolvedMTPSidecar = nil
        } else {
            do {
                resolvedMTPSidecar = try await resolveMTPHead(
                    baseModelDirectory: directory,
                    progress: progress,
                    stage: stage,
                    allowDownload: AFMMLXMTPRuntimePolicy.allowSynchronousSidecarDownload(
                        mtpEnabled: mtpEnabled
                    )
                )
            } catch {
                if mtpEnabled {
                    throw error
                }
                resolvedMTPSidecar = nil
                print("[\(ts())] [MTP] optional head prefetch failed (\(error)); continuing with AR")
            }
        }
        if mtpEnabled && resolvedMTPSidecar == nil && !usesEmbeddedMTP {
            throw MLXServiceError.loadFailed(
                "MTP was requested, but no compatible sidecar could be resolved for \(modelID)"
            )
        }

        if mtpEnabled, draftDirectory == nil, modelArchitecture.canonicalModelType == "qwen4_moe",
           let path = resolvedMTPSidecar,
           !AFMMLXSpeculativeModelCompatibility.validQwen4Sidecar(
               URL(fileURLWithPath: path), base: directory) {
            throw MLXServiceError.loadFailed(
                "Qwen4 requires a matching native BF16 mtp.* head. Check --mtp-model.")
        }

        var config = Self.modelConfiguration(
            directory: directory,
            qwenNGramTableURL: nil,
            qwenNGramResidency: qwenNGramResidency)
        // Auto-detect tool call format from model type (vendor LLMModelFactory lost this code)
        var detectedFormat = inferToolCallFormat(directory: directory)
        if let fmt = detectedFormat {
            print("[\(ts())] [ToolCallParser] Auto-detected format: \(fmt) (from model_type)")
        } else {
            print("[\(ts())] [ToolCallParser] No tool call format detected for this model")
        }
        // --tool-call-parser override: force format for the specified parser
        if let parser = toolCallParser {
            if Self.isToolCallParserDisabled(parser) {
                detectedFormat = nil
            } else if Self.shouldBypassAdaptiveXMLParser(parser: parser, format: detectedFormat) {
                print("[\(ts())] [ToolCallParser] \(Self.gemma4AdaptiveXMLBypassLog)")
            } else {
                switch parser {
                case "qwen3_xml", "afm_adaptive_xml":
                    detectedFormat = .xmlFunction
                case "hermes", "llama3_json", "mistral":
                    detectedFormat = .json
                case "gemma":
                    detectedFormat = .gemma
                default:
                    break
                }
            }
            print("[\(ts())] [ToolCallParser] --tool-call-parser override: \(parser) → \(String(describing: detectedFormat))")
        }
        config.toolCallFormat = Self.generationToolCallFormat(
            configuredParser: toolCallParser,
            detectedFormat: detectedFormat
        )
        stage?(.loadingModel)

        // Loading strategy:
        // --vlm flag: force VLM factory (for models that need vision processing)
        // Otherwise: try LLM first (faster for dual-capable models like Qwen3.5-35B-A3B),
        //            fall back to VLM for vision-only model types (qwen3_vl, lfm2_vl, etc.)
        //
        // VLM-only guard: if text_config exists but lacks key architecture fields
        // (num_attention_heads, head_dim), the LLM model will use wrong defaults
        // and crash (e.g. gemma-3 VLM). Skip LLM and go straight to VLM.
        try Self.validateForcedVisionSelection(
            forceVLM: forceVLM,
            modelID: modelID,
            qualification: visionQualification
        )
        let policyFactory = AFMMLXModelFactoryPolicy.initialFactory(
            forceVLM: forceVLM,
            architecture: modelArchitecture,
            visionQualification: visionQualification
        )
        let selectedFactory = AFMMLXMTPRuntimePolicy.loadingFactory(
            selected: policyFactory,
            mtpEnabled: mtpEnabled,
            usesEmbeddedGLMHead: usesEmbeddedMTP)
        print(
            "[\(ts())] [ModelArchitecture] declared=\(modelArchitecture.modelType) "
                + "canonical=\(modelArchitecture.canonicalModelType) "
                + "vision=\(modelArchitecture.isVisionConfiguration) "
                + "factory=\(selectedFactory == .vlm ? "VLM" : "LLM")"
        )
        if visionQualification.declaresVision && !visionQualification.isAssetUsable {
            print(
                "[\(ts())] [VisionAssets] optional vision unavailable: "
                    + visionQualification.missingAssetNames.joined(separator: ", ")
                    + "; preserving text startup"
            )
        }
        do {
            let loaded: ModelContainer
            var actualFactory = selectedFactory
            if modelArchitecture.canonicalModelType == "deepseek_v41" {
                loaded = try await DeepseekV41Model.load(directory: directory, configuration: config)
            } else if selectedFactory == .vlm {
                loaded = try await VLMModelFactory.shared.loadContainer(configuration: config)
            } else {
                do {
                    loaded = try await LLMModelFactory.shared.loadContainer(configuration: config)
                } catch let llmError {
                    print("[\(ts())] [MLX] LLM factory load failed for \(modelID): \(llmError)")
                    guard AFMMLXModelFactoryPolicy.allowsVLMFallback(
                        architecture: modelArchitecture,
                        visionQualification: visionQualification
                    ) else {
                        print(
                            "[\(ts())] [VisionAssets] skipping unsafe VLM fallback; "
                                + "required assets are unavailable"
                        )
                        throw llmError
                    }
                    // LLM factory failed — try VLM factory as fallback
                    do {
                        loaded = try await VLMModelFactory.shared.loadContainer(configuration: config)
                        actualFactory = .vlm
                        print("[\(ts())] [MLX] Loaded \(modelID) with VLM fallback")
                    } catch let vlmError {
                        print("[\(ts())] [MLX] VLM fallback also failed for \(modelID): \(vlmError)")
                        throw llmError
                    }
                }
            }
            if actualFactory != selectedFactory {
                print("[\(ts())] [ModelArchitecture] actualFactory=VLM (LLM fallback)")
            }
            // Load speculative resources only after the base model has loaded.
            // Qwen Next and GLM load native predictors from their main
            // checkpoint. Earlier Qwen generations continue using sidecars.
            var loadedMTPBinding: MTPGeneratorBinding?
            if mtpEnabled {
                if let draftDirectory {
                    let backoff = enablePrefixCaching && kvBits == nil
                        ? BatchScheduler.qwenARReplayBackoffTokenCount(
                            ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_BACKOFF"]) : 0
                    let policy = AFMMLXMTPRuntimePolicy.qwenNextVerificationPolicy()
                    loadedMTPBinding = try await loaded.perform {
                        (context: ModelContext) async throws -> MTPGeneratorBinding in
                        if let muse = context.model as? MuseGlimmer {
                            let generator = try MuseGlimmerDraftGenerator(
                                model: muse, directory: draftDirectory, depth: mtpDepth)
                            print("[MTP] Muse Glimmer DFlash2 loaded for greedy text, depth \(generator.depth)")
                            return MTPGeneratorBinding(modelID: modelID, generator: .muse(generator))
                        }
                        let generator: Qwen4ExpMTPGenerator
                        if let qwen = context.model as? Qwen4ExpModel {
                            generator = try Qwen4ExpMTPGenerator(model: qwen,
                                dflashDirectory: draftDirectory, depth: mtpDepth, promptBackoff: backoff, verificationPolicy: policy)
                        } else if let vlm = context.model as? Qwen4ExpVL {
                            generator = try vlm.makeDFlashGenerator(directory: draftDirectory,
                                depth: mtpDepth, promptBackoff: backoff, verificationPolicy: policy)
                        } else {
                            throw MLXServiceError.loadFailed("DFlash2 requires the Qwen4 MoE target")
                        }
                        print("[MTP] Qwen4 DFlash2 loaded for text, depth \(generator.depth), verifier \(policy)")
                        return MTPGeneratorBinding(modelID: modelID, generator: .qwenNext(generator))
                    }
                } else if usesEmbeddedMTP {
                    guard let runtimeModelKind = AFMMLXMTPRuntimePolicy.compatibleModelKind(
                        mtpEnabled: mtpEnabled,
                        factory: actualFactory,
                        canonicalModelType: modelArchitecture.canonicalModelType
                    ) else {
                        throw MLXServiceError.loadFailed(
                            "Embedded MTP requires a compatible text or vision architecture")
                    }
                    let quantization = mtpQuantization(resourceDirectory: directory)
                    loadedMTPBinding = try await loaded.perform {
                        (context: ModelContext) async throws -> MTPGeneratorBinding in
                        switch runtimeModelKind {
                        case .deepseekEmbedded:
                            guard let deepseek = context.model as? DeepseekV4Model,
                                  deepseek.supportsEmbeddedDSpark
                            else {
                                throw MLXServiceError.loadFailed(
                                    "DeepSeek V4 checkpoint advertises DSpARK but its embedded stages are incomplete")
                            }
                            let generator = DeepseekV4DSparkGenerator(model: deepseek)
                            print("[\(ts())] [MTP] DeepSeek V4 embedded DSpARK stages loaded — speculative decoding enabled (draft \(generator.draftLimit))")
                            return MTPGeneratorBinding(
                                modelID: modelID, generator: .deepseek(generator))

                        case .glmEmbedded:
                            let generator: GLM5NextMTPGenerator?
                            let containerKind: String
                            if let glm = context.model as? GLM5NextModel {
                                try glm.loadEmbeddedMTP(modelDirectory: directory)
                                generator = GLM5NextMTPGenerator(model: glm, depth: mtpDepth)
                                containerKind = "text"
                            } else if let glm = context.model as? GLM5NextVLModel {
                                try glm.loadEmbeddedMTP(modelDirectory: directory)
                                generator = glm.makeEmbeddedMTPGenerator(depth: mtpDepth)
                                containerKind = "vision"
                            } else {
                                throw MLXServiceError.loadFailed(
                                    "GLM embedded MTP selected, but loaded \(type(of: context.model))")
                            }
                            guard let generator else {
                                throw MLXServiceError.loadFailed(
                                    "GLM checkpoint advertises MTP but its embedded NextN layer is incomplete")
                            }
                            print("[\(ts())] [MTP] GLM embedded NextN layer loaded into \(containerKind) container — self-speculative text decoding enabled (depth 1)")
                            return MTPGeneratorBinding(
                                modelID: modelID, generator: .glm(generator))

                        case .qwenNextText:
                            guard let qwen = context.model as? Qwen4ExpModel else {
                                throw MLXServiceError.loadFailed(
                                    "Qwen Next embedded MTP selected, but loaded \(type(of: context.model))")
                            }
                            let head = try qwen.loadEmbeddedMTPHead(
                                modelDirectory: directory,
                                groupSize: quantization.groupSize,
                                bits: quantization.bits,
                                mode: quantization.mode)
                            let verificationPolicy =
                                AFMMLXMTPRuntimePolicy.qwenNextVerificationPolicy()
                            let generator = Qwen4ExpMTPGenerator(
                                model: qwen, head: head, depth: mtpDepth,
                                verificationPolicy: verificationPolicy)
                            print("[\(ts())] [MTP] Qwen Next in-checkpoint head loaded — self-speculative decoding enabled (depth \(mtpDepth))")
                            return MTPGeneratorBinding(
                                modelID: modelID, generator: .qwenNext(generator))

                        case .qwenNextVision:
                            guard let qwen = context.model as? Qwen4ExpVL else {
                                throw MLXServiceError.loadFailed(
                                    "Qwen Next vision MTP selected, but loaded \(type(of: context.model))")
                            }
                            let verificationPolicy =
                                AFMMLXMTPRuntimePolicy.qwenNextVerificationPolicy()
                            let generator = try qwen.makeEmbeddedMTPGenerator(
                                modelDirectory: directory,
                                depth: mtpDepth,
                                groupSize: quantization.groupSize,
                                bits: quantization.bits,
                                mode: quantization.mode,
                                verificationPolicy: verificationPolicy)
                            print("[\(ts())] [MTP] Qwen Next in-checkpoint head loaded through vision container — self-speculative text decoding enabled (depth \(mtpDepth))")
                            return MTPGeneratorBinding(
                                modelID: modelID, generator: .qwenNext(generator))

                        case .qwenText, .qwenVision:
                            throw MLXServiceError.loadFailed(
                                "Sidecar Qwen MTP cannot use the embedded-head path")
                        }
                    }
                } else if let sidecar = resolvedMTPSidecar {
                    do {
                        guard let runtimeModelKind = AFMMLXMTPRuntimePolicy.compatibleModelKind(
                            mtpEnabled: mtpEnabled,
                            factory: actualFactory,
                            canonicalModelType: modelArchitecture.canonicalModelType
                        ) else {
                            throw MLXServiceError.loadFailed(
                                "MTP head requires a compatible Qwen text or vision architecture"
                            )
                        }
                        let quantization = mtpQuantization(for: sidecar)
                        // Select the ModelContext overload explicitly. The dependency also
                        // exposes a deprecated (model, tokenizer) overload, and Swift can
                        // otherwise choose it while type-checking this Sendable binding.
                        loadedMTPBinding = try await loaded.perform {
                            (context: ModelContext) async throws -> MTPGeneratorBinding in
                            switch runtimeModelKind {
                            case .qwenText:
                                guard let qwen = context.model as? Qwen3_5MoEModel else {
                                    throw MLXServiceError.loadFailed(
                                        "Qwen text MTP selected, but loaded \(type(of: context.model))"
                                    )
                                }
                                let head = try qwen.loadMTPHead(
                                    sidecarPath: sidecar,
                                    groupSize: quantization.groupSize,
                                    bits: quantization.bits,
                                    mode: quantization.mode
                                )
                                let generator = Qwen3_5MoEMTPGenerator(
                                    model: qwen,
                                    head: head,
                                    depth: mtpDepth
                                )
                                print("[\(ts())] [MTP] head loaded — self-speculative decoding enabled (depth \(mtpDepth))")
                                if maxConcurrent >= 2 {
                                    print("[\(ts())] [MTP] eligible speculative requests bypass the batch scheduler; incompatible concurrent requests use AR decode")
                                }
                                return MTPGeneratorBinding(
                                    modelID: modelID,
                                    generator: .llm(generator)
                                )
                            case .qwenVision:
                                guard let qwen = context.model as? Qwen3_5MoEVL else {
                                    throw MLXServiceError.loadFailed(
                                        "Qwen vision MTP selected, but loaded \(type(of: context.model))"
                                    )
                                }
                                let head = try qwen.loadMTPHead(
                                    sidecarPath: sidecar,
                                    groupSize: quantization.groupSize,
                                    bits: quantization.bits,
                                    mode: quantization.mode
                                )
                                let generator = MTPGenerator(
                                    model: qwen,
                                    head: head,
                                    depth: mtpDepth
                                )
                                print("[\(ts())] [MTP] Qwen vision head loaded — self-speculative text decoding enabled (depth \(mtpDepth))")
                                if maxConcurrent >= 2 {
                                    print("[\(ts())] [MTP] eligible speculative requests bypass the batch scheduler; incompatible concurrent requests use AR decode")
                                }
                                return MTPGeneratorBinding(
                                    modelID: modelID,
                                    generator: .vlm(generator)
                                )
                            case .qwenNextText:
                                guard let qwen = context.model as? Qwen4ExpModel else {
                                    throw MLXServiceError.loadFailed(
                                        "Qwen Next MTP selected, but loaded \(type(of: context.model))"
                                    )
                                }
                                let head = try qwen.loadMTPHead(
                                    sidecarPath: sidecar,
                                    groupSize: quantization.groupSize,
                                    bits: AFMMLXMTPRuntimePolicy.qwenNextMTPHeadBits(
                                        configuredBits: quantization.bits
                                    ),
                                    mode: quantization.mode
                                )
                                let verificationPolicy =
                                    AFMMLXMTPRuntimePolicy.qwenNextVerificationPolicy()
                                let generator = Qwen4ExpMTPGenerator(
                                    model: qwen,
                                    head: head,
                                    depth: mtpDepth,
                                    verificationPolicy: verificationPolicy
                                )
                                let verificationLabel = verificationPolicy
                                    == .strictSingletonEquivalent
                                    ? "strict-singleton-equivalent"
                                    : "batched"
                                print("[\(ts())] [MTP] Qwen Next native head loaded — self-speculative decoding enabled (depth \(mtpDepth), verifier \(verificationLabel))")
                                if maxConcurrent >= 2 {
                                    print("[\(ts())] [MTP] concurrent/batch scheduler uses AR decode; serial requests use MTP")
                                }
                                return MTPGeneratorBinding(
                                    modelID: modelID,
                                    generator: .qwenNext(generator)
                                )
                            case .qwenNextVision:
                                guard let qwen = context.model as? Qwen4ExpVL else {
                                    throw MLXServiceError.loadFailed("Expected a Qwen Next vision container")
                                }
                                let generator = try qwen.makeSidecarMTPGenerator(
                                    path: sidecar, depth: mtpDepth, groupSize: quantization.groupSize,
                                    bits: AFMMLXMTPRuntimePolicy.qwenNextMTPHeadBits(
                                        configuredBits: quantization.bits),
                                    mode: quantization.mode,
                                    verificationPolicy: AFMMLXMTPRuntimePolicy.qwenNextVerificationPolicy())
                                print("[MTP] Qwen vision sidecar enabled for text only, depth \(mtpDepth)")
                                return MTPGeneratorBinding(modelID: modelID, generator: .qwenNext(generator))
                            case .glmEmbedded:
                                throw MLXServiceError.loadFailed(
                                    "GLM embedded MTP must not resolve a sidecar"
                                )
                            case .deepseekEmbedded:
                                throw MLXServiceError.loadFailed(
                                    "DeepSeek V4 embedded DSpARK must not resolve a sidecar"
                                )
                            }
                        }
                    } catch {
                        throw MLXServiceError.loadFailed("MTP head load failed: \(error)")
                    }
                } else {
                    throw MLXServiceError.loadFailed(
                        "MTP was requested, but no compatible sidecar could be resolved for \(modelID)"
                    )
                }
            } else if usesEmbeddedMTP {
                print("[\(ts())] [MTP] embedded native predictor available; pass --mtp to enable serial speculative decoding")
            } else if resolvedMTPSidecar != nil {
                print("[\(ts())] [MTP] matching head cached; pass --mtp to enable serial speculative decoding")
            }

            let declaredDescriptor = AFMMLXModelDescriptor.describe(
                modelID: modelID,
                resolver: resolver
            )
            let runtimeDescriptor = AFMMLXRuntimeVisionPolicy.runtimeDescriptor(
                declared: declaredDescriptor,
                architecture: modelArchitecture,
                qualification: visionQualification,
                factory: actualFactory,
                mtpEnabled: mtpEnabled,
                mtpBindingModelID: loadedMTPBinding?.modelID,
                concurrentServing: maxConcurrent >= 2
            )

            // Publish the container and its qualified runtime state as one change.
            // If a later qualification step fails, the outer transaction clears
            // this replacement rather than reopening the retired prior runtime.
            withStateLock {
                currentContainer = loaded
                currentModelID = modelID
                currentModelArchitecture = modelArchitecture
                currentVisionQualification = visionQualification
                currentModelFactory = actualFactory
                currentRuntimeDescriptor = runtimeDescriptor
                currentToolCallFormat = detectedFormat
                currentMTPBinding = loadedMTPBinding
            }

            if AFMMLXMTPRuntimePolicy.shouldPrefetchInBackground(
                mtpEnabled: mtpEnabled,
                resolvedSidecar: resolvedMTPSidecar,
                automaticRepositoryID:
                    AFMMLXSpeculativeRuntimeResourceResolver.automaticMTPRepositoryID(
                        modelDirectory: directory
                    )
            ) {
                Task { [weak self] in
                    guard let self else { return }
                    do {
                        _ = try await self.resolveMTPHead(
                            baseModelDirectory: directory,
                            progress: nil,
                            stage: nil,
                            allowDownload: true
                        )
                        print("[\(ts())] [MTP] matching head cached in background; pass --mtp on the next launch")
                    } catch {
                        print("[\(ts())] [MTP] optional background prefetch failed (\(error))")
                    }
                }
            }
            // EAGLE3: if a drafter path was given and the verifier is a dense Gemma4 text model,
            // load the drafter. Silently no-op otherwise (falls back to AR).
            if let drafterPath = eagle3DrafterPath {
                if FileManager.default.fileExists(atPath: drafterPath + "/config.json") {
                    do {
                        let drafter = try Gemma4Eagle3Drafter.load(directory: drafterPath)
                        let isGemma4 = try await loaded.perform { context in
                            context.model is Gemma4Model
                        }
                        if isGemma4 {
                            Eagle3Runtime.shared.install(drafter: drafter)
                            print("[\(ts())] [EAGLE3] drafter loaded from \(drafterPath) — speculative decoding enabled")
                        } else {
                            print("[\(ts())] [EAGLE3] verifier is not a dense Gemma4 text model — EAGLE3 disabled")
                        }
                    } catch {
                        print("[\(ts())] [EAGLE3] drafter load failed (\(error)) — falling back to AR")
                    }
                } else {
                    print("[\(ts())] [EAGLE3] no config.json at \(drafterPath) — EAGLE3 disabled (AR decode)")
                }
            }
            // Detect think start/end tags from tokenizer vocabulary
            // Run the tokenizer-vocabulary inspection inside `perform` so the
            // non-Sendable ModelContext never crosses the isolation boundary.
            try await loaded.perform { context in
                let knownThinkPairs: [(start: String, end: String)] = [
                    ("<|inner_prefix|>", "<|inner_suffix|>"),  // Apertus deliberation
                    ("<|channel>", "<channel|>"),  // Gemma 4 channel-based thinking
                    ("<think>", "</think>"),
                    ("<|think|>", "<|/think|>"),
                    ("<reasoning>", "</reasoning>"),
                    ("<|START_THINKING|>", "<|END_THINKING|>"),  // Cohere (North / cohere2_moe)
                ]
                // Check if a string is a single token in the vocabulary (not decomposed into subwords)
                func isSingleToken(_ s: String, _ tokenizer: any Tokenizer) -> Bool {
                    let ids = tokenizer.encode(text: s)
                    // A real single-vocab-entry token encodes to exactly 1 token
                    // (some tokenizers add BOS, so allow 1 or 2 with the token being the last)
                    return ids.count == 1 || (ids.count == 2 && tokenizer.decode(tokens: [ids.last!]) == s)
                }
                let hasGenericThinkTokenPair =
                    context.tokenizer.convertTokenToId("<think>") != nil
                    && context.tokenizer.convertTokenToId("</think>") != nil
                for pair in knownThinkPairs {
                    let isPresent = isSingleToken(pair.start, context.tokenizer)
                        && isSingleToken(pair.end, context.tokenizer)
                    if isPresent {
                        self.thinkStartTag = pair.start
                        self.thinkEndTag = pair.end
                        if debugLogging {
                            print("[\(ts())] [Think] Detected think tags: \(pair.start) / \(pair.end)")
                        }
                        break
                    }
                }
                // mlx-lm 0.31.x infers thinking from generic <think></think>
                // vocabulary entries and therefore injects enable_thinking=true
                // before rendering Apertus. The checkpoint also has native inner
                // deliberation markers, which AFM prefers for extraction, but the
                // default template value must match the reference runtime for
                // output-parity comparisons. Explicit request/default overrides
                // and --no-think continue to win later in prompt construction.
                if modelArchitecture.canonicalModelType == "apertus",
                    hasGenericThinkTokenPair
                {
                    var kwargs = self.defaultChatTemplateKwargs ?? [:]
                    if kwargs["enable_thinking"] == nil {
                        kwargs["enable_thinking"] = true
                        self.defaultChatTemplateKwargs = kwargs
                        if debugLogging {
                            print("[\(ts())] [Think] Auto-enabled Apertus deliberation for mlx-lm template parity")
                        }
                    }
                }
                // Gemma 4 channel-based thinking: auto-enable so the template
                // wraps reasoning in <|channel>...<channel|> tags (extractable).
                // Without this, the model still thinks but as plain text with no markers.
                if self.thinkStartTag == "<|channel>" {
                    var kwargs = self.defaultChatTemplateKwargs ?? [:]
                    if kwargs["enable_thinking"] == nil {
                        kwargs["enable_thinking"] = true
                        self.defaultChatTemplateKwargs = kwargs
                        if debugLogging {
                            print("[\(ts())] [Think] Auto-enabled Gemma 4 channel thinking")
                        }
                    }
                }
                if self.thinkStartTag == nil && debugLogging {
                    print("[\(ts())] [Think] No think tokens found in vocabulary")
                }
            }
            // Detect harmony channel format (gpt-oss). When set, the controller
            // routes <|channel|>analysis|message|> ... <|end|> to reasoning_content
            // and <|channel|>final|message|> ... <|return|>/<|end|> to content. (#121)
            self.harmonyChannels = false
            self.responseChannelFormat = .none
            self.builtinChatTemplate = nil
            self.nativeToolJSONChatTemplate = Self.nativeToolJSONChatTemplate(directory: directory)
            self.nativeTemplates = MLXHistoryTemplatePolicy.nativeTemplates(directory: directory)
            self.forceSerialGeneration = false
            // Reset implicit stops here (not only in the model_type else-branch) so a
            // subsequent load whose config.json is missing/unparsable can't inherit the
            // previous model's stops (e.g. cohere2_moe's <|END_TEXT|>).
            self.implicitStopSequences = []
            self.structuralStripTags = []
            if let modelDir = self.resolver.localModelDirectory(repoId: modelID) {
                let configURL = modelDir.appendingPathComponent("config.json")
                if let data = try? Data(contentsOf: configURL),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let modelType = (json["model_type"] as? String)?.lowercased() {
                    if modelType == "gpt_oss" {
                        self.harmonyChannels = true
                        self.responseChannelFormat = .harmony
                        if debugLogging {
                            print("[\(ts())] [Harmony] Detected gpt_oss model — enabling channel parsing")
                        }
                    }
                    if modelType == "muse_glimmer" {
                        self.responseChannelFormat = .muse
                        if debugLogging {
                            print("[\(ts())] [ResponseTemplate] Detected Muse response channels — routing to=self to reasoning_content and to=user to content")
                        }
                    }
                    if modelType == "qwen4_moe",
                       let template = try? String(
                        contentsOf: modelDir.appendingPathComponent("chat_template.jinja"),
                        encoding: .utf8),
                       template.contains("for call in message.get('tool_calls')") {
                        // swift-jinja reserves call. Rename only the loop variable
                        // and its references, preserving the model's prompt text.
                        self.builtinChatTemplate = template
                            .replacingOccurrences(of: "for call in message.get", with: "for entry in message.get")
                            .replacingOccurrences(of: "if call is mapping and call.get", with: "if entry is mapping and entry.get")
                            .replacingOccurrences(of: "[call.id | string]", with: "[entry.id | string]")
                    }
                    if modelType == "glm5_next" || modelType == "glm5_next_text" {
                        self.builtinChatTemplate = Self.swiftJinjaCompatibleGLM5NextTemplate(
                            directory: modelDir)
                    }
                    if Self.requiresSerialGeneration(canonicalModelType: modelArchitecture.canonicalModelType),
                       !(modelArchitecture.canonicalModelType == "deepseek_v41"
                         && ProcessInfo.processInfo.environment["AFM_V41_BATCH"] == "1") {
                        self.forceSerialGeneration = true
                        if debugLogging {
                            print("[\(ts())] [BatchScheduler] \(modelArchitecture.canonicalModelType) — forcing serial generation (batch decode unvalidated)")
                        }
                    }
                    // Cohere's cohere2_moe ships a chat template swift-jinja can't parse
                    // (block-set/namespace/macros). Use a built-in minimal template.
                    if modelType == "cohere2_moe" {
                        self.builtinChatTemplate = Self.cohere2MoeTemplate
                        self.implicitStopSequences = ["<|END_TEXT|>"]
                        // The model wraps its answer in <|START_TEXT|>…<|END_TEXT|> after the
                        // thinking block; <|START_TEXT|> would otherwise leak into content. (#148)
                        self.structuralStripTags = ["<|START_TEXT|>", "<|END_TEXT|>"]
                        // Cohere reasoning models are trained to always think: with the
                        // template's thinking block pre-closed they still reason, but as
                        // plain text followed by a stray <|END_THINKING|><|START_TEXT|>
                        // re-emission that corrupts content. Default thinking on so the
                        // model emits <|START_THINKING|> itself and reasoning is extracted
                        // cleanly — same rationale as the Gemma 4 channel auto-enable
                        // above. Explicit enable_thinking=false still pre-closes. (#148)
                        if self.thinkStartTag == "<|START_THINKING|>" {
                            var kwargs = self.defaultChatTemplateKwargs ?? [:]
                            if kwargs["enable_thinking"] == nil {
                                kwargs["enable_thinking"] = true
                                self.defaultChatTemplateKwargs = kwargs
                                if debugLogging {
                                    print("[\(ts())] [Think] Auto-enabled Cohere thinking (cohere2_moe)")
                                }
                            }
                        }
                        // cohere2_moe's mixed sliding/full attention (RotatingKVCache on the
                        // sliding layers, NoPE on the full layers) is corrupted by batched decode
                        // under BatchScheduler: output degenerates into repeated "thinking" text
                        // and leaks <|END_THINKING|>/<|START_TEXT|> in a position-dependent way
                        // (verified — some batch slots stay clean, others garble). Force serial
                        // generation until the batched attention path is validated for this arch.
                        // (Prefix caching IS correct here — KVCacheSimple full layers + sub-window
                        // RotatingKVCache reuse verified producing cache hits with correct output —
                        // so it is left enabled.)
                        if debugLogging {
                            print("[\(ts())] [ChatTemplate] cohere2_moe — built-in template; forcing serial generation (batch decode unvalidated)")
                        }
                    }
                }
            }
            // Register implicit stops as token-level extra-EOS tokens so the vendor
            // generate loop halts AT the token and never decodes it into the text
            // stream. String-level stop-sequence matching alone leaks these special
            // tokens in the streaming path (the detokenizer re-emits the buffered
            // tail when the special token is rendered) — token-level EOS avoids that
            // entirely and works identically for streaming and non-streaming.
            // (cohere2_moe: <|END_TEXT|>.) Must run AFTER model_type detection sets
            // implicitStopSequences above.
            if !self.implicitStopSequences.isEmpty {
                let stops = self.implicitStopSequences
                await loaded.update { context in
                    context.configuration.extraEOSTokens.formUnion(stops)
                }
                if debugLogging {
                    await loaded.perform { context in
                        for s in stops {
                            let id = context.tokenizer.convertTokenToId(s)
                            print("[\(ts())] [EOS] extra-EOS \(s) -> id=\(String(describing: id))")
                        }
                    }
                }
            }
            self.radixCache?.invalidateAll()
            // V4.1 caches include request-local CED state and host token history.
            if self.enablePrefixCaching && modelArchitecture.canonicalModelType != "deepseek_v41" {
                self.radixCache = RadixTreeCache(
                    modelID: modelID,
                    maxEntries: 64,
                    debugLogging: debugLogging
                )
                print("[\(ts())] [PrefixCache] Radix tree prefix caching active (64 entries max)")
                // /metrics: expose radix fill as afm:radix_cache_fill_perc.
                // The closure captures `self` weakly so it doesn't extend
                // the service's lifetime; nil-check guards model unload.
                StatsAggregator.shared.registerRadixCacheFillReader { [weak self] in
                    self?.radixCache?.usageFraction ?? 0
                }
            } else {
                self.radixCache = nil
                print("[\(ts())] [PrefixCache] Prefix caching disabled")
            }
            if Self.shouldCreateGLMMTPReplayCache(
                prefixCaching: self.enablePrefixCaching,
                mtpEnabled: mtpEnabled,
                usesEmbeddedMTP: usesEmbeddedMTP),
               modelArchitecture.canonicalModelType == "glm5_next"
            {
                let environment = ProcessInfo.processInfo.environment
                let entryLimit = environment[
                    "AFM_GLM_MTP_REPLAY_CACHE_ENTRIES"
                ].flatMap(Int.init) ?? 1
                let promptLimit = environment[
                    "AFM_GLM_MTP_REPLAY_MAX_PROMPT_TOKENS"
                ].flatMap(Int.init) ?? 8_192
                let byteLimit = environment[
                    "AFM_GLM_MTP_REPLAY_CACHE_MAX_BYTES"
                ].flatMap(Int.init) ?? 4 * 1_024 * 1_024 * 1_024
                let boundedEntryLimit = min(max(1, entryLimit), 8)
                let boundedPromptLimit = min(max(1, promptLimit), 131_072)
                let boundedByteLimit = min(max(1, byteLimit), 32 * 1_024 * 1_024 * 1_024)
                self.glmMTPPromptReplayCache = GLM5NextMTPPromptReplayCache(
                    modelID: modelID,
                    maxEntries: boundedEntryLimit,
                    maxPromptTokens: boundedPromptLimit,
                    maxRetainedBytes: boundedByteLimit)
                print(
                    "[\(ts())] [GLM-MTPReplay] Exact prompt cache active "
                        + "(entries=\(boundedEntryLimit), max_prompt_tokens=\(boundedPromptLimit), "
                        + "max_bytes=\(boundedByteLimit))")
            } else {
                self.glmMTPPromptReplayCache?.invalidateAll()
                self.glmMTPPromptReplayCache = nil
            }
            let qwenReplayEnvironment = QwenMTPExecutionProfile.environment
            let qwenReplayMiB = min(4096, max(0,
                Int(qwenReplayEnvironment["AFM_QWEN_MTP_REPLAY_MIB"] ?? "0") ?? 0))
            if self.enablePrefixCaching && mtpEnabled
                && ["qwen4_exp", "qwen4_moe"].contains(modelArchitecture.canonicalModelType)
                && qwenReplayMiB > 0
            {
                // The serial Codex/tool prompt commonly exceeds the scheduler's
                // 4K replay default. Allow 16K here only under the selected
                // replay profile and retain the same hard byte budget.
                self.qwenSerialMTPPromptReplayCache = ExactPromptReplayCache(
                    maximumBytes: qwenReplayMiB * 1_024 * 1_024,
                    maximumPromptTokens: Self.qwenSerialMTPReplayPromptTokenLimit(
                        qwenReplayEnvironment["AFM_QWEN_MTP_REPLAY_MAX_TOKENS"]))
            } else {
                self.qwenSerialMTPPromptReplayCache?.removeAll()
                self.qwenSerialMTPPromptReplayCache = nil
            }
            // /metrics: expose total GPU memory pressure as
            // afm:gpu_cache_usage_perc — fraction of Metal's recommended
            // working set currently in active MLX allocations. This
            // includes model weights + KV cache + intermediate tensors,
            // so it's broader than vLLM's strict "KV pool fill" but is
            // the most useful single signal for "is afm running out of
            // VRAM?". Registered on every successful model load.
            let maxWorkingSetBytes = GPU.deviceInfo().maxRecommendedWorkingSetSize
            StatsAggregator.shared.registerGpuCacheUsageReader {
                guard maxWorkingSetBytes > 0 else { return 0 }
                let active = Double(GPU.activeMemory)
                return min(1.0, active / Double(maxWorkingSetBytes))
            }
            try registry.registerModel(modelID)
            replacementReady = true
            stage?(.ready)
            return modelID
        } catch {
            throw MLXServiceError.loadFailed("\(modelID): \(error.localizedDescription)")
        }
    }

    /// Encode text using the loaded model's tokenizer. (T1.6)
    /// Concurrent mode pulls from the scheduler's nonisolated tokenizer; serial
    /// mode dives into the container under its actor lock.
    /// Throws `MLXServiceError.noModelLoaded` if no model is currently loaded.
    public func tokenize(text: String) async throws -> [Int] {
        if let scheduler = withStateLock({
            schedulerModelID == currentModelID ? self.scheduler : nil
        }) {
            return scheduler.tokenizer.encode(text: text)
        }
        guard let container = withStateLock({ currentContainer }) else {
            throw MLXServiceError.noModelLoaded
        }
        return await container.perform { context in
            context.tokenizer.encode(text: text)
        }
    }

    /// Initialize the concurrent BatchScheduler by extracting model/tokenizer/processor
    /// from the container. Must be called after ensureLoaded() and only when maxConcurrent >= 2.
    public func initScheduler() async throws {
        guard maxConcurrent >= 2 else { return }
        // AFMMLXModel.load() is intentionally idempotent and may be called for
        // every request. Keep scheduler initialization idempotent as well:
        // replacing a live scheduler orphans its pending continuations and lets
        // several schedulers drive the same model concurrently.
        let matchingSchedulerExists = withStateLock {
            !modelSwitchInProgress
                && scheduler != nil
                && schedulerModelID == currentModelID
        }
        if matchingSchedulerExists { return }

        let staleScheduler = try withStateLock { () -> BatchScheduler? in
            guard !modelSwitchInProgress else {
                throw MLXServiceError.serverBusy(max(1, maxConcurrent))
            }
            guard let scheduler else { return nil }
            guard scheduler.activeSlotCount == 0 else {
                throw MLXServiceError.serverBusy(max(1, maxConcurrent))
            }
            self.scheduler = nil
            self.schedulerModelID = nil
            return scheduler
        }
        if let staleScheduler {
            await staleScheduler.shutdown()
        }
        if forceSerialGeneration {
            print("[\(ts())] Concurrent mode requested but model requires serial generation — running serially (correct output, requests serialized through model lock)")
            return
        }
        guard let runtime = withStateLock({ () -> (String, ModelContainer)? in
            guard !modelSwitchInProgress,
                  let currentModelID,
                  let currentContainer
            else { return nil }
            return (currentModelID, currentContainer)
        }) else {
            throw MLXServiceError.noModelLoaded
        }
        let prefixCaching = self.enablePrefixCaching
        let limit = self.maxConcurrent
        let qwenMTPBinding: MTPGeneratorBinding? = withStateLock {
            guard !modelSwitchInProgress,
                  let binding = currentMTPBinding, binding.modelID == runtime.0,
                  case .qwenNext = binding.generator
            else { return nil }
            return binding
        }
        let glmMTPGenerator: GLM5NextMTPGenerator? = withStateLock {
            guard case .glm(let generator)? = currentMTPBinding?.generator else {
                return nil
            }
            return generator
        }
        let glmMTPPromptReplayCache = withStateLock {
            self.glmMTPPromptReplayCache
        }
        // GLM MTP uses the exact-prompt replay cache above. The generic radix
        // tree does not retain the hidden-state/MTP boundary needed by this
        // model family, so avoid restoring partial AR prefixes alongside it.
        let schedulerPrefixCaching = Self.schedulerPrefixCaching(
            prefixCaching: prefixCaching,
            hasGLMMTPReplayCache: glmMTPPromptReplayCache != nil)
        if prefixCaching, glmMTPPromptReplayCache != nil {
            print(
                "[GLM-MTPReplay] Generic scheduler radix disabled; "
                    + "exact-prompt speculative replay remains active")
        }
        let sched = await runtime.1.perform { context -> BatchScheduler in
            // Cross the executor boundary through the existing model-identity
            // binding, not a new Sendable promise on the generator/session.
            let qwenMTPGenerator: Qwen4ExpMTPGenerator?
            if case .qwenNext(let generator)? = qwenMTPBinding?.generator {
                qwenMTPGenerator = generator
            } else {
                qwenMTPGenerator = nil
            }
            return BatchScheduler(
                model: context.model,
                tokenizer: context.tokenizer,
                processor: context.processor,
                configuration: context.configuration,
                maxConcurrent: limit,
                enablePrefixCaching: schedulerPrefixCaching && !(context.model is DeepseekV41Model),
                cacheProfilePath: self.cacheProfilePath,
                glmMTPGenerator: glmMTPGenerator,
                qwenMTPGenerator: qwenMTPGenerator,
                glmMTPPromptReplayCache: glmMTPPromptReplayCache,
                serviceModelID: runtime.0
            )
        }
        let installed = withStateLock { () -> Bool in
            guard self.scheduler == nil,
                  self.currentModelID == runtime.0,
                  !self.modelSwitchInProgress
            else { return false }
            self.scheduler = sched
            self.schedulerModelID = runtime.0
            self.startedInBatchMode = true
            return true
        }
        guard installed else {
            // Another concurrent idempotent load won the installation race.
            // The unused scheduler has no requests and has not published
            // metric readers. Shut it down without disturbing the winner.
            await sched.shutdown()
            return
        }
        sched.activateMetrics()
        print("[\(ts())] Concurrent mode: up to \(limit) parallel generations\(prefixCaching ? " (prefix caching enabled)" : "")")
    }

    /// Auto-promote from serial to batch mode for batch requests.
    /// Thread-safe: uses stateLock + promotionInProgress to prevent races.
    public func ensureBatchMode(concurrency: Int) async throws {
        // Models that require serial generation never get a scheduler. Still increment the
        // batch reference so the caller's matching releaseBatchReference() stays balanced;
        // per-request generateStreaming() routes to the serial path when scheduler == nil.
        if forceSerialGeneration {
            _activeBatchCount.withLock { $0 += 1 }
            return
        }
        // Fast path: acquire the batch reference in the same critical section
        // that proves the scheduler still exists. Teardown uses the identical
        // lock order, so it cannot detach the scheduler between those actions.
        if withStateLock({ () -> Bool in
            guard !modelSwitchInProgress,
                  scheduler != nil,
                  schedulerModelID == currentModelID
            else { return false }
            _activeBatchCount.withLock { $0 += 1 }
            teardownWorkItem?.cancel()
            teardownWorkItem = nil
            return true
        }) {
            return
        }

        // Check if another caller is already promoting
        let shouldPromote = withStateLock { () -> Bool in
            if modelSwitchInProgress { return false }
            if scheduler != nil && schedulerModelID == currentModelID { return false }
            if promotionInProgress { return false }
            promotionInProgress = true
            return true
        }

        if !shouldPromote {
            // Wait for the other caller to finish promotion
            while withStateLock({ promotionInProgress && scheduler == nil }) {
                try await Task.sleep(nanoseconds: 10_000_000) // 10ms
            }
            // Acquire the reference atomically with observing the scheduler
            // installed by the other promotion caller.
            let acquired = withStateLock { () -> Bool in
                guard !modelSwitchInProgress,
                      scheduler != nil,
                      schedulerModelID == currentModelID
                else { return false }
                _activeBatchCount.withLock { $0 += 1 }
                return true
            }
            guard acquired else {
                throw MLXServiceError.noModelLoaded
            }
            return
        }

        // Promote: create scheduler
        let limit = max(concurrency, 8)
        self.maxConcurrent = limit

        guard let runtime = withStateLock({ () -> (String, ModelContainer)? in
            guard !modelSwitchInProgress,
                  let currentModelID,
                  let currentContainer
            else { return nil }
            return (currentModelID, currentContainer)
        }) else {
            withStateLock { promotionInProgress = false }
            throw MLXServiceError.noModelLoaded
        }

        let prefixCaching = self.enablePrefixCaching
        let qwenMTPBinding: MTPGeneratorBinding? = withStateLock {
            guard !modelSwitchInProgress,
                  let binding = currentMTPBinding, binding.modelID == runtime.0,
                  case .qwenNext = binding.generator
            else { return nil }
            return binding
        }
        let glmMTPGenerator: GLM5NextMTPGenerator? = withStateLock {
            guard case .glm(let generator)? = currentMTPBinding?.generator else {
                return nil
            }
            return generator
        }
        let glmMTPPromptReplayCache = withStateLock {
            self.glmMTPPromptReplayCache
        }
        let schedulerPrefixCaching = Self.schedulerPrefixCaching(
            prefixCaching: prefixCaching,
            hasGLMMTPReplayCache: glmMTPPromptReplayCache != nil)
        let sched = await runtime.1.perform { context -> BatchScheduler in
            let qwenMTPGenerator: Qwen4ExpMTPGenerator?
            if case .qwenNext(let generator)? = qwenMTPBinding?.generator {
                qwenMTPGenerator = generator
            } else {
                qwenMTPGenerator = nil
            }
            return BatchScheduler(
                model: context.model,
                tokenizer: context.tokenizer,
                processor: context.processor,
                configuration: context.configuration,
                maxConcurrent: limit,
                enablePrefixCaching: schedulerPrefixCaching && !(context.model is DeepseekV41Model),
                cacheProfilePath: self.cacheProfilePath,
                glmMTPGenerator: glmMTPGenerator,
                qwenMTPGenerator: qwenMTPGenerator,
                glmMTPPromptReplayCache: glmMTPPromptReplayCache,
                serviceModelID: runtime.0
            )
        }

        // Prevent a serial reservation from being routed into the new scheduler.
        // promotionInProgress blocks new serial admissions; wait only for the
        // reservation that existed before promotion began to drain.
        do {
            try await waitForSerialAdmissionsToDrain()
        } catch {
            withStateLock {
                self.maxConcurrent = 0
                self.promotionInProgress = false
            }
            throw error
        }
        let installed = withStateLock { () -> Bool in
            defer { self.promotionInProgress = false }
            guard self.scheduler == nil,
                  self.currentModelID == runtime.0,
                  !self.modelSwitchInProgress
            else { return false }
            self.scheduler = sched
            self.schedulerModelID = runtime.0
            _activeBatchCount.withLock { $0 += 1 }
            return true
        }
        guard installed else {
            await sched.shutdown()
            throw MLXServiceError.serverBusy(max(1, maxConcurrent))
        }
        sched.activateMetrics()
        print("[\(ts())] Auto-promoted to batch mode: \(limit) concurrent slots (prefix caching enabled)")
    }

    /// Decrement batch reference count and schedule teardown if appropriate.
    public func releaseBatchReference() {
        let remaining = _activeBatchCount.withLock { count -> Int in
            count = max(0, count - 1)
            return count
        }

        // Only teardown if auto-promoted (not started with --concurrent)
        guard !startedInBatchMode, remaining == 0 else { return }

        // Schedule teardown after grace period
        teardownWorkItem?.cancel()
        let workItem = DispatchWorkItem { [weak self] in
            guard let self else { return }
            Task {
                await self.performTeardownIfIdle()
            }
        }
        teardownWorkItem = workItem
        DispatchQueue.global().asyncAfter(deadline: .now() + 5.0, execute: workItem)
    }

    /// Tear down auto-promoted scheduler if no active slots or batches.
    private func performTeardownIfIdle() async {
        // Slot reservation and scheduler detachment share stateLock. Without
        // this atomic boundary, a request can reserve the batch scheduler
        // after the idle check but execute after `scheduler` becomes nil,
        // splitting admission and generation across different runtimes.
        let retiringScheduler = withStateLock { () -> BatchScheduler? in
            guard _activeBatchCount.withLock({ $0 == 0 }) else {
                return nil
            }
            guard let scheduler, scheduler.activeSlotCount == 0 else {
                return nil
            }
            self.scheduler = nil
            self.schedulerModelID = nil
            self.maxConcurrent = 0
            return scheduler
        }
        guard let retiringScheduler else { return }
        await retiringScheduler.shutdown()
        print("[\(ts())] Auto-teardown: returned to serial mode")
    }

    /// Forward cancellation to the scheduler for in-flight batch slots.
    public func cancelBatchSlots(ids: Set<UUID>) async {
        guard let sched = withStateLock({ scheduler }) else { return }
        sched.cancelSlots(ids: ids)
    }

    public func generate(
        model: String,
        messages: [AFMOpenAICompat.Message],
        temperature: Double?,
        maxTokens: Int?,
        topP: Double?,
        repetitionPenalty: Double?,
        topK: Int? = nil,
        minP: Double? = nil,
        presencePenalty: Double? = nil,
        seed: Int? = nil,
        logprobs: Bool? = nil,
        topLogprobs: Int? = nil,
        tools: [RequestTool]? = nil,
        parallelToolCalls: Bool? = nil,
        stop: [String]? = nil,
        responseFormat: ResponseFormat? = nil,
        chatTemplateKwargs: [String: AnyCodable]? = nil
    ) async throws -> (modelID: String, content: String, promptTokens: Int, completionTokens: Int, tokenLogprobs: [ResolvedLogprob]?, toolCalls: [ResponseToolCall]?, cachedTokens: Int, promptTime: Double, generateTime: Double, stoppedBySequence: Bool) {
        try beginOperation()
        defer { endOperation() }

        // /metrics: serial-path timestamps. The serial generate() has no
        // explicit queue, so queuedAt == startedAt (queue_time observes ~0).
        // Token counters (prompt_tokens_total / generation_tokens_total) and
        // the per-request histograms are recorded at the bottom of this
        // function, after `completionInfo` is available.
        let serialQueuedAt = Date()
        StatsAggregator.shared.requestStarted()
        // Balance the requests_started_total counter on every exit, including
        // throws between here and the success path below. Without this, an
        // error during model load or input prep increments started_total
        // without a matching completed_total, breaking dashboards and alerts.
        var serialRequestRecorded = false
        defer {
            if !serialRequestRecorded {
                StatsAggregator.shared.requestSucceeded(reason: "error")
                StatsAggregator.shared.requestCompleted()
            }
        }
        let modelID = try await ensureLoaded(model: model, countOperation: false)
        let resolvedMedia = try await Self.resolvedMediaRequest(for: messages)
        let messages = resolvedMedia.messages
        let runtime = try validatedRuntimeForRequest(
            modelID: modelID,
            mediaKinds: resolvedMedia.mediaKinds
        )
        let container = runtime.container
        let mtpBinding = runtime.mtpBinding

        let rawPrompt = AFMMLXPromptContext.rawPrompt
        let outputReasoning = MLXOutputReasoningPolicy.tags(
            responseFormat: responseFormat, isRawPrompt: rawPrompt != nil,
            start: self.thinkStartTag, end: self.thinkEndTag)
        let promptText = rawPrompt ?? buildPrompt(from: messages)
        let toolSpecs = convertToToolSpecs(tools, includePythonJSON: shouldUseNativePythonToolJSONTemplate(for: tools))
        let (userInput, mediaTempFiles): (UserInput, [URL])
        if let rawPrompt {
            userInput = Self.makeRawUserInput(prompt: rawPrompt)
            mediaTempFiles = []
        } else {
            (userInput, mediaTempFiles) = try buildUserInput(
                from: messages,
                tools: toolSpecs,
                responseFormat: responseFormat,
                chatTemplateKwargs: chatTemplateKwargs,
                includeSchemaInPrompt: chatTemplateKwargs?.afmIncludeSchemaInPrompt ?? true
            )
        }
        defer { cleanupTempFiles(mediaTempFiles) }
        let wantLogprobs = logprobs == true
        let effectiveMaxTokens = capMaxTokensForCapture(
            maxTokens ?? Self.defaultMaximumResponseTokens
        )
        let ignoreEndOfSequence = AFMGenerationContext.ignoreEndOfSequence
        let baseParameters = GenerateParameters(
            maxTokens: effectiveMaxTokens,
            kvBits: self.kvBits,
            kvGroupSize: 64,
            quantizedKVStart: 0,
            temperature: normalizedTemperature(temperature),
            topP: normalizedTopP(topP),
            repetitionPenalty: normalizedRepetitionPenalty(repetitionPenalty),
            repetitionContextSize: 64,
            topK: normalizedTopK(topK),
            minP: normalizedMinP(minP),
            presencePenalty: normalizedPresencePenalty(presencePenalty),
            seed: normalizedSeed(seed),
            computeLogprobs: wantLogprobs,
            topLogprobsCount: wantLogprobs ? min(max(topLogprobs ?? 0, 0), 20) : 0,
            ignoreEndOfSequence: ignoreEndOfSequence,
            prefillStepSize: self.resolvedPrefillStepSize
        )
        let greedySpeculationEligible = Self.isGreedySpeculationEligible(
            parameters: baseParameters,
            hasTools: !(tools?.isEmpty ?? true),
            hasResponseFormat: responseFormat != nil,
            wantsLogprobs: wantLogprobs,
            hasStopSequences: !(stop?.isEmpty ?? true),
            hasMedia: !resolvedMedia.mediaKinds.isEmpty)

        // Mutable generation state lives in a scratch box so the @Sendable
        // `container.perform` closure (Swift 6) can capture-and-mutate it.
        // perform serializes the whole generation under the model lock and is
        // awaited before these fields are read, so access stays single-sequence.
        let scratch = NonStreamingScratch()
        scratch.userInput = userInput
        // GPU capture/trace/profile: start before inference
        let capturePath = gpuCapturePath
        let capturing = beginGPUCaptureIfNeeded()
        let tracing = beginGPUTraceIfNeeded()
        if gpuProfile { printGPUProfileHeader() }
        // ---- Embedded DSpARK fast path (greedy, text-only, no tools/grammar/logprobs) ----
        // DeepSeek V4 checkpoints advertise this capability through metadata and carry the
        // drafter weights themselves; no model-id allowlist or separately loaded package.
        let dsparkEligible = afmDSparkEnabled()
            && greedySpeculationEligible
        if dsparkEligible {
            if let result = try await container.perform({ context -> (String, Int, Int)? in
                guard let model = context.model as? DeepseekV4Model,
                      model.supportsEmbeddedDSpark else { return nil }
                let lmInput = try await context.processor.prepare(input: scratch.userInput)
                if self.isMultimodalInput(lmInput) { return nil }
                let promptIds = self.extractTokenArray(lmInput)
                guard !promptIds.isEmpty else { return nil }
                let eos = context.resolvedEOSTokenIds
                let limit = ProcessInfo.processInfo.environment["AFM_DSPARK_DRAFT"]
                    .flatMap(Int.init)
                let t0 = Date.timeIntervalSinceReferenceDate
                let ids = DeepseekV4DSparkGenerator(
                    model: model, draftLimit: limit
                ).generate(
                    promptIds: promptIds,
                    maxTokens: effectiveMaxTokens,
                    eosIds: eos)
                let elapsed = Date.timeIntervalSinceReferenceDate - t0
                let textIds = (ids.last.map { eos.contains($0) } ?? false)
                    ? Array(ids.dropLast()) : ids
                if debugLogging {
                    let tps = elapsed > 0 ? Double(ids.count) / elapsed : 0
                    print("[\(ts())] [DSpARK] generated \(ids.count) tok in \(String(format: "%.2f", elapsed))s (\(String(format: "%.1f", tps)) tok/s)")
                }
                return (context.tokenizer.decode(tokens: textIds), promptIds.count, ids.count)
            }) {
                serialRequestRecorded = true
                StatsAggregator.shared.requestSucceeded(reason: "stop")
                StatsAggregator.shared.requestCompleted()
                return (modelID, result.0, result.1, result.2, nil, nil, 0, 0, 0, false)
            }
        }

        // Qwen Next additionally supports sampled targets; other generators
        // retain their greedy-only eligibility. Unsupported processors and
        // response contracts continue through ordinary generation unchanged.
        let mtpEligible = mtpBinding != nil
            && Self.isSpeculationEligible(
                parameters: baseParameters,
                supportsSampling: mtpBinding?.generator.supportsSampling == true,
                hasTools: !(tools?.isEmpty ?? true),
                hasResponseFormat: responseFormat != nil,
                wantsLogprobs: wantLogprobs,
                hasStopSequences: !(stop?.isEmpty ?? true),
                hasMedia: !resolvedMedia.mediaKinds.isEmpty)
        if mtpEligible {
            if let mtpResult = try await container.perform({ context -> (String, Int, Int, Double, Double)? in
                guard let gen = mtpBinding?.generator else { return nil }
                let lmInput = try await context.processor.prepare(input: scratch.userInput)
                guard AFMMLXMTPRuntimePolicy.shouldUseSpeculativeBinding(
                    requestedModelID: modelID,
                    mtpEnabled: self.mtpEnabled,
                    bindingModelID: mtpBinding?.modelID,
                    isMultimodal: self.isMultimodalInput(lmInput),
                    isCancelled: Task.isCancelled
                ) else { return nil }
                let promptIds = self.extractTokenArray(lmInput)
                guard !promptIds.isEmpty else { return nil }
                let eos = context.resolvedEOSTokenIds
                let t0 = Date.timeIntervalSinceReferenceDate
                var promptTime = 0.0
                let outIds = gen.generate(
                    promptIds: promptIds, maxTokens: effectiveMaxTokens,
                    eosIds: eos, parameters: baseParameters,
                    onPrepared: { promptTime = Date.timeIntervalSinceReferenceDate - t0 })
                let gt = Date.timeIntervalSinceReferenceDate - t0
                // strip a trailing EOS for the returned text
                let textIds = (outIds.last.map { eos.contains($0) } ?? false) ? Array(outIds.dropLast()) : outIds
                let text = context.tokenizer.decode(tokens: textIds)
                if debugLogging {
                    let tps = gt > 0 ? Double(outIds.count) / gt : 0
                    print("[\(ts())] [MTP] generated \(outIds.count) tok in \(String(format: "%.2f", gt))s (\(String(format: "%.1f", tps)) tok/s)")
                }
                if case .muse = gen {
                    return (text, promptIds.count, textIds.count, promptTime, max(0, gt - promptTime))
                }
                return (text, promptIds.count, outIds.count, 0, 0)
            }) {
                serialRequestRecorded = true
                StatsAggregator.shared.requestSucceeded(reason: "stop")
                StatsAggregator.shared.requestCompleted()
                return (modelID, mtpResult.0, mtpResult.1, mtpResult.2, nil, nil, 0, mtpResult.3, mtpResult.4, false)
            }
        }

        // ---- EAGLE3 speculative fast path (greedy, text-only, no tools/grammar/logprobs) ----
        // Eligible when a drafter is installed and the request is plain greedy generation.
        // Produces output identical to greedy AR (validated P1) with fewer verifier trunk forwards.
        let eagle3Eligible = Eagle3Runtime.shared.active != nil
            && greedySpeculationEligible
        if eagle3Eligible {
            if let e3Result = try await container.perform({ context -> (String, Int, Int)? in
                guard let drafter = Eagle3Runtime.shared.active,
                      let model = context.model as? Gemma4Model else { return nil }
                let lmInput = try await context.processor.prepare(input: scratch.userInput)
                if self.isMultimodalInput(lmInput) { return nil }   // EAGLE3 is text-only
                let promptIds = self.extractTokenArray(lmInput)
                guard !promptIds.isEmpty else { return nil }
                let eos = context.resolvedEOSTokenIds
                let t0 = Date.timeIntervalSinceReferenceDate
                let gen = Gemma4Eagle3Generator(drafter: drafter)
                // blockSize 2 is the sweet spot on the dense 31B (each round drafts only the carried
                // seed — zero in-block drafter forwards — so the 2-wide verify amortizes best;
                // larger blocks add sequential drafter forwards that erase the savings). Overridable.
                let block = ProcessInfo.processInfo.environment["AFM_EAGLE3_BLOCK"].flatMap { Int($0) } ?? 2
                let outIds = gen.generateSpeculative(
                    model: model, promptIds: promptIds, maxTokens: effectiveMaxTokens,
                    eosIds: eos, blockSize: block)
                let gt = Date.timeIntervalSinceReferenceDate - t0
                let textIds = (outIds.last.map { eos.contains($0) } ?? false) ? Array(outIds.dropLast()) : outIds
                let text = context.tokenizer.decode(tokens: textIds)
                if debugLogging {
                    let tps = gt > 0 ? Double(outIds.count) / gt : 0
                    print("[\(ts())] [EAGLE3] generated \(outIds.count) tok in \(String(format: "%.2f", gt))s (\(String(format: "%.1f", tps)) tok/s)")
                }
                return (text, promptIds.count, outIds.count)
            }) {
                serialRequestRecorded = true
                StatsAggregator.shared.requestSucceeded(reason: "stop")
                StatsAggregator.shared.requestCompleted()
                return (modelID, e3Result.0, e3Result.1, e3Result.2, nil, nil, 0, 0, 0, false)
            }
        }

        let lockFreeGenerationEligible = Self.isLockFreeGenerationEligible(
            hasRadixCache: self.radixCache != nil,
            wantLogprobs: wantLogprobs,
            responseFormat: responseFormat,
            tools: tools,
            isTextOnlyInput: self.isTextOnlyInput(messages)
        )
        // Disk-backed Engram can fail mid-decode. Keep the request cache
        // reachable until generation joins so its error reaches the caller.
        if lockFreeGenerationEligible && !withStateLock({ currentModelArchitecture?.canonicalModelType == "deepseek_v41" }) {
            var params = baseParameters
            params.computeLogprobs = false
            params.topLogprobsCount = 0
            params.extraProcessor = nil

            let input = try await container.prepare(input: scratch.userInput)
            let inputTokens = self.extractTokenArray(input)
            let tokenizer = await container.tokenizer
            let thinkStart = outputReasoning.start
            let tokens = input.text.tokens
            let ndim = tokens.ndim
            let seqLen = tokens.dim(ndim - 1)
            var generated = ""
            var templateInjectedThink = false
            if let thinkStart, seqLen > 0 {
                let flat = tokens.reshaped(-1)
                let suffixStart = max(0, seqLen - 8)
                let suffix = flat[suffixStart ..< seqLen].asArray(Int.self)
                let decoded = tokenizer.decode(tokens: suffix)
                if Self.promptSuffixOpensThink(
                    decoded,
                    startTag: thinkStart,
                    endTag: outputReasoning.end
                ) {
                    generated = thinkStart
                    templateInjectedThink = true
                }
            }

            self.logCachePrefill(
                mode: "non-streaming",
                outcome: "disabled",
                inputTokenCount: inputTokens.count,
                cachedTokenCount: 0,
                suffixTokenCount: inputTokens.count,
                radixEntryCount: nil,
                cache: []
            )

            let activeStops = ((stop ?? []) + self.implicitStopSequences).filter { !$0.isEmpty }
            var insideThink = templateInjectedThink
            var visibleBoundary = MLXReasoningVisibleBoundary()
            let reasoningEndBoundary = outputReasoning.end.map(MLXReasoningEndBoundary.init)
            var visibleContentStart: String.Index? = nil
            var collectedToolCalls = [ToolCall]()
            var completionInfo: GenerateCompletionInfo? = nil
            var stoppedBySequence = false
            let (generationStream, generationTask) = try await container.generateTask(
                input: input, parameters: params, tools: toolSpecs)
            defer {
                generationTask.cancel()
            }
            try await withTaskCancellationHandler {
                for await piece in generationStream {
                    if Task.isCancelled {
                        if debugLogging {
                            print("[\(ts())] [MLX] Non-streaming generation cancelled by client")
                        }
                        throw CancellationError()
                    }
                    if case .chunk(let text) = piece {
                        if let ts = thinkStart, text.contains(ts) { insideThink = true }
                        let visiblePiece: String
                        if let end = reasoningEndBoundary?.endOffset(
                            in: text, whileInsideReasoning: insideThink) {
                            insideThink = false
                            visibleBoundary.reasoningEnded()
                            visiblePiece = String(text[..<end])
                                + visibleBoundary.visibleText(String(text[end...]))
                        } else {
                            visiblePiece = insideThink ? text : visibleBoundary.visibleText(text)
                        }
                        generated += visiblePiece
                        if !insideThink && visibleContentStart == nil {
                            if let te = outputReasoning.end, let thinkEnd = generated.range(of: te) {
                                visibleContentStart = thinkEnd.upperBound
                            } else {
                                visibleContentStart = generated.startIndex
                            }
                        }
                        if !activeStops.isEmpty && !insideThink, let vcStart = visibleContentStart {
                            let visibleContent = String(generated[vcStart...])
                            if let match = activeStops.first(where: { visibleContent.contains($0) }) {
                                if let range = visibleContent.range(of: match) {
                                    let keepEnd = generated.index(vcStart, offsetBy: visibleContent.distance(from: visibleContent.startIndex, to: range.lowerBound))
                                    generated = String(generated[..<keepEnd])
                                }
                                stoppedBySequence = true
                                break
                            }
                        }
                    } else if case .toolCall(let tc) = piece {
                        collectedToolCalls.append(tc)
                    } else if case .info(let info) = piece {
                        completionInfo = info
                    }
                }
            } onCancel: {
                generationTask.cancel()
            }

            if capturing, let path = capturePath {
                endGPUCapture(path: path)
            }
            if tracing {
                endGPUTrace()
            }
            if gpuProfile {
                let pTok = completionInfo?.promptTokenCount ?? estimateTokens(promptText)
                let cTok = completionInfo?.generationTokenCount ?? estimateTokens(generated)
                let pTime = completionInfo?.promptTime ?? 0
                let gTime = completionInfo?.generateTime ?? 0
                printGPUProfileFooter(promptTokens: pTok, completionTokens: cTok, promptTime: pTime, generateTime: gTime)
            }

            var finalToolCalls = collectedToolCalls
            var finalContent = generated
            if finalToolCalls.isEmpty && !(tools?.isEmpty ?? true) && !self.toolCallParserDisabled {
                let (parsed, remaining) = ToolCallStreamingRuntime.parseCompletedToolCalls(
                    from: generated,
                    toolCallParser: self.resolvedToolCallParser(logBypass: false),
                    tools: tools
                )
                if !parsed.isEmpty {
                    finalToolCalls = parsed
                    finalContent = remaining
                }
            }

            let responseToolCalls: [ResponseToolCall]? = finalToolCalls.isEmpty
                ? nil
                : Self.normalizeToolCalls(
                    finalToolCalls,
                    tools: tools,
                    fixToolArgs: self.fixToolArgs
                )
            let promptTokens = inputTokens.count > 0
                ? inputTokens.count
                : (completionInfo?.promptTokenCount ?? estimateTokens(promptText))
            let completionTokens = completionInfo?.generationTokenCount ?? estimateTokens(generated)
            let promptTime = completionInfo?.promptTime ?? 0
            let generateTime = completionInfo?.generateTime ?? 0
            self.logCacheProfile(
                phase: "restore",
                mode: "non-streaming",
                outcome: "disabled",
                inputTokenCount: inputTokens.count,
                cachedTokenCount: 0,
                promptTime: promptTime
            )
            self.logCacheProfile(
                phase: "save",
                mode: "non-streaming",
                outcome: "skip",
                inputTokenCount: inputTokens.count,
                cachedTokenCount: 0,
                promptTime: promptTime
            )

            let completedAt = Date()
            let firstTokenAt: Date? = (completionTokens > 0 && promptTime >= 0)
                ? serialQueuedAt.addingTimeInterval(promptTime)
                : nil
            StatsAggregator.shared.addPromptTokens(promptTokens)
            StatsAggregator.shared.addGenTokens(completionTokens)
            StatsAggregator.shared.observeRequest(
                StatsAggregator.RequestObservation(
                    queuedAt: serialQueuedAt.timeIntervalSince1970,
                    startedAt: serialQueuedAt.timeIntervalSince1970,
                    firstTokenAt: firstTokenAt?.timeIntervalSince1970,
                    completedAt: completedAt.timeIntervalSince1970,
                    promptTokens: promptTokens,
                    generationTokens: completionTokens,
                    paramsN: 1,
                    paramsBestOf: 1
                )
            )
            let serialFinishedReason: String
            if stoppedBySequence {
                serialFinishedReason = "stop"
            } else if completionTokens >= effectiveMaxTokens {
                serialFinishedReason = "length"
            } else if responseToolCalls?.isEmpty == false {
                serialFinishedReason = "tool_calls"
            } else {
                serialFinishedReason = "stop"
            }
            StatsAggregator.shared.requestSucceeded(reason: serialFinishedReason)
            StatsAggregator.shared.requestCompleted()
            serialRequestRecorded = true

            return (modelID, finalContent, promptTokens, completionTokens, nil, responseToolCalls, 0, promptTime, generateTime, stoppedBySequence)
        }

        let generated: String = try await container.perform { context in
            var params = baseParameters
            var collectedLogprobs = [TokenLogprobData]()
            var resolvedLogprobs: [ResolvedLogprob]? = nil
            var collectedToolCalls = [ToolCall]()
            var completionInfo: GenerateCompletionInfo? = nil
            var cachedTokenCount = 0
            var stoppedBySequence = false
            var cacheOutcome = "disabled"
            var cacheLookupTime: Double? = nil
            var cacheRestoreTime: Double? = nil
            var cacheTrimTime: Double? = nil
            var cacheTruncateTime: Double? = nil
            var cacheInputTokenCount = 0
            var saveTrimTime: Double? = nil
            var saveTruncateTime: Double? = nil
            var saveInsertTime: Double? = nil
            defer {
                scratch.collectedLogprobs = collectedLogprobs
                scratch.resolvedLogprobs = resolvedLogprobs
                scratch.collectedToolCalls = collectedToolCalls
                scratch.completionInfo = completionInfo
                scratch.cachedTokenCount = cachedTokenCount
                scratch.stoppedBySequence = stoppedBySequence
                scratch.cacheOutcome = cacheOutcome
                scratch.cacheLookupTime = cacheLookupTime
                scratch.cacheRestoreTime = cacheRestoreTime
                scratch.cacheTrimTime = cacheTrimTime
                scratch.cacheTruncateTime = cacheTruncateTime
                scratch.cacheInputTokenCount = cacheInputTokenCount
                scratch.saveTrimTime = saveTrimTime
                scratch.saveTruncateTime = saveTruncateTime
                scratch.saveInsertTime = saveInsertTime
            }
            // Grammar constraint setup (needs tokenizer from context)
            let constrainedDecoding = self.setupConstrainedDecodingProcessor(
                modelID: modelID,
                responseFormat: responseFormat,
                tokenizer: context.tokenizer,
                tools: tools
            )
            let outputReasoning = MLXOutputReasoningPolicy.tags(
                responseFormat: responseFormat, isRawPrompt: rawPrompt != nil,
                hasJSONGrammar: constrainedDecoding?.mode == "json_schema",
                start: self.thinkStartTag, end: self.thinkEndTag)
            defer {
                constrainedDecoding?.matcherHandle?.release()
            }
            if let constrainedDecoding {
                params.extraProcessor = constrainedDecoding.processor
            }

            let input = try await context.processor.prepare(input: scratch.userInput)

            // DEBUG/VV: decode and print the full prompt to see what the template produced
            if debugLogging || self.trace {
                let allTokens = input.text.tokens.reshaped(-1).asArray(Int.self)
                let decoded = context.tokenizer.decode(tokens: allTokens)
                if self.trace {
                    print("\(vvCyan)[\(ts())] [VV] SEND→MODEL full prompt (\(allTokens.count) tokens):\n\(decoded)\(vvReset)")
                    print("[AFM_PROMPT_TOKEN_IDS] \(allTokens)")
                    fflush(stdout)
                } else {
                    print("[\(ts())] [DEBUG] Full tokenized prompt (\(allTokens.count) tokens):\n\(decoded)\n[/DEBUG]")
                }
                // Hash the full token array to detect non-deterministic tokenization
                let tokenHash = allTokens.withUnsafeBufferPointer { buf -> UInt64 in
                    var h: UInt64 = 0xcbf29ce484222325  // FNV-1a
                    for t in buf {
                        h ^= UInt64(bitPattern: Int64(t))
                        h &*= 0x100000001b3
                    }
                    return h
                }
                print("[\(ts())] [PrefixCache] Token hash: \(String(tokenHash, radix: 16)) (\(allTokens.count) tokens)")
            }

            // If the chat template appended a think start tag, prepend it so extractors can detect it
            let thinkStart = outputReasoning.start
            let tokens = input.text.tokens
            let ndim = tokens.ndim
            let seqLen = tokens.dim(ndim - 1)
            var out = ""
            var templateInjectedThink = false
            if let thinkStart, seqLen > 0 {
                let flat = tokens.reshaped(-1)
                let suffixStart = max(0, seqLen - 8)
                let suffix = flat[suffixStart ..< seqLen].asArray(Int.self)
                let decoded = context.tokenizer.decode(tokens: suffix)
                if Self.promptSuffixOpensThink(
                    decoded,
                    startTag: thinkStart,
                    endTag: outputReasoning.end
                ) {
                    out = thinkStart
                    templateInjectedThink = true
                }
            }

            // Prompt caching: determine cache hit/miss
            let useCache = !self.isMultimodalInput(input)
            let inputTokens = useCache ? self.extractTokenArray(input) : []
            if debugLogging {
                let cacheState = self.radixCache != nil ? "active(\(self.radixCache!.count) entries)" : "nil"
                print("[\(ts())] [PrefixCache] Path: non-streaming | useCache=\(useCache) | radixCache=\(cacheState)")
                if useCache && inputTokens.count > 0 {
                    print("[\(ts())] [PrefixCache] Input: \(inputTokens.count) tokens, first20=\(Array(inputTokens.prefix(20)))")
                }
            }
            var generationCache = context.model.newCache(parameters: params)
            var generateInput: LMInput
            var cachedPromptOutput: LMOutput?

            cacheOutcome = useCache ? "disabled" : "multimodal-skip"
            cacheLookupTime = nil
            cacheRestoreTime = nil
            cacheTrimTime = nil
            cacheTruncateTime = nil
            cacheInputTokenCount = inputTokens.count

            if useCache, let radix = self.radixCache {
                let tLookup0 = Date.timeIntervalSinceReferenceDate
                let requiresExactBoundary = MLXPrefixReplayPolicy
                    .requiresExactBoundaryRestore(generationCache)
                let candidateMatch = requiresExactBoundary
                    ? radix.findExactBoundaryMatch(inputTokens)
                    : radix.findPrefixMatch(inputTokens)
                let match = MLXPrefixReplayPolicy.validatedRestoreMatch(candidateMatch, cache: generationCache)
                let prefixLen = match.prefixLen
                let layerStates = match.layerStates
                let layerMetaStates = match.layerMetaStates
                let tLookup1 = Date.timeIntervalSinceReferenceDate
                cacheLookupTime = tLookup1 - tLookup0
                let exactReplayLogits = MLXPrefixReplayPolicy.exactReplayLogits(
                    from: match,
                    inputTokenCount: inputTokens.count,
                    requiresExactBoundary: requiresExactBoundary
                )
                let effectivePrefix = exactReplayLogits == nil
                    ? self.effectiveCachedPrefix(
                        prefixLen: prefixLen,
                        inputTokenCount: inputTokens.count,
                        requiresExactBoundary: requiresExactBoundary,
                        sourceTokenCount: match.sourceTokenCount,
                        modelType: type(of: context.model)
                    )
                    : inputTokens.count
                let bypassExactReplay = prefixLen == inputTokens.count && effectivePrefix == 0 && prefixLen > 0

                if effectivePrefix > 0, let states = layerStates {
                    let tRestore0 = Date.timeIntervalSinceReferenceDate
                    let restoredStates = MLXPrefixReplayPolicy.restoredLayerStates(
                        states,
                        cache: generationCache
                    )
                    // Restore KV cache from radix tree state
                    if debugLogging {
                        print("[\(ts())] [PrefixCache] RESTORE-BEGIN: prefixLen=\(prefixLen), effectivePrefix=\(effectivePrefix), inputTokens=\(inputTokens.count)")
                        for i in [0, 1, 3, 7] where i < states.count {
                            let shapes = states[i].map { "\($0.shape)" }.joined(separator: ", ")
                            print("[\(ts())] [PrefixCache] STORED layer[\(i)]: \(states[i].count) arrays, shapes=[\(shapes)]")
                        }
                    }
                    for i in 0..<generationCache.count where i < restoredStates.count {
                        MLXPrefixReplayPolicy.installLayerState(restoredStates[i], into: &generationCache[i],
                            sourceBoundary: match.sourceTokenCount)
                        let savedMetaState = layerMetaStates.flatMap { i < $0.count ? $0[i] : nil }
                        if let adjustedMetaState = self.restoredMetaState(
                            for: generationCache[i],
                            savedMetaState: savedMetaState
                        ) {
                            generationCache[i].metaState = adjustedMetaState
                        }
                    }
                    let tRestore1 = Date.timeIntervalSinceReferenceDate
                    if debugLogging {
                        let diagLayers = [0, 1, 3, 7]
                        for i in diagLayers where i < generationCache.count {
                            let layer = generationCache[i]
                            let cacheType = type(of: layer)
                            let stateShapes = layer.state.map { "\($0.shape)" }.joined(separator: ", ")
                            print("[\(ts())] [PrefixCache] POST-ASSIGN layer[\(i)] (\(cacheType)): offset=\(layer.offset), shapes=[\(stateShapes)]")
                        }
                    }
                    // Trim to effective prefix length
                    for i in 0..<generationCache.count {
                        let excess = generationCache[i].offset - effectivePrefix
                        if debugLogging && (i == 0 || i == 3 || i == 7) {
                            print("[\(ts())] [PrefixCache] TRIM layer[\(i)]: offset=\(generationCache[i].offset), effectivePrefix=\(effectivePrefix), excess=\(excess)")
                        }
                        if excess > 0 { generationCache[i].trim(excess) }
                    }
                    let tTrim = Date.timeIntervalSinceReferenceDate
                    // Physically truncate trimmed cache arrays to eliminate stale data. (#47)
                    for i in 0..<generationCache.count {
                        if generationCache[i].isTrimmable && generationCache[i].offset > 0
                            && self.supportsPhysicalTruncation(generationCache[i])
                        {
                            generationCache[i].truncateToOffset()
                        }
                    }
                    let tRoundtrip = Date.timeIntervalSinceReferenceDate
                    let suffixTokens = Array(inputTokens[effectivePrefix...])
                    if let exactReplayLogits {
                        cachedPromptOutput = LMOutput(logits: exactReplayLogits)
                        generateInput = input
                    } else {
                        generateInput = MLXPrefixReplayPolicy.replayInput(
                            from: input,
                            effectivePrefix: effectivePrefix
                        )
                    }
                    cachedTokenCount = effectivePrefix
                    cacheOutcome = "hit"
                    StatsAggregator.shared.cacheHit()  // /metrics: afm:radix_cache_hits_total
                    cacheRestoreTime = tRestore1 - tRestore0
                    cacheTrimTime = tTrim - tRestore1
                    cacheTruncateTime = tRoundtrip - tTrim
                    self.logCachePrefill(
                        mode: "non-streaming",
                        outcome: "hit",
                        inputTokenCount: inputTokens.count,
                        cachedTokenCount: effectivePrefix,
                        suffixTokenCount: suffixTokens.count,
                        radixEntryCount: radix.count,
                        cache: generationCache,
                        lookupTime: cacheLookupTime,
                        restoreTime: tRestore1 - tRestore0,
                        trimTime: tTrim - tRestore1,
                        truncateTime: tRoundtrip - tTrim
                    )
                    self.logReplayBoundary(
                        tokenizer: context.tokenizer,
                        mode: "non-streaming",
                        inputTokens: inputTokens,
                        effectivePrefix: effectivePrefix
                    )
                    if debugLogging {
                        print("[\(ts())] [KVCache] Radix hit: \(effectivePrefix)/\(inputTokens.count) tokens cached, processing \(suffixTokens.count) suffix")
                        print("[\(ts())] [PrefixCache] Timing: restore=\(String(format: "%.3f", tRestore1 - tRestore0))s trim=\(String(format: "%.3f", tTrim - tRestore1))s roundtrip=\(String(format: "%.3f", tRoundtrip - tTrim))s total=\(String(format: "%.3f", tRoundtrip - tRestore0))s")
                    }
                } else {
                    generateInput = input
                    cacheOutcome = bypassExactReplay ? "exact-replay-bypass" : "miss"
                    StatsAggregator.shared.cacheMiss()  // /metrics: afm:radix_cache_misses_total
                    self.logCachePrefill(
                        mode: "non-streaming",
                        outcome: cacheOutcome,
                        inputTokenCount: inputTokens.count,
                        cachedTokenCount: 0,
                        suffixTokenCount: inputTokens.count,
                        radixEntryCount: radix.count,
                        cache: generationCache,
                        lookupTime: cacheLookupTime
                    )
                    if debugLogging {
                        print("[\(ts())] [KVCache] Cache miss, full prefill for \(inputTokens.count) tokens")
                    }
                }
            } else {
                generateInput = input
                self.logCachePrefill(
                    mode: "non-streaming",
                    outcome: cacheOutcome,
                    inputTokenCount: inputTokens.count,
                    cachedTokenCount: 0,
                    suffixTokenCount: inputTokens.count,
                    radixEntryCount: self.radixCache?.count,
                    cache: generationCache
                )
                if debugLogging {
                    print("[\(ts())] [KVCache] Multimodal input, skipping cache")
                }
            }

            let activeStops = ((stop ?? []) + self.implicitStopSequences).filter { !$0.isEmpty }
            var insideThink = templateInjectedThink
            var visibleBoundary = MLXReasoningVisibleBoundary()
            let reasoningEndBoundary = outputReasoning.end.map(MLXReasoningEndBoundary.init)
            var visibleContentStart: String.Index? = nil  // Index where content after </think> begins
            let structuredJSON = responseFormat?.type == "json_object" || responseFormat?.type == "json_schema"
            var jsonStopFilter = structuredJSON && !activeStops.isEmpty
                ? MLXJSONStopFilter(startTag: thinkStart, endTag: outputReasoning.end,
                    insideReasoning: templateInjectedThink, stopSequences: activeStops) : nil
            let genStart = Date()
            var firstTokenTime: Date?
            // INSTRUMENT: Dump cache state right before generation starts
            if debugLogging || self.trace {
                print("[\(ts())] [PREFLIGHT] About to generate. Cache layers: \(generationCache.count), input shape: \(generateInput.text.tokens.shape)")
                for i in 0..<min(generationCache.count, 40) {
                    let layer = generationCache[i]
                    if layer.offset > 0 || (i < 8 && (i % 4 == 3 || i < 2)) {
                        let shapes = layer.state.map { "\($0.shape)" }.joined(separator: ", ")
                        print("[\(ts())] [PREFLIGHT] cache[\(i)] (\(type(of: layer))): offset=\(layer.offset), shapes=[\(shapes)]")
                    }
                }
                fflush(stdout)
            }
            try Task.checkCancellation()
            let capturesPromptBoundary = self.shouldCaptureSerialPromptBoundary(
                input: input, cache: generationCache, parameters: params)
            let promptBoundaryObserver: ((LMOutput, [KVCache]) -> Void)? =
                capturesPromptBoundary && cachedPromptOutput == nil
                ? { output, cache in
                    guard output.state == nil, let radix = self.radixCache else { return }
                    let tSave0 = Date.timeIntervalSinceReferenceDate
                    let states = MLXPrefixReplayPolicy.snapshotLayerStates(cache)
                    radix.insert(
                        tokens: inputTokens,
                        layerStates: states,
                        layerMetaStates: cache.map { $0.metaState },
                        promptLogits: MLXPrefixReplayPolicy.promptBoundaryLogits(output.logits),
                        statesAreIndependentSnapshots: true
                    )
                    let tSave1 = Date.timeIntervalSinceReferenceDate
                    saveInsertTime = tSave1 - tSave0
                    self.logCacheSave(
                        mode: "non-streaming",
                        inputTokenCount: inputTokens.count,
                        radixEntryCount: radix.count,
                        cache: cache,
                        insertTime: saveInsertTime
                    )
                } : nil
            var preparedPrefill: (([KVCache]) throws -> LMOutput)? = cachedPromptOutput.map {
                output in { _ in output }
            }
            let replayBackoff = BatchScheduler.qwenARReplayBackoffTokenCount(
                ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_BACKOFF"])
            // A growing chat can rewrite the template's final assistant header.
            // Reuse the batching policy to capture an actual earlier recurrent
            // state; a final-only snapshot cannot safely be trimmed to that point.
            // Exact repeats still use saved logits without prefilling again.
            if preparedPrefill == nil, replayBackoff > 0,
               MLXReplayPrefill.supportsSerialTextBackoff(
                   modelType: type(of: context.model), eligibleInput: capturesPromptBoundary) {
                preparedPrefill = { cache in
                    try MLXReplayPrefill.prepareWithSnapshot(
                        model: context.model, cache: cache, inputTokens: inputTokens,
                        restoredPrefix: cachedTokenCount, prefillStepSize: params.prefillStepSize,
                        promptSnapshotBackoffTokens: replayBackoff,
                        captureFinalCheckpoint: false,
                        serialTextReplay: true,
                        checkpoint: { boundary, states, metadata in
                            self.radixCache?.insert(tokens: Array(inputTokens.prefix(boundary)),
                                layerStates: states, layerMetaStates: metadata,
                                statesAreIndependentSnapshots: true)
                        }).output
                }
            }
            (generationCache.first as? V41Sequence)?.configureDraftSampling(params)
            let generationIterator = try TokenIterator(
                input: generateInput,
                model: context.model,
                cache: generationCache,
                parameters: params,
                processorPrompt: cachedTokenCount > 0 ? MLXArray(inputTokens) : nil,
                preparedPrefill: preparedPrefill,
                promptBoundaryObserver: promptBoundaryObserver
            )
            let (generationStream, generationTask) = MLXLMCommon.generateTask(
                promptTokenCount: generateInput.text.tokens.size,
                modelConfiguration: Self.generationConfiguration(
                    context.configuration, rawPrompt: rawPrompt, hasTools: !(tools?.isEmpty ?? true)),
                tokenizer: context.tokenizer,
                iterator: generationIterator,
                stopAfterToolCall: params.stopAfterToolCall,
                tools: toolSpecs
            )
            do {
                for await piece in generationStream {
                    if Task.isCancelled {
                        if debugLogging {
                            print("[\(ts())] [MLX] Non-streaming generation cancelled by client")
                        }
                        throw CancellationError()
                    }
                    if debugLogging {
                        print("[\(ts())] [DEBUG] Generation piece: \(piece)")
                    }
                    if case .chunk(let text) = piece {
                        if firstTokenTime == nil { firstTokenTime = Date() }
                        if let chunks = jsonStopFilter?.consume(text) {
                            out += chunks.map(\.text).joined()
                            if jsonStopFilter?.stopped == true { stoppedBySequence = true; break }
                            continue
                        }
                        // Track think boundaries — stop sequences only apply outside
                        if let ts = thinkStart, text.contains(ts) { insideThink = true }
                        let visiblePiece: String
                        if let end = reasoningEndBoundary?.endOffset(
                            in: text, whileInsideReasoning: insideThink) {
                            insideThink = false
                            visibleBoundary.reasoningEnded()
                            visiblePiece = String(text[..<end])
                                + visibleBoundary.visibleText(String(text[end...]))
                        } else {
                            visiblePiece = insideThink ? text : visibleBoundary.visibleText(text)
                        }
                        out += visiblePiece
                        // Record where visible content starts (after think end tag)
                        if !insideThink && visibleContentStart == nil {
                            if let te = outputReasoning.end, let thinkEnd = out.range(of: te) {
                                visibleContentStart = thinkEnd.upperBound
                            } else {
                                visibleContentStart = out.startIndex
                            }
                        }
                        // Only check stop sequences against visible content (after </think>)
                        if !activeStops.isEmpty && !insideThink, let vcStart = visibleContentStart {
                            let visibleContent = String(out[vcStart...])
                            if let match = activeStops.first(where: { visibleContent.contains($0) }) {
                                if let range = visibleContent.range(of: match) {
                                    let keepEnd = out.index(vcStart, offsetBy: visibleContent.distance(from: visibleContent.startIndex, to: range.lowerBound))
                                    out = String(out[..<keepEnd])
                                }
                                stoppedBySequence = true
                                break
                            }
                        }
                    } else if case .tokenLogprobs(let lps) = piece {
                        collectedLogprobs.append(contentsOf: lps)
                    } else if case .toolCall(let tc) = piece {
                        if debugLogging {
                            print("[\(ts())] [DEBUG] Tool call detected: \(tc.function.name)(\(tc.function.arguments))")
                        }
                        collectedToolCalls.append(tc)
                    } else if case .info(let info) = piece {
                        completionInfo = info
                    }
                }
                if stoppedBySequence {
                    generationTask.cancel()
                }
                await generationTask.value
            } catch {
                generationTask.cancel()
                await generationTask.value
                // On generation error, invalidate prompt cache inside the
                // serialized block so no stale state leaks to the next request.
                if debugLogging {
                    print("[\(ts())] [PrefixCache] Invalidate: generation error")
                }
                self.radixCache?.invalidateAll()
                throw error
            }

            if let error = (generationCache.first as? V41Sequence)?.failure { throw error }
            if let tail = jsonStopFilter?.finish() { out += tail.map(\.text).joined() }
            Stream.gpu.synchronize()
            // Optional per-request GPU memory cleanup (gated to avoid throughput hit).
            // Enable with AFM_CLEAR_GPU_CACHE=1 if you see memory-related crashes.
            if clearGPUCachePerRequest {
                Memory.clearCache()
            }
            if debugLogging {
                let ttft = firstTokenTime.map { $0.timeIntervalSince(genStart) } ?? 0
                let total = Date().timeIntervalSince(genStart)
                let promptTok = completionInfo?.promptTokenCount ?? 0
                let genTok = completionInfo?.generationTokenCount ?? 0
                print("[\(ts())] [KVCache] Timing: TTFT=\(String(format: "%.3f", ttft))s total=\(String(format: "%.3f", total))s prompt_tokens=\(promptTok) gen_tokens=\(genTok)")
            }

            // Save prompt cache state into radix tree.
            // Skip save when RotatingKVCache has wrapped past maxCacheSize (#94).
            if useCache, let radix = self.radixCache, !inputTokens.isEmpty,
               !capturesPromptBoundary,
               !self.hasWrappedRotatingCache(generationCache) {
                let promptLen = inputTokens.count
                let tSave0 = Date.timeIntervalSinceReferenceDate
                if debugLogging {
                    // Log KVCacheSimple layers (full attn at interval 4: indices 3,7,11,...) and MambaCache layers (0,1)
                    let diagLayers = [0, 1, 3, 7]  // 0,1=Mamba, 3,7=KVCacheSimple
                    for i in diagLayers where i < generationCache.count {
                        let layer = generationCache[i]
                        let cacheType = type(of: layer)
                        let stateShapes = layer.state.map { "\($0.shape)" }.joined(separator: ", ")
                        print("[\(ts())] [PrefixCache] PRE-TRIM layer[\(i)] (\(cacheType)): offset=\(layer.offset), isTrimmable=\(layer.isTrimmable), shapes=[\(stateShapes)]")
                    }
                    print("[\(ts())] [PrefixCache] PRE-TRIM: promptLen=\(promptLen)")
                }
                for layer in generationCache {
                    let excess = layer.offset - promptLen
                    if excess > 0 { layer.trim(excess) }
                }
                let tSaveTrim = Date.timeIntervalSinceReferenceDate
                // Physically truncate trimmed cache arrays to eliminate stale data. (#47)
                for i in 0..<generationCache.count {
                    if generationCache[i].isTrimmable && generationCache[i].offset > 0
                        && self.supportsPhysicalTruncation(generationCache[i])
                    {
                        generationCache[i].truncateToOffset()
                    }
                }
                let tSaveTruncate = Date.timeIntervalSinceReferenceDate
                if debugLogging {
                    let diagLayers = [0, 1, 3, 7]
                    for i in diagLayers where i < generationCache.count {
                        let layer = generationCache[i]
                        let cacheType = type(of: layer)
                        let stateShapes = layer.state.map { "\($0.shape)" }.joined(separator: ", ")
                        print("[\(ts())] [PrefixCache] POST-TRIM layer[\(i)] (\(cacheType)): offset=\(layer.offset), shapes=[\(stateShapes)]")
                    }
                }
                let layerStates = generationCache.map { $0.state }
                let layerMetaStates = generationCache.map { $0.metaState }
                radix.insert(
                    tokens: inputTokens,
                    layerStates: layerStates,
                    layerMetaStates: layerMetaStates
                )
                let tSaveInsert = Date.timeIntervalSinceReferenceDate
                saveTrimTime = tSaveTrim - tSave0
                saveTruncateTime = tSaveTruncate - tSaveTrim
                saveInsertTime = tSaveInsert - tSaveTruncate
                self.logCacheSave(
                    mode: "non-streaming",
                    inputTokenCount: inputTokens.count,
                    radixEntryCount: radix.count,
                    cache: generationCache,
                    trimTime: saveTrimTime,
                    truncateTime: saveTruncateTime,
                    insertTime: saveInsertTime
                )
                if debugLogging {
                    print("[\(ts())] [PrefixCache] Insert: \(inputTokens.count) tokens, \(generationCache.count) layers")
                    // Log stored state for KVCacheSimple layers
                    for i in [3, 7] where i < layerStates.count {
                        let shapes = layerStates[i].map { "\($0.shape)" }.joined(separator: ", ")
                        print("[\(ts())] [PrefixCache] Stored layer[\(i)] shapes: [\(shapes)]")
                    }
                }
            }

            if wantLogprobs && !collectedLogprobs.isEmpty {
                resolvedLogprobs = self.resolveLogprobs(collectedLogprobs, tokenizer: context.tokenizer)
            }

            return out
        }

        // Re-bind generation outputs from the scratch box so the post-closure
        // code below reads them by their original names unchanged.
        let resolvedLogprobs = scratch.resolvedLogprobs
        let collectedToolCalls = scratch.collectedToolCalls
        let completionInfo = scratch.completionInfo
        let cachedTokenCount = scratch.cachedTokenCount
        let stoppedBySequence = scratch.stoppedBySequence
        let cacheOutcome = scratch.cacheOutcome
        let cacheLookupTime = scratch.cacheLookupTime
        let cacheRestoreTime = scratch.cacheRestoreTime
        let cacheTrimTime = scratch.cacheTrimTime
        let cacheTruncateTime = scratch.cacheTruncateTime
        let cacheInputTokenCount = scratch.cacheInputTokenCount
        let saveTrimTime = scratch.saveTrimTime
        let saveTruncateTime = scratch.saveTruncateTime
        let saveInsertTime = scratch.saveInsertTime

        // GPU capture/trace/profile: end after GPU sync completes inside container.perform
        if capturing, let path = capturePath {
            endGPUCapture(path: path)
        }
        if tracing {
            endGPUTrace()
        }
        if gpuProfile {
            let pTok = completionInfo?.promptTokenCount ?? estimateTokens(promptText)
            let cTok = completionInfo?.generationTokenCount ?? estimateTokens(generated)
            let pTime = completionInfo?.promptTime ?? 0
            let gTime = completionInfo?.generateTime ?? 0
            printGPUProfileFooter(promptTokens: pTok, completionTokens: cTok, promptTime: pTime, generateTime: gTime)
        }

        // If the vendor ToolCallProcessor didn't detect tool calls, try fallback parsing.
        // Qwen3-Coder outputs <tool_call><function=name>...</function></tool_call> which
        // the vendor's XMLFunctionParser misses (regex doesn't match multiline content).
        var finalToolCalls = collectedToolCalls
        var finalContent = generated
        if finalToolCalls.isEmpty && !(tools?.isEmpty ?? true) && !self.toolCallParserDisabled {
            if debugLogging {
                print("[\(ts())] [ToolCallParser] Vendor parser found 0 tool calls, trying fallback on \(generated.count) chars")
            }
            let (parsed, remaining) = ToolCallStreamingRuntime.parseCompletedToolCalls(
                from: generated,
                toolCallParser: self.resolvedToolCallParser(logBypass: false),
                tools: tools
            )
            if !parsed.isEmpty {
                finalToolCalls = parsed
                finalContent = remaining
            }
        }

        let responseToolCalls: [ResponseToolCall]? = finalToolCalls.isEmpty
            ? nil
            : Self.normalizeToolCalls(
                finalToolCalls,
                tools: tools,
                fixToolArgs: self.fixToolArgs
            )

            let promptTokens = cacheInputTokenCount > 0
                ? cacheInputTokenCount
                : (completionInfo?.promptTokenCount ?? estimateTokens(promptText))
            let completionTokens = completionInfo?.generationTokenCount ?? estimateTokens(generated)
            let promptTime = completionInfo?.promptTime ?? 0
            let generateTime = completionInfo?.generateTime ?? 0
            self.logCacheProfile(
                phase: "restore",
                mode: "non-streaming",
                outcome: cacheOutcome,
                inputTokenCount: cacheInputTokenCount,
                cachedTokenCount: cachedTokenCount,
                promptTime: promptTime,
                lookupTime: cacheLookupTime,
                restoreTime: cacheRestoreTime,
                trimTime: cacheTrimTime,
                truncateTime: cacheTruncateTime
            )
            self.logCacheProfile(
                phase: "save",
                mode: "non-streaming",
                outcome: saveInsertTime != nil ? "save" : "skip",
                inputTokenCount: cacheInputTokenCount,
                cachedTokenCount: cachedTokenCount,
                promptTime: promptTime,
                trimTime: saveTrimTime,
                truncateTime: saveTruncateTime,
                insertTime: saveInsertTime
            )

            // /metrics: serial-path observations.
            // - queuedAt ≈ startedAt (no real queue in serial mode)
            // - firstTokenAt ≈ startedAt + promptTime (prefill ends at first token)
            // - completedAt = now
            let completedAt = Date()
            let firstTokenAt: Date? = (completionTokens > 0 && promptTime >= 0)
                ? serialQueuedAt.addingTimeInterval(promptTime)
                : nil
            StatsAggregator.shared.addPromptTokens(promptTokens)
            StatsAggregator.shared.addGenTokens(completionTokens)
            StatsAggregator.shared.observeRequest(
                StatsAggregator.RequestObservation(
                    queuedAt: serialQueuedAt.timeIntervalSince1970,
                    startedAt: serialQueuedAt.timeIntervalSince1970,
                    firstTokenAt: firstTokenAt?.timeIntervalSince1970,
                    completedAt: completedAt.timeIntervalSince1970,
                    promptTokens: promptTokens,
                    generationTokens: completionTokens,
                    paramsN: 1,
                    paramsBestOf: 1
                )
            )
            let serialFinishedReason: String
            if stoppedBySequence {
                serialFinishedReason = "stop"
            } else if completionTokens >= effectiveMaxTokens {
                serialFinishedReason = "length"
            } else if responseToolCalls?.isEmpty == false {
                serialFinishedReason = "tool_calls"
            } else {
                serialFinishedReason = "stop"
            }
            StatsAggregator.shared.requestSucceeded(reason: serialFinishedReason)
            StatsAggregator.shared.requestCompleted()
            serialRequestRecorded = true

            return (modelID, finalContent, promptTokens, completionTokens, resolvedLogprobs, responseToolCalls, cachedTokenCount, promptTime, generateTime, stoppedBySequence)
        }

    public func generateStreaming(
        model: String,
        messages: [AFMOpenAICompat.Message],
        temperature: Double?,
        maxTokens: Int?,
        topP: Double?,
        repetitionPenalty: Double?,
        topK: Int? = nil,
        minP: Double? = nil,
        presencePenalty: Double? = nil,
        seed: Int? = nil,
        logprobs: Bool? = nil,
        topLogprobs: Int? = nil,
        tools: [RequestTool]? = nil,
        parallelToolCalls: Bool? = nil,
        stop: [String]? = nil,
        responseFormat: ResponseFormat? = nil,
        chatTemplateKwargs: [String: AnyCodable]? = nil,
        preserveStructuralTags: Bool = false,
        requestId: String? = nil
    ) async throws -> (modelID: String, stream: AsyncThrowingStream<StreamChunk, Error>, promptTokens: Int, toolCallStartTag: String?, toolCallEndTag: String?, thinkStartTag: String?, thinkEndTag: String?) {
        let reqId = requestId ?? ""
        try beginOperation()
        var endOperationOnExit = true
        defer {
            if endOperationOnExit {
                endOperation()
            }
        }
        // Streaming keeps the operation open until the background Task finishes.
        // The fallback defer above only handles setup failures before the Task
        // is created; the Task itself owns the normal endOperation() call.

        let modelID = try await ensureLoaded(model: model, countOperation: false)
        let resolvedMedia = try await Self.resolvedMediaRequest(for: messages)
        let messages = resolvedMedia.messages
        let runtime = try validatedRuntimeForRequest(
            modelID: modelID,
            mediaKinds: resolvedMedia.mediaKinds
        )
        let container = runtime.container
        let mtpBinding = runtime.mtpBinding

        let rawPrompt = AFMMLXPromptContext.rawPrompt
        let outputReasoning = MLXOutputReasoningPolicy.tags(
            responseFormat: responseFormat, isRawPrompt: rawPrompt != nil,
            start: self.thinkStartTag, end: self.thinkEndTag)
        let promptText = rawPrompt ?? buildPrompt(from: messages)
        let toolSpecs = convertToToolSpecs(tools, includePythonJSON: shouldUseNativePythonToolJSONTemplate(for: tools))
        // -VV: Log tool schemas as sent to model's Jinja template
        if trace, let toolSpecs {
            for spec in toolSpecs {
                if let data = try? JSONSerialization.data(withJSONObject: spec, options: [.prettyPrinted, .sortedKeys]),
                   let str = String(data: data, encoding: .utf8) {
                    print("\(vvCyan)[\(ts())] [VV] SEND→MODEL tool spec (Jinja):\n\(str)\(vvReset)")
                }
            }
            fflush(stdout)
        }
        let (userInput, mediaTempFiles): (UserInput, [URL])
        if let rawPrompt {
            userInput = Self.makeRawUserInput(prompt: rawPrompt)
            mediaTempFiles = []
        } else {
            (userInput, mediaTempFiles) = try buildUserInput(
                from: messages,
                tools: toolSpecs,
                responseFormat: responseFormat,
                chatTemplateKwargs: chatTemplateKwargs,
                includeSchemaInPrompt: chatTemplateKwargs?.afmIncludeSchemaInPrompt ?? true
            )
        }
        var streamOwnsTempFiles = false
        defer {
            if !streamOwnsTempFiles {
                cleanupTempFiles(mediaTempFiles)
            }
        }
        let promptTokens = estimateTokens(promptText)
        let wantLogprobs = logprobs == true
        let effectiveMaxTokens = capMaxTokensForCapture(
            maxTokens ?? Self.defaultMaximumResponseTokens
        )
        let ignoreEndOfSequence = AFMGenerationContext.ignoreEndOfSequence
        // /metrics: streaming-path queue timestamp. The actual
        // requestStarted/observe calls happen ONLY in the serial-path
        // task below (the batch path's stats are owned by BatchScheduler).
        let streamQueuedAt = Date()
        let structuredJSON = responseFormat?.type == "json_object" || responseFormat?.type == "json_schema"

        let baseParameters = GenerateParameters(
            maxTokens: effectiveMaxTokens,
            kvBits: self.kvBits,
            kvGroupSize: 64,
            quantizedKVStart: 0,
            temperature: normalizedTemperature(temperature),
            topP: normalizedTopP(topP),
            repetitionPenalty: normalizedRepetitionPenalty(repetitionPenalty),
            repetitionContextSize: 64,
            topK: normalizedTopK(topK),
            minP: normalizedMinP(minP),
            presencePenalty: normalizedPresencePenalty(presencePenalty),
            seed: normalizedSeed(seed),
            computeLogprobs: wantLogprobs,
            topLogprobsCount: wantLogprobs ? min(max(topLogprobs ?? 0, 0), 20) : 0,
            ignoreEndOfSequence: ignoreEndOfSequence,
            prefillStepSize: self.resolvedPrefillStepSize
        )
        var params = baseParameters

        // Decide speculative eligibility before selecting the execution lane.
        // Merely loading an MTP head must not serialize unsupported requests
        // (incompatible tool contracts, stops, schemas, logprobs, media, or
        // sampling on greedy-only heads).
        let specGreedyStream = Self.isGreedySpeculationEligible(
            parameters: baseParameters,
            hasTools: !(tools?.isEmpty ?? true),
            hasResponseFormat: responseFormat != nil,
            wantsLogprobs: wantLogprobs,
            hasStopSequences: !(stop?.isEmpty ?? true),
            hasMedia: !resolvedMedia.mediaKinds.isEmpty)
        // Qwen's raw tool stream is parsed by AFMMLXRawToolStreamFallback.
        // Its serial MTP path owns a complete prompt-state replay cache when
        // configured, so a speculative request never borrows an AR radix entry.
        // Other generators retain the tool exclusion; strict grammar needs AR logits.
        let hasQwenNextMTP: Bool = {
            guard case .qwenNext? = mtpBinding?.generator else { return false }
            return true
        }()
        let qwenToolMTPAllowed = hasQwenNextMTP
            && !toolCallParserDisabled
            && !(enableGrammarConstraints && Self.hasStrictTools(tools))
        let mtpStreamEligible = mtpBinding != nil && Self.isSpeculationEligible(
            parameters: baseParameters,
            supportsSampling: mtpBinding?.generator.supportsSampling == true,
            hasTools: !(tools?.isEmpty ?? true),
            allowsTools: qwenToolMTPAllowed,
            hasResponseFormat: responseFormat != nil,
            wantsLogprobs: wantLogprobs,
            hasStopSequences: !(stop?.isEmpty ?? true),
            hasMedia: !resolvedMedia.mediaKinds.isEmpty)

        // Stop/tool transformation can suppress text after tokenization. Until
        // the concurrent path owns a joint text/logprob visibility buffer, use
        // the established serial implementation for this uncommon combination
        // so hidden tokens never leak standalone logprobs.
        let schedulerLogprobsAreVisible = !wantLogprobs
            || ((stop?.isEmpty ?? true) && (tools?.isEmpty ?? true))

        // --- Concurrent path: bypass container.perform lock, route through BatchScheduler ---
        // GLM and the opt-in Qwen adapter retain request-owned target/head state
        // in the scheduler. Other MTP implementations keep the serial lane.
        let schedulerOwnsGLMMTP = mtpStreamEligible
            && currentModelArchitecture?.canonicalModelType == "glm5_next"
            && maxConcurrent > 1
        let requestScheduler = withStateLock {
            schedulerModelID == modelID ? self.scheduler : nil
        }
        let schedulerOwnsQwenMTP = mtpStreamEligible && maxConcurrent > 1
            && requestScheduler?.ownsQwenMTPSessions == true
        if let scheduler = requestScheduler,
           Self.shouldUseStreamingScheduler(
                schedulerAvailable: true,
                mtpStreamEligible: mtpStreamEligible,
                schedulerCanPreserveLogprobVisibility:
                    schedulerLogprobsAreVisible,
                schedulerOwnsGLMMTP: schedulerOwnsGLMMTP,
                schedulerOwnsQwenMTP: schedulerOwnsQwenMTP)
        {
            let pipelineStart = debugLogging ? Date() : Date.distantPast

            // Use scheduler's tokenizer directly — no container lock needed.
            let constrainedDecoding = self.setupConstrainedDecodingProcessor(
                modelID: modelID,
                responseFormat: responseFormat,
                tokenizer: scheduler.tokenizer,
                tools: tools
            )
            let outputReasoning = MLXOutputReasoningPolicy.tags(
                responseFormat: responseFormat, isRawPrompt: rawPrompt != nil,
                hasJSONGrammar: constrainedDecoding?.mode == "json_schema",
                start: self.thinkStartTag, end: self.thinkEndTag)
            if let constrainedDecoding {
                params.extraProcessor = constrainedDecoding.processor
            }
            let tConstraint = debugLogging ? Date() : Date.distantPast

            let toolRuntimeConfig: BatchScheduler.ToolCallRuntimeConfiguration?
            if let tools, !tools.isEmpty, !toolCallParserDisabled {
                toolRuntimeConfig = nativeToolCallRuntimeConfiguration(tools: tools)
            } else {
                toolRuntimeConfig = nil
            }

            let tToolSetup = debugLogging ? Date() : Date.distantPast
            let input = try await scheduler.prepareInput(userInput)
            let tTokenize = debugLogging ? Date() : Date.distantPast
            let preparedPromptTokens = input.text.tokens.reshaped(-1).asArray(Int.self).count

            // If the chat template appended a think start tag to the prompt
            // (e.g. Qwen3.5-27B's template ends with `<think>\n`), the model
            // begins generation already inside a think block and the stream
            // never contains an opening tag. Detect this and synthesize a
            // leading chunk so the controller's reasoning extractor latches
            // on. Mirrors the serial-streaming path at line ~2061. (#99)
            let templateOpenedThink: Bool = {
                guard let thinkStart = outputReasoning.start else { return false }
                let tokens = input.text.tokens
                let ndim = tokens.ndim
                let seqLen = tokens.dim(ndim - 1)
                guard seqLen > 0 else { return false }
                let flat = tokens.reshaped(-1)
                let suffixStart = max(0, seqLen - 8)
                let suffix = flat[suffixStart ..< seqLen].asArray(Int.self)
                let decoded = scheduler.tokenizer.decode(tokens: suffix)
                return Self.promptSuffixOpensThink(
                    decoded,
                    startTag: thinkStart,
                    endTag: outputReasoning.end
                )
            }()

            let schedulerStream = Self.submittingAdmittedBatchRequest {
                scheduler.submit(
                    input: input,
                    parameters: params,
                    promptTokens: preparedPromptTokens,
                    toolCallRuntimeConfig: toolRuntimeConfig,
                    constraintRuntimeConfig: constrainedDecoding.map {
                        BatchScheduler.ConstraintRuntimeConfiguration(
                            mode: $0.mode,
                            matcherHandle: $0.matcherHandle
                        )
                    },
                    stopSequences: (stop ?? []) + self.implicitStopSequences,
                    thinkStartTag: outputReasoning.start,
                    thinkEndTag: outputReasoning.end,
                    templateOpenedThink: templateOpenedThink,
                    jsonStopFilter: structuredJSON && !((stop ?? []) + self.implicitStopSequences).isEmpty
                        ? MLXJSONStopFilter(
                            startTag: outputReasoning.start, endTag: outputReasoning.end,
                            insideReasoning: templateOpenedThink,
                            stopSequences: (stop ?? []) + self.implicitStopSequences) : nil,
                    requestId: reqId,
                    usesGLMMTP: schedulerOwnsGLMMTP,
                    usesQwenMTP: schedulerOwnsQwenMTP
                )
            }
            let effectiveStream: AsyncThrowingStream<StreamChunk, Error>
            if templateOpenedThink, let thinkStart = outputReasoning.start {
                effectiveStream = AsyncThrowingStream { continuation in
                    let task = Task {
                        continuation.yield(StreamChunk(syntheticText: thinkStart))
                        do {
                            for try await chunk in schedulerStream {
                                continuation.yield(chunk)
                            }
                            continuation.finish()
                        } catch {
                            continuation.finish(throwing: error)
                        }
                    }
                    continuation.onTermination = { _ in task.cancel() }
                }
            } else {
                effectiveStream = schedulerStream
            }
            self.cleanupTempFiles(mediaTempFiles)

            if debugLogging {
                let tSubmit = Date()
                let total = tSubmit.timeIntervalSince(pipelineStart) * 1000
                let constraint = tConstraint.timeIntervalSince(pipelineStart) * 1000
                let toolSetup = tToolSetup.timeIntervalSince(tConstraint) * 1000
                let tokenize = tTokenize.timeIntervalSince(tToolSetup) * 1000
                let submit = tSubmit.timeIntervalSince(tTokenize) * 1000
                print("[\(ts())] [Pipeline] req=\(reqId) total=\(String(format: "%.1f", total))ms constraint=\(String(format: "%.1f", constraint))ms tool_setup=\(String(format: "%.1f", toolSetup))ms tokenize=\(String(format: "%.1f", tokenize))ms submit=\(String(format: "%.1f", submit))ms tokens=\(preparedPromptTokens)")
            }

            // Derive tool call tags (same logic as serial path, below)
            let toolTags = toolRuntimeConfig.map { ($0.startTag, $0.endTag) }

            let operationOwningStream = Self.operationOwningStream(
                effectiveStream,
                onFinish: { [weak self] in self?.endOperation() })
            endOperationOnExit = false
            return (modelID, operationOwningStream, preparedPromptTokens, toolTags?.0, toolTags?.1, outputReasoning.start, outputReasoning.end)
        }

        // --- Speculative streaming (serial, text-only; Qwen Next also samples) ---
        // Same eligibility as the non-streaming fast paths, plus: no stop sequences (the
        // speculative generators don't implement stop — fall back to AR when stop is requested).
        // The generator's per-token `onToken` callback drives incremental detokenization, yielding
        // an SSE text delta per emitted token; think-tag extraction is done by the controller from
        // those deltas (we return the think tags). Output matches the non-streaming fast path.
        let loadedSupportsDSpark: Bool
        if specGreedyStream && afmDSparkEnabled() {
            loadedSupportsDSpark = await container.perform { context in
                (context.model as? DeepseekV4Model)?.supportsEmbeddedDSpark == true
            }
        } else {
            loadedSupportsDSpark = false
        }
        let dsparkStreamEligible = specGreedyStream && loadedSupportsDSpark
        let eagle3StreamEligible = specGreedyStream && Eagle3Runtime.shared.active != nil
        if dsparkStreamEligible || eagle3StreamEligible || mtpStreamEligible {
            // Prep prompt ids under the lock; nil => multimodal/empty/wrong-model => fall back to AR.
            // Also detect a template-opened think block (last prompt tokens contain thinkStart): for
            // thinking models whose chat template begins reasoning in the prompt, the generated
            // stream never contains the opening tag, so we must synthesize a leading thinkStart chunk
            // (mirrors the scheduler/serial paths) or the controller classifies reasoning as content.
            let prep: (ids: [Int], openedThink: Bool)? = try await container.perform { context -> (ids: [Int], openedThink: Bool)? in
                let lmInput = try await context.processor.prepare(input: userInput)
                if self.isMultimodalInput(lmInput) { return nil }
                if dsparkStreamEligible
                    && !((context.model as? DeepseekV4Model)?.supportsEmbeddedDSpark == true)
                { return nil }
                if eagle3StreamEligible && !(context.model is Gemma4Model) { return nil }
                let ids = self.extractTokenArray(lmInput)
                if ids.isEmpty { return nil }
                var opened = false
                if let ts = outputReasoning.start, !ids.isEmpty {
                    let decoded = context.tokenizer.decode(tokens: Array(ids.suffix(8)))
                    opened = Self.promptSuffixOpensThink(
                        decoded,
                        startTag: ts,
                        endTag: outputReasoning.end
                    )
                }
                return (ids, opened)
            }
            if let prep {
                let promptIds = prep.ids
                let openedThink = prep.openedThink
                let useDSpark = dsparkStreamEligible
                let useEagle3 = !useDSpark && eagle3StreamEligible
                let maxTok = effectiveMaxTokens
                let dbg = debugLogging
                let thinkStartTag = outputReasoning.start
                let stream = AsyncThrowingStream<StreamChunk, Error> { continuation in
                    let task = Task {
                        defer { self.cleanupTempFiles(mediaTempFiles) }
                        StatsAggregator.shared.requestStarted()
                        if openedThink, let thinkStartTag {
                            continuation.yield(StreamChunk(syntheticText: thinkStartTag))
                        }
                        let t0 = Date.timeIntervalSinceReferenceDate
                        do {
                            let generation = try await container.perform { context -> (
                                outCount: Int, cachedTokens: Int, prefillTime: TimeInterval
                            ) in
                                let eos = context.resolvedEOSTokenIds
                                var allTokens: [Int] = []
                                var prevText = ""
                                let emit: (Int) -> Bool = { tok in
                                    if Task.isCancelled { return false }    // client disconnected
                                    if eos.contains(tok) { return false }   // stop; never stream EOS
                                    allTokens.append(tok)
                                    let full = context.tokenizer.decode(tokens: allTokens)
                                    if full.count > prevText.count {
                                        continuation.yield(StreamChunk(text: String(full.dropFirst(prevText.count))))
                                        prevText = full
                                    }
                                    return true
                                }
                                if useDSpark, let model = context.model as? DeepseekV4Model {
                                    let limit = ProcessInfo.processInfo.environment["AFM_DSPARK_DRAFT"]
                                        .flatMap(Int.init)
                                    let generator = DeepseekV4DSparkGenerator(
                                        model: model, draftLimit: limit)
                                    _ = generator.generate(
                                        promptIds: promptIds, maxTokens: maxTok,
                                        eosIds: eos, onToken: emit)
                                } else if useEagle3, let drafter = Eagle3Runtime.shared.active,
                                   let model = context.model as? Gemma4Model {
                                    let block = ProcessInfo.processInfo.environment["AFM_EAGLE3_BLOCK"].flatMap { Int($0) } ?? 2
                                    let g = Gemma4Eagle3Generator(drafter: drafter)
                                    _ = g.generateSpeculative(model: model, promptIds: promptIds,
                                                              maxTokens: maxTok, eosIds: eos,
                                                              blockSize: block, onToken: emit)
                                } else if let gen = mtpBinding?.generator {
                                    if case .muse = gen {
                                        var decoder = MuseStreamDecoder { context.tokenizer.decode(tokens: $0) }
                                        var prefillTime = 0.0
                                        var count = 0
                                        _ = gen.generate(
                                            promptIds: promptIds, maxTokens: maxTok, eosIds: eos,
                                            parameters: baseParameters,
                                            onPrepared: { prefillTime = Date.timeIntervalSinceReferenceDate - t0 },
                                            onToken: { id in
                                                guard !Task.isCancelled else { return false }
                                                count += 1
                                                let delta = decoder.append(id)
                                                if !delta.isEmpty {
                                                    continuation.yield(StreamChunk(text: delta))
                                                }
                                                return true
                                            })
                                        let tail = decoder.finish()
                                        if !Task.isCancelled, !tail.isEmpty {
                                            continuation.yield(StreamChunk(text: tail))
                                        }
                                        return (count, 0, prefillTime)
                                    }
                                    if case .glm(let generator) = gen,
                                       let replayState = self.glmMTPPromptReplayCache?
                                           .findExactMatch(modelID: modelID, promptIds: promptIds)
                                    {
                                        _ = generator.generate(
                                            promptState: replayState,
                                            maxTokens: maxTok,
                                            eosIds: eos,
                                            onToken: emit)
                                        return (allTokens.count, replayState.promptIds.count, 0)
                                    }

                                    if case .glm(let generator) = gen,
                                       let replayCache = self.glmMTPPromptReplayCache
                                    {
                                        let shouldCaptureReplayState =
                                            replayCache.canStore(
                                                modelID: modelID,
                                                promptIds: promptIds)
                                        _ = generator.generate(
                                            promptIds: promptIds,
                                            maxTokens: maxTok,
                                            eosIds: eos,
                                            onToken: emit,
                                            onPromptState: shouldCaptureReplayState
                                                ? { state in
                                                    _ = replayCache.insert(
                                                        state, modelID: modelID)
                                                }
                                                : nil)
                                    } else if case .qwenNext(let generator) = gen
                                    {
                                        let replayCache = self.qwenSerialMTPPromptReplayCache
                                        let replayState = replayCache?.find(prompt: promptIds, allowPrefix: true)
                                        let capture = replayState?.promptIds.count != promptIds.count
                                            && replayCache?.canStore(prompt: promptIds) == true
                                        let env = QwenMTPExecutionProfile.environment
                                        let backoff = BatchScheduler.qwenMTPReplayBackoffTokenCount(
                                            env["AFM_QWEN_MTP_REPLAY_BACKOFF"])
                                        guard let session = generator.makeSession(
                                            promptIds: promptIds, maxTokens: maxTok, eosIds: eos,
                                            temperature: baseParameters.temperature,
                                            topP: baseParameters.topP, seed: baseParameters.seed,
                                            promptState: replayState,
                                            retainPromptState: capture,
                                            allowPromptPrefixReplay: true,
                                            prefillStepSize: baseParameters.prefillStepSize,
                                            promptSnapshotBackoffTokens:
                                                BatchScheduler.qwenMTPReplayCaptureBackoff(
                                                    backoff,
                                                    onlyOnMiss: env["AFM_QWEN_MTP_REPLAY_BACKOFF_ON_MISS"] == "1",
                                                    cacheHit: replayState != nil),
                                            // Batched verification changes greedy tool decisions on
                                            // real Codex prompts. Keep tool MTP on the conformant
                                            // singleton verifier regardless of throughput profile.
                                            verificationPolicyOverride: !(tools?.isEmpty ?? true)
                                                ? .strictSingletonEquivalent : nil)
                                        else { throw MLXServiceError.loadFailed("Unable to create Qwen MTP session") }
                                        if let captured = session.takePromptState(), let replayCache {
                                            let inserted = replayCache.insert(prompt: captured.promptIds,
                                                value: captured,
                                                valueBytes: captured.estimatedRetainedBytes,
                                                sourcePrompt: env["AFM_QWEN_MTP_REPLAY_BACKOFF_ON_MISS"] == "1"
                                                    && backoff > 0 ? promptIds : nil)
                                            if dbg {
                                                print("[\(ts())] [Qwen-MTPReplay] captured=\(captured.promptIds.count) "
                                                    + "bytes=\(captured.estimatedRetainedBytes) stored=\(inserted) "
                                                    + "entries=\(replayCache.count) retained=\(replayCache.retainedBytes)")
                                            }
                                        }
                                        let prefillTime = Date.timeIntervalSinceReferenceDate - t0
                                        while let token = session.nextToken() {
                                            if !emit(token) { break }
                                        }
                                        return (allTokens.count, replayState?.promptIds.count ?? 0,
                                            prefillTime)
                                    } else {
                                        _ = gen.generate(promptIds: promptIds, maxTokens: maxTok,
                                                         eosIds: eos, parameters: baseParameters,
                                                         onToken: emit)
                                    }
                                    return (allTokens.count, 0, 0)
                                }
                                return (allTokens.count, 0, 0)
                            }
                            let outCount = generation.outCount
                            let totalTime = Date.timeIntervalSinceReferenceDate - t0
                            let generateTime = max(0, totalTime - generation.prefillTime)
                            if dbg {
                                let tps = generateTime > 0 ? Double(outCount) / generateTime : 0
                                let engine = useDSpark ? "DSpARK" : (useEagle3 ? "EAGLE3" : "MTP")
                                print("[\(ts())] [\(engine)] streamed \(outCount) tok in \(String(format: "%.2f", generateTime))s (\(String(format: "%.1f", tps)) tok/s)")
                            }
                            continuation.yield(StreamChunk(text: "", promptTokens: promptIds.count,
                                                           completionTokens: outCount,
                                                           cachedTokens: generation.cachedTokens,
                                                           promptTime: generation.prefillTime,
                                                           generateTime: generateTime))
                            StatsAggregator.shared.requestSucceeded(reason: "stop")
                            StatsAggregator.shared.requestCompleted()
                            continuation.finish()
                        } catch {
                            // Surface model/tokenizer/generator failures instead of masking them as
                            // an empty success (don't emit a final usage chunk; fail the stream).
                            StatsAggregator.shared.requestSucceeded(reason: "error")
                            StatsAggregator.shared.requestCompleted()
                            continuation.finish(throwing: error)
                        }
                        self.endOperation()
                    }
                    // Cancel the decode if the SSE client disconnects (frees the serial lock + GPU).
                    continuation.onTermination = { _ in task.cancel() }
                }
                streamOwnsTempFiles = true
                endOperationOnExit = false
                return (modelID, stream, promptTokens, nil, nil, outputReasoning.start, outputReasoning.end)
            }
        }

        // --- Serial path: full-featured generation via container.perform lock ---
        // GPU capture/trace/profile: snapshot state before the async Task
        let streamCapturePath = gpuCapturePath
        let streamCapturing = beginGPUCaptureIfNeeded()
        let streamTracing = beginGPUTraceIfNeeded()
        let streamGpuProfile = gpuProfile
        if streamGpuProfile { printGPUProfileHeader() }
        // Resolve grammar framing before returning stream metadata. Suppression
        // depends on an actual matcher, not merely a requested response format;
        // prompt-only JSON still needs its leading reasoning separated. Ordinary
        // requests do not add a tokenizer/actor read.
        let serialConstraint: ConstrainedDecodingSetup?
        if responseFormat != nil || !(tools?.isEmpty ?? true) {
            serialConstraint = await container.perform { context in
                self.setupConstrainedDecodingProcessor(
                    modelID: modelID, responseFormat: responseFormat,
                    tokenizer: context.tokenizer, tools: tools)
            }
        } else {
            serialConstraint = nil
        }
        let serialOutputReasoning = MLXOutputReasoningPolicy.tags(
            responseFormat: responseFormat, isRawPrompt: rawPrompt != nil,
            hasJSONGrammar: serialConstraint?.mode == "json_schema",
            start: self.thinkStartTag, end: self.thinkEndTag)
        let stream = AsyncThrowingStream<StreamChunk, Error> { continuation in
            // /metrics: serial-streaming counters. Captured here (after the
            // batch-path branch has been ruled out) so we don't double-count
            // with BatchScheduler.submit().
            StatsAggregator.shared.requestStarted()
            // Mutables filled inside container.perform so the final
            // observation can fire just before continuation.finish().
            // Held in a scratch box so the nested @Sendable perform closure can
            // mutate them (Swift 6); the box also carries the non-Sendable input.
            let streamScratch = StreamingScratch()
            streamScratch.userInput = userInput
            let task = Task {
                defer { self.endOperation() }
                do {
                    try await container.perform { context in
                        // Local generation params (the outer `params` is a captured
                        // var used by the concurrent path; a fresh local keeps this
                        // @Sendable closure free of captured-var mutation).
                        var params = baseParameters
                        // Grammar constraint setup — see non-streaming path for details.
                        let constrainedDecoding = serialConstraint
                        let outputReasoning = serialOutputReasoning
                        defer {
                            constrainedDecoding?.matcherHandle?.release()
                        }
                        if let constrainedDecoding {
                            params.extraProcessor = constrainedDecoding.processor
                        }

                        let input = try await context.processor.prepare(input: streamScratch.userInput)

                        // -VV: decode and print the full prompt (streaming path)
                        if self.trace {
                            let allTokens = input.text.tokens.reshaped(-1).asArray(Int.self)
                            let decoded = context.tokenizer.decode(tokens: allTokens)
                            print("\(vvCyan)[\(ts())] [VV] SEND→MODEL full prompt (\(allTokens.count) tokens):\n\(decoded)\(vvReset)")
                            print("[AFM_PROMPT_TOKEN_IDS] \(allTokens)")
                            fflush(stdout)
                        }

                        // If the chat template appended a think tag, inject it
                        // into the stream so the reasoning extractor can detect it.
                        let thinkStart = outputReasoning.start
                        let thinkEnd = outputReasoning.end
                        var templateInjectedThink = false
                        let tokens = input.text.tokens
                        let ndim = tokens.ndim
                        let seqLen = tokens.dim(ndim - 1)
                        if let thinkStart, seqLen > 0 {
                            let flat = tokens.reshaped(-1)
                            let suffixStart = max(0, seqLen - 8)
                            let suffix = flat[suffixStart ..< seqLen].asArray(Int.self)
                            let decoded = context.tokenizer.decode(tokens: suffix)
                            if Self.promptSuffixOpensThink(
                                decoded,
                                startTag: thinkStart,
                                endTag: thinkEnd
                            ) {
                                continuation.yield(StreamChunk(syntheticText: thinkStart))
                                templateInjectedThink = true
                            }
                        }

                        // Prompt caching: determine cache hit/miss
                        let fullPromptTokenCount = input.text.tokens.reshaped(-1).asArray(Int.self).count
                        let useCache = !self.isMultimodalInput(input)
                        let inputTokens = useCache ? self.extractTokenArray(input) : []
                        if debugLogging {
                            let cacheState = self.radixCache != nil ? "active(\(self.radixCache!.count) entries)" : "nil"
                            print("[\(ts())] [PrefixCache] Path: streaming | useCache=\(useCache) | radixCache=\(cacheState)")
                            if useCache && inputTokens.count > 0 {
                                print("[\(ts())] [PrefixCache] Input: \(inputTokens.count) tokens, first20=\(Array(inputTokens.prefix(20)))")
                            }
                        }
                        var generationCache = context.model.newCache(parameters: params)
                        var generateInput: LMInput
                        var streamCachedTokens = 0
                        var cachedPromptOutput: LMOutput?

                        var cacheOutcome = useCache ? "disabled" : "multimodal-skip"
                        var cacheLookupTime: Double? = nil
                        var cacheRestoreTime: Double? = nil
                        var cacheTrimTime: Double? = nil
                        var cacheTruncateTime: Double? = nil

                        if useCache, let radix = self.radixCache {
                            let tLookup0 = Date.timeIntervalSinceReferenceDate
                            let requiresExactBoundary = MLXPrefixReplayPolicy
                                .requiresExactBoundaryRestore(generationCache)
                            let candidateMatch = requiresExactBoundary
                                ? radix.findExactBoundaryMatch(inputTokens)
                                : radix.findPrefixMatch(inputTokens)
                            let match = MLXPrefixReplayPolicy.validatedRestoreMatch(candidateMatch, cache: generationCache)
                            let prefixLen = match.prefixLen
                            let layerStates = match.layerStates
                            let layerMetaStates = match.layerMetaStates
                            let tLookup1 = Date.timeIntervalSinceReferenceDate
                            cacheLookupTime = tLookup1 - tLookup0
                            let exactReplayLogits = MLXPrefixReplayPolicy.exactReplayLogits(
                                from: match,
                                inputTokenCount: inputTokens.count,
                                requiresExactBoundary: requiresExactBoundary
                            )
                            let effectivePrefix = exactReplayLogits == nil
                                ? self.effectiveCachedPrefix(
                                    prefixLen: prefixLen,
                                    inputTokenCount: inputTokens.count,
                                    requiresExactBoundary: requiresExactBoundary,
                                    sourceTokenCount: match.sourceTokenCount,
                                    modelType: type(of: context.model)
                                )
                                : inputTokens.count
                            let bypassExactReplay = prefixLen == inputTokens.count && effectivePrefix == 0 && prefixLen > 0

                            if effectivePrefix > 0, let states = layerStates {
                                let tRestore0 = Date.timeIntervalSinceReferenceDate
                                let restoredStates = MLXPrefixReplayPolicy.restoredLayerStates(
                                    states,
                                    cache: generationCache
                                )
                                // Restore KV cache from radix tree state
                                for i in 0..<generationCache.count where i < restoredStates.count {
                                    MLXPrefixReplayPolicy.installLayerState(restoredStates[i], into: &generationCache[i],
                                        sourceBoundary: match.sourceTokenCount)
                                    let savedMetaState = layerMetaStates.flatMap {
                                        i < $0.count ? $0[i] : nil
                                    }
                                    if let adjustedMetaState = self.restoredMetaState(
                                        for: generationCache[i],
                                        savedMetaState: savedMetaState
                                    ) {
                                        generationCache[i].metaState = adjustedMetaState
                                    }
                                }
                                let tRestore1 = Date.timeIntervalSinceReferenceDate
                                // Trim to effective prefix length
                                for i in 0..<generationCache.count {
                                    let excess = generationCache[i].offset - effectivePrefix
                                    if excess > 0 { generationCache[i].trim(excess) }
                                }
                                let tTrim = Date.timeIntervalSinceReferenceDate
                                // Physically truncate trimmed cache arrays to eliminate stale data. (#47)
                                for i in 0..<generationCache.count {
                                    if generationCache[i].isTrimmable && generationCache[i].offset > 0
                                        && self.supportsPhysicalTruncation(generationCache[i])
                                    {
                                        generationCache[i].truncateToOffset()
                                    }
                                }
                                let tRoundtrip = Date.timeIntervalSinceReferenceDate
                                let suffixTokens = Array(inputTokens[effectivePrefix...])
                                if let exactReplayLogits {
                                    cachedPromptOutput = LMOutput(logits: exactReplayLogits)
                                    generateInput = input
                                } else {
                                    generateInput = MLXPrefixReplayPolicy.replayInput(
                                        from: input,
                                        effectivePrefix: effectivePrefix
                                    )
                                }
                                streamCachedTokens = effectivePrefix
                                cacheOutcome = "hit"
                                StatsAggregator.shared.cacheHit()  // /metrics: afm:radix_cache_hits_total
                                cacheRestoreTime = tRestore1 - tRestore0
                                cacheTrimTime = tTrim - tRestore1
                                cacheTruncateTime = tRoundtrip - tTrim
                                self.logCachePrefill(
                                    mode: "streaming",
                                    outcome: "hit",
                                    inputTokenCount: inputTokens.count,
                                    cachedTokenCount: effectivePrefix,
                                    suffixTokenCount: suffixTokens.count,
                                    radixEntryCount: radix.count,
                                    cache: generationCache,
                                    lookupTime: cacheLookupTime,
                                    restoreTime: tRestore1 - tRestore0,
                                    trimTime: tTrim - tRestore1,
                                    truncateTime: tRoundtrip - tTrim
                                )
                                self.logReplayBoundary(
                                    tokenizer: context.tokenizer,
                                    mode: "streaming",
                                    inputTokens: inputTokens,
                                    effectivePrefix: effectivePrefix
                                )
                                if debugLogging {
                                    print("[\(ts())] [KVCache] Radix hit: \(effectivePrefix)/\(inputTokens.count) tokens cached, processing \(suffixTokens.count) suffix")
                                    print("[\(ts())] [PrefixCache] Timing: restore=\(String(format: "%.3f", tRestore1 - tRestore0))s trim=\(String(format: "%.3f", tTrim - tRestore1))s roundtrip=\(String(format: "%.3f", tRoundtrip - tTrim))s total=\(String(format: "%.3f", tRoundtrip - tRestore0))s")
                                }
                            } else {
                                generateInput = input
                                cacheOutcome = bypassExactReplay ? "exact-replay-bypass" : "miss"
                                StatsAggregator.shared.cacheMiss()  // /metrics: afm:radix_cache_misses_total
                                self.logCachePrefill(
                                    mode: "streaming",
                                    outcome: cacheOutcome,
                                    inputTokenCount: inputTokens.count,
                                    cachedTokenCount: 0,
                                    suffixTokenCount: inputTokens.count,
                                    radixEntryCount: radix.count,
                                    cache: generationCache,
                                    lookupTime: cacheLookupTime
                                )
                                if debugLogging {
                                    print("[\(ts())] [KVCache] Cache miss, full prefill for \(inputTokens.count) tokens")
                                }
                            }
                        } else {
                            generateInput = input
                            self.logCachePrefill(
                                mode: "streaming",
                                outcome: useCache ? "disabled" : "multimodal-skip",
                                inputTokenCount: inputTokens.count,
                                cachedTokenCount: 0,
                                suffixTokenCount: inputTokens.count,
                                radixEntryCount: self.radixCache?.count,
                                cache: generationCache
                            )
                            if debugLogging {
                                print("[\(ts())] [KVCache] Multimodal input, skipping cache")
                            }
                        }

                        // Emit cached token count so the controller can include it in usage
                        continuation.yield(StreamChunk(text: "", cachedTokens: streamCachedTokens))
                        self.logUsageChunk(stage: "preliminary", streaming: true, cachedTokens: streamCachedTokens)

                        let activeStops = ((stop ?? []) + self.implicitStopSequences).filter { !$0.isEmpty }
                        // Buffer to handle stop strings that span chunk boundaries.
                        // Stop sequences only apply to content OUTSIDE <think> blocks —
                        // thinking models emit reasoning inside <think>...</think> tags
                        // and stop strings like "3." or "\n" commonly appear in reasoning.
                        var stopBuffer = MLXStreamingStopBuffer(stopSequences: activeStops)
                        var insideThink = templateInjectedThink
                        var visibleBoundary = MLXReasoningVisibleBoundary()
                        let reasoningEndBoundary = thinkEnd.map(MLXReasoningEndBoundary.init)
                        var jsonStopFilter = structuredJSON && !activeStops.isEmpty
                            ? MLXJSONStopFilter(startTag: thinkStart, endTag: thinkEnd,
                                insideReasoning: templateInjectedThink, stopSequences: activeStops) : nil
                        let genStart = Date()
                        var firstTokenTime: Date?
                        var observedGenerationTokenCount = 0
                        var receivedCompletionInfo = false
                        streamScratch.streamStatPromptTokens = fullPromptTokenCount

                        var pendingLogprobs: [TokenLogprobData]? = nil
                        var nextToolCallIndex = 0
                        var saveTrimTime: Double? = nil
                        var saveTruncateTime: Double? = nil
                        var saveInsertTime: Double? = nil
                        // INSTRUMENT: Dump cache state right before generation starts (streaming)
                        if debugLogging || self.trace {
                            print("[\(ts())] [PREFLIGHT-STREAM] About to generate. Cache layers: \(generationCache.count), input shape: \(generateInput.text.tokens.shape)")
                            for i in 0..<min(generationCache.count, 40) {
                                let layer = generationCache[i]
                                if layer.offset > 0 || (i < 8 && (i % 4 == 3 || i < 2)) {
                                    let shapes = layer.state.map { "\($0.shape)" }.joined(separator: ", ")
                                    print("[\(ts())] [PREFLIGHT-STREAM] cache[\(i)] (\(type(of: layer))): offset=\(layer.offset), shapes=[\(shapes)]")
                                }
                            }
                            fflush(stdout)
                        }
                        let generationIterator: TokenIterator
                        let capturesPromptBoundary = self.shouldCaptureSerialPromptBoundary(
                            input: input, cache: generationCache, parameters: params)
                        let promptBoundaryObserver: ((LMOutput, [KVCache]) -> Void)? =
                            capturesPromptBoundary && cachedPromptOutput == nil
                            ? { output, cache in
                                guard output.state == nil, let radix = self.radixCache else { return }
                                let tSave0 = Date.timeIntervalSinceReferenceDate
                                let states = MLXPrefixReplayPolicy.snapshotLayerStates(cache)
                                radix.insert(
                                    tokens: inputTokens,
                                    layerStates: states,
                                    layerMetaStates: cache.map { $0.metaState },
                                    promptLogits: MLXPrefixReplayPolicy.promptBoundaryLogits(output.logits),
                                    statesAreIndependentSnapshots: true
                                )
                                let tSave1 = Date.timeIntervalSinceReferenceDate
                                saveInsertTime = tSave1 - tSave0
                                self.logCacheSave(
                                    mode: "streaming",
                                    inputTokenCount: inputTokens.count,
                                    radixEntryCount: radix.count,
                                    cache: cache,
                                    insertTime: saveInsertTime
                                )
                            } : nil
                        var preparedPrefill: (([KVCache]) throws -> LMOutput)? =
                            cachedPromptOutput.map { output in { _ in output } }
                        let replayBackoff = BatchScheduler.qwenARReplayBackoffTokenCount(
                            ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_BACKOFF"])
                        // Keep serial HTTP streaming and non-streaming on the
                        // same exact-boundary snapshot policy as batch admission.
                        if preparedPrefill == nil, replayBackoff > 0,
                           MLXReplayPrefill.supportsSerialTextBackoff(
                               modelType: type(of: context.model), eligibleInput: capturesPromptBoundary) {
                            preparedPrefill = { cache in
                                try MLXReplayPrefill.prepareWithSnapshot(
                                    model: context.model, cache: cache, inputTokens: inputTokens,
                                    restoredPrefix: streamCachedTokens,
                                    prefillStepSize: params.prefillStepSize,
                                    promptSnapshotBackoffTokens: replayBackoff,
                                    captureFinalCheckpoint: false,
                                    serialTextReplay: true,
                                    checkpoint: { boundary, states, metadata in
                                        self.radixCache?.insert(tokens: Array(inputTokens.prefix(boundary)),
                                            layerStates: states, layerMetaStates: metadata,
                                            statesAreIndependentSnapshots: true)
                                    }).output
                            }
                        }
                        do {
                            (generationCache.first as? V41Sequence)?.configureDraftSampling(params)
                            generationIterator = try TokenIterator(
                                input: generateInput,
                                model: context.model,
                                cache: generationCache,
                                parameters: params,
                                processorPrompt: streamCachedTokens > 0 ? MLXArray(inputTokens) : nil,
                                preparedPrefill: preparedPrefill,
                                promptBoundaryObserver: promptBoundaryObserver
                            )
                        } catch {
                            if debugLogging {
                                print("[\(ts())] [PrefixCache] Invalidate: generation setup error (streaming)")
                            }
                            self.radixCache?.invalidateAll()
                            throw error
                        }
                        let (generationStream, generationTask) = MLXLMCommon.generateTask(
                            promptTokenCount: generateInput.text.tokens.size,
                            modelConfiguration: Self.generationConfiguration(
                                context.configuration, rawPrompt: rawPrompt, hasTools: !(tools?.isEmpty ?? true)),
                            tokenizer: context.tokenizer,
                            iterator: generationIterator,
                            stopAfterToolCall: params.stopAfterToolCall,
                            ignoreEndOfSequence: params.ignoreEndOfSequence,
                            tools: toolSpecs
                        )
                        var generationWasCancelled = false
                        do {
                            for await piece in generationStream {
                                if Task.isCancelled {
                                    print("[\(ts())] [MLX] Generation cancelled by client")
                                    generationWasCancelled = true
                                    break
                                }
                                if case .tokenLogprobs(let lps) = piece {
                                    pendingLogprobs = lps
                                } else if case .chunk(let rawText) = piece {
                                    // MLXLMCommon emits one chunk event per generated token,
                                    // including tokens that complete an API stop sequence.
                                    // Keep an independent count because stopping early cancels
                                    // the task before its terminal `.info` event is guaranteed.
                                    observedGenerationTokenCount += 1
                                    if firstTokenTime == nil { firstTokenTime = Date() }
                                    var resolved: [ResolvedLogprob]?
                                    if let lps = pendingLogprobs {
                                        resolved = self.resolveLogprobs(lps, tokenizer: context.tokenizer)
                                    } else {
                                        resolved = nil
                                    }

                                    // Drop structural wrapper tokens (e.g. Cohere <|START_TEXT|>) at the
                                    // source, where chunks are still per-token and the tag is atomic —
                                    // the stopBuffer flush below can split a tag mid-string, defeating
                                    // any downstream per-piece strip. Tags that double as stop strings
                                    // are kept so string-level stop matching still sees them. (#148)
                                    let text = preserveStructuralTags || self.structuralStripTags.isEmpty ? rawText : {
                                        var t = rawText
                                        for tag in self.structuralStripTags
                                        where !activeStops.contains(tag) && t.contains(tag) {
                                            t = t.replacingOccurrences(of: tag, with: "")
                                        }
                                        return t
                                    }()

                                    if let chunks = jsonStopFilter?.consume(text, logprobs: resolved) {
                                        for chunk in chunks {
                                            continuation.yield(chunk)
                                        }
                                        pendingLogprobs = nil
                                        if jsonStopFilter?.stopped == true {
                                            streamScratch.streamStatStoppedBySequence = true
                                            break
                                        }
                                        continue
                                    }

                                    // Track think boundaries for stop sequence scoping
                                    if let ts = thinkStart, text.contains(ts) { insideThink = true }
                                    let endOffset = reasoningEndBoundary?.endOffset(
                                        in: text, whileInsideReasoning: insideThink)
                                    if endOffset != nil { insideThink = false }

                                    if !activeStops.isEmpty && !insideThink {
                                        // If we just transitioned out of think, pass the reasoning tail +
                                        // end tag through (the controller needs the end tag to close the
                                        // think block — swallowing it left the stream inside reasoning
                                        // forever, #148); only the visible text after it is stop-scoped.
                                        if let endOffset {
                                            let throughEnd = String(text[..<endOffset])
                                            continuation.yield(StreamChunk(text: throughEnd, logprobs: resolved))
                                            resolved = nil
                                            visibleBoundary.reasoningEnded()
                                            let afterThink = visibleBoundary.visibleText(
                                                String(text[endOffset...]))
                                            if !afterThink.isEmpty {
                                                let outcome = stopBuffer.consume(afterThink)
                                                if let visible = outcome.text {
                                                    continuation.yield(StreamChunk(
                                                        copying: StreamChunk(
                                                            text: visible,
                                                            logprobs: resolved,
                                                            stoppedBySequence: outcome.stopped ? true : nil
                                                        ),
                                                        generatedTokenCount: 0
                                                    ))
                                                }
                                                if outcome.stopped {
                                                    streamScratch.streamStatStoppedBySequence = true
                                                    break
                                                }
                                            }
                                        } else {
                                            let outcome = stopBuffer.consume(visibleBoundary.visibleText(text))
                                            if let visible = outcome.text {
                                                continuation.yield(StreamChunk(
                                                    text: visible,
                                                    logprobs: resolved,
                                                    stoppedBySequence: outcome.stopped ? true : nil
                                                ))
                                            }
                                            if outcome.stopped {
                                                streamScratch.streamStatStoppedBySequence = true
                                                break
                                            }
                                        }
                                    } else {
                                        // Inside <think> or no stops: preserve raw chunk accounting.
                                        continuation.yield(StreamChunk(text: text, logprobs: resolved))
                                    }
                                    pendingLogprobs = nil
                                } else if case .toolCall(let tc) = piece {
                                    // Emit tool call as a stream chunk with empty text
                                    continuation.yield(
                                        Self.serialToolCallChunk(
                                            tc,
                                            nextIndex: &nextToolCallIndex
                                        )
                                    )
                                } else if case .info(let info) = piece {
                                    receivedCompletionInfo = true
                                    // Emit real token counts and timing as a final info chunk
                                    let finalPromptTokens = fullPromptTokenCount
                                    self.logUsageChunk(
                                        stage: "final",
                                        streaming: true,
                                        cachedTokens: streamCachedTokens,
                                        promptTokens: finalPromptTokens,
                                        completionTokens: info.generationTokenCount,
                                        promptTime: info.promptTime,
                                        generateTime: info.generateTime
                                    )
                                    self.logCacheProfile(
                                        phase: "restore",
                                        mode: "streaming",
                                        outcome: cacheOutcome,
                                        inputTokenCount: inputTokens.count,
                                        cachedTokenCount: streamCachedTokens,
                                        promptTime: info.promptTime,
                                        lookupTime: cacheLookupTime,
                                        restoreTime: cacheRestoreTime,
                                        trimTime: cacheTrimTime,
                                        truncateTime: cacheTruncateTime
                                    )
                                    continuation.yield(StreamChunk(text: "", promptTokens: finalPromptTokens, completionTokens: info.generationTokenCount, promptTime: info.promptTime, generateTime: info.generateTime))
                                    // /metrics: capture for the post-loop observation
                                    streamScratch.streamStatPromptTokens = finalPromptTokens
                                    streamScratch.streamStatCompletionTokens = info.generationTokenCount
                                    streamScratch.streamStatPromptTime = info.promptTime
                                    streamScratch.streamStatGenerateTime = info.generateTime
                                    // GPU profile: emit footer with real token counts
                                    if streamGpuProfile {
                                        self.printGPUProfileFooter(promptTokens: finalPromptTokens, completionTokens: info.generationTokenCount, promptTime: info.promptTime, generateTime: info.generateTime)
                                    }
                                }
                            }
                        }
                        if streamScratch.streamStatStoppedBySequence || generationWasCancelled {
                            generationTask.cancel()
                        }
                        await generationTask.value
                        if let error = (generationCache.first as? V41Sequence)?.failure { throw error }
                        if !receivedCompletionInfo {
                            let fallbackGenerateTime = Date().timeIntervalSince(genStart)
                            streamScratch.streamStatPromptTokens = fullPromptTokenCount
                            streamScratch.streamStatCompletionTokens = observedGenerationTokenCount
                            streamScratch.streamStatGenerateTime = fallbackGenerateTime
                            continuation.yield(StreamChunk(
                                text: "",
                                promptTokens: fullPromptTokenCount,
                                completionTokens: observedGenerationTokenCount,
                                promptTime: 0,
                                generateTime: fallbackGenerateTime,
                                stoppedBySequence: streamScratch.streamStatStoppedBySequence ? true : nil
                            ))
                        }
                        if let tail = jsonStopFilter?.finish() {
                            for chunk in tail { continuation.yield(chunk) }
                        }
                        // Flush any remaining buffered text (no stop match found)
                        let remainingStopBuffer = stopBuffer.finish()
                        if !remainingStopBuffer.isEmpty {
                            continuation.yield(StreamChunk(text: remainingStopBuffer))
                        }
                        // Synchronize GPU after generation completes (or breaks early).
                        Stream.gpu.synchronize()
                        // GPU capture/trace: stop after GPU sync
                        if streamCapturing, let path = streamCapturePath {
                            self.endGPUCapture(path: path)
                        }
                        if streamTracing {
                            self.endGPUTrace()
                        }
                        // Optional per-request GPU memory cleanup (gated to avoid throughput hit).
                        if clearGPUCachePerRequest {
                            Memory.clearCache()
                        }
                        // Invalidate prompt cache on cancellation to prevent stale state
                        if Task.isCancelled {
                            if debugLogging {
                                print("[\(ts())] [PrefixCache] Invalidate: task cancelled")
                            }
                            self.radixCache?.invalidateAll()
                        }
                        if debugLogging {
                            let ttft = firstTokenTime.map { $0.timeIntervalSince(genStart) } ?? 0
                            let total = Date().timeIntervalSince(genStart)
                            print("[\(ts())] [KVCache] Timing: TTFT=\(String(format: "%.3f", ttft))s total=\(String(format: "%.3f", total))s (streaming)")
                        }

                        // Save prompt cache state into radix tree.
                        // Skip when RotatingKVCache has wrapped (#94).
                        if useCache, let radix = self.radixCache, !inputTokens.isEmpty, !Task.isCancelled,
                           !capturesPromptBoundary,
                           !self.hasWrappedRotatingCache(generationCache) {
                            let promptLen = inputTokens.count
                            let tSave0 = Date.timeIntervalSinceReferenceDate
                            for layer in generationCache {
                                let excess = layer.offset - promptLen
                                if excess > 0 { layer.trim(excess) }
                            }
                            let tSaveTrim = Date.timeIntervalSinceReferenceDate
                            // Physically truncate trimmed cache arrays to eliminate stale data. (#47)
                            for i in 0..<generationCache.count {
                                if generationCache[i].isTrimmable && generationCache[i].offset > 0
                                    && self.supportsPhysicalTruncation(generationCache[i])
                                {
                                    generationCache[i].truncateToOffset()
                                }
                            }
                            let tSaveTruncate = Date.timeIntervalSinceReferenceDate
                            let layerStates = generationCache.map { $0.state }
                            let layerMetaStates = generationCache.map { $0.metaState }
                            radix.insert(
                                tokens: inputTokens,
                                layerStates: layerStates,
                                layerMetaStates: layerMetaStates
                            )
                            let tSaveInsert = Date.timeIntervalSinceReferenceDate
                            saveTrimTime = tSaveTrim - tSave0
                            saveTruncateTime = tSaveTruncate - tSaveTrim
                            saveInsertTime = tSaveInsert - tSaveTruncate
                            self.logCacheSave(
                                mode: "streaming",
                                inputTokenCount: inputTokens.count,
                                radixEntryCount: radix.count,
                                cache: generationCache,
                                trimTime: saveTrimTime,
                                truncateTime: saveTruncateTime,
                                insertTime: saveInsertTime
                            )
                            if debugLogging {
                                print("[\(ts())] [PrefixCache] Insert: \(inputTokens.count) tokens, \(generationCache.count) layers")
                            }
                        }
                        self.logCacheProfile(
                            phase: "save",
                            mode: "streaming",
                            outcome: useCache && !Task.isCancelled ? "save" : "skip",
                            inputTokenCount: inputTokens.count,
                            cachedTokenCount: streamCachedTokens,
                            promptTime: 0,
                            trimTime: saveTrimTime,
                            truncateTime: saveTruncateTime,
                            insertTime: saveInsertTime
                        )
                    }
                    // Re-bind metric counters from the scratch box so the
                    // observation below reads them by their original names.
                    let streamStatPromptTokens = streamScratch.streamStatPromptTokens
                    let streamStatCompletionTokens = streamScratch.streamStatCompletionTokens
                    let streamStatPromptTime = streamScratch.streamStatPromptTime
                    let streamStatStoppedBySequence = streamScratch.streamStatStoppedBySequence
                    self.cleanupTempFiles(mediaTempFiles)

                    // /metrics: serial-streaming observation. Mirrors the
                    // non-streaming generate() path; queue time ≈ 0 in
                    // serial mode so queuedAt == startedAt.
                    let streamCompletedAt = Date()
                    let streamFirstTokenAt: Date? = (streamStatCompletionTokens > 0 && streamStatPromptTime >= 0)
                        ? streamQueuedAt.addingTimeInterval(streamStatPromptTime)
                        : nil
                    StatsAggregator.shared.addPromptTokens(streamStatPromptTokens)
                    StatsAggregator.shared.addGenTokens(streamStatCompletionTokens)
                    StatsAggregator.shared.observeRequest(
                        StatsAggregator.RequestObservation(
                            queuedAt: streamQueuedAt.timeIntervalSince1970,
                            startedAt: streamQueuedAt.timeIntervalSince1970,
                            firstTokenAt: streamFirstTokenAt?.timeIntervalSince1970,
                            completedAt: streamCompletedAt.timeIntervalSince1970,
                            promptTokens: streamStatPromptTokens,
                            generationTokens: streamStatCompletionTokens,
                            paramsN: 1,
                            paramsBestOf: 1
                        )
                    )
                    let streamReason: String
                    if streamStatStoppedBySequence {
                        streamReason = "stop"
                    } else if streamStatCompletionTokens >= effectiveMaxTokens {
                        streamReason = "length"
                    } else {
                        streamReason = "stop"
                    }
                    StatsAggregator.shared.requestSucceeded(reason: streamReason)
                    StatsAggregator.shared.requestCompleted()

                    continuation.finish()
                } catch {
                    if debugLogging {
                        print("[\(ts())] [PrefixCache] Invalidate: stream error")
                    }
                    self.radixCache?.invalidateAll()
                    self.cleanupTempFiles(mediaTempFiles)
                    // /metrics: error path — still complete the lifecycle so
                    // requests_completed_total tracks requests_started_total.
                    StatsAggregator.shared.requestSucceeded(reason: "error")
                    StatsAggregator.shared.requestCompleted()
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }

        // Derive tool call start/end tags for streaming detection
        let toolTags: (start: String, end: String)?
        if let tools, !tools.isEmpty, !toolCallParserDisabled {
            let configuration = nativeToolCallRuntimeConfiguration(tools: tools)
            toolTags = (configuration.startTag, configuration.endTag)
        } else {
            toolTags = nil
        }

        streamOwnsTempFiles = true
        endOperationOnExit = false
        return (modelID, stream, promptTokens, toolTags?.start, toolTags?.end, serialOutputReasoning.start, serialOutputReasoning.end)
    }

    public func shutdownAndReleaseResources(verbose: Bool = false, timeoutSeconds: TimeInterval = 30) async {
        // Shut down concurrent scheduler first (cancels pending + active)
        if let scheduler = withStateLock({ () -> BatchScheduler? in
            self.isShuttingDown = true
            let scheduler = self.scheduler
            self.scheduler = nil
            self.schedulerModelID = nil
            return scheduler
        }) {
            await scheduler.shutdown()
        } else {
            withStateLock { isShuttingDown = true }
        }

        let start = Date()

        while Date().timeIntervalSince(start) < timeoutSeconds {
            if withStateLock({ activeOperations == 0 }) {
                break
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }

        if debugLogging {
            print("[\(ts())] [PrefixCache] Invalidate: cleanup")
        }
        self.radixCache?.invalidateAll()
        self.glmMTPPromptReplayCache?.invalidateAll()
        self.glmMTPPromptReplayCache = nil
        self.qwenSerialMTPPromptReplayCache?.removeAll()
        self.qwenSerialMTPPromptReplayCache = nil
        autoreleasepool {
            withStateLock {
                currentContainer = nil
                currentModelID = nil
                currentModelArchitecture = nil
                currentVisionQualification = nil
                currentModelFactory = nil
                currentRuntimeDescriptor = nil
                currentMTPBinding = nil
            }
        }

        if gpuInitialized {
            // Ensure queued GPU work is complete before clearing recycled buffers.
            // The BatchScheduler's decode loop synchronizes the GPU stream before
            // exiting on cancellation, so this should be safe.
            Stream.gpu.synchronize()
            Stream.cpu.synchronize()
            Memory.clearCache()
            Stream.gpu.synchronize()
            Memory.clearCache()
        }

        if verbose {
            if gpuInitialized {
                let snapshot = Memory.snapshot()
                print("MLX memory after shutdown - active: \(formatBytes(snapshot.activeMemory)), cache: \(formatBytes(snapshot.cacheMemory)), peak: \(formatBytes(snapshot.peakMemory))")
            } else {
                print("MLX memory after shutdown - GPU was not initialized")
            }
        }
    }

    // MARK: - Tool conversion helpers

    /// Convert OpenAI-format RequestTool array to vendor ToolSpec array.
    private func convertToToolSpecs(_ tools: [RequestTool]?, includePythonJSON: Bool = false) -> [ToolSpec]? {
        guard let tools, !tools.isEmpty else { return nil }
        return tools.map { tool -> ToolSpec in
            var funcDict: [String: any Sendable] = [
                "name": tool.function.name
            ]
            if let desc = tool.function.description {
                funcDict["description"] = desc
            }
            if let params = tool.function.parameters {
                funcDict["parameters"] = params.toJinjaCompatible()
            }
            var spec: ToolSpec = [
                "type": tool.type,
                "function": funcDict
            ]
            if includePythonJSON {
                spec["__python_json__"] = Self.pythonStyleToolJSON(tool)
            }
            return spec
        }
    }

    private func shouldUseNativePythonToolJSONTemplate(for tools: [RequestTool]?) -> Bool {
        guard let tools, !tools.isEmpty else { return false }
        guard nativeToolJSONChatTemplate != nil else { return false }
        guard builtinChatTemplate == nil else { return false }
        return Self.usesModelOwnedToolTemplate(
            parser: resolvedChatTemplateToolCallParser(logBypass: false)
        )
    }

    static func usesModelOwnedToolTemplate(parser: String?) -> Bool {
        // Match the compatibility-template selection in buildUserInput.
        // Other parser choices leave the checkpoint template in place.
        switch parser {
        case "afm_adaptive_xml", "hermes", "llama3_json", "mistral":
            return false
        default:
            return true
        }
    }

    static func usesNativeQwenToolHistory(canonicalModelType: String?, parser: String?) -> Bool {
        // These native templates render structured calls and wrap results.
        // All share Qwen3VLProcessor; do not duplicate its restored metadata
        // in generic fallback text. Both XML and JSON dialects are covered.
        switch canonicalModelType {
        case "qwen4_exp", "qwen4_moe", "qwen3_5", "qwen3_5_moe", "qwen3_vl":
            return usesModelOwnedToolTemplate(parser: parser)
        default:
            return false
        }
    }

    static func templateOwnsToolHistory(
        canonicalModelType: String?, parser: String?, hasCurrentTools: Bool = true,
        hasBuiltinTemplate: Bool = false
    ) -> Bool {
        // Compatibility template overrides are applied only with current
        // callable tools. History-only requests keep the native template,
        // and built-in model templates win after compatibility overrides.
        let parser = hasCurrentTools && !hasBuiltinTemplate ? parser : nil
        if canonicalModelType == "apertus" { return true }
        if canonicalModelType == "muse_glimmer" {
            // Muse renders ATEM calls and named results from structured history.
            return usesModelOwnedToolTemplate(parser: parser)
        }
        if canonicalModelType == "glm5_next" || canonicalModelType == "glm5_next_text" {
            // GLM renders structured calls and wraps results itself. Generic
            // JSON fallback calls in content teach a second, invalid dialect.
            return usesModelOwnedToolTemplate(parser: parser)
        }
        return usesNativeQwenToolHistory(canonicalModelType: canonicalModelType, parser: parser)
    }

    static func assistantToolHistoryContent(
        _ message: AFMOpenAICompat.Message, templateOwnsHistory: Bool
    ) -> String {
        let text = message.textContent
        guard !templateOwnsHistory else { return text }
        var parts = text.isEmpty ? [] : [text]
        for call in message.toolCalls ?? [] {
            parts.append("<tool_call>\n{\"name\": \"\(call.function.name)\", \"arguments\": \(call.function.arguments)}\n</tool_call>")
        }
        return parts.joined(separator: "\n")
    }

    static func toolResultHistoryContent(
        _ text: String, name: String?, templateOwnsHistory: Bool
    ) -> String {
        guard !templateOwnsHistory, let name else { return text }
        return "<tool_response>\n{\"name\": \"\(name)\", \"content\": \(text)}\n</tool_response>"
    }

    private static func nativeToolJSONChatTemplate(directory: URL) -> String? {
        let templateURL = directory.appendingPathComponent("chat_template.jinja")
        guard let template = try? String(contentsOf: templateURL, encoding: .utf8) else { return nil }
        let patched = patchNativeTemplateForPythonToolJSON(template)
        return patched == template ? nil : patched
    }

    static func patchNativeTemplateForPythonToolJSON(_ template: String) -> String {
        template
            .replacingOccurrences(of: "{{- tool | tojson }}", with: "{{- tool.__python_json__ }}")
            .replacingOccurrences(of: "{{ tool | tojson }}", with: "{{ tool.__python_json__ }}")
            .replacingOccurrences(of: "{{- tool|tojson }}", with: "{{- tool.__python_json__ }}")
            .replacingOccurrences(of: "{{ tool|tojson }}", with: "{{ tool.__python_json__ }}")
    }

    private static func swiftJinjaCompatibleGLM5NextTemplate(directory: URL) -> String? {
        let templateURL = directory.appendingPathComponent("chat_template.jinja")
        guard let template = try? String(contentsOf: templateURL, encoding: .utf8) else {
            return nil
        }
        let patched = patchNumericDotIndexesForSwiftJinja(template)
        return patched == template ? nil : patched
    }

    static func patchNumericDotIndexesForSwiftJinja(_ template: String) -> String {
        template.replacingOccurrences(of: ".0.", with: "[0].")
    }

    static func pythonStyleToolJSON(_ tool: RequestTool) -> String {
        var functionPairs: [(String, Any)] = [("name", tool.function.name)]
        if let description = tool.function.description {
            functionPairs.append(("description", description))
        }
        if let parameters = tool.function.parameters {
            functionPairs.append(("parameters", parameters.value.toAny()))
        }
        // False is the API default, not part of the function's semantic schema.
        // Keep explicit strict opt-in visible without teaching a different tool
        // definition for clients which serialize the default versus omit it.
        // This only renders the prompt; the original tool still drives grammar policy.
        if tool.function.strict == true {
            functionPairs.append(("strict", true))
        }
        let functionValue = orderedJSONObject(functionPairs)
        return "{\(jsonStringLiteral("type")): \(jsonStringLiteral(tool.type)), \(jsonStringLiteral("function")): \(functionValue)}"
    }

    private static func orderedJSONObject(_ pairs: [(String, Any)]) -> String {
        let parts = pairs.compactMap { key, value -> String? in
            if value is NSNull { return nil }
            return "\(jsonStringLiteral(key)): \(pythonStyleJSONValue(value, parentKey: key))"
        }
        return "{\(parts.joined(separator: ", "))}"
    }

    private static func pythonStyleJSONValue(_ value: Any, parentKey: String? = nil) -> String {
        if let value = value as? AnyCodableValue {
            return pythonStyleJSONValue(value.toAny(), parentKey: parentKey)
        }
        if let value = value as? String {
            return jsonStringLiteral(value)
        }
        if let value = value as? Bool {
            return value ? "true" : "false"
        }
        if let value = value as? Int {
            return String(value)
        }
        if let value = value as? Double {
            return String(value)
        }
        if let value = value as? [Any] {
            return "[\(value.map { pythonStyleJSONValue($0) }.joined(separator: ", "))]"
        }
        if let value = value as? [String] {
            return "[\(value.map { jsonStringLiteral($0) }.joined(separator: ", "))]"
        }
        if let value = value as? [String: Any] {
            return pythonStyleJSONObject(value, parentKey: parentKey)
        }
        if let value = value as? [String: any Sendable] {
            return pythonStyleJSONObject(value, parentKey: parentKey)
        }
        if value is NSNull {
            return "null"
        }
        return jsonStringLiteral(String(describing: value))
    }

    private static func pythonStyleJSONObject(_ dict: [String: Any], parentKey: String?) -> String {
        let preferred: [String]
        switch parentKey {
        case "parameters":
            preferred = ["type", "properties", "required"]
        case "properties":
            preferred = ["path", "old_string", "new_string", "dir", "recursive", "start_line", "limit", "query", "glob", "semantic", "cmd", "cwd", "timeout"]
        default:
            preferred = ["type", "default", "description", "properties", "required"]
        }
        let keys = orderedKeys(Array(dict.keys), preferred: preferred)
        let parts = keys.compactMap { key -> String? in
            guard let value = dict[key] else { return nil }
            // Preserve explicit JSON nulls (e.g. "const": null) — dropping them
            // changes schema meaning and diverges from Python's json.dumps.
            return "\(jsonStringLiteral(key)): \(pythonStyleJSONValue(value, parentKey: key))"
        }
        return "{\(parts.joined(separator: ", "))}"
    }

    private static func orderedKeys(_ keys: [String], preferred: [String]) -> [String] {
        let keySet = Set(keys)
        let first = preferred.filter { keySet.contains($0) }
        let rest = keys.filter { !preferred.contains($0) }.sorted()
        return first + rest
    }

    private static func jsonStringLiteral(_ value: String) -> String {
        let data = try? JSONSerialization.data(withJSONObject: [value], options: [.withoutEscapingSlashes])
        let encoded = data.flatMap { String(data: $0, encoding: .utf8) } ?? "[\"\"]"
        return String(encoded.dropFirst().dropLast())
    }

    /// Convert a serial vendor event into a uniquely indexed stream chunk.
    static func serialToolCallChunk(
        _ toolCall: ToolCall,
        nextIndex: inout Int
    ) -> StreamChunk {
        let chunk = StreamChunk(
            text: "",
            toolCalls: [convertToolCall(toolCall, index: nextIndex)]
        )
        nextIndex += 1
        return chunk
    }

    // Some XML calls omit the outer brackets around a sequence of objects.
    // Decode the entire sequence, preserving commas and nested arrays in values.
    static func objectArrayArgument(_ value: Any, schema: [String: Any]) -> [[String: Any]]? {
        guard schema["type"] as? String == "array",
              let items = schema["items"] as? [String: Any],
              items["type"] as? String == "object" else { return nil }
        if let object = value as? [String: Any] { return [object] }
        guard let text = value as? String else { return nil }
        let body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard body.first == "{", body.last == "}" else { return nil }
        return try? JSONSerialization.jsonObject(with: Data("[\(body)]".utf8)) as? [[String: Any]]
    }

    /// Convert a vendor ToolCall to an OpenAI-compatible ResponseToolCall.
    static func convertToolCall(_ tc: ToolCall, index: Int, paramNameMapping: [String: String] = [:], tools: [RequestTool]? = nil) -> ResponseToolCall {
        // Apply parameter name mapping (e.g. snake_case → camelCase) if provided.
        // Qwen3-Coder converts camelCase param names to snake_case in XML output.
        var argsDict: [String: Any]
        if paramNameMapping.isEmpty {
            argsDict = tc.function.arguments.mapValues { $0.anyValue }
        } else {
            var mapped = [String: Any]()
            for (key, value) in tc.function.arguments {
                let mappedKey = paramNameMapping[key] ?? key
                mapped[mappedKey] = value.anyValue
            }
            argsDict = mapped
        }

        // Pre-serialization type coercion: convert string values to their schema types
        // BEFORE JSON serialization. This handles Gemma 4's escape markers (<|"|>) which
        // become un-coerceable once embedded in a JSON string.
        if let tools,
           let tool = tools.first(where: { $0.function.name == tc.function.name }),
           let paramsAny = tool.function.parameters?.toSendable() as? [String: Any],
           let props = paramsAny["properties"] as? [String: Any] {
            for (key, value) in argsDict {
                guard let stringValue = value as? String,
                      let propSchema = props[key] as? [String: Any],
                      let schemaType = propSchema["type"] as? String else { continue }
                if let coerced = coerceStringValue(stringValue, schemaType: schemaType) {
                    argsDict[key] = coerced
                }
            }
        }

        let argsJSON: String
        if let data = try? JSONSerialization.data(withJSONObject: argsDict, options: [.sortedKeys]),
           let str = String(data: data, encoding: .utf8) {
            argsJSON = str
        } else {
            argsJSON = "{}"
        }
        // -VV: Log the serialized JSON that will be sent to the client
        if traceLogging {
            let preview = argsJSON.count > 500 ? "\(argsJSON.prefix(250))...\(argsJSON.suffix(250))" : argsJSON
            print("\(vvCyan)[\(ts())] [VV] SEND→CLIENT tool_call \(tc.function.name) args JSON (\(argsJSON.count) chars):\n\(preview)\(vvReset)")
            fflush(stdout)
        }
        return ResponseToolCall(
            index: index,
            id: "call_\(generateCallID())",
            type: "function",
            function: ResponseToolCallFunction(
                name: tc.function.name,
                arguments: argsJSON
            )
        )
    }

    static func normalizeToolCall(
        _ tc: ToolCall,
        index: Int,
        paramNameMapping: [String: String] = [:],
        tools: [RequestTool]? = nil,
        fixToolArgs: Bool = false
    ) -> ResponseToolCall {
        var converted = convertToolCall(tc, index: index, paramNameMapping: paramNameMapping, tools: tools)
        if fixToolArgs, let tools, !tools.isEmpty {
            converted = remapResponseToolCallArguments(converted, tools: tools)
        }
        return coerceArgumentTypes(
            converted,
            tools: tools,
            repairArguments: fixToolArgs
        )
    }

    public static func normalizeToolCalls(
        _ toolCalls: [ToolCall],
        startIndex: Int = 0,
        paramNameMapping: [String: String] = [:],
        tools: [RequestTool]? = nil,
        fixToolArgs: Bool = false
    ) -> [ResponseToolCall] {
        toolCalls.enumerated().map { offset, toolCall in
            normalizeToolCall(
                toolCall,
                index: startIndex + offset,
                paramNameMapping: paramNameMapping,
                tools: tools,
                fixToolArgs: fixToolArgs
            )
        }
    }

    /// Recursively convert a `JSONSerialization`-derived value (Foundation `Any`)
    /// into an `any Sendable` tree. Strings bridge `NSString -> String`; `NSNumber`
    /// and `NSNull` already conform to `Sendable` and are kept as-is so JSON
    /// round-tripping through `JSONSerialization` stays byte-identical.
    static func asSendableJSON(_ value: Any) -> any Sendable {
        switch value {
        case let s as String: return s
        case let b as Bool: return b
        case let i as Int: return i
        case let d as Double: return d
        case let f as Float: return Double(f)
        case let arr as [Any]: return arr.map { asSendableJSON($0) }
        case let dict as [String: Any]: return dict.mapValues { asSendableJSON($0) }
        case let n as NSNumber: return n
        case is NSNull: return NSNull()
        default:
            // Unreachable for the only caller input (`JSONSerialization.jsonObject`
            // output, which is exclusively NSString/NSNumber/NSNull/NSArray/
            // NSDictionary). Kept as a non-throwing safety net so an unexpected
            // value can never crash the tool-call argument path; it degrades to a
            // string rather than propagating. Revisit if a non-JSON source is added.
            return String(describing: value)
        }
    }

    public static func remapResponseToolCallArguments(_ rtc: ResponseToolCall, tools: [RequestTool]?) -> ResponseToolCall {
        guard let tools, !tools.isEmpty else { return rtc }
        guard let data = rtc.function.arguments.data(using: .utf8),
              var argsDict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return rtc }
        if let repaired = repairSingleParameterPayload(argsDict, toolName: rtc.function.name, tools: tools) {
            argsDict = repaired
        }
        var sendableArgs = [String: any Sendable]()
        for (key, value) in argsDict { sendableArgs[key] = Self.asSendableJSON(value) }
        let remapped = remapArgumentKeys(sendableArgs, toolName: rtc.function.name, tools: tools)
        let remappedAny = remapped.mapValues { $0 as Any }
        guard let newData = try? JSONSerialization.data(withJSONObject: remappedAny, options: [.sortedKeys]),
              let newString = String(data: newData, encoding: .utf8) else { return rtc }
        return ResponseToolCall(
            index: rtc.index,
            id: rtc.id,
            type: rtc.type,
            function: ResponseToolCallFunction(name: rtc.function.name, arguments: newString)
        )
    }

    private static func repairSingleParameterPayload(
        _ arguments: [String: Any],
        toolName: String,
        tools: [RequestTool]
    ) -> [String: Any]? {
        guard arguments.count == 1,
              let payload = arguments["parameter"] as? String,
              let tool = tools.first(where: { $0.function.name == toolName }),
              let paramsAny = tool.function.parameters?.toSendable() as? [String: Any],
              let props = paramsAny["properties"] as? [String: Any] else {
            return nil
        }

        let schemaKeys = Array(props.keys)
        guard !schemaKeys.isEmpty else { return nil }

        let keyAlternation = schemaKeys
            .map { NSRegularExpression.escapedPattern(for: $0) }
            .joined(separator: "|")
        guard let markerRegex = try? NSRegularExpression(
            pattern: #"(?:"("# + keyAlternation + #")"\s*:\s*|(?:^|[,{]\s*)("?("# + keyAlternation + #")>))"#,
            options: []
        ) else { return nil }
        let matches = markerRegex.matches(in: payload, range: NSRange(payload.startIndex..., in: payload))
        guard !matches.isEmpty else { return nil }

        var markers: [(key: String, start: String.Index, valueStart: String.Index)] = []
        for match in matches {
            let keyRange = Range(match.range(at: 1), in: payload) ?? Range(match.range(at: 3), in: payload)
            guard let keyRange,
                  let fullRange = Range(match.range, in: payload) else { continue }
            var valueStart = fullRange.upperBound
            while valueStart < payload.endIndex, payload[valueStart].isWhitespace {
                valueStart = payload.index(after: valueStart)
            }
            if valueStart < payload.endIndex, payload[valueStart] == "\"" {
                valueStart = payload.index(after: valueStart)
            }
            markers.append((String(payload[keyRange]), fullRange.lowerBound, valueStart))
        }
        markers.sort { $0.start < $1.start }
        guard !markers.isEmpty else { return nil }

        var repaired = [String: Any]()
        for (idx, marker) in markers.enumerated() {
            let end = idx + 1 < markers.count ? markers[idx + 1].start : payload.endIndex
            guard marker.valueStart <= end else { continue }
            var value = String(payload[marker.valueStart..<end])
                .trimmingCharacters(in: CharacterSet(charactersIn: " \n\r\t,\"{}"))
            value = value.replacingOccurrences(
                of: #"</?(tool_call|function|parameter)[^>]*>"#,
                with: "",
                options: .regularExpression
            )
            value = decodeJSONEscapes(decodeXMLEntities(value))
            if !value.isEmpty {
                repaired[marker.key] = value
            }
        }

        guard !repaired.isEmpty else { return nil }
        if debugLogging {
            let names = repaired.keys.sorted().joined(separator: ", ")
            print("[\(ts())] [ToolCallParser] repaired single parameter payload for \(toolName): \(names)")
        }
        return repaired
    }

    /// Remap tool call argument keys to match the original tool schema.
    /// Heuristics (in priority order):
    /// 1. Exact match — key exists in schema → keep as-is
    /// 2. Case-insensitive match — e.g. "filepath" → "filePath"
    /// 3. Snake↔Camel match — e.g. "file_path" → "filePath" or "filePath" → "file_path"
    /// 4. Suffix match — e.g. "path" matches "filePath" (only if exactly one candidate)
    public static func remapArgumentKeys(_ arguments: [String: any Sendable], toolName: String, tools: [RequestTool]) -> [String: any Sendable] {
        // Find the matching tool schema
        guard let tool = tools.first(where: { $0.function.name == toolName }),
              let paramsAny = tool.function.parameters?.toSendable() as? [String: Any],
              let props = paramsAny["properties"] as? [String: Any] else {
            return arguments
        }
        let schemaKeys = Array(props.keys)
        let schemaKeysLower = schemaKeys.map { $0.lowercased() }

        var remapped = [String: any Sendable]()
        for (key, value) in arguments {
            // 1. Exact match
            if props[key] != nil {
                remapped[key] = value
                continue
            }

            // 2. Case-insensitive match
            let keyLower = key.lowercased()
            if let idx = schemaKeysLower.firstIndex(of: keyLower) {
                let mapped = schemaKeys[idx]
                if debugLogging { print("[\(ts())] [ToolCallRemap] \(key) → \(mapped) (case-insensitive)") }
                remapped[mapped] = value
                continue
            }

            // 3. Snake↔Camel conversion
            // Try converting key from snake_case to camelCase
            let camelized = snakeToCamel(key)
            if camelized != key, props[camelized] != nil {
                if debugLogging { print("[\(ts())] [ToolCallRemap] \(key) → \(camelized) (snake→camel)") }
                remapped[camelized] = value
                continue
            }
            // Try converting key from camelCase to snake_case
            let snaked = camelToSnake(key)
            if snaked != key, props[snaked] != nil {
                if debugLogging { print("[\(ts())] [ToolCallRemap] \(key) → \(snaked) (camel→snake)") }
                remapped[snaked] = value
                continue
            }

            // 4. Suffix match — model's key is a suffix of exactly one schema key
            let suffixCandidates = schemaKeys.filter {
                $0.lowercased().hasSuffix(keyLower) && $0.count > key.count
            }
            if suffixCandidates.count == 1 {
                let mapped = suffixCandidates[0]
                if debugLogging { print("[\(ts())] [ToolCallRemap] \(key) → \(mapped) (suffix)") }
                remapped[mapped] = value
                continue
            }

            // No match — keep original key
            remapped[key] = value
        }
        return remapped
    }

    /// Convert snake_case to camelCase: "file_path" → "filePath"
    private static func snakeToCamel(_ s: String) -> String {
        let parts = s.split(separator: "_", omittingEmptySubsequences: false)
        guard parts.count > 1 else { return s }
        return String(parts[0]) + parts.dropFirst().map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined()
    }

    /// Convert camelCase to snake_case: "filePath" → "file_path"
    private static func camelToSnake(_ s: String) -> String {
        var result = ""
        for (i, char) in s.enumerated() {
            if char.isUppercase {
                if i > 0 { result += "_" }
                result += char.lowercased()
            } else {
                result += String(char)
            }
        }
        return result
    }

    /// Generate a random alphanumeric ID for tool call IDs.
    private static func generateCallID() -> String {
        let chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        return String((0..<24).map { _ in chars.randomElement()! })
    }

    /// Coerce string argument values to match the tool's declared schema types.
    /// XML tool call parsers emit all values as strings; this converts "true" → true, "5" → 5, etc.
    /// Also fills in default values for missing required parameters (model omission fix).
    public static func coerceArgumentTypes(
        _ rtc: ResponseToolCall,
        tools: [RequestTool]?
    ) -> ResponseToolCall {
        coerceArgumentTypes(rtc, tools: tools, repairArguments: true)
    }

    /// Internal strict path can disable repairs so native parsers preserve model output.
    static func coerceArgumentTypes(
        _ rtc: ResponseToolCall,
        tools: [RequestTool]?,
        repairArguments: Bool
    ) -> ResponseToolCall {
        guard let tools, !tools.isEmpty else { return rtc }
        guard let tool = tools.first(where: { $0.function.name == rtc.function.name }),
              let paramsAny = tool.function.parameters?.toSendable() as? [String: Any],
              let props = paramsAny["properties"] as? [String: Any] else { return rtc }
        guard let data = rtc.function.arguments.data(using: .utf8),
              var argsDict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return rtc }

        var changed = false

        // Type coercion: "5" → 5, "true" → true, etc.
        for (key, value) in argsDict {
            guard let propSchema = props[key] as? [String: Any],
                  let schemaType = propSchema["type"] as? String else { continue }
            if let objects = objectArrayArgument(value, schema: propSchema) {
                argsDict[key] = objects
                changed = true
                continue
            }
            guard let stringValue = value as? String else { continue }
            if let coerced = coerceStringValue(
                stringValue,
                schemaType: schemaType,
                allowMalformedRepair: repairArguments
            ) {
                if debugLogging {
                    print("[\(ts())] [ToolCallParser] coerce \(rtc.function.name).\(key): \"\(stringValue)\" → \(coerced) (schema: \(schemaType))")
                }
                argsDict[key] = coerced
                changed = true
            }
        }

        // Fill missing required parameters with type-appropriate defaults (recursive).
        // Models (especially Qwen3-Coder) often omit required params like "description"
        // which causes downstream validation errors ("expected string, received undefined").
        // This walks the full schema tree: top-level object → array items → nested objects.
        if repairArguments,
           fillMissingRequired(&argsDict, schema: paramsAny, toolName: rtc.function.name) {
            changed = true
        }

        guard changed,
              let newData = try? JSONSerialization.data(withJSONObject: argsDict, options: [.sortedKeys]),
              let newStr = String(data: newData, encoding: .utf8) else { return rtc }
        // -VV: Log coercion result
        if traceLogging {
            print("\(vvCyan)[\(ts())] [VV] COERCED \(rtc.function.name):\n  before: \(rtc.function.arguments.prefix(300))\n  after:  \(newStr.prefix(300))\(vvReset)")
            fflush(stdout)
        }
        return ResponseToolCall(
            index: rtc.index,
            id: rtc.id, type: rtc.type,
            function: ResponseToolCallFunction(name: rtc.function.name, arguments: newStr)
        )
    }

    /// Coerce a single string value to the schema-declared type.
    static func coerceStringValue(
        _ stringValue: String,
        schemaType: String,
        allowMalformedRepair: Bool = false
    ) -> Any? {
        switch schemaType {
        case "integer":
            return Int(stringValue)
        case "number":
            if let d = Double(stringValue) {
                let i = Int(d)
                return d == Double(i) ? i : d
            }
            return nil
        case "boolean":
            switch stringValue.lowercased() {
            case "true": return true
            case "false": return false
            default: return nil
            }
        case "array", "object":
            // Try raw JSON first
            if let jsonData = stringValue.data(using: .utf8),
               let parsed = try? JSONSerialization.jsonObject(with: jsonData) {
                return parsed
            }
            guard allowMalformedRepair else { return nil }
            // Compatibility repair for models that use escape markers or bare keys.
            // Convert to valid JSON: quote keys and replace escape markers with quotes
            var normalized = stringValue.replacingOccurrences(of: "<|\"|>", with: "\"")
            // Quote bare keys: word characters before a colon that aren't already quoted
            if let regex = try? NSRegularExpression(pattern: #"(?<=[\{,])\s*(\w+)\s*:"#) {
                normalized = regex.stringByReplacingMatches(
                    in: normalized,
                    range: NSRange(normalized.startIndex..., in: normalized),
                    withTemplate: "\"$1\":")
            }
            if let jsonData = normalized.data(using: .utf8),
               let parsed = try? JSONSerialization.jsonObject(with: jsonData) {
                return parsed
            }
            if schemaType == "array" {
                // ATEM and XML models occasionally emit a plain scalar or a
                // comma/newline-delimited list despite an array schema. Keep
                // the OpenAI tool contract type-safe at the serving boundary.
                let elements = normalized
                    .split(whereSeparator: { $0 == "," || $0 == "\n" })
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                if !elements.isEmpty {
                    return elements
                }
            }
            return nil
        default:
            return nil
        }
    }

    /// Recursively fill missing required fields in a JSON object according to its schema.
    /// Walks: object → check required keys; array → iterate items; nested objects → recurse.
    /// Returns true if any fields were filled.
    @discardableResult
    private static func fillMissingRequired(_ dict: inout [String: Any], schema: [String: Any], toolName: String, path: String = "") -> Bool {
        guard let props = schema["properties"] as? [String: Any] else { return false }
        var filled = false

        // 1. Fill missing required keys at this level
        if let required = schema["required"] as? [String] {
            for key in required where dict[key] == nil {
                if let propSchema = props[key] as? [String: Any],
                   let schemaType = propSchema["type"] as? String {
                    let fullPath = path.isEmpty ? key : "\(path).\(key)"
                    switch schemaType {
                    case "string":  // Don't fill strings
                        print("[\(ts())] [ToolCallParser] Missing required string param '\(fullPath)' for \(toolName) — not filling")
                    case "boolean": dict[key] = false; filled = true
                        print("[\(ts())] [ToolCallParser] Filled missing required param '\(fullPath)' (\(schemaType)) with default for \(toolName)")
                    case "integer", "number": dict[key] = 0; filled = true
                        print("[\(ts())] [ToolCallParser] Filled missing required param '\(fullPath)' (\(schemaType)) with default for \(toolName)")
                    case "array":   dict[key] = [Any](); filled = true
                        print("[\(ts())] [ToolCallParser] Filled missing required param '\(fullPath)' (\(schemaType)) with default for \(toolName)")
                    case "object":  dict[key] = [String: Any](); filled = true
                        print("[\(ts())] [ToolCallParser] Filled missing required param '\(fullPath)' (\(schemaType)) with default for \(toolName)")
                    default: break
                    }
                }
            }
        }

        // 2. Recurse into existing values that have nested schemas
        for (key, propSchema) in props {
            guard let propDict = propSchema as? [String: Any],
                  let propType = propDict["type"] as? String else { continue }
            let childPath = path.isEmpty ? key : "\(path).\(key)"

            if propType == "object", var nested = dict[key] as? [String: Any] {
                // Recurse into nested object
                if fillMissingRequired(&nested, schema: propDict, toolName: toolName, path: childPath) {
                    dict[key] = nested
                    filled = true
                }
            } else if propType == "array", let itemSchema = propDict["items"] as? [String: Any],
                      itemSchema["type"] as? String == "object",
                      var arr = dict[key] as? [[String: Any]] {
                // Recurse into each array item
                for i in 0..<arr.count {
                    let itemPath = "\(childPath)[\(i)]"
                    if fillMissingRequired(&arr[i], schema: itemSchema, toolName: toolName, path: itemPath) {
                        filled = true
                    }
                }
                if filled { dict[key] = arr }
            }
        }

        return filled
    }

    /// Fallback tool call extraction for formats the vendor parser misses.
    /// Handles <tool_call><function=name><parameter=key>value</parameter></function></tool_call>
    /// and <tool_call>{"name":"func","arguments":{...}}</tool_call> patterns.
    /// Returns extracted ToolCalls and remaining non-tool-call content.
    static func extractToolCallsFallback(from text: String, tools: [RequestTool]? = nil, allowMalformedRepair: Bool = false) -> ([ToolCall], String) {
        let trimmedInput = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedInput.hasPrefix("{"),
           let data = trimmedInput.data(using: .utf8),
           (try? JSONSerialization.jsonObject(with: data)) != nil {
            // A complete JSON object is never an envelope-search surface:
            // embedded XML/GLM examples belong to its argument strings.
            guard let call = parseJSONToolCall(trimmedInput),
                  tools == nil || tools?.contains(where: { $0.function.name == call.function.name }) == true
            else { return ([], text) }
            return ([call], "")
        }
        if trimmedInput.hasPrefix("<function=") {
            // A bare function owns its parameter bodies just as a wrapped one
            // does. Never promote literal inner <tool_call> examples to calls.
            return extractBareXMLToolCalls(from: text, allowMalformedRepair: allowMalformedRepair, tools: tools)
        }
        if text.contains("<|tools_prefix|>") {
            // Batch/raw-text generation must recognize the same complete native
            // envelopes as serial streaming, preserving malformed or partial text.
            let processor = ToolCallProcessor(format: .apertus)
            let visible = (processor.processChunk(text) ?? "")
                + (processor.finishPendingText() ?? "")
            return (processor.toolCalls, visible)
        }
        var toolCalls = [ToolCall]()
        var remaining = text

        let gemma4Parser = Gemma4FunctionParser()
        // Convert RequestTool to ToolSpec format for schema-aware coercion
        let toolSpecs: [[String: any Sendable]]? = tools?.map { t in
            var funcDict: [String: any Sendable] = ["name": t.function.name]
            if let params = t.function.parameters { funcDict["parameters"] = params.toSendable() }
            return ["type": t.type, "function": funcDict] as [String: any Sendable]
        }
        if let start = text.range(of: "<tool_call>"),
           GLM4ToolCallParser.isNativeBody(String(text[start.upperBound...])) {
            // The generic non-greedy regex cannot distinguish a literal closing
            // tool tag inside a GLM arg_value from the envelope boundary.
            let processor = ToolCallProcessor(format: .glm4, tools: toolSpecs)
            let visible = (processor.processChunk(text) ?? "")
                + (processor.finishPendingText() ?? "")
            return (processor.toolCalls, visible.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let gemma4Matches = Self.gemma4WrappedToolCallRegex.matches(in: text, range: NSRange(text.startIndex..., in: text))
        for match in gemma4Matches.reversed() {
            guard let fullRange = Range(match.range, in: remaining) else { continue }
            let full = String(remaining[fullRange])
            if let tc = gemma4Parser.parse(content: full, tools: toolSpecs) {
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(fullRange)
            }
        }

        // Recognize envelope ends outside JSON strings and XML parameters.
        let toolCallText = remaining
        let matches = fallbackToolCallEnvelopes(in: toolCallText, allowMalformedRepair: allowMalformedRepair)

        if debugLogging && !matches.isEmpty {
            print("[\(ts())] [ToolCallParser] extractToolCallsFallback: found \(matches.count) <tool_call> block(s)")
        }

        for match in matches.reversed() {
            let inner = String(toolCallText[match.bodyRange])

            // Do not reinterpret XML examples embedded in valid JSON strings.
            if let tc = parseJSONToolCall(inner) {
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(match.range)
                continue
            }

            // Try XML function format: <function=name><parameter=key>value</parameter></function>
            if let tc = parseXMLFunction(inner, tools: tools) {
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(match.range)
                continue
            }

            // GLM emits function names and arguments as arg_key/arg_value
            // elements. The generic XML/JSON fallbacks do not understand that
            // shape, while BatchScheduler consumes text after bypassing the
            // vendor tool-call event producer.
            let trimmedInner = inner.trimmingCharacters(in: .whitespacesAndNewlines)
            let knownNoArgumentGLMCall = tools?.contains {
                $0.function.name == trimmedInner
            } == true
            if inner.contains("<arg_key>") || knownNoArgumentGLMCall,
               let tc = GLM4ToolCallParser().parse(content: inner, tools: toolSpecs) {
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(match.range)
                continue
            }

            // Try hybrid format: <function=NAME, "arguments": {JSON}}
            // Some models mix XML function tags with inline JSON arguments.
            if let tc = parseXMLFunctionWithEmbeddedJSON(inner) {
                if debugLogging {
                    print("[\(ts())] [ToolCallParser] XML+embedded-JSON: \(tc.function.name)(\(tc.function.arguments.keys.joined(separator: ", ")))")
                }
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(match.range)
                continue
            }

            // Try malformed Qwen JSON/XML hybrids observed in Qwen3.6 MoE:
            // {"name="tool", "arguments": {...}} or {"function="tool", "path="..."}
            // Repair-mode only: default native/parity mode must not coerce
            // malformed output into tool calls (docs/mlx-tool-calling.md).
            if allowMalformedRepair, let tc = parseQwenMalformedToolCall(inner) {
                if debugLogging {
                    print("[\(ts())] [ToolCallParser] Qwen malformed hybrid: \(tc.function.name)(\(tc.function.arguments.keys.joined(separator: ", ")))")
                }
                toolCalls.insert(tc, at: 0)
                remaining.removeSubrange(match.range)
            }
        }

        // Fallback: Mistral models may emit [TOOL_CALLS] in various formats
        if toolCalls.isEmpty {
            let trimmed = remaining.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("[TOOL_CALLS]") {
                if debugLogging {
                    print("[\(ts())] [ToolCallParser] Trying Mistral [TOOL_CALLS] format")
                }
                let afterPrefix = String(trimmed.dropFirst("[TOOL_CALLS]".count)).trimmingCharacters(in: .whitespacesAndNewlines)

                // Format 1: [TOOL_CALLS][{"name":"func","arguments":{...}}]
                if let data = afterPrefix.data(using: .utf8),
                   let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] {
                    for item in arr {
                        if let tc = parseJSONToolCall(String(data: (try? JSONSerialization.data(withJSONObject: item)) ?? Data(), encoding: .utf8) ?? "{}") {
                            toolCalls.append(tc)
                        }
                    }
                    if !toolCalls.isEmpty {
                        remaining = ""
                    }
                }

                // Format 2: [TOOL_CALLS]func_name[ARGS]{"key":"value"}
                if toolCalls.isEmpty {
                    let argsPattern = try! NSRegularExpression(
                        pattern: #"([a-zA-Z_][a-zA-Z0-9_]*)\[ARGS\](\{[\s\S]*?\})(?:\s|$)"#,
                        options: [])
                    let matches = argsPattern.matches(in: afterPrefix, range: NSRange(afterPrefix.startIndex..., in: afterPrefix))
                    for match in matches {
                        if let nameRange = Range(match.range(at: 1), in: afterPrefix),
                           let argsRange = Range(match.range(at: 2), in: afterPrefix) {
                            let name = String(afterPrefix[nameRange])
                            let argsStr = String(afterPrefix[argsRange])
                            if let argsData = argsStr.data(using: .utf8),
                               let argsDict = try? JSONSerialization.jsonObject(with: argsData) as? [String: Any] {
                                var args: [String: String] = [:]
                                for (k, v) in argsDict {
                                    args[k] = "\(v)"
                                }
                                toolCalls.append(ToolCall(function: .init(name: name, arguments: args)))
                            }
                        }
                    }
                    if !toolCalls.isEmpty {
                        remaining = ""
                    }
                }
            }
        }

        // Fallback: bare NAME[ARGS]{JSON} without [TOOL_CALLS] prefix
        // Some models (e.g. Ministral) emit the Mistral format without the prefix.
        if toolCalls.isEmpty {
            let trimmed = remaining.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.contains("[ARGS]") {
                let argsPattern = try! NSRegularExpression(
                    pattern: #"([a-zA-Z_][a-zA-Z0-9_]*)\[ARGS\](\{[\s\S]*?\})(?:\s|$|\[)"#,
                    options: [])
                let matches = argsPattern.matches(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed))
                for match in matches {
                    if let nameRange = Range(match.range(at: 1), in: trimmed),
                       let argsRange = Range(match.range(at: 2), in: trimmed) {
                        let name = String(trimmed[nameRange])
                        let argsStr = String(trimmed[argsRange])
                        if let argsData = argsStr.data(using: .utf8),
                           let argsDict = try? JSONSerialization.jsonObject(with: argsData) as? [String: Any] {
                            var args: [String: String] = [:]
                            for (k, v) in argsDict {
                                args[k] = "\(v)"
                            }
                            toolCalls.append(ToolCall(function: .init(name: name, arguments: args)))
                        }
                    }
                }
                if !toolCalls.isEmpty {
                    remaining = ""
                }
            }
        }

        // Fallback: bare <function=...></function> without <tool_call> wrapper
        // Some models (e.g. Qwen3-Coder-Next) emit the XML function block directly,
        // sometimes with a trailing </tool_call> but no opening <tool_call>.
        if toolCalls.isEmpty {
            (toolCalls, remaining) = extractBareXMLToolCalls(from: remaining, allowMalformedRepair: allowMalformedRepair, tools: tools)
        }

        if toolCalls.isEmpty {
            let trimmed = remaining.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.contains("call:"),
               let tc = gemma4Parser.parse(content: trimmed, tools: toolSpecs) {
                toolCalls.append(tc)
                remaining = ""
            }
        }

        // Trim leftover whitespace/think tags from remaining
        remaining = remaining
            .replacingOccurrences(of: #"<think>\s*</think>"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if debugLogging && !toolCalls.isEmpty {
            let names = toolCalls.map { "\($0.function.name)(\($0.function.arguments.count) args)" }.joined(separator: ", ")
            print("[\(ts())] [ToolCallParser] extractToolCallsFallback result: \(toolCalls.count) tool call(s) → \(names)")
        }

        return (toolCalls, remaining)
    }

    /// Native envelopes use lexical framing. Explicit adaptive mode may also
    /// recover its recognized malformed opener families, but only after a
    /// complete candidate actually passes the compatibility parser. Iterate in
    /// source order so valid and repaired adjacent calls cannot mask each other.
    private static func fallbackToolCallEnvelopes(
        in text: String, allowMalformedRepair: Bool
    ) -> [(range: Range<String.Index>, bodyRange: Range<String.Index>)] {
        guard allowMalformedRepair else {
            return ToolCallEnvelopeScanner.envelopes(in: text).map { ($0.range, $0.bodyRange) }
        }
        var result: [(range: Range<String.Index>, bodyRange: Range<String.Index>)] = []
        var cursor = text.startIndex
        while let start = text.range(of: "<tool_call>", range: cursor..<text.endIndex) {
            var end: Range<String.Index>?
            if hasRepairableQwenOpener(text[start.upperBound...]) {
                var candidateStart = start.upperBound
                while let candidate = text.range(of: "</tool_call>", range: candidateStart..<text.endIndex) {
                    if parseQwenMalformedToolCall(String(text[start.upperBound..<candidate.lowerBound])) != nil {
                        end = candidate
                        break
                    }
                    candidateStart = candidate.upperBound
                }
            }
            if end == nil {
                var scanner = ToolCallEnvelopeScanner()
                end = scanner.closingTagRange(in: text, endTag: "</tool_call>", from: start.upperBound)
            }
            if end == nil, text[start.upperBound...].drop(while: { $0.isWhitespace }).hasPrefix("<function=") {
                // Completed-text/EOF compatibility only: retain the existing
                // salvage of a parameter missing its closing tag. Valid XML
                // always uses the structural boundary above.
                var candidateStart = start.upperBound
                while let candidate = text.range(of: "</tool_call>", range: candidateStart..<text.endIndex) {
                    if parseXMLFunction(String(text[start.upperBound..<candidate.lowerBound]), repairArguments: true) != nil {
                        end = candidate
                        break
                    }
                    candidateStart = candidate.upperBound
                }
            }
            guard let end else { break }
            result.append((start.lowerBound..<end.upperBound, start.upperBound..<end.lowerBound))
            cursor = end.upperBound
        }
        return result
    }

    private static func extractBareXMLToolCalls(
        from text: String, allowMalformedRepair: Bool, tools: [RequestTool]?
    ) -> ([ToolCall], String) {
        var ranges = ToolCallEnvelopeScanner.envelopes(
            in: text, startTag: "<function=", endTag: "</function>", syntax: .xmlFunction).map(\.range)
        if ranges.isEmpty, allowMalformedRepair {
            let regex = try! NSRegularExpression(pattern: #"<function=[^>]+>[\s\S]*?</function>"#)
            ranges = regex.matches(in: text, range: NSRange(text.startIndex..., in: text))
                .compactMap { Range($0.range, in: text) }
        }
        var remaining = text
        var calls: [ToolCall] = []
        for range in ranges.reversed() {
            if let call = parseXMLFunction(String(text[range]), repairArguments: allowMalformedRepair, tools: tools) {
                calls.insert(call, at: 0)
                remaining.removeSubrange(range)
            }
        }
        if !calls.isEmpty {
            remaining = remaining.replacingOccurrences(of: "</tool_call>", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return (calls, remaining)
    }

    static func hasRepairableQwenOpener(_ text: Substring) -> Bool {
        var body = text.drop(while: { $0.isWhitespace })
        guard body.first == "{" else { return false }
        body = body.dropFirst().drop(while: { $0.isWhitespace })
        return body.hasPrefix("\"name=") || body.hasPrefix("\"function=") || body.hasPrefix("\"function>")
    }

    /// Parse <function=name><parameter=key>value</parameter></function> via regex.
    /// NSXMLParser silently drops parameters when values contain bare < or & (common in code),
    /// so we go straight to regex which handles arbitrary content correctly.
    static func parseXMLFunction(
        _ content: String,
        repairArguments: Bool = true,
        tools: [RequestTool]? = nil
    ) -> ToolCall? {
        var funcName: String?
        var normalized = content

        // Standard: <function=NAME>
        let funcNameRegex = try! NSRegularExpression(
            pattern: #"<function=([^>]+)>"#, options: []
        )
        if let nameMatch = funcNameRegex.firstMatch(in: content, range: NSRange(content.startIndex..., in: content)),
           let nameRange = Range(nameMatch.range(at: 1), in: content) {
            funcName = String(content[nameRange])
        }

        // Hybrid JSON/XML: {"name": "NAME"> or {"name="NAME">
        // Qwen3.5-27B generates this format without grammar constraints.
        // Rewrite to standard <function=NAME> so parseXMLFunctionRegex handles it.
        if funcName == nil {
            let hybridRegex = try! NSRegularExpression(
                pattern: #"\{["\s]*name["\s]*[:=]\s*"?([a-zA-Z_][a-zA-Z0-9_]*)"?\s*>"#, options: []
            )
            if let match = hybridRegex.firstMatch(in: content, range: NSRange(content.startIndex..., in: content)),
               let nameRange = Range(match.range(at: 1), in: content),
               let fullRange = Range(match.range, in: content) {
                funcName = String(content[nameRange])
                normalized = content.replacingCharacters(in: fullRange, with: "<function=\(funcName!)>")
                if debugLogging {
                    print("[\(ts())] [ToolCallParser] hybrid JSON/XML opener rewritten for \(funcName!)")
                }
            }
        }

        guard let funcName else { return nil }

        // Reject function names that contain JSON structural characters — indicates
        // the hybrid regex matched a JSON tool call body, not an XML function tag.
        // Let the JSON fallback parser handle these instead.
        if funcName.contains("\"") || funcName.contains("{") || funcName.contains(",") {
            if debugLogging {
                print("[\(ts())] [ToolCallParser] parseXMLFunction: rejected \(funcName.prefix(40)) (contains JSON chars)")
            }
            return nil
        }

        if debugLogging {
            print("[\(ts())] [ToolCallParser] parseXMLFunction: \(funcName) (\(content.count) chars)")
        }
        return parseXMLFunctionRegex(
            normalized,
            funcName: funcName,
            repairArguments: repairArguments,
            tools: tools
        )
    }

    /// Parse hybrid format: `<function=NAME", "arguments": {JSON}}` or `<function=NAME, "arguments": {JSON}>`
    /// Models sometimes mix XML function tags with inline JSON arguments instead of `<parameter>` tags.
    private static func parseXMLFunctionWithEmbeddedJSON(_ content: String) -> ToolCall? {
        // Match <function=NAME followed by optional quote, comma, then "arguments": {JSON}
        let regex = try! NSRegularExpression(
            pattern: #"<function=([a-zA-Z_][a-zA-Z0-9_]*)["']?[,\s]*"arguments"\s*:\s*(\{.*\})"#,
            options: [.dotMatchesLineSeparators]
        )
        guard let match = regex.firstMatch(in: content, range: NSRange(content.startIndex..., in: content)),
              let nameRange = Range(match.range(at: 1), in: content),
              let argsRange = Range(match.range(at: 2), in: content) else {
            return nil
        }
        let name = String(content[nameRange])
        var argsStr = String(content[argsRange])
        // Greedy regex may capture trailing }} — trim until valid JSON.
        var parsed: [String: Any]?
        for _ in 0..<3 {
            if let data = argsStr.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                parsed = obj
                break
            }
            if argsStr.hasSuffix("}") {
                argsStr = String(argsStr.dropLast())
            } else {
                break
            }
        }
        guard let parsed else { return nil }
        var arguments: [String: String] = [:]
        for (k, v) in parsed {
            if let s = v as? String {
                arguments[k] = s
            } else if let s = jsonValueToString(v) {
                arguments[k] = s
            } else {
                arguments[k] = "\(v)"
            }
        }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }

    /// Serialize a JSON value (parsed via `JSONSerialization`) to its string form.
    ///
    /// `JSONSerialization.data(withJSONObject:)` raises an Objective-C
    /// `NSInvalidArgumentException` ("Invalid top-level type in JSON write") when the
    /// top-level value is a scalar — a number, boolean, or null. That exception is NOT a
    /// Swift `Error`, so `try?` cannot catch it and the process crashes. We wrap the value
    /// in a single-element array (always a valid top-level type), serialize, then strip the
    /// enclosing brackets to recover the value's JSON representation. Mirrors the idiom in
    /// `ToolCallStreamingRuntime.jsonEncodeString`.
    private static func jsonValueToString(_ value: Any) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: [value]),
              let wrapped = String(data: data, encoding: .utf8),
              wrapped.count >= 2 else {
            return nil
        }
        return String(wrapped.dropFirst().dropLast())
    }

    static func xmlParameterIsString(
        function name: String,
        key: String,
        tools: [RequestTool]?
    ) -> Bool {
        guard let tool = tools?.first(where: { $0.function.name == name }),
              let parameters = tool.function.parameters?.toSendable() as? [String: Any],
              let properties = parameters["properties"] as? [String: Any],
              let schema = properties[key] as? [String: Any] else {
            return false
        }
        return schema["type"] as? String == "string"
    }

    static func xmlStringValue(_ value: String) -> String {
        // Valid JSON file contents may contain escaped newlines and quotes.
        // Those escapes belong to the file, not the XML transport.
        if (value.hasPrefix("{") || value.hasPrefix("[")),
           let data = value.data(using: .utf8),
           (try? JSONSerialization.jsonObject(with: data)) != nil {
            return value
        }
        return decodeJSONEscapes(value)
    }

    /// Regex-based XML function parser with entity decoding.
    private static func parseXMLFunctionRegex(
        _ content: String,
        funcName: String,
        repairArguments: Bool = true,
        tools: [RequestTool]? = nil
    ) -> ToolCall? {
        guard let header = content.range(of: #"<function=[^>]+>"#, options: .regularExpression)
        else { return nil }
        var scanner = ToolCallEnvelopeScanner(syntax: .xmlFunction)
        guard let end = scanner.closingTagRange(in: content, endTag: "</function>", from: header.upperBound)
            ?? (repairArguments ? content.range(of: "</function>", range: header.upperBound..<content.endIndex) : nil)
        else { return nil }
        let bodyRange = header.upperBound..<end.lowerBound
        let body = String(content[bodyRange])
        // -VV: Log raw XML body exactly as model generated it
        if traceLogging {
            print("\(vvCyan)[\(ts())] [VV] RECV←MODEL raw XML body for \(funcName) (\(body.count) chars):\n\(body)\(vvReset)")
            fflush(stdout)
        }

        var arguments: [String: any Sendable] = [:]
        let paramRegex = try! NSRegularExpression(
            pattern: #"<parameter=([^>]+)>(.*?)</parameter>"#,
            options: [.dotMatchesLineSeparators]
        )
        let paramMatches = paramRegex.matches(in: body, range: NSRange(body.startIndex..., in: body))
        for pm in paramMatches {
            guard let keyRange = Range(pm.range(at: 1), in: body),
                  let valRange = Range(pm.range(at: 2), in: body) else { continue }
            let key = String(body[keyRange])
            let rawVal = decodeXMLEntities(String(body[valRange]).trimmingCharacters(in: .whitespacesAndNewlines))
            let isString = xmlParameterIsString(function: funcName, key: key, tools: tools)
            let val = isString ? xmlStringValue(rawVal) : decodeJSONEscapes(rawVal)
            if !val.isEmpty, arguments[key] == nil {
                // JSON-looking file contents remain text when the tool requires a string.
                if isString {
                    arguments[key] = val
                } else if let data = val.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: data),
                   (parsed is [Any] || parsed is [String: Any]) {
                    arguments[key] = Self.asSendableJSON(parsed)
                } else {
                    arguments[key] = val
                }
            }
        }

        // Salvage unclosed parameters (e.g. model hit max_tokens mid-content)
        let unclosedRegex = try! NSRegularExpression(
            pattern: #"<parameter=([^>]+)>([\s\S]+)$"#,
            options: []
        )
        if repairArguments,
           let unclosedMatch = unclosedRegex.firstMatch(in: body, range: NSRange(body.startIndex..., in: body)),
           let keyRange = Range(unclosedMatch.range(at: 1), in: body),
           let valRange = Range(unclosedMatch.range(at: 2), in: body) {
            let key = String(body[keyRange])
            if arguments[key] == nil {
                var val = String(body[valRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                if let funcEnd = val.range(of: "</function>") {
                    val = String(val[..<funcEnd.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                }
                let rawVal = decodeXMLEntities(val)
                let isString = xmlParameterIsString(function: funcName, key: key, tools: tools)
                let decoded = isString ? xmlStringValue(rawVal) : decodeJSONEscapes(rawVal)
                if !decoded.isEmpty {
                    if isString {
                        arguments[key] = decoded
                    } else if let data = decoded.data(using: .utf8),
                       let parsed = try? JSONSerialization.jsonObject(with: data),
                       (parsed is [Any] || parsed is [String: Any]) {
                        arguments[key] = Self.asSendableJSON(parsed)
                    } else {
                        arguments[key] = decoded
                    }
                    if debugLogging {
                        print("[\(ts())] [ToolCallParser] Salvaged unclosed parameter '\(key)' (\(decoded.count) chars)")
                    }
                }
            }
        }

        // Cross-parameter deduplication: strip JSON fragments leaked into parameter
        // values when the same key+value exists as a separate <parameter> tag.
        // Only when grammar constraints are active (XML structure is reliable).
        if repairArguments && grammarConstraintsActive && arguments.count > 1 {
            let otherKeys = arguments.keys
            for key in otherKeys {
                guard var val = arguments[key] as? String else { continue }
                var cleaned = false
                // Check if this value contains JSON fragments referencing other parsed params
                for otherKey in otherKeys where otherKey != key {
                    guard let otherVal = arguments[otherKey] as? String else { continue }
                    // Look for patterns like: ", "otherKey": "otherVal"\n} or ","otherKey":"otherVal"}}
                    // at the end of the value (with flexible whitespace/punctuation)
                    let escaped = NSRegularExpression.escapedPattern(for: otherKey)
                    let escapedVal = NSRegularExpression.escapedPattern(for: otherVal)
                    let trailPattern = #"\n?"?\s*,?\s*"?"# + escaped + #""?\s*:\s*"?"# + escapedVal + #""?\s*\n?\}*\s*$"#
                    if let trailRegex = try? NSRegularExpression(pattern: trailPattern, options: []),
                       let match = trailRegex.firstMatch(in: val, range: NSRange(val.startIndex..., in: val)) {
                        let cleanEnd = val.index(val.startIndex, offsetBy: match.range.location)
                        val = String(val[..<cleanEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
                        cleaned = true
                    }
                }
                if cleaned {
                    arguments[key] = val
                    if debugLogging {
                        let preview = val.count > 100 ? "\(val.prefix(50))...\(val.suffix(50))" : val
                        print("[\(ts())] [ToolCallParser] Cross-param dedup cleaned '\(key)' → \(val.count) chars: \(preview)")
                    }
                }
            }
        }

        // -VV: Log each parsed parameter value (post-decode)
        if traceLogging {
            for (key, value) in arguments {
                let valStr = (value as? String) ?? String(describing: value)
                let preview = valStr.count > 200 ? "\(valStr.prefix(100))...\(valStr.suffix(100))" : valStr
                print("\(vvCyan)[\(ts())] [VV] PARSED param \(funcName).\(key) = \(preview) (\(valStr.count) chars)\(vvReset)")
            }
            fflush(stdout)
        }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }

    /// Decode the five standard XML entities in a string value.
    static func decodeXMLEntities(_ s: String) -> String {
        guard s.contains("&") else { return s }
        return s
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&apos;", with: "'")
    }

    /// Undo JSON-style escape sequences in XML parameter values.
    /// Some models (e.g. Qwen3-Coder) emit edit oldString/newString with literal `\n`, `\"`, `\t`
    /// instead of real newlines and quotes — the model pre-escapes content as if generating JSON.
    /// Detect this: if the value has NO real newlines but contains literal `\n`, unescape.
    static func decodeJSONEscapes(_ s: String) -> String {
        // Only activate when the value looks like it was JSON-escaped:
        // no real newlines but has literal \n sequences
        guard !s.contains("\n"), s.contains("\\n") || s.contains("\\\"") else { return s }
        if traceLogging {
            print("\(vvCyan)[\(ts())] [VV] decodeJSONEscapes: unescaping \\n/\\\" in \(s.count)-char value (no real newlines detected)\(vvReset)")
            fflush(stdout)
        }
        return s
            .replacingOccurrences(of: "\\\\", with: "\u{0000}")  // protect real backslashes first
            .replacingOccurrences(of: "\\\"", with: "\"")
            .replacingOccurrences(of: "\\n", with: "\n")
            .replacingOccurrences(of: "\\t", with: "\t")
            .replacingOccurrences(of: "\\r", with: "\r")
            .replacingOccurrences(of: "\u{00000}", with: "\\")   // restore real backslashes
    }

    /// Parse {"name":"func","arguments":{...}} JSON tool call
    private static func parseJSONToolCall(_ content: String) -> ToolCall? {
        guard let data = content.trimmingCharacters(in: .whitespacesAndNewlines).data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = json["name"] as? String else {
            return nil
        }
        var arguments: [String: any Sendable] = [:]
        if let args = (json["arguments"] as? [String: Any]) ?? (json["parameters"] as? [String: Any]) {
            for (k, v) in args {
                arguments[k] = Self.asSendableJSON(v)
            }
        }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }

    /// Parse malformed Qwen3.6 MoE tool calls seen under XML tool prompting.
    ///
    /// Examples:
    /// - `{"name="edit_file", "arguments": {...}}`
    /// - `{"function="edit_file", "path="file", "old_string="...", "new_string="..."}`
    /// - `{"function="run_command", "arguments="cmd="..."}`
    /// - `{"function><name>edit_file</name><parameter=path>...</parameter></function>`
    private static func parseQwenMalformedToolCall(_ content: String) -> ToolCall? {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)

        // Every malformed hybrid this parser targets opens with `{`. Plain XML
        // bodies (e.g. an unterminated <function=...> at stream end) must fall
        // through to the runtime's own salvage path, which closes tags properly.
        guard trimmed.hasPrefix("{") else { return nil }

        if trimmed.contains(#"{"function>"#),
           let nameStart = trimmed.range(of: "<name>"),
           let nameEnd = trimmed.range(of: "</name>", range: nameStart.upperBound..<trimmed.endIndex) {
            let name = String(trimmed[nameStart.upperBound..<nameEnd.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return nil }
            let bodyStart = nameEnd.upperBound
            let normalized = "<function=\(name)>" + trimmed[bodyStart...]
            return parseXMLFunctionRegex(String(normalized), funcName: name)
        }

        if let tc = parseQwenMalformedNameEqualsWithJSONArguments(trimmed) {
            return tc
        }

        let fields = parseMalformedEqualsFields(trimmed)
        guard let name = fields["name"] ?? fields["function"], !name.isEmpty else {
            return nil
        }

        var arguments: [String: any Sendable] = [:]
        for (key, value) in fields where key != "name" && key != "function" && key != "arguments" {
            arguments[key] = decodeJSONEscapes(decodeXMLEntities(value))
        }
        if arguments.isEmpty, let nested = fields["arguments"] {
            for (key, value) in parseMalformedEqualsFields(nested) where key != "arguments" {
                arguments[key] = decodeJSONEscapes(decodeXMLEntities(value))
            }
        }

        guard !arguments.isEmpty else { return nil }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }

    private static func parseQwenMalformedNameEqualsWithJSONArguments(_ content: String) -> ToolCall? {
        let regex = try! NSRegularExpression(
            pattern: #"^\s*\{\s*"(?:name|function)=["']?([a-zA-Z_][a-zA-Z0-9_]*)["']?\s*,\s*"arguments"\s*:\s*(\{[\s\S]*\})\s*\}+\s*$"#,
            options: []
        )
        guard let match = regex.firstMatch(in: content, range: NSRange(content.startIndex..., in: content)),
              let nameRange = Range(match.range(at: 1), in: content),
              let argsRange = Range(match.range(at: 2), in: content) else {
            return nil
        }
        let name = String(content[nameRange])
        var argsStr = String(content[argsRange])
        var parsed: [String: Any]?
        for _ in 0..<4 {
            if let data = argsStr.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                parsed = obj
                break
            }
            guard argsStr.hasSuffix("}") else { break }
            argsStr.removeLast()
        }
        guard let parsed else { return nil }
        var arguments: [String: any Sendable] = [:]
        for (key, value) in parsed {
            arguments[key] = Self.asSendableJSON(value)
        }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }

    /// Quote-aware `key=value` field scanner for malformed Qwen tool calls.
    ///
    /// A naive global `identifier=` regex splits values that themselves contain
    /// assignments — `old_string="x=1"` would be broken at the inner `x=`,
    /// corrupting code-edit arguments. Keys are therefore only recognized at
    /// field boundaries, and a value that opens with a quote is consumed
    /// through its closing quote (backslash escapes honored) before the scan
    /// looks for the next key.
    private static func parseMalformedEqualsFields(_ content: String) -> [String: String] {
        let chars = Array(content)
        let n = chars.count
        var fields: [String: String] = [:]
        var i = 0

        func isIdentifierStart(_ c: Character) -> Bool {
            (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c == "_"
        }
        func isIdentifierChar(_ c: Character) -> Bool {
            isIdentifierStart(c) || (c >= "0" && c <= "9")
        }
        // Characters that may legitimately precede a key marker in the
        // malformed grammar ({"key="v", key=v, <parameter=...).
        func isKeyBoundary(_ c: Character) -> Bool {
            c.isWhitespace || "{},\"'<>".contains(c)
        }
        // A quote inside a value only terminates it when what follows reads as
        // a field boundary; `cmd="ls -la"` embedded in a value stays intact.
        func isClosingQuote(after index: Int) -> Bool {
            var k = index + 1
            while k < n, chars[k] == " " || chars[k] == "\t" { k += 1 }
            if k >= n { return true }
            return ",}\"'<\n".contains(chars[k])
        }
        func cleanValue(_ raw: String) -> String {
            var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            value = value.replacingOccurrences(
                of: #"</?(tool_call|function|parameter)[^>]*>"#,
                with: "",
                options: .regularExpression
            )
            return value.trimmingCharacters(in: CharacterSet(charactersIn: " \n\r\t,}\"{"))
        }

        while i < n {
            guard isIdentifierStart(chars[i]),
                  i == 0 || isKeyBoundary(chars[i - 1]) else {
                i += 1
                continue
            }
            var j = i
            while j < n, isIdentifierChar(chars[j]) { j += 1 }
            guard j < n, chars[j] == "=" else {
                i = j
                continue
            }
            let key = String(chars[i..<j])
            var v = j + 1
            if v < n, chars[v] == "\"" || chars[v] == "'" {
                let quote = chars[v]
                v += 1
                let valueStart = v
                var valueEnd = n
                while v < n {
                    if chars[v] == "\\" { v += 2; continue }
                    if chars[v] == quote, isClosingQuote(after: v) {
                        valueEnd = v
                        v += 1
                        break
                    }
                    v += 1
                }
                // Quoted values are exact — the delimiters are known, so code
                // content like a trailing `}` in new_string must survive
                // untouched by cleanValue's junk trimming.
                let value = String(chars[valueStart..<Swift.min(valueEnd, n)])
                if !value.isEmpty {
                    fields[key] = value
                }
                i = Swift.min(v, n)
            } else {
                // Unquoted value: runs until the next boundary-preceded key marker.
                let valueStart = v
                var valueEnd = n
                var k = v
                while k < n {
                    if isIdentifierStart(chars[k]), k > valueStart, isKeyBoundary(chars[k - 1]) {
                        var m = k
                        while m < n, isIdentifierChar(chars[m]) { m += 1 }
                        if m < n, chars[m] == "=" {
                            valueEnd = k
                            break
                        }
                        k = m
                        continue
                    }
                    k += 1
                }
                let value = cleanValue(String(chars[valueStart..<valueEnd]))
                if !value.isEmpty {
                    fields[key] = value
                }
                i = valueEnd
            }
        }
        return fields
    }

    // MARK: - Private helpers

    private func beginOperation() throws {
        try withStateLock {
            if isShuttingDown {
                throw MLXServiceError.serviceShuttingDown
            }
            activeOperations += 1
        }
    }

    private func endOperation() {
        withStateLock {
            activeOperations = max(0, activeOperations - 1)
        }
    }

    /// Transfers the operation lifetime from `generateStreaming` setup to the
    /// scheduler-backed stream. The forwarding task owns exactly one matching
    /// `endOperation()` call across normal completion, scheduler failure, and
    /// client cancellation.
    static func operationOwningStream<Element: Sendable>(
        _ source: AsyncThrowingStream<Element, Error>,
        onFinish: @escaping @Sendable () -> Void
    ) -> AsyncThrowingStream<Element, Error> {
        AsyncThrowingStream { continuation in
            let forwardingTask = Task {
                defer { onFinish() }
                do {
                    for try await chunk in source {
                        continuation.yield(chunk)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                forwardingTask.cancel()
            }
        }
    }

    private func withStateLock<T>(_ body: () throws -> T) rethrows -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return try body()
    }

    private func formatBytes(_ bytes: Int) -> String {
        let gb = Double(bytes) / 1_073_741_824.0
        return String(format: "%.2f GB", gb)
    }

    /// Resolve the HF hub cache directory, respecting env vars.
    /// Used by both downloadModel() and the resolver to ensure they agree on the path.
    static func resolveHFHubCache() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let val = env["HF_HUB_CACHE"] ?? env["HUGGINGFACE_HUB_CACHE"],
           !val.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: NSString(string: val).expandingTildeInPath)
        }
        if let val = env["HF_HOME"], !val.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: NSString(string: val).expandingTildeInPath)
                .appendingPathComponent("hub")
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub")
    }

    private func downloadModel(modelID: String, progress: (@Sendable (Progress) -> Void)?) async throws {
        guard let repoID = HuggingFace.Repo.ID(rawValue: modelID) else {
            throw MLXServiceError.invalidModel(modelID)
        }
        do {
            // Download to HF hub cache (HF-style layout, shared with Python mlx_lm).
            let cacheDir = Self.resolveHFHubCache()
            let cache = HubCache(cacheDirectory: cacheDir)
            print("Download destination: \(cacheDir.path)")
            let client = HuggingFace.HubClient(cache: cache)
            let patterns = AFMMLXModelStore.defaultDownloadPatterns
            let revision = try await client.getModel(repoID).sha
            let manifest = try await client.listFiles(
                in: repoID,
                revision: revision ?? "main").filter { entry in
                patterns.contains { fnmatch($0, entry.path, 0) == 0 }
            }
            if let revision, !manifest.isEmpty {
                #if Xet
                print("Hugging Face transport: explicit (small=LFS, large=Xet-first with LFS fallback)")
                #else
                print("Hugging Face transport: LFS")
                #endif
                try await downloadManifest(
                    manifest,
                    repoID: repoID,
                    revision: revision,
                    cache: cache,
                    client: client,
                    progressHandler: progress)
            } else {
                // Retain the official snapshot fallback for repositories whose
                // API metadata does not expose a commit SHA.
                _ = try await client.downloadSnapshot(
                    of: repoID,
                    matching: patterns
                )
            }
        } catch {
            throw MLXServiceError.downloadFailed("\(modelID): \(error.localizedDescription)")
        }
    }

    private func downloadManifest(
        _ entries: [Git.TreeEntry],
        repoID: HuggingFace.Repo.ID,
        revision: String,
        cache: HubCache,
        client: HuggingFace.HubClient,
        progressHandler: (@Sendable (Progress) -> Void)?
    ) async throws {
        let total = entries.reduce(Int64(0)) { partial, entry in
            partial + max(Int64(entry.size ?? 1), 1)
        }
        let aggregate = Progress(totalUnitCount: max(total, 1))
        let files = try entries.map { entry in
            let weight = max(Int64(entry.size ?? 1), 1)
            let blobKey = Self.hubBlobKey(
                repoID: repoID,
                revision: revision,
                entry: entry)
            let destination = try cache.blobPath(
                repo: repoID,
                kind: .model,
                etag: blobKey)
            let tracked = weight >= 16 * 1024 * 1024
                ? destination.appendingPathExtension("incomplete") : destination
            let progress = Progress(totalUnitCount: weight)
            if tracked != destination {
                // Older clients left both completed shards and interrupted prefixes
                // at the final blob path. Count them before taking the first rate sample.
                let existing = AFMHubResumableDownload.fileSize(destination)
                if existing == weight || (existing < weight && !FileManager.default.fileExists(atPath: tracked.path)) {
                    progress.completedUnitCount = existing
                }
            }
            return AFMDownloadProgressUserInfo.File(
                path: entry.path,
                expectedBytes: weight,
                destination: tracked,
                progress: progress)
        }

        let monitor = Task {
            while !Task.isCancelled {
                AFMDownloadProgressUserInfo.enrich(aggregate, files: files)
                progressHandler?(aggregate)
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        defer { monitor.cancel() }

        let indexed = Array(zip(entries.indices, entries))
        let lfsEntries = indexed.filter { ($0.1.size ?? 0) < 16 * 1024 * 1024 }
        let weightEntries = indexed.filter { ($0.1.size ?? 0) >= 16 * 1024 * 1024 }

        try await withThrowingTaskGroup(of: Void.self) { group in
            var active = 0
            for (index, entry) in lfsEntries {
                while active >= 4 {
                    if try await group.next() != nil { active -= 1 }
                }
                group.addTask {
                    do {
                        files[index].setTransport("lfs")
                        try FileManager.default.createDirectory(
                            at: files[index].destination!.deletingLastPathComponent(),
                            withIntermediateDirectories: true)
                        _ = try await client.downloadFile(
                            entry,
                            from: repoID,
                            to: files[index].destination,
                            revision: revision,
                            progress: files[index].progress,
                            transport: .lfs)
                        try await cache.storeFile(
                            at: files[index].destination!,
                            repo: repoID,
                            kind: .model,
                            revision: revision,
                            filename: entry.path,
                            etag: Self.hubBlobKey(
                                repoID: repoID,
                                revision: revision,
                                entry: entry),
                            ref: "main")
                        files[index].progress.totalUnitCount = files[index].expectedBytes
                        files[index].progress.completedUnitCount = files[index].progress.totalUnitCount
                    } catch {
                        throw MLXServiceError.downloadFailed("\(entry.path): \(error.localizedDescription)")
                    }
                }
                active += 1
            }
            for try await _ in group {}
        }

        // Keep one writer per large file. An incomplete file is never a snapshot entry.
        for (index, entry) in weightEntries {
            let file = files[index]
            guard let partial = file.destination else { throw MLXServiceError.invalidModel(entry.path) }
            let blob = partial.deletingPathExtension()
            do {
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(), withIntermediateDirectories: true)
                let lease = try await AFMHubResumableDownload.acquireWriter(
                    partial: partial, cachedArtifact: blob, expectedBytes: file.expectedBytes, reuseBySize: false)
                defer { try? lease?.close() }
                if lease != nil {
                    try await Self.transferWeight(entry, repoID: repoID, revision: revision,
                        client: client, file: file, partial: partial, blob: blob)
                }
                try await cache.storeFile(at: blob, repo: repoID, kind: .model,
                    revision: revision, filename: entry.path, etag: blob.lastPathComponent, ref: "main")
                file.progress.totalUnitCount = file.expectedBytes
                file.progress.completedUnitCount = file.expectedBytes
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                throw MLXServiceError.downloadFailed("\(entry.path): \(error.localizedDescription)")
            }
        }
        monitor.cancel()
        await monitor.value
        AFMDownloadProgressUserInfo.enrich(aggregate, files: files)
        progressHandler?(aggregate)
    }

    private static func transferWeight(
        _ entry: Git.TreeEntry, repoID: HuggingFace.Repo.ID, revision: String,
        client: HuggingFace.HubClient, file: AFMDownloadProgressUserInfo.File,
        partial: URL, blob: URL
    ) async throws {
        typealias Transfer = AFMHubResumableDownload
        let fm = FileManager.default
        let expected = file.expectedBytes
        // Older versions wrote the Xet prefix directly into the revision-specific blob.
        for url in [partial, blob] {
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
               attrs[.type] as? FileAttributeType != .typeRegular {
                throw AFMHubDownloadError.invalidResponse("Unexpected cache file type.")
            }
        }
        let token = await client.bearerToken
        let metadata: AFMHubXetMetadata?
        let logger = Logger(subsystem: "com.maclocal.afm", category: "HubDownloads")
        do {
            metadata = try await Transfer.fetchXetMetadata(repositoryID: repoID.description,
                revision: revision, path: entry.path, expectedBytes: expected, token: token, host: client.host)
        } catch {
            try Task.checkCancellation()
            if error is CancellationError { throw error }
            // Do not log signed URLs or authorization headers.
            logger.warning("Hub metadata unavailable, using manifest (code \(String(describing: type(of: error)), privacy: .public) \((error as NSError).code))")
            metadata = nil
        }
        try Task.checkCancellation()
        guard (metadata?.expectedBytes ?? expected) == expected else {
            throw AFMHubDownloadError.invalidResponse("The weight size differs from the pinned manifest.")
        }
        let digest = metadata?.expectedSHA256 ?? Transfer.normalizeSHA256(entry.oid)
        if try Transfer.prepareWeight(blob: blob, partial: partial, expectedBytes: expected, expectedSHA256: digest) {
            return
        }
        var offset = Transfer.fileSize(partial)
        file.progress.completedUnitCount = offset
        #if Xet
        if offset == 0 {
            file.setTransport("xet")
            do {
                // Preserve HubClient's auth, endpoint and Xet policy on cold downloads.
                // Its Xet progress is a 0...100 fraction, so track physical file bytes.
                _ = try await client.downloadFile(entry, from: repoID, to: partial,
                    revision: revision, progress: nil, transport: .xet)
            } catch {
                try Task.checkCancellation()
                if error is CancellationError { throw error }
                logger.warning("Xet transfer interrupted, checking HTTPS fallback (code \(String(describing: type(of: error)), privacy: .public) \((error as NSError).code))")
                // Xet writes a contiguous prefix. Keep it when falling back to HTTPS.
            }
            offset = Transfer.fileSize(partial)
        }
        #endif
        try Task.checkCancellation()
        if offset < expected {
            file.setTransport(offset == 0 ? "lfs" : "lfs-range")
            try await Transfer.downloadLFSRange(repositoryID: repoID.description, revision: revision,
                path: entry.path, destination: partial, offset: offset, expectedBytes: expected,
                token: token, host: client.host) { count in
                    file.progress.completedUnitCount = count
                }
        }
        try Task.checkCancellation()
        file.setTransport("verifying")
        do {
            try Transfer.publish(partial: partial, blob: blob, expectedBytes: expected,
                expectedSHA256: digest)
        } catch AFMHubDownloadError.checksumMismatch(let expectedHash, let actualHash) {
            // Do not retry an invalid full-length prefix forever or publish it to consumers.
            // Leave a zero-byte marker so a bad legacy prefix is not adopted again.
            try Data().write(to: partial, options: .atomic)
            throw AFMHubDownloadError.checksumMismatch(expected: expectedHash, actual: actualHash)
        }
    }

    private static func hubBlobKey(
        repoID: HuggingFace.Repo.ID,
        revision: String,
        entry: Git.TreeEntry
    ) -> String {
        let identity = "\(repoID.description)|\(revision)|\(entry.path)|\(entry.oid ?? "")"
        return SHA256.hash(data: Data(identity.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
    }

    private func inferToolCallFormat(directory: URL) -> ToolCallFormat? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let modelType = json["model_type"] as? String else {
            return nil
        }
        return ToolCallFormat.infer(from: modelType)
    }

    /// Read `vocab_size` from a model's config.json.
    private func readVocabSize(directory: URL) -> Int? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        // Try top-level first, then text_config (VLM models)
        if let vs = json["vocab_size"] as? Int { return vs }
        if let textConfig = json["text_config"] as? [String: Any],
           let vs = textConfig["vocab_size"] as? Int { return vs }
        return nil
    }

    /// Check whether any tool in the request has `strict: true`.
    static func hasStrictTools(_ tools: [RequestTool]?) -> Bool {
        AFMMLXGrammarPolicy.hasStrictTools(tools)
    }

    /// The lock-free path is for plain text generation only. Tool requests use
    /// the serialized path so structured generation, cache lifecycle, and GPU
    /// synchronization follow the mature MLX Python-parity path.
    static func isLockFreeGenerationEligible(
        hasRadixCache: Bool,
        wantLogprobs: Bool,
        responseFormat: ResponseFormat?,
        tools: [RequestTool]?,
        isTextOnlyInput: Bool
    ) -> Bool {
        !hasRadixCache
            && !wantLogprobs
            && responseFormat == nil
            && (tools?.isEmpty ?? true)
            && isTextOnlyInput
    }

    /// Check whether a response_format has json_schema with strict: true.
    static func hasStrictSchema(_ responseFormat: ResponseFormat?) -> Bool {
        AFMMLXGrammarPolicy.hasStrictSchema(responseFormat)
    }

    public static func shouldDowngradeGrammarConstraints(
        responseFormat: ResponseFormat?,
        tools: [RequestTool]?,
        supportsStrictToolGrammar: Bool,
        enableGrammarConstraints: Bool
    ) -> Bool {
        AFMMLXGrammarPolicy.shouldDowngradeGrammarConstraints(
            responseFormat: responseFormat,
            tools: tools,
            supportsStrictToolGrammar: supportsStrictToolGrammar,
            enableGrammarConstraints: enableGrammarConstraints
        )
    }

    /// Set up grammar-constrained decoding based on strict × CLI policy.
    /// Returns a ConstrainedDecodingSetup on success, nil on failure (falls back to prompt injection).
    /// Policy: strict: true is the per-request opt-in, --enable-grammar-constraints is the admin opt-in.
    private func setupConstrainedDecodingProcessor(
        modelID: String,
        responseFormat: ResponseFormat?,
        tokenizer: any Tokenizer,
        tools: [RequestTool]?
    ) -> ConstrainedDecodingSetup? {
        let wantStrictSchema = Self.hasStrictSchema(responseFormat) && self.enableGrammarConstraints
        let wantStrictTools = Self.hasStrictTools(tools) && self.enableGrammarConstraints && self.supportsStrictToolGrammar

        if wantStrictSchema {
            guard let processor = setupGrammarConstraint(
                modelID: modelID,
                responseFormat: responseFormat,
                tokenizer: tokenizer
            ) else {
                return nil
            }
            return ConstrainedDecodingSetup(
                processor: processor,
                mode: "json_schema",
                matcherHandle: processor.matcherHandle as? GrammarMatcherHandle
            )
        }
        if wantStrictTools {
            guard let processor = setupToolCallGrammarConstraint(
                modelID: modelID,
                tokenizer: tokenizer,
                tools: tools
            ) else {
                return nil
            }
            return ConstrainedDecodingSetup(
                processor: processor,
                mode: "tool_call_grammar",
                matcherHandle: processor.matcherHandle as? GrammarMatcherHandle
            )
        }

        // Observability: warn when strict requested but engine not enabled
        if !self.enableGrammarConstraints {
            if Self.hasStrictSchema(responseFormat) {
                print("[\(ts())] [XGrammar] strict: true on json_schema but --enable-grammar-constraints not set; best-effort")
            }
            if Self.hasStrictTools(tools) && self.supportsStrictToolGrammar {
                print("[\(ts())] [XGrammar] strict: true on tools but --enable-grammar-constraints not set; best-effort")
            }
        }

        if self.enableGrammarConstraints && Self.hasStrictTools(tools) && !self.supportsStrictToolGrammar {
            print("[\(ts())] [XGrammar] strict: true on tools requested for unsupported tool-call format; skipping tool grammar")
        }

        return nil
    }

    /// Set up grammar-constrained decoding for a json_schema response format.
    /// Returns a GrammarLogitProcessor on success, nil on failure (falls back to prompt injection).
    private func setupGrammarConstraint(
        modelID: String,
        responseFormat: ResponseFormat?,
        tokenizer: any Tokenizer
    ) -> GrammarLogitProcessor? {
        guard let responseFormat, responseFormat.type == "json_schema",
              let schema = responseFormat.jsonSchema?.schema else {
            return nil
        }

        do {
            // Initialize service if needed
            if xgrammarService == nil {
                guard let directory = resolver.localModelDirectory(repoId: modelID) else {
                    if debugLogging { print("[\(ts())] [XGrammar] Model directory not found") }
                    return nil
                }
                let vocabSize = readVocabSize(directory: directory) ?? 151936
                let service = XGrammarService(vocabSize: vocabSize, debugLogging: debugLogging)
                let eosId = tokenizer.eosTokenId
                try service.setupTokenizer(tokenizer: tokenizer, eosTokenId: eosId)
                self.xgrammarService = service
            }

            guard let service = xgrammarService else { return nil }

            // Convert schema to JSON string
            let schemaValue = schema.toSendable()
            let schemaData = try JSONSerialization.data(withJSONObject: schemaValue)
            let schemaJSON = String(data: schemaData, encoding: .utf8) ?? "{}"

            // Compile and create matcher
            let matcher = try service.compileAndCreateMatcher(schemaJSON: schemaJSON)

            // Create processor
            let proc = GrammarLogitProcessor()
            proc.matcherHandle = matcher
            proc.tokenMask = matcher.nextTokenMask()
            proc.onTokenSampled = { [weak matcher] tokenID in
                guard let matcher, !matcher.isTerminated() else {
                    proc.tokenMask = nil
                    return
                }
                matcher.acceptToken(tokenID)
                proc.tokenMask = matcher.nextTokenMask()
            }

            if debugLogging {
                print("[\(ts())] [XGrammar] Grammar constraint active for json_schema (native C++, vocab_size=\(service.vocabSize))")
            }

            return proc
        } catch {
            if debugLogging {
                print("[\(ts())] [XGrammar] Failed to set up grammar: \(error). Falling back to prompt injection.")
            }
            return nil
        }
    }

    /// Set up grammar-constrained decoding for XML tool call format (afm_adaptive_xml).
    /// Uses xgrammar EBNF to force valid <tool_call><function=...> structure.
    /// Grammar enforces minimum required parameter count per tool from the schema.
    private func setupToolCallGrammarConstraint(
        modelID: String,
        tokenizer: any Tokenizer,
        tools: [RequestTool]?
    ) -> GrammarLogitProcessor? {
        guard let tools, !tools.isEmpty else { return nil }

        do {
            // Initialize xgrammar service if needed (same pattern as json_schema path)
            if xgrammarService == nil {
                guard let directory = resolver.localModelDirectory(repoId: modelID) else {
                    if debugLogging { print("[\(ts())] [XGrammar] Model directory not found") }
                    return nil
                }
                let vocabSize = readVocabSize(directory: directory) ?? 151936
                let service = XGrammarService(vocabSize: vocabSize, debugLogging: debugLogging)
                let eosId = tokenizer.eosTokenId
                try service.setupTokenizer(tokenizer: tokenizer, eosTokenId: eosId)
                self.xgrammarService = service
            }

            guard let service = xgrammarService else { return nil }

            // Build EBNF grammar with literal tool names (llama.cpp approach).
            // Reasoner gating suspends the grammar during <think>...</think>,
            // so the free_text rule doesn't need to handle think tags.
            let ebnfGrammar = Self.buildToolCallEBNF(tools: tools)
            if debugLogging || trace {
                print("\(vvCyan)[\(ts())] [VV] SEND→MODEL grammar (EBNF):\n\(ebnfGrammar)\(vvReset)")
            }

            let matcher: GrammarMatcherHandle
            do {
                matcher = try service.compileAndCreateMatcherFromEBNF(grammar: ebnfGrammar)
            } catch {
                // Fallback to structural tag if EBNF compilation fails
                if debugLogging {
                    print("[\(ts())] [XGrammar] EBNF failed (\(error)), falling back to structural tag")
                }
                let structuralTagJSON = Self.buildToolCallStructuralTag(tools: tools)
                matcher = try service.compileAndCreateMatcherFromStructuralTag(json: structuralTagJSON)
            }

            let proc = GrammarLogitProcessor()
            proc.matcherHandle = matcher

            // vLLM-style reasoner gating: disable grammar during <think>...</think>
            // The grammar only applies AFTER reasoning ends (</think> detected).
            let thinkTokenId = tokenizer.convertTokenToId("<think>")
            let endThinkTokenId = tokenizer.convertTokenToId("</think>")
            var inReasoning = false
            let dbg = debugLogging
            let vvTrace = self.trace
            let vvTokenizer = tokenizer

            // Initial mask: nil (model may start with <think>, so don't constrain yet)
            // If model's first token is NOT <think>, we enable the grammar in onTokenSampled.
            proc.tokenMask = nil

            var firstToken = true
            var grammarTokenCount = 0
            proc.onTokenSampled = { [weak matcher] tokenID in
                guard let matcher else {
                    proc.tokenMask = nil
                    return
                }
                grammarTokenCount += 1

                // Track reasoning state
                if firstToken {
                    firstToken = false
                    if tokenID == thinkTokenId {
                        inReasoning = true
                        if dbg { print("[\(ts())] [XGrammar] Reasoning started, grammar suspended") }
                        proc.tokenMask = nil
                        return  // Don't advance grammar during thinking
                    }
                    // First token is not <think> — enable grammar immediately
                    if dbg { print("[\(ts())] [XGrammar] No reasoning, grammar active from token 1") }
                }

                if inReasoning {
                    if tokenID == endThinkTokenId {
                        inReasoning = false
                        if dbg { print("[\(ts())] [XGrammar] Reasoning ended, grammar active") }
                        // Start applying grammar from here
                        proc.tokenMask = matcher.nextTokenMask()
                    } else {
                        // Still in reasoning — don't advance grammar, don't apply mask
                        proc.tokenMask = nil
                    }
                    return
                }

                // If grammar reached accepting state, reset it so the Kleene star
                // `root ::= free_text (tool_call free_text)*` can match more tool calls.
                // Without reset, subsequent tool calls are unconstrained.
                if matcher.isTerminated() {
                    matcher.reset()
                    if dbg {
                        print("[\(ts())] [XGrammar] Grammar terminated at token \(grammarTokenCount) — reset to constrain next tool call")
                    }
                }

                // Outside reasoning: advance grammar normally
                let accepted = matcher.acceptToken(tokenID)
                if !accepted && dbg {
                    print("[\(ts())] [XGrammar] WARNING: acceptToken(\(tokenID)) returned false — grammar state may be corrupted")
                    if let err = XGrammarService.consumeLastError() {
                        print("[\(ts())] [XGrammar] C++ error: \(err)")
                    }
                }
                let mask = matcher.nextTokenMask()
                proc.tokenMask = mask
                // -VV: Log each grammar-constrained token
                if vvTrace {
                    let tokenStr = vvTokenizer.decode(tokens: [tokenID])
                    let maskStatus = mask != nil ? "constrained" : "unconstrained"
                    print("\(vvCyan)[\(ts())] [VV] GRAMMAR token[\(grammarTokenCount)] id=\(tokenID) \"\(tokenStr.replacingOccurrences(of: "\n", with: "\\n"))\" accepted=\(accepted) \(maskStatus)\(vvReset)")
                }
                if mask == nil && !matcher.isTerminated() && dbg {
                    // nil mask on non-terminated grammar means all tokens are allowed.
                    print("[\(ts())] [XGrammar] INFO: nextTokenMask() returned nil (all tokens allowed) at token \(grammarTokenCount)")
                }
            }

            if debugLogging {
                print("[\(ts())] [XGrammar] Grammar constraint active for tool_call (EBNF, \(tools.count) tools, vocab_size=\(service.vocabSize), reasoner gating=\(thinkTokenId != nil ? "enabled" : "disabled"))")
            }

            return proc
        } catch {
            if debugLogging {
                print("[\(ts())] [XGrammar] Failed to set up tool call grammar: \(error). Falling back to parsing-only mode.")
            }
            return nil
        }
    }

    /// Build a structural tag JSON spec for xgrammar's TagDispatch.
    /// Uses TriggeredTagsFormat: allows ALL text until "<tool_call>\n<function=" trigger,
    /// then constrains to valid XML parameter format per tool schema.
    /// This is the same approach vLLM/SGLang use — no character-class issues with <think> etc.
    static func buildToolCallStructuralTag(tools: [RequestTool]) -> String {
        var tags: [[String: Any]] = []
        for tool in tools {
            let name = tool.function.name
            // Build JSON schema for the tool's parameters
            var paramSchema: Any = true  // true = any JSON
            if let params = tool.function.parameters?.toSendable() as? [String: Any] {
                paramSchema = params
            }
            tags.append([
                "type": "tag",
                "begin": "<tool_call>\n<function=\(name)>\n",
                "content": [
                    "type": "qwen_xml_parameter",
                    "json_schema": paramSchema
                ] as [String: Any],
                "end": "\n</function>\n</tool_call>"
            ])
        }

        let triggeredTags: [String: Any] = [
            "type": "triggered_tags",
            "triggers": ["<tool_call>\n<function="],
            "tags": tags,
            "at_least_one": false,
            "stop_after_first": false,
            "excludes": [] as [String]  // Think tokens handled by reasoner gating, not excludes
        ]

        let structuralTag: [String: Any] = [
            "type": "structural_tag",
            "format": triggeredTags
        ]

        let data = try! JSONSerialization.data(withJSONObject: structuralTag, options: [.sortedKeys])
        return String(data: data, encoding: .utf8)!
    }

    /// Build an EBNF grammar that allows free text OR valid XML tool calls.
    /// For tools with `type: "array"` or `type: "object"` parameters, enumerates ALL
    /// parameters explicitly with typed value rules — no generic `param` fallback, so
    /// the JSON constraint is actually enforced (CFG union of alternatives can't escape).
    static func buildToolCallEBNF(tools: [RequestTool]) -> String {
        var toolRules: [String] = []
        var toolVariantNames: [String] = []
        var typedRules: [String] = []
        var needsJsonGrammar = false

        for tool in tools {
            let name = tool.function.name
            let safeName = name.unicodeScalars.map { CharacterSet.alphanumerics.contains($0) ? String($0) : "_" }.joined()
            let ruleName = "call_\(safeName)"
            let requiredNames = Self.requiredParamNames(for: tool)
            let requiredSet = Set(requiredNames)

            // Check for array/object parameters that need JSON grammar enforcement
            let structured = Self.structuredParams(for: tool) // [(name, "array"|"object")]
            let structuredNames = Set(structured.map { $0.name })
            let allParams = Self.allParams(for: tool) // [(name, type)]

            if !structuredNames.isEmpty { needsJsonGrammar = true }

            // Value rule based on parameter type (JSON grammar for array/object, permissive otherwise)
            func valueRule(for paramName: String) -> String {
                if structuredNames.contains(paramName) {
                    let pType = allParams.first(where: { $0.name == paramName })?.type ?? "object"
                    return pType == "array" ? "json_array" : "json_object"
                }
                return "param_value"
            }

            // Generate named rules for required params — enforces each must appear, in order
            var requiredRuleRefs: [String] = []
            for paramName in requiredNames {
                let rRule = "\(safeName)_rp_\(paramName)"
                typedRules.append("\(rRule) ::= \"<parameter=\(paramName)>\\n\" \(valueRule(for: paramName)) \"\\n</parameter>\\n\"")
                requiredRuleRefs.append(rRule)
            }

            // Build the extras section (optional params after required)
            let optionalParams = allParams.filter { !requiredSet.contains($0.name) }

            if allParams.isEmpty && requiredNames.isEmpty {
                // No schema info at all — fall back to at least 1 generic param
                toolRules.append("\(ruleName) ::= \"<function=\(name)>\\n\" param extra_params \"</function>\\n\"")
            } else {
                // Named required params + typed union for optional params.
                // Only schema-defined parameter names are allowed — prevents
                // the model from hallucinating extra parameters like "description".
                var optAlts: [String] = []
                for (pName, _) in optionalParams {
                    let oRule = "\(safeName)_op_\(pName)"
                    typedRules.append("\(oRule) ::= \"<parameter=\(pName)>\\n\" \(valueRule(for: pName)) \"\\n</parameter>\\n\"")
                    optAlts.append(oRule)
                }

                let requiredPart = requiredRuleRefs.joined(separator: " ")
                if optAlts.isEmpty {
                    toolRules.append("\(ruleName) ::= \"<function=\(name)>\\n\" \(requiredPart) \"</function>\\n\"")
                } else {
                    let optUnion = "\(safeName)_opt"
                    typedRules.append("\(optUnion) ::= \(optAlts.joined(separator: " | "))")
                    typedRules.append("\(safeName)_extra ::= \(optUnion)*")
                    let sep = requiredPart.isEmpty ? "" : " "
                    toolRules.append("\(ruleName) ::= \"<function=\(name)>\\n\" \(requiredPart)\(sep)\(safeName)_extra \"</function>\\n\"")
                }
            }

            toolVariantNames.append(ruleName)
        }

        let toolAlternation = toolVariantNames.joined(separator: " | ")

        var grammar = """
        root ::= free_text (tool_call free_text)*
        free_text ::= free_char*
        free_char ::= [^<] | "<" [^t] | "<t" [^o] | "<to" [^o] | "<too" [^l] | "<tool" [^_] | "<tool_" [^c] | "<tool_c" [^a] | "<tool_ca" [^l] | "<tool_cal" [^l] | "<tool_call" [^>]
        tool_call ::= "<tool_call>\\n" tool_variant "</tool_call>"
        tool_variant ::= \(toolAlternation)
        \(toolRules.joined(separator: "\n        "))
        extra_params ::= param*
        param ::= "<parameter=" param_name ">\\n" param_value "\\n</parameter>\\n"
        param_name ::= [a-zA-Z_] [a-zA-Z0-9_]*
        pv_char ::= [^\\n] | "\\n" [^<] | "\\n<" [^/]
        param_value ::= pv_char+
        \(typedRules.joined(separator: "\n        "))
        """

        if needsJsonGrammar {
            grammar += "\n"
            grammar += "        json_array ::= \"[\" json_ws (json_value (json_ws \",\" json_ws json_value)*)? json_ws \"]\"\n"
            grammar += "        json_object ::= \"{\" json_ws (json_pair (json_ws \",\" json_ws json_pair)*)? json_ws \"}\"\n"
            grammar += "        json_pair ::= json_string json_ws \":\" json_ws json_value\n"
            grammar += "        json_value ::= json_string | json_number | json_object | json_array | \"true\" | \"false\" | \"null\"\n"
            grammar += "        json_string ::= \"\\\"\" json_char* \"\\\"\"\n"
            grammar += "        json_char ::= [^\"\\\\] | \"\\\\\" [\"\\\\bfnrt/] | \"\\\\u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]\n"
            grammar += "        json_number ::= \"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n"
            grammar += "        json_ws ::= [ \\t\\n]*\n"
        }

        return grammar
    }

    /// Extract parameters with type "array" or "object" from a tool's JSON Schema.
    private static func structuredParams(for tool: RequestTool) -> [(name: String, type: String)] {
        guard let params = tool.function.parameters,
              let dict = params.value.toAny() as? [String: Any],
              let props = dict["properties"] as? [String: Any] else { return [] }

        var result: [(String, String)] = []
        for (key, value) in props {
            if let propDict = value as? [String: Any],
               let propType = propDict["type"] as? String,
               propType == "array" || propType == "object" {
                result.append((key, propType))
            }
        }
        return result
    }

    /// Extract ALL parameters (name, type) from a tool's JSON Schema.
    private static func allParams(for tool: RequestTool) -> [(name: String, type: String)] {
        guard let params = tool.function.parameters,
              let dict = params.value.toAny() as? [String: Any],
              let props = dict["properties"] as? [String: Any] else { return [] }

        var result: [(String, String)] = []
        for (key, value) in props {
            let propType: String
            if let propDict = value as? [String: Any],
               let t = propDict["type"] as? String {
                propType = t
            } else {
                propType = "string" // default
            }
            result.append((key, propType))
        }
        return result.sorted(by: { $0.0 < $1.0 }) // deterministic order
    }

    /// Extract the names of required parameters from a tool's JSON Schema.
    /// Preserves the order from the client's "required" array — this matters because
    /// the grammar forces params in this order, and the natural schema order
    /// (e.g. filePath → oldString → newString) helps the model generate correct values.
    static func requiredParamNames(for tool: RequestTool) -> [String] {
        guard let params = tool.function.parameters,
              let dict = params.value.toAny() as? [String: Any],
              let required = dict["required"] as? [String],
              !required.isEmpty else { return [] }
        return required
    }

    private func isVisionModel(directory: URL) throws -> Bool {
        let config = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: config),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        let modelType = (json["model_type"] as? String ?? "").lowercased()
        if modelType.contains("vl") || modelType.contains("vision") {
            return true
        }
        // Multimodal models (e.g. gemma3) have both text_config and vision_config
        if json["text_config"] != nil && json["vision_config"] != nil {
            return true
        }
        // Vision token IDs only count as VLM if vision_config is also present.
        // Text-only variants (e.g. gemma-3n-*-lm) may inherit image_token_id
        // from the base multimodal config without actually being VLMs.
        if json["vision_config"] != nil
            && (json["image_token_id"] != nil || json["vision_start_token_id"] != nil)
        {
            return true
        }
        return false
    }

    public func loadedModelDescriptor(model rawModel: String) -> AFMModelDescriptor? {
        let modelID = normalizeModel(rawModel)
        return withStateLock {
            guard currentModelID == modelID else { return nil }
            return currentRuntimeDescriptor
        }
    }

    static func validateForcedVisionSelection(
        forceVLM: Bool,
        modelID: String,
        qualification: AFMMLXVisionAssetQualification
    ) throws {
        guard forceVLM,
              qualification.requiresQualifiedConditionalVisionAssets,
              !qualification.isAssetUsable else { return }
        throw MLXServiceError.visionAssetsUnavailable(
            model: modelID,
            missing: qualification.missingAssetNames
        )
    }

    public func validateMediaRequestCapabilities(
        model rawModel: String,
        messages: [AFMOpenAICompat.Message]
    ) throws {
        let mediaKinds = AFMMLXMediaSecurityPolicy.declaredMediaKinds(in: messages)
        guard !mediaKinds.isEmpty else { return }

        let modelID = normalizeModel(rawModel)
        let state = withStateLock {
            (
                matches: currentModelID == modelID && currentContainer != nil,
                architecture: currentModelArchitecture,
                qualification: currentVisionQualification,
                factory: currentModelFactory
            )
        }
        guard state.matches else { throw MLXServiceError.noModelLoaded }
        guard let architecture = state.architecture,
              let qualification = state.qualification,
              let factory = state.factory else {
            throw MLXServiceError.loadFailed(
                "\(modelID): loaded runtime capability state is unavailable"
            )
        }
        try Self.validateMediaKinds(
            mediaKinds,
            modelID: modelID,
            architecture: architecture,
            qualification: qualification,
            factory: factory
        )
    }

    public func preflightMediaRequest(
        model rawModel: String,
        messages: [AFMOpenAICompat.Message]
    ) async throws -> AFMMLXResolvedMediaRequest {
        guard Self.containsMedia(in: messages) else {
            return AFMMLXResolvedMediaRequest(messages: messages, mediaKinds: [])
        }
        let modelID = normalizeModel(rawModel)
        let state = withStateLock {
            (
                matches: currentModelID == modelID && currentContainer != nil,
                architecture: currentModelArchitecture,
                qualification: currentVisionQualification,
                factory: currentModelFactory
            )
        }
        guard state.matches else { throw MLXServiceError.noModelLoaded }
        guard let architecture = state.architecture,
              let qualification = state.qualification,
              let factory = state.factory else {
            throw MLXServiceError.loadFailed(
                "\(modelID): loaded runtime capability state is unavailable"
            )
        }
        let resolved = try await Self.resolveMediaRequest(messages)
        try Self.validateMediaKinds(
            resolved.mediaKinds,
            modelID: modelID,
            architecture: architecture,
            qualification: qualification,
            factory: factory
        )
        return resolved
    }

    public func withPreflightedMediaRequest<Result: Sendable>(
        _ request: AFMMLXResolvedMediaRequest,
        operation: ([AFMOpenAICompat.Message]) async throws -> Result
    ) async throws -> Result {
        try await AFMMLXPreflightedMediaContext.$request.withValue(request) {
            try await operation(request.messages)
        }
    }

    private func validatedRuntimeForRequest(
        modelID: String,
        mediaKinds: [AFMMLXRequestMediaKind]
    ) throws -> (container: ModelContainer, mtpBinding: MTPGeneratorBinding?) {
        let state = withStateLock {
            (
                container: currentContainer,
                architecture: currentModelArchitecture,
                qualification: currentVisionQualification,
                factory: currentModelFactory,
                mtpBinding: currentMTPBinding,
                matches: currentModelID == modelID
            )
        }
        guard let container = state.container, state.matches else {
            throw MLXServiceError.noModelLoaded
        }
        guard let architecture = state.architecture,
              let qualification = state.qualification,
              let factory = state.factory else {
            throw MLXServiceError.loadFailed(
                "\(modelID): loaded runtime capability state is unavailable"
            )
        }
        try Self.validateMediaKinds(
            mediaKinds,
            modelID: modelID,
            architecture: architecture,
            qualification: qualification,
            factory: factory
        )
        let binding = AFMMLXMTPRuntimePolicy.bindingIsUsable(
            for: modelID,
            mtpEnabled: mtpEnabled,
            bindingModelID: state.mtpBinding?.modelID
        ) ? state.mtpBinding : nil
        return (container, binding)
    }

    private static func containsMedia(
        in messages: [AFMOpenAICompat.Message]
    ) -> Bool {
        messages.contains { message in
            guard let content = message.content, case .parts(let parts) = content else {
                return false
            }
            return parts.contains { $0.type == "image_url" || $0.type == "input_audio" }
        }
    }

    private static func resolveMediaRequest(
        _ messages: [AFMOpenAICompat.Message]
    ) async throws -> AFMMLXResolvedMediaRequest {
        do {
            return try await AFMMLXMediaSecurityPolicy.resolveRequest(in: messages)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.invalidMediaInput(error.localizedDescription)
        }
    }

    static func resolvedMediaRequest(
        for messages: [AFMOpenAICompat.Message]
    ) async throws -> AFMMLXResolvedMediaRequest {
        if let preflighted = AFMMLXPreflightedMediaContext.request {
            return preflighted
        }
        return try await resolveMediaRequest(messages)
    }

    private static func validateMediaKinds(
        _ kinds: [AFMMLXRequestMediaKind],
        modelID: String,
        architecture: AFMMLXModelArchitecturePreflight,
        qualification: AFMMLXVisionAssetQualification,
        factory: AFMMLXModelFactoryKind
    ) throws {
        for kind in kinds {
            switch AFMMLXRuntimeVisionPolicy.admission(
                for: kind,
                architecture: architecture,
                qualification: qualification,
                factory: factory
            ) {
            case .allowed:
                continue
            case .unsupported:
                throw MLXServiceError.unsupportedMediaInput(
                    model: modelID,
                    kind: kind.label
                )
            case .visionAssetsUnavailable(let missing):
                throw MLXServiceError.visionAssetsUnavailable(
                    model: modelID,
                    missing: missing
                )
            }
        }
    }

    private func buildPrompt(from messages: [AFMOpenAICompat.Message]) -> String {
        messages.map { "\($0.role): \($0.textContent)" }.joined(separator: "\n")
    }

    // Qwen Next and native Qwen4 can both advertise qwen4_exp. Read the
    // active template's allowed values, including overrides and reformatting.
    private static func qwenMiddleEffort(_ requested: String, template: String?) -> String {
        guard let template,
              let validation = template.range(
                  of: #"\b(?:resolved_)?reasoning_effort\s+not\s+in\s*[\[(][^\])}]*[\])]"#,
                  options: .regularExpression)
        else { return "high" }
        let words = template[validation].split { !$0.isLetter }
        if words.contains(Substring(requested)) { return requested }
        return words.contains("medium") ? "medium" : "high"
    }

    static func normalizeReasoningKwargs(
        _ kwargs: [String: any Sendable],
        canonicalModelType: String?,
        forceDisableThinking: Bool,
        template: String? = nil
    ) -> (kwargs: [String: any Sendable], note: String?) {
        guard canonicalModelType == "apertus"
            || canonicalModelType == "qwen4_moe"
            || canonicalModelType == "qwen4_exp"
            || canonicalModelType == "muse_glimmer"
            || canonicalModelType == "glm5_next"
            || canonicalModelType == "glm5_next_text"
        else {
            return (kwargs, nil)
        }

        var normalized = kwargs
        let explicitNoThinking = forceDisableThinking
            || (normalized["enable_thinking"] as? Bool) == false
        let effort = (normalized["reasoning_effort"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()

        if canonicalModelType == "qwen4_moe" || canonicalModelType == "qwen4_exp" {
            // Qwen4 validates effort and the thinking flag together before rendering.
            if explicitNoThinking || effort == "none" || effort == "off" {
                normalized["enable_thinking"] = false
                normalized["reasoning_effort"] = "off"
            } else if let effort {
                switch effort {
                case "minimal", "low": normalized["reasoning_effort"] = "low"
                case "medium", "high": normalized["reasoning_effort"] = qwenMiddleEffort(effort, template: template)
                case "max", "xhigh": normalized["reasoning_effort"] = "xhigh"
                default: normalized.removeValue(forKey: "reasoning_effort")
                }
            }
            return (normalized, nil)
        }

        if canonicalModelType == "apertus" {
            // Apertus has a binary deliberation switch, not graded effort.
            // Reuse AFM's existing precedence: --no-think / explicit false wins.
            if explicitNoThinking {
                normalized["enable_thinking"] = false
            } else if normalized["enable_thinking"] == nil, let effort {
                if ["none", "off"].contains(effort) {
                    normalized["enable_thinking"] = false
                } else if ["minimal", "low", "medium", "high", "max"].contains(effort) {
                    normalized["enable_thinking"] = true
                }
            }
            normalized.removeValue(forKey: "reasoning_effort")
            return (normalized, nil)
        }

        if canonicalModelType == "glm5_next" || canonicalModelType == "glm5_next_text" {
            normalized.removeValue(forKey: "enable_thinking")
            if explicitNoThinking {
                normalized["reasoning_effort"] = "low"
                return (
                    normalized,
                    "GLM-5.3 does not expose an off switch in its template; using reasoning_effort=low"
                )
            }
            if let effort, ["low", "high", "max"].contains(effort) {
                normalized["reasoning_effort"] = effort
            } else if effort != nil {
                normalized.removeValue(forKey: "reasoning_effort")
            }
            return (normalized, nil)
        }

        // Both Glimmer generations use the same architecture ID. Follow the
        // active template so local paths and renamed conversions also work.
        if template?.contains("reasoning_effort") == true {
            normalized.removeValue(forKey: "enable_thinking")
            let legacy = normalized.removeValue(forKey: "reasoning_strength") as? String
            let requested = effort ?? legacy?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if explicitNoThinking || requested == "off" || requested == "none" {
                normalized["reasoning_effort"] = "low"
                return (normalized, "Muse Glimmer always reasons. Using reasoning_effort=low.")
            }
            switch requested {
            case "minimal", "low": normalized["reasoning_effort"] = "low"
            case "medium": normalized["reasoning_effort"] = "medium"
            case "high": normalized["reasoning_effort"] = "high"
            case "max", "xhigh": normalized["reasoning_effort"] = "xhigh"
            default: normalized.removeValue(forKey: "reasoning_effort")
            }
            return (normalized, nil)
        }

        if explicitNoThinking {
            normalized["reasoning_strength"] = "low"
            normalized.removeValue(forKey: "reasoning_effort")
            normalized.removeValue(forKey: "enable_thinking")
            return (
                normalized,
                "Muse Glimmer does not expose an off switch in its template; using reasoning_strength=low"
            )
        }

        if normalized["reasoning_strength"] == nil, let effort {
            normalized["reasoning_strength"] = effort
        }

        normalized.removeValue(forKey: "reasoning_effort")
        normalized.removeValue(forKey: "enable_thinking")
        return (normalized, nil)
    }

    private func buildUserInput(
        from messages: [AFMOpenAICompat.Message],
        tools: [ToolSpec]? = nil,
        responseFormat: ResponseFormat? = nil,
        chatTemplateKwargs: [String: AnyCodable]? = nil,
        includeSchemaInPrompt: Bool = true
    ) throws -> (UserInput, tempFiles: [URL]) {
        var chatMessages: [Chat.Message] = []
        var hasSystemMessage = false
        var allTempFiles: [URL] = []
        var callerOwnsTempFiles = false
        defer {
            if !callerOwnsTempFiles {
                cleanupTempFiles(allTempFiles)
            }
        }
        // Merge consecutive system/developer messages into one so that Jinja
        // templates requiring a single system message at position 0 don't fail
        // (e.g. Qwen3.5). The OpenAI API allows multiple system messages, so
        // we consolidate them here for broader compatibility.
        var pendingSystemParts: [String] = []
        let historyModelType = withStateLock {
            currentModelArchitecture?.canonicalModelType
        }
        let hasTools = tools != nil && !tools!.isEmpty
        let usesApertusTemplate = historyModelType == "apertus"
        // Native templates render structured calls and wrap tool
        // results itself. A text fallback here duplicates calls and injects
        // JSON-like braces into returned source files. Keep legacy and forced
        // parser behavior unchanged pending their independent qualification.
        let templateOwnsToolHistory = Self.templateOwnsToolHistory(
            canonicalModelType: historyModelType,
            parser: resolvedChatTemplateToolCallParser(logBypass: false),
            hasCurrentTools: hasTools, hasBuiltinTemplate: builtinChatTemplate != nil)
        func flushSystemParts() {
            guard !pendingSystemParts.isEmpty else { return }
            hasSystemMessage = true
            chatMessages.append(.system(pendingSystemParts.joined(separator: "\n\n")))
            pendingSystemParts.removeAll()
        }
        for m in messages {
            let text = m.textContent
            let media = try extractMedia(from: m)
            allTempFiles.append(contentsOf: media.tempFiles)
            switch m.role {
            case "system", "developer":
                pendingSystemParts.append(text)
            case "assistant":
                flushSystemParts()
                if let toolCalls = m.toolCalls, !toolCalls.isEmpty {
                    // Pass structured tool calls for templates that check message['tool_calls']
                    // (e.g. Gemma 4 uses native <|tool_call>...<tool_call|> format).
                    // Only legacy templates need an additional content fallback.
                    var structuredCalls: [[String: Any]] = []
                    for tc in toolCalls {
                        // Parse arguments string into dict if possible
                        var argsValue: Any = tc.function.arguments
                        if let data = tc.function.arguments.data(using: .utf8),
                           let parsed = try? JSONSerialization.jsonObject(with: data) {
                            argsValue = parsed
                        }
                        if usesApertusTemplate {
                            // Apertus renders OpenAI call history with string arguments
                            // and an explicit type. Do not duplicate it as generic XML.
                            structuredCalls.append([
                                "type": "function",
                                "function": ["name": tc.function.name, "arguments": tc.function.arguments]
                            ])
                        } else {
                            structuredCalls.append([
                                "function": ["name": tc.function.name, "arguments": argsValue]
                            ])
                        }
                    }
                    let msg = Chat.Message(
                        role: .assistant,
                        content: Self.assistantToolHistoryContent(
                            m, templateOwnsHistory: templateOwnsToolHistory),
                        toolCalls: structuredCalls
                    )
                    chatMessages.append(msg)
                } else {
                    chatMessages.append(.assistant(text))
                }
            case "tool":
                flushSystemParts()
                // Tool result messages — resolve function name from tool_call_id if not
                // provided (OpenAI spec makes name optional, but templates like Gemma require it).
                var resolvedName = m.name
                if resolvedName == nil, let callId = m.toolCallId {
                    for prev in messages {
                        if let tcs = prev.toolCalls {
                            if let match = tcs.first(where: { $0.id == callId }) {
                                resolvedName = match.function.name
                                break
                            }
                        }
                    }
                }
                // Build structured tool_responses for templates that check message['tool_responses']
                var toolResponses: [[String: Any]]?
                if let name = resolvedName {
                    var responseValue: Any = text
                    if let data = text.data(using: .utf8),
                       let parsed = try? JSONSerialization.jsonObject(with: data) {
                        responseValue = parsed
                    }
                    toolResponses = [["name": name, "response": responseValue]]
                }
                // Text fallback for templates that only read content
                let toolContent: String
                if usesApertusTemplate {
                    // Apertus inserts each result directly into its native JSON
                    // array. Preserve JSON values; quote ordinary text so neither
                    // XML nor unescaped output can corrupt the next model turn.
                    if let data = text.data(using: .utf8),
                       (try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])) != nil {
                        toolContent = text
                    } else {
                        toolContent = String(decoding: try JSONEncoder().encode(text), as: UTF8.self)
                    }
                } else {
                    toolContent = Self.toolResultHistoryContent(
                        text, name: resolvedName, templateOwnsHistory: templateOwnsToolHistory)
                }
                let msg = Chat.Message(role: .tool, content: toolContent, name: resolvedName, toolResponses: toolResponses)
                chatMessages.append(msg)
            default:
                flushSystemParts()
                chatMessages.append(.user(text, images: media.images, videos: media.videos))
            }
        }
        flushSystemParts()

        // Preserve the model-owned Qwen Next and DeepSeek V4.1 prompts.
        // Their reference encoders do not synthesize a system turn. Adding one
        // changes both the token sequence and the model's first-token logits.
        // Keep the established compatibility default for existing families.
        let promptModelType = withStateLock {
            currentModelArchitecture?.canonicalModelType
        }
        if !hasSystemMessage, promptModelType != "qwen4_exp", promptModelType != "qwen4_moe",
           promptModelType != "deepseek_v41" {
            chatMessages.insert(.system("You are a helpful assistant!"), at: 0)
        }

        // Inject JSON format instructions when response_format is requested
        if includeSchemaInPrompt, let format = responseFormat {
            let jsonInstruction: String?
            switch format.type {
            case "json_object":
                jsonInstruction = "Respond with valid JSON only. Do not include any text outside the JSON object."
            case "json_schema":
                if let schema = format.jsonSchema {
                    var parts = ["Respond with valid JSON only. Do not include any text outside the JSON object."]
                    if let schemaValue = schema.schema {
                        let encoder = JSONEncoder()
                        encoder.outputFormatting = [.sortedKeys]
                        if let data = try? encoder.encode(schemaValue),
                           let schemaStr = String(data: data, encoding: .utf8) {
                            parts.append("Your response must conform to this JSON schema: \(schemaStr)")
                        }
                    }
                    if let name = schema.name {
                        parts.append("The response object is: \(name)")
                    }
                    jsonInstruction = parts.joined(separator: "\n")
                } else {
                    jsonInstruction = "Respond with valid JSON only. Do not include any text outside the JSON object."
                }
            default:
                jsonInstruction = nil
            }
            if let instruction = jsonInstruction {
                // Append to existing system message rather than adding a second one,
                // because some chat templates (e.g. Qwen3.5) don't support multiple
                // system messages and throw Jinja.TemplateException.
                if let sysIdx = chatMessages.firstIndex(where: { $0.role == .system }) {
                    chatMessages[sysIdx] = .system(chatMessages[sysIdx].content + "\n\n" + instruction)
                } else {
                    chatMessages.insert(.system(instruction), at: 0)
                }
            }
        }

        if chatMessages.isEmpty {
            callerOwnsTempFiles = true
            return (UserInput(prompt: ""), tempFiles: allTempFiles)
        }

        let promptArchitecture = withStateLock {
            currentModelArchitecture?.canonicalModelType
        }
        var input = UserInput(chat: chatMessages,
            processing: AFMMLXRuntimeAdapter.imageProcessing(modelType: promptArchitecture), tools: tools)
        var appliedChatTemplateOverride = false

        // Compatibility parsers can override the chat template. Native Qwen XML
        // keeps the model-owned template so AFM changes the prompt as little as possible.
        if let parser = resolvedChatTemplateToolCallParser(logBypass: true), hasTools {
            let templateOverride: String?
            switch parser {
            case "afm_adaptive_xml":
                templateOverride = Self.qwen3XMLTemplate
            case "qwen3_xml":
                templateOverride = nil
            case "deepseek_dsml":
                // DeepSeek V4 uses its architecture-owned encoder below.
                templateOverride = nil
            case "hermes":
                templateOverride = Self.hermesTemplate
            case "llama3_json":
                templateOverride = Self.llama3JSONTemplate
            case "mistral":
                templateOverride = Self.mistralTemplate
            case "gemma":
                // Gemma uses the model's built-in template; no override needed
                templateOverride = nil
            default:
                print("Warning: unknown tool-call-parser '\(parser)', using default chat template")
                templateOverride = nil
            }
            if let tpl = templateOverride {
                input.additionalContext = (input.additionalContext ?? [:])
                input.additionalContext?["chatTemplateOverride"] = tpl
                appliedChatTemplateOverride = true
            }
            if debugLogging {
                print("[\(ts())] [ToolCallParser] Using \(parser) chat template override")
            }
        }

        if !appliedChatTemplateOverride, hasTools, let nativeToolJSONChatTemplate {
            input.additionalContext = (input.additionalContext ?? [:])
            input.additionalContext?["chatTemplateOverride"] = nativeToolJSONChatTemplate
            appliedChatTemplateOverride = true
        }

        // Built-in template override for models whose own chat_template.jinja swift-jinja
        // cannot parse (e.g. cohere2_moe). Applied last so it wins — these models' official
        // templates fail outright, so there is no usable template to fall back to.
        if let builtin = self.builtinChatTemplate {
            input.additionalContext = (input.additionalContext ?? [:])
            input.additionalContext?["chatTemplateOverride"] = builtin
            appliedChatTemplateOverride = true
        }

        // Merge chat template kwargs: server defaults first, then request-level overrides.
        // Booleans must reach the template as a native Swift Bool: asSendableJSON bridges
        // them to NSNumber, which swift-jinja's `x is false` identity test does NOT treat as
        // boolean false — this silently broke `--no-think` / `--default-chat-template-kwargs`
        // (enable_thinking=false had no effect). The per-request path already delivers a Bool.
        // CFBooleanGetTypeID catches both native Swift Bool and JSON __NSCFBoolean while leaving
        // integer NSNumbers (e.g. a numeric kwarg) untouched.
        var resolvedKwargs: [String: any Sendable] = [:]
        for (key, value) in (self.defaultChatTemplateKwargs ?? [:]) {
            if let num = value as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() {
                resolvedKwargs[key] = num.boolValue
            } else {
                resolvedKwargs[key] = Self.asSendableJSON(value)
            }
        }
        if let requestKwargs = chatTemplateKwargs {
            for (key, value) in requestKwargs {
                if key == "afm_include_schema_in_prompt" {
                    continue
                }
                resolvedKwargs[key] = value.value.toAny()
            }
        }
        let override = input.additionalContext?["chatTemplateOverride"] as? String
        let activeTemplate = nativeTemplates?.selected(override: override, hasTools: hasTools) ?? override
        resolvedKwargs = MLXHistoryTemplatePolicy.applyingDefaults(resolvedKwargs, template: activeTemplate)
        if forceDisableThinking {
            resolvedKwargs["enable_thinking"] = false
            resolvedKwargs.removeValue(forKey: "reasoning_effort")
        }
        if responseFormat?.type == "json_schema",
           thinkStartTag != nil, thinkEndTag != nil,
           (resolvedKwargs["enable_thinking"] as? Bool) != false {
            resolvedKwargs["enable_thinking"] = false
            print("[\(ts())] [StructuredOutput] Disabling thinking for guided JSON on reasoning-capable model")
        }

        let reasoningNormalization = Self.normalizeReasoningKwargs(
            resolvedKwargs,
            canonicalModelType: promptArchitecture,
            forceDisableThinking: forceDisableThinking,
            template: activeTemplate
        )
        resolvedKwargs = reasoningNormalization.kwargs
        if let note = reasoningNormalization.note {
            print("[\(ts())] [Think] \(note)")
        }
        let usesDeepseekV4Encoder = promptArchitecture == "deepseek_v4"
        print(
            "[\(ts())] [ChatTemplate] architecture=\(promptArchitecture ?? "unavailable") "
                + "encoder=\(usesDeepseekV4Encoder ? "native-deepseek-v4-0731" : "model-template")"
        )

        if usesDeepseekV4Encoder {
            var additionalContext = input.additionalContext ?? [:]
            for (key, value) in resolvedKwargs {
                additionalContext[key] = value
            }
            let prompt = try DeepseekV4ChatEncoder.renderOpenAIChat(
                messages: try Self.deepseekV4OpenAIMessages(from: chatMessages),
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: true
            )
            callerOwnsTempFiles = true
            return (
                UserInput(
                    prompt: .text(prompt),
                    processing: .init(resize: .init(width: 1024, height: 1024)),
                    tools: tools,
                    additionalContext: additionalContext.isEmpty ? nil : additionalContext
                ),
                tempFiles: allTempFiles
            )
        }

        if !resolvedKwargs.isEmpty {
            if input.additionalContext == nil { input.additionalContext = [:] }
            for (key, value) in resolvedKwargs {
                input.additionalContext?[key] = value
            }
            if debugLogging {
                print("[\(ts())] [ChatTemplateKwargs] Merged into additionalContext: \(resolvedKwargs.keys.sorted().joined(separator: ", "))")
            }
        }

        callerOwnsTempFiles = true
        return (input, tempFiles: allTempFiles)
    }

    private static func deepseekV4OpenAIMessages(from chatMessages: [Chat.Message]) throws -> [[String: any Sendable]] {
        try chatMessages.map { message in
            if !message.images.isEmpty || !message.videos.isEmpty {
                throw MLXServiceError.invalidModel("deepseek_v4 does not support media inputs in the MLX text runtime")
            }
            var raw: [String: any Sendable] = [
                "role": message.role.rawValue,
                "content": message.content
            ]
            if let name = message.name {
                raw["name"] = name
            }
            if let toolCalls = message.toolCalls {
                raw["tool_calls"] = toolCalls.map { Self.sendableJSONDictionary($0) }
                raw["_vmlx_raw_tool_arguments_json"] = toolCalls.compactMap { call -> String? in
                    guard let function = call["function"] as? [String: Any] else { return nil }
                    return function["arguments"] as? String
                }
            }
            if let toolResponses = message.toolResponses {
                raw["tool_responses"] = toolResponses.map { Self.sendableJSONDictionary($0) }
            }
            return raw
        }
    }

    private static func sendableJSONDictionary(_ value: [String: Any]) -> [String: any Sendable] {
        value.mapValues { asSendableJSON($0) }
    }

    /// Remove temp files created during media extraction.
    private func cleanupTempFiles(_ files: [URL]) {
        for file in files {
            try? FileManager.default.removeItem(at: file)
        }
    }

    private func extractMedia(from message: AFMOpenAICompat.Message) throws -> (images: [UserInput.Image], videos: [UserInput.Video], tempFiles: [URL]) {
        guard let content = message.content, case .parts(let parts) = content else { return ([], [], []) }
        var images: [UserInput.Image] = []
        var videos: [UserInput.Video] = []
        var tempFiles: [URL] = []
        for part in parts where part.type == "image_url" {
            guard let raw = part.image_url?.url else { continue }
            let payload: AFMMLXMediaPayload
            do {
                payload = try AFMMLXMediaSecurityPolicy.decodeDataURL(raw)
            } catch {
                throw MLXServiceError.invalidMediaInput(error.localizedDescription)
            }
            switch payload.kind {
            case .image:
                guard let image = CIImage(data: payload.data) else {
                    throw MLXServiceError.invalidMediaInput(
                        "image_url does not contain a decodable image"
                    )
                }
                images.append(.ciImage(image))
            case .video:
                let fileExtension = Self.mediaFileExtension(for: payload.mimeType)
                let temp = FileManager.default.temporaryDirectory.appendingPathComponent(
                    "afm_mlx_video_\(UUID().uuidString).\(fileExtension)"
                )
                try payload.data.write(to: temp, options: .atomic)
                videos.append(.url(temp))
                tempFiles.append(temp)
            }
        }
        return (images, videos, tempFiles)
    }

    private static func mediaFileExtension(for mimeType: String) -> String {
        switch mimeType {
        case "video/quicktime": "mov"
        case "video/webm": "webm"
        default: "mp4"
        }
    }

    private func estimateTokens(_ text: String) -> Int {
        let words = text.split(whereSeparator: \.isWhitespace).count
        let charBased = Double(text.count) / 4.0
        let wordBased = Double(words) / 0.75
        return Int(max(charBased, wordBased))
    }

    static func makeRawUserInput(prompt: String) -> UserInput {
        var input = UserInput(prompt: prompt)
        input.prompt = .text(prompt)
        return input
    }

    private func resolveLogprobs(_ data: [TokenLogprobData], tokenizer: any Tokenizer) -> [ResolvedLogprob] {
        data.map { entry in
            let token = tokenizer.decode(tokens: [entry.tokenId])
            let topTokens = zip(entry.topTokenIds, entry.topLogprobs).map { (id, lp) in
                (token: tokenizer.decode(tokens: [id]), tokenId: id, logprob: lp)
            }
            return ResolvedLogprob(
                token: token,
                tokenId: entry.tokenId,
                logprob: entry.logprob,
                topTokens: topTokens
            )
        }
    }

    private func summarizeCacheState(_ cache: [KVCache], sampleLimit: Int = 4) -> String {
        guard !cache.isEmpty else { return "layers=0" }

        let activeLayers = cache.reduce(into: 0) { count, layer in
            if layer.offset > 0 { count += 1 }
        }
        let maxOffset = cache.map(\.offset).max() ?? 0
        let preferredSamples = [0, 1, 3, 7]
        var sampleIndices = preferredSamples.filter { $0 < cache.count && cache[$0].offset > 0 }

        if sampleIndices.count < sampleLimit {
            for index in cache.indices where cache[index].offset > 0 && !sampleIndices.contains(index) {
                sampleIndices.append(index)
                if sampleIndices.count == sampleLimit { break }
            }
        }

        if sampleIndices.isEmpty {
            sampleIndices = Array(cache.indices.prefix(min(sampleLimit, cache.count)))
        }

        let sample = sampleIndices.map { index in
            "\(index):\(type(of: cache[index]))@\(cache[index].offset)"
        }.joined(separator: ", ")

        return "layers=\(cache.count) active_layers=\(activeLayers) max_offset=\(maxOffset) sample=[\(sample)]"
    }

    private func formatCacheSeconds(_ value: Double?) -> String {
        String(format: "%.6f", value ?? 0)
    }

    private func exportCacheProfile(_ record: [String: Any]) {
        let environment = ProcessInfo.processInfo.environment
        guard let path = cacheProfilePath ?? environment["MACAFM_CACHE_PROFILE_PATH"] ?? environment["AFM_CACHE_PROFILE_PATH"] else {
            return
        }

        CacheProfileExporter.append(record: record, to: path)
    }

    private func logCachePrefill(
        mode: String,
        outcome: String,
        inputTokenCount: Int,
        cachedTokenCount: Int,
        suffixTokenCount: Int,
        radixEntryCount: Int?,
        cache: [KVCache],
        lookupTime: Double? = nil,
        restoreTime: Double? = nil,
        trimTime: Double? = nil,
        truncateTime: Double? = nil
    ) {
        var parts = [
            "mode=\(mode)",
            "outcome=\(outcome)",
            "input_tokens=\(inputTokenCount)",
            "cached_tokens=\(cachedTokenCount)",
            "suffix_tokens=\(suffixTokenCount)"
        ]
        if let radixEntryCount {
            parts.append("radix_entries=\(radixEntryCount)")
        }
        if let lookupTime {
            parts.append("lookup=\(formatCacheSeconds(lookupTime))s")
        }
        if let restoreTime {
            parts.append("restore=\(formatCacheSeconds(restoreTime))s")
        }
        if let trimTime {
            parts.append("trim=\(formatCacheSeconds(trimTime))s")
        }
        if let truncateTime {
            parts.append("truncate=\(formatCacheSeconds(truncateTime))s")
        }
        parts.append(summarizeCacheState(cache))

        print("[\(ts())] [PrefixCache] Prefill: \(parts.joined(separator: " | "))")
    }

    private func logCacheSave(
        mode: String,
        inputTokenCount: Int,
        radixEntryCount: Int?,
        cache: [KVCache],
        trimTime: Double? = nil,
        truncateTime: Double? = nil,
        insertTime: Double? = nil
    ) {
        var parts = [
            "mode=\(mode)",
            "stored_tokens=\(inputTokenCount)"
        ]
        if let radixEntryCount {
            parts.append("radix_entries=\(radixEntryCount)")
        }
        if let trimTime {
            parts.append("trim=\(formatCacheSeconds(trimTime))s")
        }
        if let truncateTime {
            parts.append("truncate=\(formatCacheSeconds(truncateTime))s")
        }
        if let insertTime {
            parts.append("insert=\(formatCacheSeconds(insertTime))s")
        }
        parts.append(summarizeCacheState(cache))
        print("[\(ts())] [PrefixCache] Save complete: \(parts.joined(separator: " | "))")
    }

    private func logCacheProfile(
        phase: String,
        mode: String,
        outcome: String,
        inputTokenCount: Int,
        cachedTokenCount: Int,
        promptTime: Double,
        lookupTime: Double? = nil,
        restoreTime: Double? = nil,
        trimTime: Double? = nil,
        truncateTime: Double? = nil,
        insertTime: Double? = nil
    ) {
        let lookup = lookupTime ?? 0
        let restore = restoreTime ?? 0
        let trim = trimTime ?? 0
        let truncate = truncateTime ?? 0
        let insert = insertTime ?? 0
        let cacheOverhead = lookup + restore + trim + truncate + insert
        let reuseRatio = inputTokenCount > 0 ? Double(cachedTokenCount) / Double(inputTokenCount) : 0
        let overheadShare = promptTime > 0 ? cacheOverhead / promptTime : 0

        print(
            "[\(ts())] [CacheProfile] phase=\(phase) | mode=\(mode) | outcome=\(outcome) | " +
                "input_tokens=\(inputTokenCount) | cached_tokens=\(cachedTokenCount) | " +
                "reuse_ratio=\(String(format: "%.3f", reuseRatio)) | " +
                "lookup=\(formatCacheSeconds(lookupTime))s | " +
                "restore=\(formatCacheSeconds(restoreTime))s | " +
                "trim=\(formatCacheSeconds(trimTime))s | " +
                "truncate=\(formatCacheSeconds(truncateTime))s | " +
                "insert=\(formatCacheSeconds(insertTime))s | " +
                "cache_overhead=\(formatCacheSeconds(cacheOverhead))s | " +
                "prompt_time=\(String(format: "%.3f", promptTime))s | " +
                "overhead_share=\(String(format: "%.6f", overheadShare))"
        )

        exportCacheProfile([
            "timestamp": ts(),
            "phase": phase,
            "mode": mode,
            "outcome": outcome,
            "input_tokens": inputTokenCount,
            "cached_tokens": cachedTokenCount,
            "reuse_ratio": reuseRatio,
            "lookup_s": lookup,
            "restore_s": restore,
            "trim_s": trim,
            "truncate_s": truncate,
            "insert_s": insert,
            "cache_overhead_s": cacheOverhead,
            "prompt_time_s": promptTime,
            "overhead_share": overheadShare,
        ])
    }

    private func logUsageChunk(
        stage: String,
        streaming: Bool,
        cachedTokens: Int? = nil,
        promptTokens: Int? = nil,
        completionTokens: Int? = nil,
        promptTime: Double? = nil,
        generateTime: Double? = nil
    ) {
        func describe<T>(_ value: T?) -> String {
            value.map { "\($0)" } ?? "pending"
        }

        let promptTimeValue = promptTime.map { String(format: "%.3f", $0) } ?? "pending"
        let generateTimeValue = generateTime.map { String(format: "%.3f", $0) } ?? "pending"

        print(
            "[\(ts())] [ChunkStats] stage=\(stage) | stream=\(streaming) | " +
                "cached_tokens=\(describe(cachedTokens)) | " +
                "prompt_tokens=\(describe(promptTokens)) | " +
                "completion_tokens=\(describe(completionTokens)) | " +
                "prompt_time=\(promptTimeValue)s | " +
                "generate_time=\(generateTimeValue)s"
        )
    }

    private func shouldTraceReplayBoundary() -> Bool {
        let env = ProcessInfo.processInfo.environment
        let value = env["AFM_PREFIX_CACHE_TRACE_BOUNDARY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return value == "1" || value == "true" || value == "yes"
    }

    private func logReplayBoundary(
        tokenizer: any Tokenizer,
        mode: String,
        inputTokens: [Int],
        effectivePrefix: Int
    ) {
        guard shouldTraceReplayBoundary() else { return }

        let split = max(0, min(effectivePrefix, inputTokens.count))
        let prefixTail = Array(inputTokens[max(0, split - 8)..<split])
        let suffixHead = Array(inputTokens[split..<min(inputTokens.count, split + 16)])
        let prefixTailDecoded = prefixTail.isEmpty ? "" : tokenizer.decode(tokens: prefixTail)
        let suffixHeadDecoded = suffixHead.isEmpty ? "" : tokenizer.decode(tokens: suffixHead)

        print(
            "[\(ts())] [PrefixCache] Boundary: mode=\(mode) | prefix_tokens=\(split) | " +
                "suffix_tokens=\(inputTokens.count - split) | prefix_tail_ids=\(prefixTail) | " +
                "suffix_head_ids=\(suffixHead) | prefix_tail_decoded=\(String(reflecting: prefixTailDecoded)) | " +
                "suffix_head_decoded=\(String(reflecting: suffixHeadDecoded))"
        )
    }

    private func unsafeExactReplaySuffix() -> Int? {
        let env = ProcessInfo.processInfo.environment
        guard let rawValue = env["AFM_PREFIX_CACHE_ALLOW_UNSAFE_EXACT_REPLAY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !rawValue.isEmpty else {
            return nil
        }
        let value = rawValue.lowercased()
        if value == "true" || value == "yes" {
            return 1
        }
        if let suffix = Int(value), suffix >= 1 {
            return suffix
        }
        return nil
    }

    private func supportsPhysicalTruncation(_ cache: KVCache) -> Bool {
        !(cache is RotatingKVCache)
    }

    /// Hybrid/recurrent state cannot be reconstructed by trimming a later cache.
    /// Capture its exact prompt boundary before decode mutates it. The matching
    /// raw logits are persisted with the state, so exact replay does not need an
    /// empty model call or an architecture-specific prefill implementation.
    private func shouldCaptureSerialPromptBoundary(
        input: LMInput, cache: [KVCache], parameters: GenerateParameters
    ) -> Bool {
        radixCache != nil && !isMultimodalInput(input)
            && parameters.kvBits == nil && input.text.tokens.size > 0
            && MLXPrefixReplayPolicy.requiresExactBoundaryRestore(cache)
    }

    /// Check if any RotatingKVCache in the array has wrapped past maxCacheSize.
    /// Wrapped rotating caches cannot be safely saved to the radix tree (#94).
    private func hasWrappedRotatingCache(_ caches: [KVCache]) -> Bool {
        caches.contains { cache in
            guard let rc = cache as? RotatingKVCache else { return false }
            return rc.offset > rc.cacheSize
        }
    }

    private func restoredMetaState(for cache: KVCache, savedMetaState: [String]?) -> [String]? {
        guard let savedMetaState else { return nil }
        if cache is RotatingKVCache, savedMetaState.count == 5 {
            // Use saved offset/idx directly — they were captured at save time and
            // reflect the correct rotation state. The state setter already set
            // offset = keys.dim(2); metaState setter will override with saved values.
            return savedMetaState
        }
        return savedMetaState
    }

    private func effectiveCachedPrefix(
        prefixLen: Int,
        inputTokenCount: Int,
        requiresExactBoundary: Bool,
        sourceTokenCount: Int?,
        modelType: any LanguageModel.Type
    ) -> Int {
        MLXPrefixReplayPolicy.effectivePrefixLength(
            matchedPrefix: prefixLen,
            inputTokenCount: inputTokenCount,
            requiresExactBoundary: requiresExactBoundary,
            forcedSuffix: unsafeExactReplaySuffix(),
            sourceTokenCount: sourceTokenCount,
            allowsSingletonExtension: MLXPrefixReplayPolicy.allowsSingletonPrefixExtension(modelType: modelType)
        )
    }

    // MARK: - Prompt cache helpers

    /// Extract a flat array of token IDs from prepared LMInput.
    private func extractTokenArray(_ input: LMInput) -> [Int] {
        input.text.tokens.reshaped(-1).asArray(Int.self)
    }

    /// Check if the LMInput contains multimodal content (images/video) which we don't cache.
    private func isMultimodalInput(_ input: LMInput) -> Bool {
        input.image != nil || input.video != nil
    }

    /// Keep media requests on the processor-backed path; the lock-free text
    /// adapter intentionally accepts text-only OpenAI content.
    private func isTextOnlyInput(_ messages: [AFMOpenAICompat.Message]) -> Bool {
        for message in messages {
            guard let content = message.content, case .parts(let parts) = content else { continue }
            if parts.contains(where: { $0.type != "text" }) {
                return false
            }
        }
        return true
    }

    private func normalizedRepetitionPenalty(_ value: Double?) -> Float? {
        guard let value else { return nil }
        if abs(value - 1.0) < 0.000_001 {
            return nil
        }
        return Float(value)
    }

    private func normalizedTopP(_ value: Double?) -> Float {
        guard let value else {
            // Swiss AI recommends top_p=0.9 for Apertus. Request and server
            // CLI overrides have already replaced nil by this point.
            if withStateLock { currentModelArchitecture?.canonicalModelType } == "apertus" {
                return 0.9
            }
            return 1.0  // MLX library default
        }
        return Float(min(max(value, 0.0), 1.0))
    }

    private func normalizedTemperature(_ value: Double?) -> Float {
        guard let value else {
            // Swiss AI recommends temperature=0.8 for Apertus. Request and
            // server CLI overrides have already replaced nil by this point.
            if withStateLock { currentModelArchitecture?.canonicalModelType } == "apertus" {
                return 0.8
            }
            return 0.6  // MLX library default
        }
        return Float(min(max(value, 0.0), 1.0))
    }

    private func normalizedTopK(_ value: Int?) -> Int {
        guard let value else { return 0 }  // 0 = disabled
        return max(0, value)
    }

    private func normalizedMinP(_ value: Double?) -> Float {
        guard let value else { return 0.0 }  // 0.0 = disabled
        return Float(min(max(value, 0.0), 1.0))
    }

    private func normalizedPresencePenalty(_ value: Double?) -> Float {
        guard let value else { return 0.0 }  // 0.0 = disabled
        return Float(value)
    }

    private func normalizedSeed(_ value: Int?) -> UInt64? {
        guard let value else { return nil }
        return UInt64(max(0, value))
    }

    // MARK: - Built-in chat templates (for models whose own template swift-jinja can't parse)

    /// Minimal Cohere `cohere2_moe` chat template. Cohere's official 262-line template uses
    /// block-`set`, `namespace()`, and macros that swift-jinja cannot parse. This emits the
    /// same control tokens for plain chat: per-turn `<|START_OF_TURN_TOKEN|>` + role token +
    /// `<|START_TEXT|>…<|END_TEXT|>`. With thinking enabled (the load-time default for
    /// cohere2_moe) the assistant turn is left open so the model emits
    /// `<|START_THINKING|>…<|END_THINKING|><|START_TEXT|>answer` itself and reasoning is
    /// extracted via the think-tag pipeline; with enable_thinking=false the turn is primed
    /// with an empty thinking block + `<|START_TEXT|>` so the model answers directly. (#148)
    /// Tool/document/RAG features of the official template are not reproduced.
    static let cohere2MoeTemplate = """
    {{ '<BOS_TOKEN>' }}{%- for message in messages -%}{{ '<|START_OF_TURN_TOKEN|>' }}{%- if message['role'] == 'system' -%}{{ '<|SYSTEM_TOKEN|>' }}{%- elif message['role'] == 'user' -%}{{ '<|USER_TOKEN|>' }}{%- else -%}{{ '<|CHATBOT_TOKEN|>' }}{%- endif -%}{{ '<|START_TEXT|>' }}{{ message['content'] }}{{ '<|END_TEXT|>' }}{{ '<|END_OF_TURN_TOKEN|>' }}{%- endfor -%}{%- if add_generation_prompt -%}{{ '<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>' }}{%- if not enable_thinking -%}{{ '<|START_THINKING|><|END_THINKING|><|START_TEXT|>' }}{%- endif -%}{%- endif -%}
    """

    // MARK: - Tool call parser templates

    /// vLLM's tool_chat_template_qwen3coder.jinja — teaches the model the exact XML tool call format.
    /// Source: https://github.com/vllm-project/vllm/blob/main/examples/tool_chat_template_qwen3coder.jinja
    static let qwen3XMLTemplate = """
    {%- macro sorted_json(obj) -%}
        {%- if obj is mapping -%}
            {%- set ns = namespace(first=true) -%}
            {{- "{" -}}
            {%- for k, v in obj|dictsort -%}
                {%- if not ns.first -%},{%- endif -%}
                {%- set ns.first = false -%}
                {{- '"' ~ k ~ '":' -}}
                {{- sorted_json(v) -}}
            {%- endfor -%}
            {{- "}" -}}
        {%- elif obj is sequence and obj is not string -%}
            {{- "[" -}}
            {%- for item in obj -%}
                {%- if not loop.first -%},{%- endif -%}
                {{- sorted_json(item) -}}
            {%- endfor -%}
            {{- "]" -}}
        {%- elif obj is string -%}
            {{- '"' ~ obj ~ '"' -}}
        {%- elif obj is boolean -%}
            {{- "true" if obj else "false" -}}
        {%- elif obj is none -%}
            {{- "null" -}}
        {%- else -%}
            {{- obj -}}
        {%- endif -%}
    {%- endmacro -%}
    {% macro render_extra_keys(json_dict, handled_keys) %}
        {%- if json_dict is mapping %}
            {%- for json_key, _ in json_dict|dictsort if json_key not in handled_keys %}
                {%- if json_dict[json_key] is mapping or (json_dict[json_key] is sequence and json_dict[json_key] is not string) %}
                    {{- '\\n<' ~ json_key ~ '>' }}{{ sorted_json(json_dict[json_key]) }}{{- '</' ~ json_key ~ '>' }}
                {%- else %}
                    {{-'\\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | string) ~ '</' ~ json_key ~ '>' }}
                {%- endif %}
            {%- endfor %}
        {%- endif %}
    {% endmacro %}

    {%- if messages[0]["role"] == "system" %}
        {%- set system_message = messages[0]["content"] %}
        {%- set loop_messages = messages[1:] %}
    {%- else %}
        {%- set loop_messages = messages %}
    {%- endif %}

    {%- if not tools is defined %}
        {%- set tools = [] %}
    {%- endif %}

    {%- if system_message is defined %}
        {{- "<|im_start|>system\\n" + system_message }}
    {%- else %}
        {%- if tools is iterable and tools | length > 0 %}
            {{- "<|im_start|>system\\nYou are Qwen, a helpful AI assistant that can interact with a computer to solve tasks." }}
        {%- endif %}
    {%- endif %}
    {%- if tools is iterable and tools | length > 0 %}
        {{- "\\n\\n# Tools\\n\\nYou have access to the following functions:\\n\\n" }}
        {{- "<tools>" }}
        {%- for tool in tools %}
            {%- if tool.function is defined %}
                {%- set tool = tool.function %}
            {%- endif %}
            {{- "\\n<function>\\n<name>" ~ tool.name ~ "</name>" }}
            {%- if tool.description is defined %}
                {{- '\\n<description>' ~ (tool.description | trim) ~ '</description>' }}
            {%- endif %}
            {{- '\\n<parameters>' }}
            {%- if tool.parameters is defined and tool.parameters is mapping and tool.parameters.properties is defined and tool.parameters.properties is mapping %}
                {%- for param_name, param_fields in tool.parameters.properties|dictsort %}
                    {{- '\\n<parameter>' }}
                    {{- '\\n<name>' ~ param_name ~ '</name>' }}
                    {%- if param_fields.type is defined %}
                        {{- '\\n<type>' ~ (param_fields.type | string) ~ '</type>' }}
                    {%- endif %}
                    {%- if param_fields.description is defined %}
                        {{- '\\n<description>' ~ (param_fields.description | trim) ~ '</description>' }}
                    {%- endif %}
                    {%- set handled_keys = ['name', 'type', 'description'] %}
                    {{- render_extra_keys(param_fields, handled_keys) }}
                    {{- '\\n</parameter>' }}
                {%- endfor %}
            {%- endif %}
            {% set handled_keys = ['type', 'properties'] %}
            {{- render_extra_keys(tool.parameters, handled_keys) }}
            {{- '\\n</parameters>' }}
            {%- set handled_keys = ['type', 'name', 'description', 'parameters'] %}
            {{- render_extra_keys(tool, handled_keys) }}
            {{- '\\n</function>' }}
        {%- endfor %}
        {{- "\\n</tools>" }}
        {{- '\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\nthat can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n<IMPORTANT>\\nReminder:\\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\\n- Required parameters MUST be specified\\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\\n</IMPORTANT>' }}
    {%- endif %}
    {%- if system_message is defined %}
        {{- '<|im_end|>\\n' }}
    {%- else %}
        {%- if tools is iterable and tools | length > 0 %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- endif %}
    {%- for message in loop_messages %}
        {%- if message.role == "assistant" and message.tool_calls is defined and message.tool_calls is iterable and message.tool_calls | length > 0 %}
            {{- '<|im_start|>' + message.role }}
            {%- if message.content is defined and message.content is string and message.content | trim | length > 0 %}
                {{- '\\n' + message.content | trim + '\\n' }}
            {%- endif %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|dictsort %}
                        {{- '<parameter=' + args_name + '>\\n' }}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value }}
                        {{- '\\n</parameter>\\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\\n</tool_call>' }}
            {%- endfor %}
            {{- '<|im_end|>\\n' }}
        {%- elif message.role == "user" or message.role == "system" or message.role == "assistant" %}
            {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
        {%- elif message.role == "tool" %}
            {%- if loop.previtem and loop.previtem.role != "tool" %}
                {{- '<|im_start|>user\\n' }}
            {%- endif %}
            {{- '<tool_response>\\n' }}
            {{- message.content }}
            {{- '\\n</tool_response>\\n' }}
            {%- if not loop.last and loop.nextitem.role != "tool" %}
                {{- '<|im_end|>\\n' }}
            {%- elif loop.last %}
                {{- '<|im_end|>\\n' }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\\n' }}
    {%- endif %}
    """

    /// vLLM's tool_chat_template_hermes.jinja — ChatML format with <tool_call> JSON wrapping.
    /// Source: https://github.com/vllm-project/vllm/blob/main/examples/tool_chat_template_hermes.jinja
    static let hermesTemplate = """
    {%- macro json_to_python_type(json_spec) %}
        {%- set basic_type_map = {
        "string": "str",
        "number": "float",
        "integer": "int",
        "boolean": "bool"
    } %}
        {%- if basic_type_map[json_spec.type] is defined %}
            {{- basic_type_map[json_spec.type] }}
        {%- elif json_spec.type == "array" %}
            {{- "list[" +  json_to_python_type(json_spec|items) + "]" }}
        {%- elif json_spec.type == "object" %}
            {%- if json_spec.additionalProperties is defined %}
                {{- "dict[str, " + json_to_python_type(json_spec.additionalProperties) + ']' }}
            {%- else %}
                {{- "dict" }}
            {%- endif %}
        {%- elif json_spec.type is iterable %}
            {{- "Union[" }}
            {%- for t in json_spec.type %}
                {{- json_to_python_type({"type": t}) }}
                {%- if not loop.last %}
                    {{- "," }}
                {%- endif %}
            {%- endfor %}
            {{- "]" }}
        {%- else %}
            {{- "Any" }}
        {%- endif %}
    {%- endmacro %}

    {{- bos_token }}
    {{- "<|im_start|>system\\nYou are a function calling AI model. You are provided with function signatures within <tools></tools> XML tags. You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug into functions. Here are the available tools: <tools> " }}
    {%- if tools is iterable and tools | length > 0 %}
        {%- for tool in tools %}
            {%- if tool.function is defined %}
                {%- set tool = tool.function %}
            {%- endif %}
            {{- '{"type": "function", "function": ' }}
            {{- '{"name": "' + tool.name + '", ' }}
            {{- '"description": "' + tool.name + '(' }}
            {%- for param_name, param_fields in tool.parameters.properties|dictsort %}
                {{- param_name + ": " + json_to_python_type(param_fields) }}
                {%- if not loop.last %}
                    {{- ", " }}
                {%- endif %}
            {%- endfor %}
            {{- ")" }}
            {%- if tool.return is defined %}
                {{- " -> " + json_to_python_type(tool.return) }}
            {%- endif %}
            {{- " - " + tool.description + "\\n\\n" }}
            {%- for param_name, param_fields in tool.parameters.properties|dictsort %}
                {%- if loop.first %}
                    {{- "    Args:\\n" }}
                {%- endif %}
                {{- "        " + param_name + "(" + json_to_python_type(param_fields) + "): " + param_fields.description|trim }}
            {%- endfor %}
            {%- if tool.return is defined and tool.return.description is defined %}
                {{- "\\n    Returns:\\n        " + tool.return.description }}
            {%- endif %}
            {{- '"' }}
            {{- ', "parameters": ' }}
            {%- if tool.parameters.properties | length == 0 %}
                {{- "{}" }}
            {%- else %}
                {{- tool.parameters|tojson }}
            {%- endif %}
            {{- "}" }}
            {%- if not loop.last %}
                {{- "\\n" }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
    {{- " </tools>" }}
    {{- 'Use the following pydantic model json schema for each tool call you will make: {"properties": {"name": {"title": "Name", "type": "string"}, "arguments": {"title": "Arguments", "type": "object"}}, "required": ["name", "arguments"], "title": "FunctionCall", "type": "object"}\\n' }}
    {{- "For each function call return a json object with function name and arguments within <tool_call></tool_call> XML tags as follows:\\n" }}
    {{- "<tool_call>\\n" }}
    {{- '{"name": <function-name>, "arguments": <args-dict>}\\n' }}
    {{- '</tool_call><|im_end|>' }}
    {%- for message in messages %}
        {%- if message.role == "user" or message.role == "system" or (message.role == "assistant" and message.tool_calls is not defined) %}
            {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
        {%- elif message.role == "assistant" and message.tool_calls is defined %}
            {{- '<|im_start|>' + message.role }}
            {%- for tool_call in message.tool_calls %}
                {{- '\\n<tool_call>\\n' }}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '{' }}
                {{- '"name": "' }}
                {{- tool_call.name }}
                {{- '"' }}
                {%- if tool_call.arguments is defined %}
                    {{- ', ' }}
                    {{- '"arguments": ' }}
                    {{- tool_call.arguments|tojson }}
                {%- endif %}
                {{- '}' }}
                {{- '\\n</tool_call>' }}
            {%- endfor %}
            {{- '<|im_end|>\\n' }}
        {%- elif message.role == "tool" %}
            {%- if loop.previtem and loop.previtem.role != "tool" %}
                {{- '<|im_start|>tool\\n' }}
            {%- endif %}
            {{- '<tool_response>\\n' }}
            {{- message.content }}
            {%- if not loop.last %}
                {{- '\\n</tool_response>\\n' }}
            {%- else %}
                {{- '\\n</tool_response>' }}
            {%- endif %}
            {%- if not loop.last and loop.nextitem.role != "tool" %}
                {{- '<|im_end|>' }}
            {%- elif loop.last %}
                {{- '<|im_end|>' }}
            {%- endif %}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\\n' }}
    {%- endif %}
    """

    /// Adapted from vLLM's tool_chat_template_llama3.1_json.jinja — Llama 3.1/3.3 format.
    /// Modifications: wraps tool calls in <tool_call>/<\/tool_call> for streaming detection,
    /// uses "arguments" key, removes raise_exception, hardcodes date fallback.
    /// Source: https://github.com/vllm-project/vllm/blob/main/examples/tool_chat_template_llama3.1_json.jinja
    static let llama3JSONTemplate = """
    {{- bos_token }}
    {%- if custom_tools is defined %}
        {%- set tools = custom_tools %}
    {%- endif %}
    {%- if not tools_in_user_message is defined %}
        {%- set tools_in_user_message = true %}
    {%- endif %}
    {%- if not date_string is defined %}
        {%- set date_string = "23 Feb 2026" %}
    {%- endif %}
    {%- if not tools is defined %}
        {%- set tools = none %}
    {%- endif %}

    {%- if messages[0]['role'] == 'system' %}
        {%- if messages[0]['content'] is string %}
            {%- set system_message = messages[0]['content']|trim %}
        {%- else %}
            {%- set system_message = messages[0]['content'][0]['text']|trim %}
        {%- endif %}
        {%- set messages = messages[1:] %}
    {%- else %}
        {%- if tools is not none %}
            {%- set system_message = "You are a helpful assistant with tool calling capabilities. Only reply with a tool call if the function exists in the library provided by the user. If it doesn't exist, just reply directly in natural language. When you receive a tool call response, use the output to format an answer to the original user question." %}
        {%- else %}
            {%- set system_message = "" %}
        {%- endif %}
    {%- endif %}

    {{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}
    {%- if tools is not none %}
        {{- "Environment: ipython\\n" }}
    {%- endif %}
    {{- "Cutting Knowledge Date: December 2023\\n" }}
    {{- "Today Date: " + date_string + "\\n\\n" }}
    {%- if tools is not none and not tools_in_user_message %}
        {{- "You have access to the following functions. To call a function, please respond with JSON for a function call " }}
        {{- 'wrapped in <tool_call></tool_call> tags with the keys "name" and "arguments".\\n\\n' }}
        {%- for t in tools %}
            {{- t | tojson(indent=4) }}
            {{- "\\n\\n" }}
        {%- endfor %}
    {%- endif %}
    {{- system_message }}
    {{- "<|eot_id|>" }}

    {%- if tools_in_user_message and not tools is none %}
        {%- if messages | length != 0 %}
            {%- if messages[0]['content'] is string %}
                {%- set first_user_message = messages[0]['content']|trim %}
            {%- else %}
                {%- set first_user_message = messages[0]['content'] | selectattr('type', 'equalto', 'text') | map(attribute='text') | map('trim') | join('\\n') %}
            {%- endif %}
            {%- set messages = messages[1:] %}
        {%- else %}
            {%- set first_user_message = "" %}
        {%- endif %}
        {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}
        {{- "Given the following functions, please respond with a JSON for a function call " }}
        {{- 'wrapped in <tool_call></tool_call> tags with the keys "name" and "arguments".\\n\\n' }}
        {%- for t in tools %}
            {{- t | tojson(indent=4) }}
            {{- "\\n\\n" }}
        {%- endfor %}
        {{- first_user_message + "<|eot_id|>"}}
    {%- endif %}

    {%- for message in messages %}
        {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
            {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' }}
            {%- if message['content'] is string %}
                {{- message['content'] | trim}}
            {%- else %}
                {%- for content in message['content'] %}
                    {%- if content['type'] == 'text' %}
                        {{- content['text'] | trim }}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
            {{- '<|eot_id|>' }}
        {%- elif 'tool_calls' in message %}
            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}
            {%- for history_call in message.tool_calls %}
            {%- set tool_call = history_call.function %}
            {%- if not loop.first %}{{- '\\n' }}{%- endif %}
            {{- '<tool_call>\\n' }}
            {{- '{"name": "' + tool_call.name + '", ' }}
            {{- '"arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\\n' }}
            {{- '</tool_call>' }}
            {%- endfor %}
            {{- "<|eot_id|>" }}
        {%- elif message.role == "tool" or message.role == "ipython" %}
            {{- "<|start_header_id|>ipython<|end_header_id|>\\n\\n" }}
            {%- if message.content is string %}
                {{- message.content }}
            {%- else %}
                {%- for content in message['content'] %}
                    {%- if content['type'] == 'text' %}
                        {{- content['text'] }}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
            {{- "<|eot_id|>" }}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}
    {%- endif %}
    """

    static func promptSuffixOpensThink(
        _ decodedSuffix: String,
        startTag: String,
        endTag: String?
    ) -> Bool {
        guard let startRange = decodedSuffix.range(of: startTag, options: .backwards) else {
            return false
        }
        guard let endTag,
              let endRange = decodedSuffix.range(of: endTag, options: .backwards)
        else {
            return true
        }
        return startRange.lowerBound > endRange.lowerBound
    }

    /// Adapted from vLLM's tool_chat_template_mistral.jinja — Mistral v7 format.
    /// Modifications: wraps tool calls in <tool_call>/<\/tool_call> instead of [TOOL_CALLS],
    /// removes raise_exception calls, simplified tool_call_id handling.
    /// Source: https://github.com/vllm-project/vllm/blob/main/examples/tool_chat_template_mistral.jinja
    static let mistralTemplate = """
    {%- if messages[0]["role"] == "system" %}
        {%- set system_message = messages[0]["content"] %}
        {%- set loop_messages = messages[1:] %}
    {%- else %}
        {%- set loop_messages = messages %}
    {%- endif %}
    {%- if not tools is defined %}
        {%- set tools = none %}
    {%- endif %}
    {%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}

    {{- bos_token }}
    {%- for message in loop_messages %}
        {%- if message["role"] == "user" %}
            {%- if tools is not none and (message == user_messages[-1]) %}
                {{- "[AVAILABLE_TOOLS] [" }}
                {%- for tool in tools %}
                    {%- set tool = tool.function %}
                    {{- '{"type": "function", "function": {' }}
                    {%- for key, val in tool.items() if key != "return" %}
                        {%- if val is string %}
                            {{- '"' + key + '": "' + val + '"' }}
                        {%- else %}
                            {{- '"' + key + '": ' + val|tojson }}
                        {%- endif %}
                        {%- if not loop.last %}
                            {{- ", " }}
                        {%- endif %}
                    {%- endfor %}
                    {{- "}}" }}
                    {%- if not loop.last %}
                        {{- ", " }}
                    {%- else %}
                        {{- "]" }}
                    {%- endif %}
                {%- endfor %}
                {{- "[/AVAILABLE_TOOLS]" }}
            {%- endif %}
            {%- if loop.last and system_message is defined %}
                {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}
            {%- else %}
                {{- "[INST] " + message["content"] + "[/INST]" }}
            {%- endif %}
        {%- elif message["role"] == "tool_calls" or message.tool_calls is defined %}
            {%- if message.tool_calls is defined %}
                {%- set tool_calls = message.tool_calls %}
            {%- else %}
                {%- set tool_calls = message.content %}
            {%- endif %}
            {%- for tool_call in tool_calls %}
                {{- "\\n<tool_call>\\n" }}
                {%- if tool_call.function is defined %}
                    {{- tool_call.function|tojson }}
                {%- else %}
                    {{- tool_call|tojson }}
                {%- endif %}
                {{- "\\n</tool_call>" }}
            {%- endfor %}
            {{- eos_token }}
        {%- elif message["role"] == "assistant" %}
            {{- " " + message["content"] + eos_token }}
        {%- elif message["role"] == "tool_results" or message["role"] == "tool" %}
            {%- if message.content is defined and message.content.content is defined %}
                {%- set content = message.content.content %}
            {%- else %}
                {%- set content = message.content %}
            {%- endif %}
            {{- '[TOOL_RESULTS] {"content": ' + content|string + '}[/TOOL_RESULTS]' }}
        {%- endif %}
    {%- endfor %}
    """

}

extension MLXModelService: AFMMLXServingConfigurationProviding {
    public var servingConfiguration: AFMMLXServingConfiguration {
        AFMMLXServingConfiguration(
            toolCallParser: toolCallParser,
            supportsStrictToolGrammar: supportsStrictToolGrammar,
            thinkStartTag: thinkStartTag,
            thinkEndTag: thinkEndTag,
            harmonyChannels: harmonyChannels,
            responseChannelFormat: responseChannelFormat,
            structuralStripTags: structuralStripTags,
            fixToolArguments: fixToolArgs,
            grammarConstraintsEnabled: enableGrammarConstraints
        )
    }
}
