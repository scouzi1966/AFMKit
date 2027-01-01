import Foundation
import AFMOpenAICompat
import MLX
@preconcurrency import MLXLLM
// See MLXModelService.swift for rationale: MLXLMCommon value types predate Swift 6
// concurrency; downgrade their Sendable diagnostics to warnings.
@preconcurrency import MLXLMCommon
@preconcurrency import MLXVLM
import Tokenizers
import os

private let _batchTsFormatter: DateFormatter = {
    let f = DateFormatter()
    f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
    f.locale = Locale(identifier: "en_US_POSIX")
    return f
}()

private func batchTs() -> String { _batchTsFormatter.string(from: Date()) }

private protocol FixedDecodeCohortModel {
    var requiresFixedDecodeCohorts: Bool { get }
}

extension Gemma4Model: FixedDecodeCohortModel {
    var requiresFixedDecodeCohorts: Bool { true }
}

extension Gemma4VLM: FixedDecodeCohortModel {
    var requiresFixedDecodeCohorts: Bool { true }
}

extension Qwen4ExpModel: FixedDecodeCohortModel {
    var requiresFixedDecodeCohorts: Bool { true }
}

extension Qwen4ExpVL: FixedDecodeCohortModel {
    var requiresFixedDecodeCohorts: Bool { true }
}

/// Manages concurrent generation with dynamic slot allocation and request queuing.
///
/// **Phase 2: Dense Batched Decoding**
///
/// All GPU operations run in a **single serial loop**. During decode, multiple
/// sequences are packed into a single `model([B, 1])` call that returns
/// `[B, 1, vocabSize]` logits. Per-sequence sampling, detokenization, and
/// stream dispatch happen after each batched step.
///
/// Prefill runs individually per sequence (B=1), then the per-layer KV caches
/// are merged into `BatchKVCacheSimple` for batched decode. Dynamic slot
/// add/remove uses `extend()` and `filter()` on the batch cache.
actor BatchScheduler {
    static let maximumConsecutiveSuppressedEndOfSequenceTokens = 64

    enum TokenDisposition: Equatable {
        case length
        case stop
        case suppress
        case emit
    }

    static func tokenDisposition(
        tokenCount: Int,
        maxTokens: Int?,
        tokenID: Int,
        unknownTokenID: Int?,
        ignoreEndOfSequence: Bool,
        eosTokenIDs: Set<Int>,
        consecutiveSuppressedEndOfSequenceTokens: Int
    ) -> TokenDisposition {
        if let maxTokens, tokenCount >= maxTokens { return .length }
        if unknownTokenID == tokenID { return .stop }
        guard eosTokenIDs.contains(tokenID) else { return .emit }
        guard ignoreEndOfSequence else { return .stop }
        return consecutiveSuppressedEndOfSequenceTokens + 1
            >= maximumConsecutiveSuppressedEndOfSequenceTokens ? .stop : .suppress
    }

    static func shouldCaptureReplayBoundary(
        prefixCacheEnabled: Bool,
        hasRecurrentLayers: Bool,
        isMultimodal: Bool,
        inputTokenCount: Int
    ) -> Bool {
        prefixCacheEnabled
            && hasRecurrentLayers
            && !isMultimodal
            && inputTokenCount > 0
    }

    static func pairedHostTokenIDs(
        for modelInputTokens: MLXArray,
        modelConsumesHostTokenIDs: Bool
    ) -> [Int]? {
        modelConsumesHostTokenIDs
            ? modelInputTokens.reshaped(-1).asArray(Int.self)
            : nil
    }

    struct ConstraintRuntimeConfiguration: @unchecked Sendable {
        let mode: String
        let matcherHandle: GrammarMatcherHandle?
    }

    struct ToolCallRuntimeConfiguration: @unchecked Sendable {
        let startTag: String
        let endTag: String
        let parser: String?
        let tools: [RequestTool]?
        let repairToolArguments: Bool
    }

    /// Default maximum concurrent generations.
    static let defaultMaxConcurrent = 8
    /// Small admission window for concurrent bursts. Without this, the first
    /// request can start a one-slot prefill/decode before peer requests created
    /// by the same client batch reach the queue, which looks like serial TTFT.
    static let defaultAdmissionWindowNanoseconds: UInt64 = 8_000_000
    /// Maximum time an empty fixed-cohort scheduler may spend collecting one
    /// burst. Additional quiet windows are used only when new requests arrived
    /// during the previous window, so a singleton still pays exactly one 8 ms
    /// wait while larger HTTP bursts are not split by connection/parser jitter.
    static let maximumAdmissionWindowMultiplier: UInt64 = 4

    let maxConcurrent: Int
    private let model: any LanguageModel
    /// Tokenizer — nonisolated so concurrent requests can access without actor hop.
    nonisolated let tokenizer: Tokenizer
    private let processor: any UserInputProcessor
    private let configuration: ModelConfiguration
    private let cacheProfilePath: String?
    private let admissionWindowNanoseconds: UInt64
    private let glmMTPGenerator: GLM5NextMTPGenerator?
    private let qwenMTPGenerator: Qwen4ExpMTPGenerator?
    private let qwenMTPReplayCache: ExactPromptReplayCache<Qwen4ExpMTPPromptState>?
    private let qwenMTPReplayBackoffTokens: Int
    private let qwenMTPReplayBackoffOnMiss: Bool
    private let qwenARReplayBackoffTokens: Int
    private let qwenARReplayCoarseAnchor: Bool
    private let qwenARReplayInlineAnchor: Bool
    private static let maximumQwenMTPReplayBackoffTokens = 256
    /// Bounded independent graph submission, not cross-request verification.
    /// One preserves the existing submit/wait order and is the default.
    private let qwenMTPSubmissionWindow: Int
    private var qwenMTPPreparedCycles = 0
    private let qwenMTPSharedVerification: Bool
    private let qwenMTPIndependentAttention: Bool
    /// Experimental phase alignment for continuous MTP arrivals. Off by default.
    private let qwenMTPPhaseAlignment: Bool
    private var qwenMTPHeldTokenTicks = 0
    /// Experimental decoded-token service between pairs of MTP admissions.
    private let qwenMTPAdmissionInterleave: Bool
    private var qwenMTPAdmissionInterleavedTicks = 0
    private let qwenMTPSharedVocabulary: Bool
    private let qwenMTPSharedHead: Bool
    /// Delay mapped PLE's draft-ID host read until its existing private-leaf
    /// fill barrier. This is experimental and affects shared verification only.
    private let qwenMTPSharedDeferredPLEIDs: Bool
    private let qwenMTPAdaptiveDepth: Bool
    private var qwenMTPCohortDepth: CohortSpeculationController?
    private let qwenMTPPersistentState: SpeculativeRowStateCache?
    private var qwenMTPSharedDraftRows = 0
    private var qwenMTPSharedRepairRows = 0
    private var qwenMTPDepthCycles: [Int: Int] = [:]
    private var qwenMTPSharedVerificationBatches = 0
    private var qwenMTPSharedVerificationRows = 0
    nonisolated let ownsQwenMTPSessions: Bool
    private let glmMTPPromptReplayCache: GLM5NextMTPPromptReplayCache?
    private let glmMTPReplayModelID: String
    /// Some models change attention behavior when a later, shorter sequence is
    /// left-padded into an active batch. Keep their decode cohorts fixed so
    /// staggered arrivals retain the same path as serial generation.
    private let requiresFixedDecodeCohorts: Bool
    private let collectQwen4TextBurst: Bool
    private let interleaveQwenDecodeRows: Bool
    private let earlyBurst = ProcessInfo.processInfo.environment["AFM_QWEN4_EARLY_BURST"] == "1"
    private let trimBurst = ProcessInfo.processInfo.environment["AFM_QWEN4_TRIM_AFTER_BURST"] == "1"
    private let fairBurst = ProcessInfo.processInfo.environment["AFM_QWEN4_FAIR_BURST"] == "1"
    /// Experimental text-only Qwen adapter; no other architecture or default
    /// execution path changes until its state contract is qualified.
    private let enablesUniformDecodeGroups: Bool
    private let enablesContinuousIndependentAdmission: Bool
    private let enablesContinuousVLMTextAdmission: Bool
    private let enablesPrefillInterleave: Bool
    private let enablesRequestOwnedDecodeBatch: Bool
    private let retainedRequestBatch: RetainedRequestBatchOwner?
    private var requestOwnedBatchRowsSeen: Set<Int> = []
    private let continuousPrefillTokenBudget: Int
    private let continuousYieldInterval: Int
    private var uniformDecodeGroups: [UniformDecodeGroup] = []
    private var groupedSlotIDs: Set<UUID> = []
    private var needsUniformDecodeGrouping = false
    private var uniformGroupForwardCalls = 0
    private var uniformGroupSlotSteps = 0

    /// EOS token IDs built once at init.
    private let eosTokenIds: Set<Int>

    /// Shared prefix cache for all slots (safe: all access is serialized inside this actor).
    private let radixCache: RadixTreeCache?

    // MARK: - Slot State

    /// Request-owned speculative state uses the same token dispatcher as AR.
    /// Sessions are advanced only by this actor, never by concurrent GPU tasks.
    private enum SpeculativeSession {
        case glm(GLM5NextMTPSession)
        case qwen(Qwen4ExpMTPSession)

        func nextToken() -> Int? {
            switch self {
            case .glm(let session): session.nextToken()
            case .qwen(let session): session.nextToken()
            }
        }

        var periodicCaches: [KVCache] {
            switch self {
            case .glm(let session): session.targetCache
            // Qwen materializes its bounded verification/repair work internally.
            // Do not expose or publish incomplete target-only radix snapshots.
            case .qwen: []
            }
        }

        var label: String {
            switch self {
            case .glm: "GLM"
            case .qwen: "Qwen"
            }
        }
    }

    /// Per-request state for batched generation.
    /// Each slot holds its own sampler/processor (since each request can have
    /// different temperature, top_p, penalties etc.).
    private class SlotState {
        let id: UUID
        let requestId: String
        let continuation: AsyncThrowingStream<StreamChunk, Error>.Continuation
        let promptTokenCount: Int
        /// Wall-clock instant the request was accepted by `submit()` —
        /// drives e2e latency, queue time, and TTFT in `/metrics`.
        let queuedAt: Date
        /// Set to the moment prefill begins (prefillStart), so elapsed includes prefill + decode.
        let startTime: Date
        let prefillTime: TimeInterval
        var tokenCount = 0
        var firstTokenTime: TimeInterval = 0
        /// Wall-clock instant the first generated token was yielded to the
        /// continuation, or nil if the request finished before producing any.
        var firstTokenAt: Date?
        let inputTokens: [Int]
        let cachedTokens: Int
        /// Token boundary represented by the persisted prefix snapshot. DeepSeek
        /// stores prompt-minus-one so replay can restore recurrent state and
        /// evaluate the final prompt token to recover the next-token logits.
        let prefixCacheTokens: [Int]
        /// Snapshotted per-layer KV state from prefill (for prefix cache save).
        /// Stored as arrays rather than live KVCache references to avoid mutation
        /// by the decode loop (batchCaches shares objects in .unbatched mode).
        // Decode ownership moves to a persistent group after admission. The
        // immutable prefillStates below remain available for radix insertion.
        var prefillCaches: [KVCache]
        let prefillStates: [[MLXArray]]
        let prefillMetaStates: [[String]]
        var modelState: LMOutput.State?
        var permitsUniformDecodeGroup = false

        // Per-sequence decode state
        var lastTokenId: Int
        /// The sampled token as an MLXArray — used directly as model input on the
        /// next decode step (avoids Int→MLXArray roundtrip and enables overlap).
        /// Set from the evaluated first token during prefill, then from the lazy
        /// sampled token after each decode step.
        var lastTokenArray: MLXArray
        let sampler: LogitSampler
        var processor: LogitProcessor?
        var detokenizer: NaiveStreamingDetokenizer
        let maxTokens: Int?
        let ignoreEndOfSequence: Bool
        var consecutiveSuppressedEndOfSequenceTokens = 0
        let toolRuntime: ToolCallStreamingRuntime?
        let constraintRuntime: ConstraintRuntimeConfiguration?

        /// Lazy token array from the previous decode step (for deferred dispatch).
        /// Set after asyncEval; materialized via .item() after the NEXT model call.
        var pendingTokenArray: MLXArray? = nil
        /// Per-slot logprob configuration
        let computeLogprobs: Bool
        let topLogprobsCount: Int
        let temperatureForLogprobs: Float
        let activeStops: [String]
        let maxStopLength: Int
        let thinkStartTag: String?
        let thinkEndTag: String?
        var stopBuffer = ""
        var reasoningBuffer = ""
        var insideThink = false
        var visibleBoundary = MLXReasoningVisibleBoundary()
        var jsonStopFilter: MLXJSONStopFilter?
        var stoppedBySequence = false
        let speculativeSession: SpeculativeSession?

        init(
            id: UUID,
            requestId: String = "",
            continuation: AsyncThrowingStream<StreamChunk, Error>.Continuation,
            promptTokenCount: Int,
            queuedAt: Date,
            startTime: Date,
            prefillTime: TimeInterval,
            inputTokens: [Int],
            cachedTokens: Int,
            prefillCaches: [KVCache],
            prefixCacheTokens: [Int]? = nil,
            prefixCacheStates: [[MLXArray]]? = nil,
            prefixCacheMetaStates: [[String]]? = nil,
            modelState: LMOutput.State? = nil,
            lastTokenId: Int,
            lastTokenArray: MLXArray,
            sampler: LogitSampler,
            processor: LogitProcessor?,
            detokenizer: NaiveStreamingDetokenizer,
            maxTokens: Int?,
            ignoreEndOfSequence: Bool,
            toolRuntime: ToolCallStreamingRuntime?,
            constraintRuntime: ConstraintRuntimeConfiguration?,
            activeStops: [String],
            thinkStartTag: String?,
            thinkEndTag: String?,
            templateOpenedThink: Bool = false,
            jsonStopFilter: MLXJSONStopFilter? = nil,
            computeLogprobs: Bool = false,
            topLogprobsCount: Int = 0,
            temperatureForLogprobs: Float = 1.0,
            speculativeSession: SpeculativeSession? = nil
        ) {
            self.id = id
            self.requestId = requestId
            self.continuation = continuation
            self.promptTokenCount = promptTokenCount
            self.queuedAt = queuedAt
            self.prefillTime = prefillTime
            self.startTime = startTime
            self.inputTokens = inputTokens
            self.cachedTokens = cachedTokens
            self.prefillCaches = prefillCaches
            self.prefixCacheTokens = prefixCacheTokens ?? inputTokens
            (self.prefillStates, self.prefillMetaStates) = BatchScheduler.radixSnapshot(
                caches: prefillCaches, tokens: self.prefixCacheTokens,
                states: prefixCacheStates, metadata: prefixCacheMetaStates)
            self.modelState = modelState
            self.lastTokenId = lastTokenId
            self.lastTokenArray = lastTokenArray
            self.sampler = sampler
            self.processor = processor
            self.detokenizer = detokenizer
            self.maxTokens = maxTokens
            self.ignoreEndOfSequence = ignoreEndOfSequence
            self.toolRuntime = toolRuntime
            self.constraintRuntime = constraintRuntime
            self.activeStops = activeStops
            self.maxStopLength = activeStops.map(\.count).max() ?? 0
            self.thinkStartTag = thinkStartTag
            self.thinkEndTag = thinkEndTag
            self.insideThink = templateOpenedThink
            self.jsonStopFilter = jsonStopFilter
            self.computeLogprobs = computeLogprobs
            self.topLogprobsCount = topLogprobsCount
            self.temperatureForLogprobs = temperatureForLogprobs
            self.speculativeSession = speculativeSession
        }
    }

    /// Active slots in the batched decode loop.
    private var slots: [SlotState] = []

    /// Per-layer dense batch caches. Empty for native-cache cohorts, whose
    /// request-owned concrete caches remain on each SlotState.
    private var batchCaches: [KVCache] = []

    /// Model output state (e.g. cross-attention states for VLMs).
    /// For most LLMs (including Qwen3.5-MoE), this is nil — recurrent
    /// state lives inside the KV cache, not in LMOutput.State.
    private var batchState: LMOutput.State? = nil

    /// Total tokens generated across all slots (for periodic cache clearing).
    private var totalTokensGenerated = 0
    private var independentDecodeSteps = 0
    // Host-only diagnostic; leave both clock reads and storage off in clean runs.
    private var executionProfile: BatchExecutionProfile? =
        ProcessInfo.processInfo.environment["AFM_PERF"] == "1" ? BatchExecutionProfile() : nil

    nonisolated static func supportsPrefillInterleave(
        modelType: any LanguageModel.Type, continuousGroups: Bool,
        ownsMTP: Bool, enabled: Bool, permitsVLMTextAdmission: Bool = false
    ) -> Bool {
        enabled && continuousGroups && !ownsMTP
            && (modelType == Qwen4ExpModel.self
                || (modelType == Qwen4ExpVL.self && permitsVLMTextAdmission))
    }

    /// Hybrid recurrent state cannot be trimmed to an arbitrary token offset.
    /// Capture it one token before the prompt boundary, then replay that token
    /// after restore to recover the same next-token logits.
    nonisolated static func requiresReplayBoundarySnapshot(_ cache: [KVCache]) -> Bool {
        MLXPrefixReplayPolicy.requiresExactBoundaryRestore(cache)
    }

    /// Whether a per-request cache can be promoted into the scheduler's dense
    /// batch cache representation. Hybrid caches carry model-specific state and
    /// must provide their own batch implementation before entering this path.
    nonisolated static func supportsDenseBatchMerge(_ cache: KVCache) -> Bool {
        cache is UniformBatchKVCache
            || cache is KVCacheSimple
            || isPlainBatchableArraysCache(cache)
            || cache is CacheList
            || cache is DeepseekV4Cache
            || (cache as? RotatingKVCache)?.isBatchable == true
    }

    /// A bare `ArraysCache` and its established `MambaCache` specialization
    /// have the scheduler's simple axis-0 batch semantics. An arbitrary
    /// subclass may carry private host state or model-specific invariants and
    /// must opt in through `UniformBatchKVCache` instead of being coerced into
    /// a `MambaCache` solely because of inheritance.
    nonisolated static func isPlainBatchableArraysCache(_ cache: KVCache) -> Bool {
        cache is MambaCache || type(of: cache) == ArraysCache.self
    }

    /// Uniform recurrent caches can share a dense decode graph only when every
    /// request begins at the same logical offset. Prompt length is the offset
    /// proxy for cold text-only admissions; multimodal positions remain on the
    /// request-owned path until the model supplies an explicit merge contract.
    nonisolated static func requiresIndependentUniformCacheCohort(
        promptTokenCounts: [Int],
        hasMultimodalInput: Bool
    ) -> Bool {
        hasMultimodalInput || Set(promptTokenCounts).count > 1
    }

    nonisolated static func requiresFixedDecodeCohorts(
        for modelType: Any.Type,
        continuousUniformGroups: Bool = false
    ) -> Bool {
        // Only the text Qwen adapter has persistent independent group ownership.
        // Other fixed-cohort models must retain their existing admission guard.
        modelType is any FixedDecodeCohortModel.Type
            && !(continuousUniformGroups && modelType == Qwen4ExpModel.self)
    }

    nonisolated static func continuousAdmissionLimit(
        maxConcurrent: Int, activeCount: Int, enabled: Bool,
        tokenBudget: Int = 1
    ) -> Int {
        guard enabled, activeCount > 0 else { return maxConcurrent }
        let capacity = max(0, maxConcurrent - activeCount)
        return tokenBudget > 1 ? capacity : min(1, capacity)
    }

    /// Preserve FIFO order and admit at least the head request for progress.
    /// This bounds estimated new-token work across prompts, not individual
    /// forward chunks. One oversized head prompt can still exceed the budget.
    nonisolated static func continuousAdmissionPrefixCount(
        estimatedTokenCounts: [Int], tokenBudget: Int
    ) -> Int {
        var remaining = max(1, tokenBudget)
        for (index, count) in estimatedTokenCounts.enumerated() {
            let cost = max(1, count)
            if cost > remaining { return max(1, index) }
            remaining -= cost
        }
        return estimatedTokenCounts.count
    }

    /// Only a nonempty save key can be consumed by finishSlot. Even a lazy
    /// contiguous slice would otherwise keep the old prompt banks alive when
    /// the first decode token updates the active request's cache.
    nonisolated static func radixSnapshot(
        caches: [KVCache], tokens: [Int], states: [[MLXArray]]?, metadata: [[String]]?
    ) -> ([[MLXArray]], [[String]]) {
        guard !tokens.isEmpty else { return ([], []) }
        let arrays = states ?? caches.map { cache in
            cache.state.map { MLX.contiguous($0) }
        }
        return (arrays, metadata ?? caches.map { $0.metaState })
    }

    /// Collect a partial first MTP or opt-in Qwen4 text burst until one quiet window has
    /// passed. Otherwise a 3+1 or 7+1 arrival split can remain out of phase
    /// for the entire speculative decode, preventing shared verification.
    /// Other models retain the existing singleton-only admission wait.
    nonisolated static func shouldCollectInitialBurst(
        requestCount: Int, maxConcurrent: Int, allRequestsUseQwenMTP: Bool,
        admissionWindowNanoseconds: UInt64, collectTextBurst: Bool = false
    ) -> Bool {
        guard requestCount > 0, maxConcurrent > 1, admissionWindowNanoseconds > 0 else {
            return false
        }
        return requestCount == 1
            || ((allRequestsUseQwenMTP || collectTextBurst) && requestCount < maxConcurrent)
    }

    /// Input preparation shares this actor. Shorter yield intervals improve
    /// admission latency but can fragment compatible batches. Preserve the
    /// existing schedule unless a controlled experiment requests otherwise.
    nonisolated static func shouldYieldIndependentDecode(
        stepCount: Int, continuousGroups: Bool, interval: Int = 64
    ) -> Bool {
        stepCount.isMultiple(of: continuousGroups ? min(64, max(1, interval)) : 64)
    }

    /// Hold only rows already at a cycle boundary while peers drain accepted
    /// tokens. A singleton or fully aligned cohort is never delayed.
    nonisolated static func qwenMTPBoundaryHoldIndices(_ ready: [Bool]) -> Set<Int> {
        guard ready.count > 1, ready.contains(true), ready.contains(false) else { return [] }
        return Set(ready.indices.filter { ready[$0] })
    }

    nonisolated static func supportsQwenMTPScheduler(
        modelType: Any.Type, hasGenerator: Bool, enabled: Bool
    ) -> Bool {
        // The VLM factory binds its generator to this same wrapper's text trunk.
        // This permits text-only MTP, not speculative vision or continuous VLM
        // admission: the fixed-cohort and prepared-media guards remain in force.
        enabled && hasGenerator
            && (modelType == Qwen4ExpModel.self || modelType == Qwen4ExpVL.self)
    }

    nonisolated static func canUseQwenMTPSession(requested: Bool, input: LMInput) -> Bool {
        // Defend the actual prepared input as well as the service's UserInput
        // eligibility check. The MTP session consumes token IDs only and must
        // never discard image/video embeddings produced by the processor.
        requested && input.image == nil && input.video == nil
    }

    nonisolated static func supportsQwenDecodeGroups(modelType: Any.Type, enabled: Bool) -> Bool {
        enabled && (modelType == Qwen4ExpModel.self || modelType == Qwen4ExpVL.self)
    }

    nonisolated static func permitsQwenDecodeGroup(
        enabled: Bool, independentCaches: Bool, isMultimodal: Bool, hasModelState: Bool
    ) -> Bool {
        enabled && independentCaches && !isMultimodal && !hasModelState
    }

    /// Copy cache tensors into independent MLX storage before retaining them
    /// beyond the current decode step. Views and already-contiguous arrays may
    /// otherwise alias mutable rotating-cache buffers.
    nonisolated static func snapshotCacheState(_ state: [MLXArray]) -> [MLXArray] {
        MLXReplayPrefill.snapshot(state)
    }

    /// Select bounded exact recurrent-state boundaries across a prefill. These
    /// checkpoints let a later divergent request restore the closest captured
    /// prefix without pretending recurrent state can be trimmed.
    nonisolated static func recurrentCheckpointBoundaries(
        restoredPrefix: Int,
        finalBoundary: Int,
        minimumStride: Int = 256,
        maximumCheckpoints: Int = 8
    ) -> [Int] {
        MLXReplayPrefill.boundaries(
            restoredPrefix: restoredPrefix, finalBoundary: finalBoundary,
            minimumStride: minimumStride, maximumCheckpoints: maximumCheckpoints)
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

    private func restoredMetaState(for cache: KVCache, savedMetaState: [String]?) -> [String]? {
        guard let savedMetaState else { return nil }
        if cache is RotatingKVCache, savedMetaState.count == 5 {
            return savedMetaState
        }
        return savedMetaState
    }

    private func shouldTraceReplayBoundary() -> Bool {
        let env = ProcessInfo.processInfo.environment
        let value = env["AFM_PREFIX_CACHE_TRACE_BOUNDARY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return value == "1" || value == "true" || value == "yes"
    }

    private func logReplayBoundary(inputTokens: [Int], effectivePrefix: Int) {
        guard shouldTraceReplayBoundary() else { return }

        let split = max(0, min(effectivePrefix, inputTokens.count))
        let prefixTail = Array(inputTokens[max(0, split - 8)..<split])
        let suffixHead = Array(inputTokens[split..<min(inputTokens.count, split + 16)])
        let prefixTailDecoded = prefixTail.isEmpty ? "" : tokenizer.decode(tokens: prefixTail)
        let suffixHeadDecoded = suffixHead.isEmpty ? "" : tokenizer.decode(tokens: suffixHead)

        print(
            "[\(batchTs())] [PrefixCache] Boundary: mode=batch | prefix_tokens=\(split) | " +
                "suffix_tokens=\(inputTokens.count - split) | prefix_tail_ids=\(prefixTail) | " +
                "suffix_head_ids=\(suffixHead) | prefix_tail_decoded=\(String(reflecting: prefixTailDecoded)) | " +
                "suffix_head_decoded=\(String(reflecting: suffixHeadDecoded))"
        )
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
        func formatCacheSeconds(_ value: Double?) -> String {
            String(format: "%.6f", value ?? 0)
        }

        print(
            "[\(batchTs())] [CacheProfile] phase=\(phase) | mode=\(mode) | outcome=\(outcome) | " +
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

        let environment = ProcessInfo.processInfo.environment
        guard let path = cacheProfilePath ?? environment["MACAFM_CACHE_PROFILE_PATH"] ?? environment["AFM_CACHE_PROFILE_PATH"] else {
            return
        }

        CacheProfileExporter.append(record: [
            "timestamp": batchTs(),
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
        ], to: path)
    }

    struct PendingRequest: @unchecked Sendable {
        let id: UUID
        let requestId: String
        /// Wall-clock instant the request was accepted by `submit()`. Used to
        /// derive queue time, e2e latency, and TTFT in `/metrics`.
        let queuedAt: Date
        let input: LMInput
        let parameters: GenerateParameters
        let ignoreEndOfSequence: Bool
        let promptTokens: Int
        let toolCallRuntimeConfig: ToolCallRuntimeConfiguration?
        let constraintRuntimeConfig: ConstraintRuntimeConfiguration?
        let stopSequences: [String]
        let thinkStartTag: String?
        let thinkEndTag: String?
        let templateOpenedThink: Bool
        let jsonStopFilter: MLXJSONStopFilter?
        let continuation: AsyncThrowingStream<StreamChunk, Error>.Continuation
        let usesGLMMTP: Bool
        let usesQwenMTP: Bool

        var usesSpeculativeSession: Bool { usesGLMMTP || usesQwenMTP }
    }

    /// Thread-safe request queue — accessed without actor isolation.
    /// submit() pushes here (nonisolated); generationLoop() drains (actor-isolated).
    private let _pendingQueue = OSAllocatedUnfairLock(initialState: [PendingRequest]())

    /// Thread-safe shutdown flag — accessed without actor isolation.
    private let _isShutdown = OSAllocatedUnfairLock(initialState: false)

    /// Thread-safe in-flight counter (pending + active). Incremented in submit(),
    /// decremented in finishSlot() and error paths. Used for capacity checks.
    private let _inFlightCount = OSAllocatedUnfairLock(initialState: 0)

    private let _admissionTelemetry = OSAllocatedUnfairLock<MLXAdmissionTelemetry?>(initialState: nil)

    nonisolated func connectAdmissionTelemetry(_ telemetry: MLXAdmissionTelemetry) {
        _admissionTelemetry.withLock { $0 = telemetry }
    }

    /// Membership transitions only. Never call on an unchanged decode tick,
    /// nor while holding a queue/counter lock. The bridge does not enter the
    /// service lock, so service-held reservations are safe as well.
    nonisolated private func publishAdmission() {
        _admissionTelemetry.withLock { $0 }?.publish()
    }

    /// Cancellation must be observable from the synchronous GPU loop without
    /// waiting for an actor hop. The generation loop intentionally contains no
    /// suspension point while slots are active.
    private let _cancelledSlotIDs = OSAllocatedUnfairLock(initialState: Set<UUID>())

    /// Atomically reserve a slot if under capacity. Returns true if reserved.
    nonisolated func tryReserve() -> Bool {
        let reserved = _inFlightCount.withLock { count in
            if count >= maxConcurrent { return false }
            count += 1
            return true
        }
        if reserved { publishAdmission() }
        return reserved
    }

    /// Exponential backoff constants for slot polling.
    private static let initialPollInterval: UInt64 = 10_000_000   // 10ms
    private static let maxPollInterval: UInt64     = 500_000_000  // 500ms

    /// Wait up to `timeout` seconds for a slot to become available.
    /// Returns true if a slot was reserved, false if timed out, cancelled, or shutdown.
    nonisolated func waitForSlot(timeout: TimeInterval = 30) async -> Bool {
        if Task.isCancelled || _isShutdown.withLock({ $0 }) { return false }
        if tryReserve() { return true }

        let deadline = ContinuousClock.now + .seconds(timeout)
        var delay = Self.initialPollInterval

        while ContinuousClock.now < deadline {
            if Task.isCancelled || _isShutdown.withLock({ $0 }) { return false }
            try? await Task.sleep(nanoseconds: delay)
            if Task.isCancelled || _isShutdown.withLock({ $0 }) { return false }
            if tryReserve() { return true }
            delay = min(delay * 2, Self.maxPollInterval)
        }
        return false
    }

    /// Release a reserved slot (call if request fails before reaching submit).
    nonisolated func releaseReservation() {
        _inFlightCount.withLock { $0 = max($0 - 1, 0) }
        publishAdmission()
    }

    /// Atomically reserve N slots. Returns true if all N were reserved,
    /// false if insufficient capacity (no slots reserved in that case).
    nonisolated func tryReserveMultiple(count: Int) -> Bool {
        let reserved = _inFlightCount.withLock { current in
            if current + count <= maxConcurrent {
                current += count
                return true
            }
            return false
        }
        if reserved { publishAdmission() }
        return reserved
    }

    /// Release N slot reservations at once.
    nonisolated func releaseMultipleReservations(count: Int) {
        _inFlightCount.withLock { current in
            current = max(0, current - count)
        }
        publishAdmission()
    }

    /// Current number of active + pending slots (for teardown decisions).
    nonisolated var activeSlotCount: Int {
        _inFlightCount.withLock { $0 }
    }

    nonisolated var pendingSlotCount: Int {
        _pendingQueue.withLock { $0.count }
    }

    nonisolated var acceptsNewRequests: Bool {
        !_isShutdown.withLock { $0 }
    }

    /// Cancel pending or active scheduler slots. This is nonisolated so an SSE
    /// stream's termination handler can signal the synchronous GPU loop.
    nonisolated func cancelSlots(ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        _cancelledSlotIDs.withLock { $0.formUnion(ids) }

        let removed = _pendingQueue.withLock { queue -> [PendingRequest] in
            var cancelled: [PendingRequest] = []
            queue.removeAll { request in
                guard ids.contains(request.id) else { return false }
                cancelled.append(request)
                return true
            }
            return cancelled
        }
        guard !removed.isEmpty else { return }

        _inFlightCount.withLock { $0 = max(0, $0 - removed.count) }
        publishAdmission()
        for request in removed {
            clearCancellation(request.id)
            request.constraintRuntimeConfig?.matcherHandle?.release()
            request.continuation.finish(throwing: CancellationError())
            StatsAggregator.shared.requestSucceeded(reason: "abort")
            StatsAggregator.shared.requestCompleted()
        }
    }

    nonisolated private func isCancellationRequested(_ id: UUID) -> Bool {
        _cancelledSlotIDs.withLock { $0.contains(id) }
    }

    nonisolated private func clearCancellation(_ id: UUID) {
        _cancelledSlotIDs.withLock { cancelledIDs in
            _ = cancelledIDs.remove(id)
        }
    }

    private var loopTask: Task<Void, Never>?

    /// Tracks concrete type in batchCaches to avoid per-step type checks.
    private enum CacheMode {
        case empty      // batchCaches is []
        case unbatched  // batchCaches contains KVCacheSimple (B=1, zero overhead)
        case batched    // batchCaches contains BatchKVCacheSimple (B≥1)
        case independent // request-owned native caches; graphs submitted as one cohort
    }
    private var cacheMode: CacheMode = .empty

    init(
        model: any LanguageModel,
        tokenizer: Tokenizer,
        processor: any UserInputProcessor,
        configuration: ModelConfiguration,
        maxConcurrent: Int = BatchScheduler.defaultMaxConcurrent,
        enablePrefixCaching: Bool = false,
        cacheProfilePath: String? = nil,
        admissionWindowNanoseconds: UInt64 = BatchScheduler.defaultAdmissionWindowNanoseconds,
        glmMTPGenerator: GLM5NextMTPGenerator? = nil,
        qwenMTPGenerator: Qwen4ExpMTPGenerator? = nil,
        glmMTPPromptReplayCache: GLM5NextMTPPromptReplayCache? = nil,
        serviceModelID: String? = nil
    ) {
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.configuration = configuration
        self.maxConcurrent = maxConcurrent
        self.cacheProfilePath = cacheProfilePath
        self.admissionWindowNanoseconds = admissionWindowNanoseconds
        self.glmMTPGenerator = glmMTPGenerator
        let ownsQwenMTP = Self.supportsQwenMTPScheduler(
            modelType: type(of: model), hasGenerator: qwenMTPGenerator != nil,
            enabled: QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_SCHEDULER"] == "1")
        self.ownsQwenMTPSessions = ownsQwenMTP
        self.qwenMTPGenerator = ownsQwenMTP ? qwenMTPGenerator : nil
        let sharedVerification = ownsQwenMTP
            && QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_SHARED_VERIFY"] == "1"
        self.qwenMTPSharedVerification = sharedVerification
        let independentAttention = sharedVerification
            && QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_INDEPENDENT_ATTENTION"] == "1"
        self.qwenMTPIndependentAttention = independentAttention
        self.qwenMTPSharedVocabulary = sharedVerification
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_SHARED_VOCAB"] == "1"
        self.qwenMTPSharedHead = sharedVerification
            && QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_SHARED_HEAD"] == "1"
        self.qwenMTPSharedDeferredPLEIDs = sharedVerification
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_SHARED_DEFER_PLE_IDS"] == "1"
        let cohortDepth = sharedVerification && qwenMTPGenerator?.verificationPolicy == .batched
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_COHORT_DEPTH"] == "1"
        self.qwenMTPCohortDepth = cohortDepth
            ? CohortSpeculationController(maximumDepth: qwenMTPGenerator!.depth) : nil
        let adaptiveDepth = ownsQwenMTP && !cohortDepth
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_ADAPTIVE_DEPTH"] == "1"
        self.qwenMTPAdaptiveDepth = adaptiveDepth
        let phaseAlignment = independentAttention && !cohortDepth
            && !adaptiveDepth
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_PHASE_ALIGNMENT"] == "1"
        self.qwenMTPPhaseAlignment = phaseAlignment
        self.qwenMTPAdmissionInterleave = phaseAlignment
            && ProcessInfo.processInfo.environment["AFM_QWEN_MTP_ADMISSION_INTERLEAVE"] == "1"
        let stateMiB = min(2048, max(0, Int(ProcessInfo.processInfo.environment[
            "AFM_QWEN_MTP_PERSISTENT_STATE_MIB"] ?? "0") ?? 0))
        self.qwenMTPPersistentState = independentAttention && stateMiB > 0
            ? SpeculativeRowStateCache(maximumBytes: stateMiB * 1024 * 1024,
                remapMembership: ProcessInfo.processInfo.environment["AFM_QWEN_MTP_STATE_REMAP"] == "1") : nil
        self.qwenMTPSubmissionWindow = ownsQwenMTP ? min(independentAttention ? 8 : 4, max(sharedVerification ? 2 : 1,
            Int(QwenMTPExecutionProfile.environment[
                "AFM_QWEN_MTP_SUBMISSION_WINDOW"] ?? "1") ?? 1)) : 1
        let replayMiB = min(4096, max(0,
            Int(QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_REPLAY_MIB"] ?? "0") ?? 0))
        self.qwenMTPReplayCache = ownsQwenMTP && enablePrefixCaching && replayMiB > 0
            ? ExactPromptReplayCache(maximumBytes: replayMiB * 1024 * 1024,
                maximumPromptTokens: Self.qwenMTPReplayPromptTokenLimit(
                    ProcessInfo.processInfo.environment["AFM_QWEN_MTP_REPLAY_MAX_TOKENS"]),
                preserveCoverageAnchor: ProcessInfo.processInfo.environment[
                    "AFM_QWEN_MTP_REPLAY_ANCHOR"] == "1") : nil
        self.qwenMTPReplayBackoffTokens = ownsQwenMTP && enablePrefixCaching && replayMiB > 0
            ? Self.qwenMTPReplayBackoffTokenCount(
                QwenMTPExecutionProfile.environment["AFM_QWEN_MTP_REPLAY_BACKOFF"]) : 0
        self.qwenMTPReplayBackoffOnMiss = QwenMTPExecutionProfile.environment[
            "AFM_QWEN_MTP_REPLAY_BACKOFF_ON_MISS"] == "1"
        self.qwenARReplayBackoffTokens = Self.qwenARReplayBackoffTokenCount(
            modelType: type(of: model), prefixCacheEnabled: enablePrefixCaching,
            ownsMTP: ownsQwenMTP,
            vlmTextReplayEnabled: ProcessInfo.processInfo.environment[
                "AFM_QWEN_BATCH_VLM_TEXT_REPLAY"] == "1",
            value: ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_BACKOFF"])
        self.qwenARReplayCoarseAnchor = Self.qwenARReplayUsesCoarseAnchor(
            backoffTokens: qwenARReplayBackoffTokens, ownsMTP: ownsQwenMTP,
            enabled: ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_COARSE_ANCHOR"] == "1")
        self.qwenARReplayInlineAnchor = qwenARReplayCoarseAnchor
            && ProcessInfo.processInfo.environment["AFM_QWEN_PREFIX_REPLAY_INLINE_ANCHOR"] == "1"
        self.glmMTPPromptReplayCache = glmMTPPromptReplayCache
        self.glmMTPReplayModelID = Self.glmMTPReplayModelID(
            serviceModelID: serviceModelID,
            configurationName: configuration.name)
        let uniformGroups = Self.supportsQwenDecodeGroups(
            modelType: type(of: model),
            enabled: ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_COMPATIBLE_GROUPS"] == "1")
        let continuousGroups = uniformGroups
            && ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_CONTINUOUS_GROUPS"] == "1"
        self.enablesUniformDecodeGroups = uniformGroups
        let requestOwnedBatch = continuousGroups && !ownsQwenMTP
            && ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_MIXED_POSITIONS"] == "1"
        self.enablesRequestOwnedDecodeBatch = requestOwnedBatch
        self.enablesContinuousVLMTextAdmission = Self.supportsContinuousVLMTextAdmission(
            modelType: type(of: model), requestOwnedBatch: requestOwnedBatch,
            ownsMTP: ownsQwenMTP,
            enabled: ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_VLM_TEXT_ADMISSION"] == "1")
        if requestOwnedBatch,
           ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_RETAIN_RECURRENT"] == "1",
           let adapter = model as? any RetainedRequestOwnedDecodeBatchModel {
            self.retainedRequestBatch = RetainedRequestBatchOwner(
                state: adapter.makeRequestOwnedDecodeBatchState())
        } else {
            self.retainedRequestBatch = nil
        }
        self.enablesContinuousIndependentAdmission = continuousGroups || ownsQwenMTP
        self.enablesPrefillInterleave = Self.supportsPrefillInterleave(
            modelType: type(of: model), continuousGroups: continuousGroups,
            ownsMTP: ownsQwenMTP,
            enabled: ProcessInfo.processInfo.environment["AFM_QWEN_BATCH_PREFILL_INTERLEAVE"] == "1",
            permitsVLMTextAdmission: enablesContinuousVLMTextAdmission)
        self.continuousPrefillTokenBudget = min(8192, max(1,
            Int(ProcessInfo.processInfo.environment[
                "AFM_QWEN_BATCH_PREFILL_TOKEN_BUDGET"] ?? "1024") ?? 1024))
        self.continuousYieldInterval = min(64, max(1,
            Int(ProcessInfo.processInfo.environment[
                "AFM_QWEN_BATCH_YIELD_INTERVAL"] ?? "64") ?? 64))
        self.interleaveQwenDecodeRows = !ownsQwenMTP && !uniformGroups
            && ProcessInfo.processInfo.environment["AFM_QWEN4_INTERLEAVED_DECODE"] == "1"
            && (model as? Qwen4ExpModel)?.supportsInterleavedRows == true
        self.collectQwen4TextBurst = !ownsQwenMTP
            && (model as? Qwen4ExpModel)?.supportsQwen4ChunkReplay == true
            && ProcessInfo.processInfo.environment["AFM_QWEN4_BURST"] == "1"
        self.requiresFixedDecodeCohorts = Self.requiresFixedDecodeCohorts(
            for: type(of: model), continuousUniformGroups: continuousGroups || ownsQwenMTP)

        let debug = ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
        self.radixCache = enablePrefixCaching
            ? RadixTreeCache(
                modelID: configuration.name,
                maxEntries: 64,
                debugLogging: debug
            )
            : nil

        var eos = configuration.eosTokenIds
        if let tokenizerEos = tokenizer.eosTokenId {
            eos.insert(tokenizerEos)
        }
        for token in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) {
                eos.insert(id)
            }
        }
        self.eosTokenIds = eos

    }

    /// Publish gauges only after this scheduler wins the service installation
    /// race. Registering from `init` lets a concurrently-created loser replace
    /// the live scheduler's readers immediately before it is shut down.
    nonisolated func activateMetrics() {
        // `num_running` is (inflight - waiting), since _inFlightCount covers
        // both actively decoding and still-pending requests. Both closures
        // read nonisolated state through their existing unfair locks.
        let pending = self._pendingQueue
        let inflight = self._inFlightCount
        StatsAggregator.shared.registerGaugeReaders(
            running: {
                let total = inflight.withLock { $0 }
                let queued = pending.withLock { $0.count }
                return max(0, total - queued)
            },
            waiting: {
                return pending.withLock { $0.count }
            }
        )
    }

    /// Number of requests currently generating.
    var activeCount: Int { slots.count }

    /// Prepare UserInput into LMInput (tokenization + chat template).
    /// Actor-isolated — processor.prepare may not be thread-safe despite Sendable conformance.
    func prepareInput(_ userInput: UserInput) async throws -> LMInput {
        try await processor.prepare(input: userInput)
    }

    /// Submit a generation request. Returns a stream of StreamChunks immediately.
    /// Nonisolated — no actor hop needed. Pushes to lock-protected queue.
    nonisolated func submit(
        input: LMInput,
        parameters: GenerateParameters,
        promptTokens: Int,
        toolCallRuntimeConfig: ToolCallRuntimeConfiguration? = nil,
        constraintRuntimeConfig: ConstraintRuntimeConfiguration? = nil,
        stopSequences: [String] = [],
        thinkStartTag: String? = nil,
        thinkEndTag: String? = nil,
        templateOpenedThink: Bool = false,
        jsonStopFilter: MLXJSONStopFilter? = nil,
        requestId: String = "",
        usesGLMMTP: Bool = false,
        usesQwenMTP: Bool = false
    ) -> AsyncThrowingStream<StreamChunk, Error> {
        if _isShutdown.withLock({ $0 }) {
            return AsyncThrowingStream { $0.finish(throwing: MLXServiceError.serviceShuttingDown) }
        }

        let (stream, continuation) = AsyncThrowingStream<StreamChunk, Error>.makeStream()
        let slotID = UUID()

        continuation.onTermination = { [weak self] termination in
            guard case .cancelled = termination else { return }
            self?.cancelSlots(ids: [slotID])
        }

        // Note: slot already reserved by tryReserve() in the controller layer.
        _pendingQueue.withLock {
            $0.append(PendingRequest(
                id: slotID,
                requestId: requestId,
                queuedAt: Date(),
                input: input,
                parameters: parameters,
                ignoreEndOfSequence: parameters.ignoreEndOfSequence,
                promptTokens: promptTokens,
                toolCallRuntimeConfig: toolCallRuntimeConfig,
                constraintRuntimeConfig: constraintRuntimeConfig,
                stopSequences: stopSequences,
                thinkStartTag: thinkStartTag,
                thinkEndTag: thinkEndTag,
                templateOpenedThink: templateOpenedThink,
                jsonStopFilter: jsonStopFilter,
                continuation: continuation,
                usesGLMMTP: usesGLMMTP,
                usesQwenMTP: Self.canUseQwenMTPSession(requested: usesQwenMTP, input: input)
            ))
        }

        publishAdmission()
        StatsAggregator.shared.requestStarted()
        DebugLogger.log("[BatchScheduler] Request enqueued req=\(requestId) (\(_inFlightCount.withLock { $0 })/\(maxConcurrent))")
        Task { await self.ensureLoopRunning() }

        return stream
    }

    /// Drain all pending requests from the nonisolated queue.
    /// Called from within the actor-isolated generationLoop.
    private func drainPendingQueue(limit: Int? = nil, ordinaryTextOnly: Bool = false) -> [PendingRequest] {
        let drained = _pendingQueue.withLock { q in
            let result: [PendingRequest]
            if ordinaryTextOnly {
                // Inspect/remove under the same lock. Never skip a media or
                // speculative head: it must retain FIFO priority at the barrier.
                let count = Self.eligibleAdmissionPrefixCount(q, limit: limit ?? q.count) {
                    Self.isOrdinaryVLMTextAdmission(
                        input: $0.input, usesSpeculativeSession: $0.usesSpeculativeSession)
                }
                result = Array(q.prefix(count))
                q.removeFirst(count)
            } else if let limit, q.count > limit {
                result = Array(q.prefix(limit))
                q.removeFirst(limit)
            } else {
                result = q
                q.removeAll()
            }
            return result
        }
        if !drained.isEmpty { publishAdmission() }
        return drained
    }

    /// Give same-burst requests a bounded chance to join an empty scheduler.
    /// One quiet window preserves the existing singleton behavior. If peers
    /// arrived during that window, keep collecting until the queue is quiet,
    /// capacity is reached, or the bounded maximum expires. This avoids
    /// splitting a large HTTP burst merely because its final connections were
    /// parsed a few milliseconds after its first connections.
    private func drainAdmissionBatch(ordinaryTextOnly: Bool = false) async -> [PendingRequest] {
        let admissionLimit = Self.continuousAdmissionLimit(
            maxConcurrent: maxConcurrent, activeCount: slots.count,
            enabled: enablesContinuousIndependentAdmission,
            tokenBudget: continuousPrefillTokenBudget)
        var requests = drainPendingQueue(limit: admissionLimit, ordinaryTextOnly: ordinaryTextOnly)
        if enablesContinuousIndependentAdmission, !slots.isEmpty, requests.count > 1 {
            let admitted = Self.continuousAdmissionPrefixCount(
                estimatedTokenCounts: requests.map(estimatedContinuousPrefillTokens),
                tokenBudget: continuousPrefillTokenBudget)
            let deferred = Array(requests.dropFirst(admitted))
            requests = Array(requests.prefix(admitted))
            if !deferred.isEmpty {
                // Requests enqueued during cost estimation must remain behind
                // the older work, without holding the queue lock for cache lookup.
                _pendingQueue.withLock { $0.insert(contentsOf: deferred, at: 0) }
                publishAdmission()
            }
        }
        guard slots.isEmpty,
              Self.shouldCollectInitialBurst(
                  requestCount: requests.count, maxConcurrent: maxConcurrent,
                  allRequestsUseQwenMTP: ownsQwenMTPSessions
                      && requests.allSatisfy(\.usesQwenMTP),
                  admissionWindowNanoseconds: admissionWindowNanoseconds,
                  collectTextBurst: collectQwen4TextBurst && requests.allSatisfy {
                      !$0.usesSpeculativeSession && $0.input.image == nil && $0.input.video == nil
                  })
        else {
            return requests
        }

        let maximumWait = admissionWindowNanoseconds.multipliedReportingOverflow(
            by: Self.maximumAdmissionWindowMultiplier
        ).partialValue
        var waited: UInt64 = 0
        while requests.count < maxConcurrent && waited < maximumWait {
            do {
                try await Task.sleep(nanoseconds: admissionWindowNanoseconds)
            } catch {
                // The generation loop is cancelled by shutdown. Return the
                // locally held requests so the loop can reject them before GPU work.
                return requests
            }
            waited += admissionWindowNanoseconds

            let priorCount = requests.count
            let remainingCapacity = max(0, maxConcurrent - priorCount)
            requests.append(contentsOf: drainPendingQueue(limit: remainingCapacity))

            // A full quiet window with no new arrivals marks the end of the burst.
            if requests.count == priorCount {
                break
            }
        }
        return requests
    }

    /// Gracefully shut down.
    func shutdown() async {
        _isShutdown.withLock { $0 = true }

        // Drain and cancel any pending requests
        let pending = _pendingQueue.withLock { q in
            let result = q; q.removeAll(); return result
        }
        for req in pending {
            clearCancellation(req.id)
            req.constraintRuntimeConfig?.matcherHandle?.release()
            req.continuation.finish(throwing: MLXServiceError.serviceShuttingDown)
            StatsAggregator.shared.requestSucceeded(reason: "abort")
            StatsAggregator.shared.requestCompleted()
        }

        if let task = loopTask {
            task.cancel()
            await task.value
            loopTask = nil
        }

        for slot in slots {
            slot.continuation.finish(throwing: MLXServiceError.serviceShuttingDown)
            slot.constraintRuntime?.matcherHandle?.release()
        }
        // Reset in-flight counter
        _inFlightCount.withLock { $0 = 0 }
        publishAdmission()
        slots.removeAll()
        uniformDecodeGroups.removeAll()
        if let retained = retainedRequestBatch {
            retained.reset()
            print("[BatchScheduler] Retained AR recurrent bank: layer_hits=\(retained.state.layerHits) layer_rebuilds=\(retained.state.layerRebuilds) resets=\(retained.resets) retained_bytes=\(retained.state.retainedBytes) peak_payload_bytes=\(retained.state.peakRetainedBytes)")
        }
        if qwenMTPSubmissionWindow > 1 {
            print("[BatchScheduler] Qwen MTP submitted cycles: \(qwenMTPPreparedCycles) | window=\(qwenMTPSubmissionWindow)")
        }
        if qwenMTPSharedVerification {
            print("[BatchScheduler] Qwen MTP shared verification: batches=\(qwenMTPSharedVerificationBatches) | rows=\(qwenMTPSharedVerificationRows)")
            print("[BatchScheduler] Qwen MTP independent attention: \(qwenMTPIndependentAttention)")
            print("[BatchScheduler] Qwen MTP phase alignment: \(qwenMTPPhaseAlignment) | held token ticks=\(qwenMTPHeldTokenTicks)")
            print("[BatchScheduler] Qwen MTP admission interleave: \(qwenMTPAdmissionInterleave) | decode ticks=\(qwenMTPAdmissionInterleavedTicks)")
            print("[BatchScheduler] Qwen MTP shared vocabulary: \(qwenMTPSharedVocabulary)")
            print("[BatchScheduler] Qwen MTP shared head: \(qwenMTPSharedHead) | draft rows=\(qwenMTPSharedDraftRows) | repair rows=\(qwenMTPSharedRepairRows)")
            print("[BatchScheduler] Qwen MTP shared deferred PLE IDs: \(qwenMTPSharedDeferredPLEIDs)")
            print("[BatchScheduler] Qwen MTP adaptive depth: \(qwenMTPAdaptiveDepth)")
            print("[BatchScheduler] Qwen MTP cohort depth: \(qwenMTPCohortDepth != nil) | epochs=\(qwenMTPCohortDepth?.completedEpochs ?? 0) | changes=\(qwenMTPCohortDepth?.depthChanges ?? 0)")
            if qwenMTPAdaptiveDepth || qwenMTPCohortDepth != nil {
                let histogram = qwenMTPDepthCycles.keys.sorted().map { "\($0):\(qwenMTPDepthCycles[$0]!)" }.joined(separator: ",")
                print("[BatchScheduler] Qwen MTP depth cycles: \(histogram)")
            }
            if let state = qwenMTPPersistentState {
                print("[BatchScheduler] Qwen MTP persistent state: reused rows=\(state.reusedRows) | refreshed rows=\(state.refreshedRows) | retained bytes=\(state.retainedBytes)")
                print("[BatchScheduler] Qwen MTP state membership: hits=\(state.membershipHits) | remapped rows=\(state.remappedRows) | peak bytes=\(state.peakRetainedBytes)")
            }
        }
        if let replay = qwenMTPReplayCache {
            print("[BatchScheduler] Qwen MTP replay maximum prompt tokens: \(replay.maximumPromptTokens)")
            replay.removeAll()
        }
        if let profile = executionProfile {
            for line in profile.logLines { print(line) }
            executionProfile = nil
        }
        qwenMTPPersistentState?.prune(activeRows: [])
        groupedSlotIDs.removeAll()
        needsUniformDecodeGrouping = false
        batchCaches = []
        batchState = nil
        cacheMode = .empty
    }

    // MARK: - Private

    private func ensureLoopRunning() {
        guard loopTask == nil else { return }
        loopTask = Task { [weak self] in
            await self?.generationLoop()
        }
    }

    /// Main generation loop: prefill pending → batched decode → dispatch.
    /// ALL GPU operations happen here — never from concurrent Tasks.
    ///
    /// **Pipelined decode with CPU-GPU overlap** (extends serial TokenIterator pattern):
    /// 1. Build computation graph lazily: model(lastTokenArray) → sample (CPU, ~2.7ms)
    /// 2. asyncEval — GPU starts computing
    /// 3. While GPU runs: dispatch PREVIOUS step's tokens (.item() instant, detokenize, yield)
    /// 4. Update lastTokenArray + stash for next iteration, loop back to 1
    ///
    /// This overlaps ~1-2ms of CPU dispatch work with GPU compute that would
    /// otherwise be idle time. The model input uses `lastTokenArray` (MLXArray)
    /// directly — no Int→MLXArray roundtrip needed.
    private func generationLoop() async {
        defer { retainedRequestBatch?.reset() }
        var stepCount = 0
        // Previous step's sampled tokens + slot IDs + logits, for deferred dispatch.
        // nil on the first iteration (newly prefilled slots have no pending work).
        var dispatchTokens: [MLXArray]? = nil
        var dispatchSlotIDs: [UUID]? = nil
        var dispatchLogits: [MLXArray?]? = nil

        // Decode-step timing accumulators (debug only)
        let debugTiming = ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
        var stepTimeAccum: Double = 0
        var modelTimeAccum: Double = 0
        var dispatchTimeAccum: Double = 0
        var timingStepCount = 0

        while !_isShutdown.withLock({ $0 }) {
            let stepStart = debugTiming ? Date() : Date.distantPast

            // Drain nonisolated queue. When idle, wait a bounded admission
            // window so same-burst concurrent requests start together.
            let newRequests: [PendingRequest]
            // Only request-owned AR text rows may relax the VLM fixed barrier.
            // Keep the default hot path unchanged and inspect CPU metadata only.
            let admitVLMText = enablesContinuousVLMTextAdmission && !slots.isEmpty
                && cacheMode == .independent && slots.allSatisfy {
                    Self.permitsContinuousVLMTextSlot(
                        permitsDecodeGroup: $0.permitsUniformDecodeGroup,
                        hasModelState: $0.modelState != nil,
                        hasSpeculativeSession: $0.speculativeSession != nil,
                        hasRequestCaches: !$0.prefillCaches.isEmpty)
                }
            if Self.shouldDeferStaggeredAdmissions(
                requiresFixedDecodeCohorts: requiresFixedDecodeCohorts,
                activeSlotCount: slots.count,
                permitsVLMTextAdmission: admitVLMText
            ) {
                newRequests = []
            } else {
                newRequests = await drainAdmissionBatch(ordinaryTextOnly: admitVLMText)
            }
            if Task.isCancelled || _isShutdown.withLock({ $0 }) {
                for req in newRequests {
                    _inFlightCount.withLock { $0 = max(0, $0 - 1) }
                    publishAdmission()
                    clearCancellation(req.id)
                    req.constraintRuntimeConfig?.matcherHandle?.release()
                    req.continuation.finish(
                        throwing: MLXServiceError.serviceShuttingDown)
                    StatsAggregator.shared.requestSucceeded(reason: "abort")
                    StatsAggregator.shared.requestCompleted()
                }
                if !slots.isEmpty {
                    // Drain in-flight GPU work before shutdown tears down cache.
                    Stream.gpu.synchronize()
                }
                return
            }
            if !newRequests.isEmpty {
                // Separate capacity-limited requests from overflow
                var accepted: [PendingRequest] = []
                for req in newRequests {
                    if isCancellationRequested(req.id) {
                        clearCancellation(req.id)
                        _inFlightCount.withLock { $0 = max(0, $0 - 1) }
                        publishAdmission()
                        req.constraintRuntimeConfig?.matcherHandle?.release()
                        req.continuation.finish(throwing: CancellationError())
                        StatsAggregator.shared.requestSucceeded(reason: "abort")
                        StatsAggregator.shared.requestCompleted()
                        continue
                    }
                    if slots.count + accepted.count < maxConcurrent {
                        accepted.append(req)
                    } else {
                        _pendingQueue.withLock { $0.append(req) }
                        publishAdmission()
                    }
                }

                if enablesContinuousIndependentAdmission, !slots.isEmpty, !accepted.isEmpty {
                    print("[BatchScheduler] Continuous admission: active=\(slots.count) admitted=\(accepted.count)")
                }

                // An active independent cohort must never merge a later AR
                // request into `batchCaches`; that transition is unsupported
                // and traps. Keep every later admission request-owned as well.
                if Self.shouldUseIndependentPrefill(
                    cacheModeIsIndependent: cacheMode == .independent || ownsQwenMTPSessions || model is DeepseekV41Model,
                    acceptedContainsGLMMTP: accepted.contains(where: \.usesSpeculativeSession))
                {
                    switch cacheMode {
                    case .empty, .independent:
                        let interleaveQwenBurst = qwenMTPAdmissionInterleave
                            && accepted.count > 2 && accepted.allSatisfy(\.usesQwenMTP)
                        for (index, req) in accepted.enumerated() {
                            if model is DeepseekV41Model, isCancellationRequested(req.id) {
                                failPendingRequest(req, error: CancellationError())
                                continue
                            }
                            if req.usesGLMMTP {
                                prefillGLMMTP(req)
                            } else if req.usesQwenMTP {
                                prefillQwenMTP(req)
                            } else {
                                prefillOne(req, forceIndependentCaches: true)
                            }
                            if interleaveQwenBurst, (index + 1).isMultiple(of: 2),
                               index + 1 < accepted.count, !slots.isEmpty {
                                advanceIndependentDecode(phaseAlignment: false)
                                qwenMTPAdmissionInterleavedTicks += 1
                            }
                        }
                        if enablesContinuousIndependentAdmission {
                            // Rejoin decode after the budgeted incoming cohort,
                            // rather than draining every queued prefill first.
                            // This is not token-chunk prefill interleaving.
                            accepted.removeAll()
                        } else {
                            continue
                        }
                    case .unbatched, .batched:
                        // GLM speculative state is request-owned. Do not coerce
                        // it into an active dense AR cohort. Defer the entire
                        // admission batch and give GLM head-of-line priority so
                        // later AR arrivals cannot starve the drain barrier.
                        let deferredGLM = accepted.filter(\.usesGLMMTP)
                        let deferredAR = accepted.filter { !$0.usesGLMMTP }
                        accepted.removeAll()
                        _pendingQueue.withLock { queue in
                            queue = Self.prioritizedDeferredGLMMTPQueue(
                                existing: queue,
                                deferredGLM: deferredGLM,
                                deferredAR: deferredAR,
                                isGLMMTP: \.usesGLMMTP)
                        }
                        publishAdmission()
                        continue
                    }
                }

                if accepted.count > 1 {
                    let cohortCache = model.newCache(parameters: accepted[0].parameters)
                    let requiresUniformOffsets = cohortCache.contains {
                        $0 is UniformBatchKVCache
                    }
                    if requiresUniformOffsets {
                        let hadActiveDecodes = !slots.isEmpty
                        let hasMultimodalInput = accepted.contains {
                            $0.input.image != nil || $0.input.video != nil
                        }
                        if fairBurst, let qwen = model as? Qwen4ExpModel,
                           Self.permitsFairBurst(
                               count: accepted.count, collectsText: collectQwen4TextBurst,
                               interleavedRows: interleaveQwenDecodeRows,
                               cold: !hadActiveDecodes && cacheMode == .empty,
                               prefixCaching: radixCache != nil, continuous: enablesContinuousIndependentAdmission),
                           !hasMultimodalInput, accepted.allSatisfy({
                               !$0.usesSpeculativeSession && $0.parameters.prefillStepSize > 0
                                   && $0.input.text.tokens.ndim == 1 && $0.input.text.mask == nil
                                   && $0.input.text.tokens.size > 0
                           }) {
                            prefillQwenBurst(accepted, qwen: qwen)
                            continue
                        }
                        let useIndependentCaches =
                            interleaveQwenDecodeRows || enablesContinuousIndependentAdmission
                            || Self.requiresIndependentUniformCacheCohort(
                                promptTokenCounts: accepted.map {
                                    $0.input.text.tokens.size
                                },
                                hasMultimodalInput: hasMultimodalInput)
                        for req in accepted {
                            prefillOne(
                                req,
                                forceIndependentCaches: useIndependentCaches,
                                allowDecodeInterleave: hadActiveDecodes)
                        }
                        continue
                    }

                    // Batch only cold, non-multimodal requests. A batched prefill starts
                    // from fresh caches, so routing a reusable radix hit through it would
                    // silently discard the cached prefix and misreport cached_tokens=0.
                    var batchEligible: [PendingRequest] = []
                    var individual: [PendingRequest] = []

                    for req in accepted {
                        let isMultimodal = req.input.image != nil || req.input.video != nil
                        let requestCache = model.newCache(parameters: req.parameters)
                        let recurrentCache = radixCache != nil
                            && Self.requiresReplayBoundarySnapshot(requestCache)
                        if isMultimodal
                            || recurrentCache
                            || hasReusableCachedPrefix(for: req, cache: requestCache)
                        {
                            individual.append(req)
                        } else {
                            batchEligible.append(req)
                        }
                    }

                    for req in individual { prefillOne(req) }

                    if batchEligible.count > 1 {
                        prefillBatch(batchEligible)
                    } else if let req = batchEligible.first {
                        prefillOne(req)
                    }
                } else if let req = accepted.first {
                    prefillOne(req, forceIndependentCaches: enablesContinuousIndependentAdmission)
                }
            }

            if slots.isEmpty { break }
            if Task.isCancelled {
                // Drain any in-flight GPU work before exiting so synchronize() won't trap.
                Stream.gpu.synchronize()
                return
            }

            if case .independent = cacheMode {
                advanceIndependentDecode()
                stepCount += 1
                if Self.shouldYieldIndependentDecode(
                    stepCount: stepCount,
                    continuousGroups: enablesContinuousIndependentAdmission,
                    interval: continuousYieldInterval)
                {
                    await Task.yield()
                }
                continue
            }

            // The dense path overlaps model step N+1 with publication of token
            // N. If token N will satisfy a request's explicit output cap, publish
            // that ready token before constructing step N+1 so a short request
            // never pays for an unobservable extra model forward. Other slots
            // retain the normal pipeline.
            if let pendingTokens = dispatchTokens,
               let pendingIDs = dispatchSlotIDs
            {
                var consumed = Array(repeating: false, count: pendingIDs.count)
                var completedIDs: [UUID] = []
                for j in pendingIDs.indices {
                    guard let slot = slots.first(where: { $0.id == pendingIDs[j] }),
                          let maxTokens = slot.maxTokens,
                          slot.tokenCount + 1 >= maxTokens
                    else { continue }
                    consumed[j] = true
                    if isCancellationRequested(slot.id) {
                        completedIDs.append(slot.id)
                        continue
                    }
                    let savedLogits = dispatchLogits.flatMap { values in
                        j < values.count ? values[j] : nil
                    }
                    if dispatchSampledToken(
                        pendingTokens[j],
                        processedLogits: savedLogits,
                        to: slot,
                        processorAlreadyAdvanced: slot.constraintRuntime != nil,
                        updateLastTokenArray: false)
                    {
                        completedIDs.append(slot.id)
                    }
                }
                for id in completedIDs {
                    if let index = slots.firstIndex(where: { $0.id == id }) {
                        finishSlot(at: index)
                    }
                }
                if consumed.contains(true) {
                    let keep = consumed.indices.filter { !consumed[$0] }
                    dispatchTokens = keep.isEmpty ? nil : keep.map { pendingTokens[$0] }
                    dispatchSlotIDs = keep.isEmpty ? nil : keep.map { pendingIDs[$0] }
                    if let pendingLogits = dispatchLogits {
                        dispatchLogits = keep.isEmpty
                            ? nil
                            : keep.map { pendingLogits[$0] }
                    }
                }
            }

            if slots.isEmpty { break }

            // --- Batched decode: build graph from lastTokenArray (CPU, ~2.7ms) ---
            let activeB = slots.count
            if activeB > 1, stepCount == 0 || stepCount % 256 == 0 {
                let deepseekHybrid = batchCaches.contains {
                    $0 is BatchDeepseekV4Cache || $0 is DeepseekV4Cache
                }
                if deepseekHybrid {
                    let enabled = ProcessInfo.processInfo.environment[
                        "VMLX_DSV4_DWARFSTAR_CACHE_BATCH"]
                        .map { !["0", "false", "off"].contains($0.lowercased()) }
                        ?? true
                    let mode = enabled
                        ? "DwarfStar-style private cache descriptors + batched attention"
                        : "legacy row-split attention"
                    print("[\(batchTs())] [BatchScheduler] DeepSeek V4 hybrid decode: B=\(activeB) \(mode)")
                }
            }
            let tokens: MLXArray
            if activeB == 1 {
                tokens = slots[0].lastTokenArray.reshaped([1, 1])
            } else {
                tokens = stacked(slots.map { $0.lastTokenArray.reshaped([1]) }).reshaped([activeB, 1])
            }
            let input = LMInput.Text(tokens: tokens)
            // Keep the optional host-side PLE token exactly paired with the
            // tensor supplied to the model. `lastTokenId` advances during the
            // deferred publication stage and therefore intentionally trails
            // `lastTokenArray` while the dense decode pipeline is overlapped.
            let hostTokenIDs = Self.pairedHostTokenIDs(
                for: tokens,
                modelConsumesHostTokenIDs: model.consumesHostTokenIDs)

            let modelStart = debugTiming ? Date() : Date.distantPast
            retainedRequestBatch?.reset()
            let output = model(
                input,
                cache: batchCaches,
                state: batchState,
                hostTokenIDs: hostTokenIDs)
            batchState = output.state

            let logits = output.logits[0..., -1, 0...]

            // Lazy sampling — build graph without eval
            // Also store processed logits per-slot for logprob computation during dispatch
            var tokenArrays = [MLXArray]()
            var slotLogitsForLogprobs = [MLXArray?]()
            for i in 0..<activeB {
                let slot = slots[i]
                let slotLogits = activeB == 1 ? logits : logits[i]
                let processed = slot.processor?.process(logits: slotLogits) ?? slotLogits
                let sampled = slot.sampler.sample(logits: processed)
                tokenArrays.append(sampled)
                slotLogitsForLogprobs.append(slot.computeLogprobs ? processed : nil)
            }

            // Kick off async evaluation — GPU starts computing current step
            asyncEval(tokenArrays)
            // Grammar processors are stateful: the mask for token N+1 must be
            // updated from token N before the next sampling graph is built.
            // Waiting for the deferred dispatch below leaves the grammar one token
            // behind. Materialize constrained samples now and advance their matcher;
            // unconstrained slots retain the pipelined CPU/GPU overlap.
            for i in 0..<activeB where slots[i].constraintRuntime != nil {
                slots[i].processor?.didSample(token: tokenArrays[i])
            }
            if debugTiming {
                modelTimeAccum += Date().timeIntervalSince(modelStart)
            }

            // Update lastTokenArray BEFORE dispatch (indices still match tokenArrays).
            // These lazy MLXArrays are being asyncEval'd — by next iteration they'll
            // be evaluated and ready for model input.
            for i in 0..<activeB {
                slots[i].lastTokenArray = tokenArrays[i]
            }

            // Save previous dispatch info, then stash current step (while indices match).
            // Must happen before dispatch can remove slots and shift indices.
            let toDispatchTokens = dispatchTokens
            let toDispatchSlotIDs = dispatchSlotIDs
            let toDispatchLogits = dispatchLogits
            dispatchTokens = tokenArrays
            dispatchSlotIDs = slots.map { $0.id }  // order matches tokenArrays
            dispatchLogits = slotLogitsForLogprobs

            // --- While GPU runs: dispatch PREVIOUS step's tokens ---
            // .item() is instant because these were asyncEval'd last iteration.
            let dispatchStart = debugTiming ? Date() : Date.distantPast
            if let prevTokens = toDispatchTokens, let prevIDs = toDispatchSlotIDs {
                var completedIndices: [Int] = []
                for j in 0..<prevIDs.count {
                    guard let i = slots.firstIndex(where: { $0.id == prevIDs[j] }) else { continue }
                    let slot = slots[i]

                    // Check for per-slot cancellation
                    if isCancellationRequested(slot.id) {
                        completedIndices.append(i)
                        continue
                    }

                    if dispatchSampledToken(
                        prevTokens[j],
                        processedLogits: toDispatchLogits?[j] ?? nil,
                        to: slot,
                        processorAlreadyAdvanced: slot.constraintRuntime != nil,
                        updateLastTokenArray: false)
                    {
                        completedIndices.append(i)
                    }
                }

                for i in completedIndices.sorted().reversed() {
                    finishSlot(at: i)
                }
            }

            if debugTiming {
                dispatchTimeAccum += Date().timeIntervalSince(dispatchStart)
                stepTimeAccum += Date().timeIntervalSince(stepStart)
                timingStepCount += 1
                if timingStepCount % 200 == 0 {
                    let avgStep = stepTimeAccum / Double(timingStepCount) * 1000
                    let avgModel = modelTimeAccum / Double(timingStepCount) * 1000
                    let avgDispatch = dispatchTimeAccum / Double(timingStepCount) * 1000
                    DebugLogger.log("[BatchScheduler] Decode timing (\(timingStepCount) steps, B=\(activeB)): step=\(String(format: "%.2f", avgStep))ms model=\(String(format: "%.2f", avgModel))ms dispatch=\(String(format: "%.2f", avgDispatch))ms")
                }
            }

            totalTokensGenerated += activeB
            if totalTokensGenerated % 1024 < activeB {
                Memory.clearCache()
            }

            // Periodically eval cache arrays to collapse the lazy compute graph.
            // Without this, slice-assignment in cache.update() accumulates ~120 new
            // Metal buffers per step (60 layers × 2 K/V). At the OS limit of 499K
            // buffers, the server crashes after ~4000 steps. Eval every 512 steps
            // materializes the arrays and releases graph intermediates.
            if stepCount % 512 == 0 {
                eval(batchCaches.flatMap { $0.innerState() })
            }

            // Yield rarely — just for cooperative scheduling / graceful shutdown.
            // submit() no longer needs actor hop, so no yield needed for request pickup.
            stepCount += 1
            if stepCount % 256 == 0 {
                await Task.yield()
            }
        }

        // Flush: dispatch any remaining tokens from the last step
        if let prevTokens = dispatchTokens, let prevIDs = dispatchSlotIDs {
            for j in 0..<prevIDs.count {
                guard let i = slots.firstIndex(where: { $0.id == prevIDs[j] }) else { continue }
                let slot = slots[i]
                if dispatchSampledToken(
                    prevTokens[j],
                    processedLogits: dispatchLogits?[j] ?? nil,
                    to: slot,
                    processorAlreadyAdvanced: slot.constraintRuntime != nil,
                    updateLastTokenArray: false)
                {
                    finishSlot(at: i)
                }
            }
        }

        loopTask = nil

        // A request can be submitted after the final queue drain but before
        // this loop clears `loopTask`. Its submit-side wakeup then observes the
        // old task and returns, leaving the new request queued indefinitely.
        // Recheck after clearing the task to close that lost-wakeup window.
        if !_pendingQueue.withLock({ $0.isEmpty }) && !_isShutdown.withLock({ $0 }) {
            ensureLoopRunning()
        }
    }

    // MARK: - Prefill

    /// CPU-only estimate for the qualified text Qwen admission path. The normal
    /// prefill still validates and restores the entry; this lookup cannot bypass
    /// replay checks. Treat unknown state as a full miss. Costs are estimates:
    /// a failed restore or an oversized FIFO head can exceed the soft budget.
    private func estimatedContinuousPrefillTokens(_ req: PendingRequest) -> Int {
        let count = req.input.text.tokens.size
        guard let radix = radixCache, req.input.image == nil, req.input.video == nil,
              !req.usesSpeculativeSession
        else { return max(1, count) }
        let ids = req.input.text.tokens.reshaped(-1).asArray(Int.self)
        let match = radix.findExactBoundaryMatch(ids)
        guard match.prefixLen > 0, match.layerStates != nil else { return max(1, count) }
        if MLXPrefixReplayPolicy.exactReplayLogits(
            from: match, inputTokenCount: count, requiresExactBoundary: true) != nil {
            return 1
        }
        let prefix = Self.effectiveCachedPrefixLength(
            matchedPrefix: match.prefixLen, inputTokenCount: count,
            hasRecurrentLayers: true, forcedSuffix: unsafeExactReplaySuffix(),
            sourceTokenCount: match.sourceTokenCount,
            allowsSingletonExtension: MLXPrefixReplayPolicy.allowsSingletonPrefixExtension(modelType: type(of: model)))
        return max(1, count - prefix)
    }

    /// Returns the prefix length that can actually be restored after applying the
    /// same replay-safety rules used by `prefillOne`.
    static func effectiveCachedPrefixLength(
        matchedPrefix: Int,
        inputTokenCount: Int,
        hasRecurrentLayers: Bool,
        forcedSuffix: Int?,
        sourceTokenCount: Int? = nil,
        allowsSingletonExtension: Bool = true
    ) -> Int {
        MLXPrefixReplayPolicy.effectivePrefixLength(
            matchedPrefix: matchedPrefix,
            inputTokenCount: inputTokenCount,
            requiresExactBoundary: hasRecurrentLayers,
            forcedSuffix: forcedSuffix,
            sourceTokenCount: sourceTokenCount,
            allowsSingletonExtension: allowsSingletonExtension
        )
    }

    static func shouldDeferStaggeredAdmissions(
        requiresFixedDecodeCohorts: Bool,
        activeSlotCount: Int,
        permitsVLMTextAdmission: Bool = false
    ) -> Bool {
        requiresFixedDecodeCohorts && activeSlotCount > 0 && !permitsVLMTextAdmission
    }

    /// This experiment needs independent per-request caches and mixed-position
    /// decode. Uniform groups can transfer cache ownership out of their slots;
    /// speculative and media state have not qualified for this admission route.
    nonisolated static func supportsContinuousVLMTextAdmission(
        modelType: Any.Type, requestOwnedBatch: Bool, ownsMTP: Bool, enabled: Bool
    ) -> Bool {
        enabled && modelType == Qwen4ExpVL.self && requestOwnedBatch && !ownsMTP
    }

    nonisolated static func permitsContinuousVLMTextSlot(
        permitsDecodeGroup: Bool, hasModelState: Bool,
        hasSpeculativeSession: Bool, hasRequestCaches: Bool
    ) -> Bool {
        permitsDecodeGroup && !hasModelState && !hasSpeculativeSession && hasRequestCaches
    }

    nonisolated static func isOrdinaryVLMTextAdmission(
        input: LMInput, usesSpeculativeSession: Bool
    ) -> Bool {
        guard !usesSpeculativeSession, input.image == nil, input.video == nil else { return false }
        let shape = input.text.tokens.shape
        // Match Qwen4ExpVL.prepare's delegation to its text trunk, without
        // evaluating a tensor or reading token values back from the GPU.
        return shape.count == 1 || (shape.count == 2 && shape[0] == 1)
    }

    nonisolated static func eligibleAdmissionPrefixCount<Request>(
        _ requests: [Request], limit: Int, isEligible: (Request) -> Bool
    ) -> Int {
        var count = 0
        for request in requests.prefix(max(0, limit)) {
            guard isEligible(request) else { break }
            count += 1
        }
        return count
    }

    /// `ModelConfiguration.name` is a display-oriented relative name for
    /// directory checkpoints. Replay entries are keyed by the service's
    /// normalized model ID, which is also the identity used on the serial path.
    static func glmMTPReplayModelID(
        serviceModelID: String?,
        configurationName: String
    ) -> String {
        serviceModelID ?? configurationName
    }

    /// A prompt-count eligibility limit is separate from the replay byte budget.
    /// Preserve the 4K policy unless explicitly overridden; bound this experiment
    /// at 8K. Larger prompts otherwise miss even when the cache budget has room.
    /// This does not relax complete-state ownership, entry count or byte limits.
    static func qwenMTPReplayPromptTokenLimit(_ value: String?) -> Int {
        min(8192, max(0, Int(value ?? "4096") ?? 4096))
    }

    /// Default-off earlier complete-state snapshot; does not expand cache budgets.
    static func qwenMTPReplayBackoffTokenCount(_ value: String?) -> Int {
        min(maximumQwenMTPReplayBackoffTokens, max(0, Int(value ?? "0") ?? 0))
    }

    /// Qwen Next's recurrent PLE state is expensive to snapshot. Keep one
    /// near-end boundary by default instead of materializing the generic
    /// eight-checkpoint grid during every concurrent prefill. The 31-token
    /// policy corresponds to the reference scheduler's 30-token prefill
    /// backoff because `MLXReplayPrefill` plans against prompt-minus-one.
    /// An explicit zero remains available for controlled comparisons.
    static func qwenARReplayBackoffTokenCount(_ value: String?) -> Int {
        guard let value else { return 31 }
        guard let parsed = Int(value) else { return 31 }
        return min(maximumQwenMTPReplayBackoffTokens, max(0, parsed))
    }

    /// Extend the existing text-trunk policy only to explicitly opted-in AR
    /// requests in the Qwen VLM wrapper. Media remains excluded by
    /// shouldCaptureReplayBoundary; MTP owns its separate replay policy.
    /// This changes prefill geometry, so it requires quality qualification as
    /// well as timing measurements before any default is changed.
    static func qwenARReplayBackoffTokenCount(
        modelType: Any.Type, prefixCacheEnabled: Bool, ownsMTP: Bool,
        vlmTextReplayEnabled: Bool, value: String?
    ) -> Int {
        guard prefixCacheEnabled else { return 0 }
        let eligible = modelType == Qwen4ExpModel.self
            || (modelType == Qwen4ExpVL.self && vlmTextReplayEnabled && !ownsMTP)
        return eligible ? qwenARReplayBackoffTokenCount(value) : 0
    }

    /// Optional two-stage admission within the SAME replay budget: misses seed
    /// a shared earlier boundary, hits retain the full endpoint for exact reuse.
    static func qwenMTPReplayCaptureBackoff(_ requested: Int, onlyOnMiss: Bool, cacheHit: Bool) -> Int {
        onlyOnMiss && cacheHit ? 0 : requested
    }

    /// Default-off AR-only coverage experiment. The resolved backoff already
    /// encodes prefix-cache/model eligibility; MTP keeps its own snapshot policy.
    static func qwenARReplayUsesCoarseAnchor(backoffTokens: Int, ownsMTP: Bool, enabled: Bool) -> Bool {
        enabled && !ownsMTP && backoffTokens > 1
    }

    /// Keep deferred GLM work ahead of AR work while a dense cohort drains.
    /// Existing GLM requests remain ahead of newly deferred GLM requests.
    static func prioritizedDeferredGLMMTPQueue<T>(
        existing: [T],
        deferredGLM: [T],
        deferredAR: [T],
        isGLMMTP: (T) -> Bool
    ) -> [T] {
        existing.filter(isGLMMTP)
            + deferredGLM
            + existing.filter { !isGLMMTP($0) }
            + deferredAR
    }

    static func shouldUseIndependentPrefill(
        cacheModeIsIndependent: Bool,
        acceptedContainsGLMMTP: Bool
    ) -> Bool {
        cacheModeIsIndependent || acceptedContainsGLMMTP
    }

    /// Probe whether a request must use individual prefill to preserve a reusable
    /// radix entry. This is called only from the actor's serialized generation loop.
    private func hasReusableCachedPrefix(
        for req: PendingRequest,
        cache: [KVCache]
    ) -> Bool {
        guard let radix = radixCache else { return false }
        let inputTokens = req.input.text.tokens.reshaped(-1).asArray(Int.self)
        guard !inputTokens.isEmpty else { return false }

        let recurrent = Self.requiresReplayBoundarySnapshot(cache)
        let match = recurrent
            ? radix.findExactBoundaryMatch(inputTokens)
            : radix.findPrefixMatch(inputTokens)
        guard match.prefixLen > 0, match.layerStates != nil else { return false }
        if MLXPrefixReplayPolicy.exactReplayLogits(
            from: match,
            inputTokenCount: inputTokens.count,
            requiresExactBoundary: recurrent
        ) != nil {
            return true
        }
        return Self.effectiveCachedPrefixLength(
            matchedPrefix: match.prefixLen,
            inputTokenCount: inputTokens.count,
            hasRecurrentLayers: recurrent,
            forcedSuffix: unsafeExactReplaySuffix(),
            sourceTokenCount: match.sourceTokenCount,
            allowsSingletonExtension: MLXPrefixReplayPolicy.allowsSingletonPrefixExtension(modelType: type(of: model))
        ) > 0
    }

    /// Prefill one request-owned GLM speculative session.
    ///
    /// The scheduler intentionally keeps this cohort independent from dense AR
    /// caches. Each slot owns its target and NextN state, while the normal slot
    /// dispatcher continues to enforce output caps, EOS, cancellation, streaming,
    /// and request accounting.
    private func prefillGLMMTP(_ req: PendingRequest) {
        retainedRequestBatch?.suspend()
        defer { retainedRequestBatch?.resume() }
        guard let generator = glmMTPGenerator else {
            failPendingRequest(
                req,
                error: MLXServiceError.loadFailed("GLM MTP generator is unavailable"))
            return
        }

        let prefillStart = Date()
        let inputTokens = req.input.text.tokens.reshaped(-1).asArray(Int.self)
        let replayState = glmMTPPromptReplayCache?
            .findExactMatch(modelID: glmMTPReplayModelID, promptIds: inputTokens)
        let shouldCapturePromptState = replayState == nil
            && glmMTPPromptReplayCache?.canStore(
                modelID: glmMTPReplayModelID,
                promptIds: inputTokens) == true

        guard let session = generator.makeSession(
            promptIds: inputTokens,
            promptState: replayState,
            retainPromptHiddenStates: shouldCapturePromptState)
        else {
            failPendingRequest(
                req,
                error: MLXServiceError.loadFailed("Unable to create GLM MTP session"))
            return
        }

        if shouldCapturePromptState,
           let replayCache = glmMTPPromptReplayCache,
           let capturedState = session.capturePromptState()
        {
            _ = replayCache.insert(capturedState, modelID: glmMTPReplayModelID)
        }

        installSpeculativeSession(.glm(session), request: req,
            inputTokens: inputTokens, prefillStart: prefillStart,
            cachedTokens: replayState?.promptIds.count ?? 0)
    }

    private func prefillQwenMTP(_ req: PendingRequest) {
        retainedRequestBatch?.suspend()
        defer { retainedRequestBatch?.resume() }
        guard let generator = qwenMTPGenerator else {
            failPendingRequest(req,
                error: MLXServiceError.loadFailed("Qwen MTP generator is unavailable"))
            return
        }
        let prefillStart = Date()
        let inputTokens = req.input.text.tokens.reshaped(-1).asArray(Int.self)
        // The common dispatcher owns caps, EOS suppression and cancellation.
        // Speculative replay includes both target and head/history at the exact
        // saved boundary. The model may continue a longer prompt from there;
        // never substitute a target-only AR radix entry or trim recurrent state.
        let replayState = qwenMTPReplayCache?.find(prompt: inputTokens, allowPrefix: true)
        guard let session = generator.makeSession(
            promptIds: inputTokens, maxTokens: Int.max, eosIds: [],
            temperature: req.parameters.temperature, topP: req.parameters.topP,
            seed: req.parameters.seed, promptState: replayState,
            retainPromptState: replayState?.promptIds.count != inputTokens.count
                && qwenMTPReplayCache?.canStore(prompt: inputTokens) == true,
            allowPromptPrefixReplay: true, adaptiveDepth: qwenMTPAdaptiveDepth,
            prefillStepSize: req.parameters.prefillStepSize,
            promptSnapshotBackoffTokens: Self.qwenMTPReplayCaptureBackoff(qwenMTPReplayBackoffTokens,
                onlyOnMiss: qwenMTPReplayBackoffOnMiss, cacheHit: replayState != nil),
            // Tool calls must keep singleton verification even when the
            // throughput profile selects batched verification for plain text.
            // Shared verification already filters for batched-policy sessions.
            verificationPolicyOverride: req.toolCallRuntimeConfig != nil
                ? .strictSingletonEquivalent : nil)
        else {
            failPendingRequest(req,
                error: MLXServiceError.loadFailed("Unable to create Qwen MTP session"))
            return
        }
        if let captured = session.takePromptState() {
            qwenMTPReplayCache?.insert(prompt: captured.promptIds, value: captured,
                valueBytes: captured.estimatedRetainedBytes,
                sourcePrompt: qwenMTPReplayBackoffOnMiss && qwenMTPReplayBackoffTokens > 0
                    ? inputTokens : nil)
        }
        installSpeculativeSession(.qwen(session), request: req,
            inputTokens: inputTokens, prefillStart: prefillStart,
            cachedTokens: replayState?.promptIds.count ?? 0)
    }

    private func installSpeculativeSession(
        _ session: SpeculativeSession, request req: PendingRequest,
        inputTokens: [Int], prefillStart: Date, cachedTokens: Int
    ) {
        retainedRequestBatch?.reset()
        if case .empty = cacheMode {
            cacheMode = .independent
        } else if case .independent = cacheMode {
            // Additional GLM and native-cache requests share the fair cohort.
        } else {
            preconditionFailure("Cannot add speculative state to a dense AR cohort")
        }

        guard let firstToken = session.nextToken() else {
            failPendingRequest(
                req,
                error: MLXServiceError.loadFailed("\(session.label) MTP session produced no first token"))
            return
        }
        let tokenArray = MLXArray(Int32(firstToken))
        let prefillTime = Date().timeIntervalSince(prefillStart)

        let slot = SlotState(
            id: req.id,
            requestId: req.requestId,
            continuation: req.continuation,
            promptTokenCount: inputTokens.count,
            queuedAt: req.queuedAt,
            startTime: prefillStart,
            prefillTime: prefillTime,
            inputTokens: inputTokens,
            cachedTokens: cachedTokens,
            prefillCaches: session.periodicCaches,
            prefixCacheTokens: [],
            prefixCacheStates: [],
            prefixCacheMetaStates: [],
            modelState: nil,
            lastTokenId: firstToken,
            lastTokenArray: tokenArray,
            sampler: req.parameters.sampler(),
            processor: nil,
            detokenizer: NaiveStreamingDetokenizer(tokenizer: tokenizer),
            maxTokens: req.parameters.maxTokens,
            ignoreEndOfSequence: req.ignoreEndOfSequence,
            toolRuntime: req.toolCallRuntimeConfig.map { config in
                ToolCallStreamingRuntime(
                    toolCallStartTag: config.startTag,
                    toolCallEndTag: config.endTag,
                    toolCallParser: config.parser,
                    tools: config.tools,
                    repairToolArguments: config.repairToolArguments,
                    applyFixToolArgs: { rtc in
                        config.repairToolArguments
                            ? Self.applyFixToolArgs(rtc, tools: config.tools)
                            : rtc
                    },
                    remapSingleKey: { rtc, toolName in
                        config.repairToolArguments
                            ? Self.remapSingleKey(rtc, toolName: toolName, tools: config.tools)
                            : rtc
                    })
            },
            constraintRuntime: req.constraintRuntimeConfig,
            activeStops: req.stopSequences,
            thinkStartTag: req.thinkStartTag,
            thinkEndTag: req.thinkEndTag,
            templateOpenedThink: req.templateOpenedThink,
            jsonStopFilter: req.jsonStopFilter,
            computeLogprobs: false,
            topLogprobsCount: 0,
            temperatureForLogprobs: req.parameters.temperature,
            speculativeSession: session)

        let firstTokenFinished = dispatchSampledToken(
            tokenArray,
            processedLogits: nil,
            to: slot,
            processorAlreadyAdvanced: true,
            updateLastTokenArray: true)

        if cachedTokens > 0 {
            req.continuation.yield(StreamChunk(text: "", cachedTokens: cachedTokens))
        }

        StatsAggregator.shared.addPromptTokens(max(0, inputTokens.count - cachedTokens))
        if cachedTokens > 0 {
            StatsAggregator.shared.cacheHit()
        } else {
            StatsAggregator.shared.cacheMiss()
        }

        let replaySummary: String
        if case .qwen = session, let replay = qwenMTPReplayCache {
            replaySummary = " replay_entries=\(replay.count) replay_bytes=\(replay.retainedBytes)"
        } else {
            replaySummary = ""
        }
        print(
            "[\(batchTs())] [\(session.label)-MTPScheduler] Prefilled speculative slot "
                + "req=\(slot.requestId) cached=\(cachedTokens) "
                + "time=\(String(format: "%.3f", prefillTime))s" + replaySummary)
        slots.append(slot)
        if firstTokenFinished {
            finishSlot(at: slots.count - 1)
        }
    }

    nonisolated static func permitsFairBurst(
        count: Int, collectsText: Bool, interleavedRows: Bool,
        cold: Bool, prefixCaching: Bool, continuous: Bool
    ) -> Bool {
        (2...8).contains(count) && collectsText && interleavedRows
            && cold && !prefixCaching && !continuous
    }

    // Leave a nonempty final chunk to prefillOne, including exact multiples.
    nonisolated static func qwenPromptTurn(size: Int, offset: Int, step: Int) -> Range<Int>? {
        guard step > 0, offset >= 0, offset < size, size - offset > step else { return nil }
        return offset..<(offset + step)
    }

    /// Keep the whole rotation for uneven prompts. Restrict the shorter
    /// rotation to cold text jobs with comparable work and bounded steps.
    /// The first wave gets a majority of the slots. A pair starts in order.
    nonisolated static func qwenRotationWidth(
        enabled: Bool, sizes: [Int], steps: [Int]
    ) -> Int {
        let count = sizes.count
        guard enabled, (2...8).contains(count), steps.count == count,
              let step = steps.first, (128...1024).contains(step),
              steps.allSatisfy({ $0 == step }),
              let shortest = sizes.min(), let longest = sizes.max(),
              shortest > step, longest - shortest <= step else { return count }
        return count == 2 ? 1 : count / 2 + 1
    }

    /// Let the GPU process a few full chunks between decode submissions.
    /// Always service the active streams before another request starts sampling.
    nonisolated static func qwenShouldAdvance(
        early: Bool, turns: Int, final: Bool
    ) -> Bool {
        !early || final || turns >= 4
    }

    private struct QwenPrompt {
        let request: PendingRequest
        let cache: [KVCache]
        let start: Date
        var offset = 0
    }

    /// Rotate cold requests in admission order within a bounded window.
    /// Caches stay separate. The last chunk still uses normal sampling, stop
    /// handling and full-prompt processor state. No sampled text is held back.
    private func prefillQwenBurst(_ requests: [PendingRequest], qwen: Qwen4ExpModel) {
        let start = Date()
        var pending = requests.map {
            QwenPrompt(request: $0, cache: model.newCache(parameters: $0.parameters), start: start)
        }
        let width = Self.qwenRotationWidth(
            enabled: earlyBurst, sizes: requests.map { $0.input.text.tokens.size },
            steps: requests.map { $0.parameters.prefillStepSize })
        var turns = 0
        var fence: MLXArray?
        while !pending.isEmpty {
            var job = pending.removeFirst()
            let req = job.request
            if Task.isCancelled || _isShutdown.withLock({ $0 }) || isCancellationRequested(req.id) {
                failPendingRequest(req, error: CancellationError())
                continue
            }
            let turn = Self.qwenPromptTurn(
                size: req.input.text.tokens.size, offset: job.offset, step: req.parameters.prefillStepSize)
            if cacheMode == .independent && !slots.isEmpty {
                turns += 1
                if Self.qwenShouldAdvance(early: width < requests.count, turns: turns, final: turn == nil) {
                    advanceIndependentDecode(phaseAlignment: false)
                    turns = 0
                }
            }
            if let turn {
                let started = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
                let next = qwen.submitPromptChunk(req.input.text, range: turn, cache: job.cache,
                                                  maxTokens: req.parameters.maxTokens)
                if let fence { eval(fence) }
                fence = next
                if let started {
                    executionProfile?.record(.prefillService, rows: 1,
                        nanoseconds: DispatchTime.now().uptimeNanoseconds - started)
                }
                job.offset = turn.upperBound
                // Keep later jobs queued until an earlier job leaves the
                // rotation. Cancellation can shrink it below its initial width.
                pending.insert(job, at: min(width - 1, pending.count))
            } else {
                prefillOne(req, forceIndependentCaches: true, allowDecodeInterleave: false,
                           partial: job)
                fence = nil
            }
        }
        // Release unused MLX scratch allocations at the phase boundary.
        // Live request caches and tokens remain owned by their slots.
        if trimBurst && !slots.isEmpty { Memory.clearCache() }
    }

    /// Prefill a single request (B=1), then merge its cache into the batch.
    private func prefillOne(
        _ req: PendingRequest,
        forceIndependentCaches: Bool = false,
        allowDecodeInterleave: Bool = true,
        partial: QwenPrompt? = nil
    ) {
        // afterChunk may perform nested decode. Do not recreate a retained
        // group between prefill chunks, even when independent admission is on.
        retainedRequestBatch?.suspend()
        defer { retainedRequestBatch?.resume() }
        let profileStart = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
        let nestedDecodeBefore = executionProfile?.independentNanoseconds ?? 0
        defer {
            if let profileStart {
                let nested = (executionProfile?.independentNanoseconds ?? 0) - nestedDecodeBefore
                executionProfile?.record(.prefillService, rows: 1,
                    nanoseconds: BatchExecutionProfile.exclusiveNanoseconds(
                        start: profileStart, end: DispatchTime.now().uptimeNanoseconds, nested: nested))
            }
        }
        var cache = partial?.cache ?? model.newCache(parameters: req.parameters)
        if let sequence = cache.first as? V41Sequence {
            sequence.configureDraftSampling(req.parameters)
            sequence.cancelled = { [weak self, id = req.id] in self?.isCancellationRequested(id) ?? true }
        }
        var generateInput = req.input
        if let partial, partial.offset > 0 {
            generateInput = LMInput(text: req.input.text[partial.offset...])
        }
        var cachedTokens = 0
        var cacheOutcome = "miss"
        var cacheLookupTime: Double? = nil
        var cacheRestoreTime: Double? = nil
        var cacheTrimTime: Double? = nil
        var cacheTruncateTime: Double? = nil
        var cachedPromptOutput: LMOutput?

        // Extract token array for prefix cache lookup
        let inputTokens = req.input.text.tokens.reshaped(-1).asArray(Int.self)
        let isMultimodal = req.input.image != nil || req.input.video != nil
        if isMultimodal {
            cacheOutcome = "multimodal-skip"
        }

        // Prefix cache: restore KV state if available
        if !isMultimodal, let radix = radixCache {
            let tLookup0 = Date.timeIntervalSinceReferenceDate
            let recurrent = Self.requiresReplayBoundarySnapshot(cache)
            let candidateMatch = recurrent
                ? radix.findExactBoundaryMatch(inputTokens)
                : radix.findPrefixMatch(inputTokens)
            let match = MLXPrefixReplayPolicy.validatedRestoreMatch(candidateMatch, cache: cache)
            let prefixLen = match.prefixLen
            let layerStates = match.layerStates
            let layerMetaStates = match.layerMetaStates
            let tLookup1 = Date.timeIntervalSinceReferenceDate
            cacheLookupTime = tLookup1 - tLookup0
            let forcedSuffix = unsafeExactReplaySuffix()
            let exactReplayLogits = MLXPrefixReplayPolicy.exactReplayLogits(
                from: match,
                inputTokenCount: inputTokens.count,
                requiresExactBoundary: recurrent
            )
            // Inlined hasRecurrentLayers(cache): an actor-isolated call would make
            // the compiler treat the non-Sendable `cache` as "sent", conflicting
            // with its later in-actor uses. Inlining keeps it in one region.
            let effectivePrefix = exactReplayLogits == nil
                ? Self.effectiveCachedPrefixLength(
                    matchedPrefix: prefixLen,
                    inputTokenCount: inputTokens.count,
                    hasRecurrentLayers: recurrent,
                    forcedSuffix: forcedSuffix,
                    sourceTokenCount: match.sourceTokenCount,
                    allowsSingletonExtension: MLXPrefixReplayPolicy.allowsSingletonPrefixExtension(modelType: type(of: model))
                )
                : inputTokens.count
            if prefixLen == inputTokens.count && recurrent && forcedSuffix == nil
                && exactReplayLogits == nil && prefixLen > 0 {
                cacheOutcome = "exact-replay-bypass"
            }

            if effectivePrefix > 0, let states = layerStates {
                let tRestore0 = Date.timeIntervalSinceReferenceDate
                let restoredStates = MLXPrefixReplayPolicy.restoredLayerStates(
                    states,
                    cache: cache
                )
                for i in 0..<cache.count where i < restoredStates.count {
                    MLXPrefixReplayPolicy.installLayerState(restoredStates[i], into: &cache[i],
                        sourceBoundary: match.sourceTokenCount)
                    let savedMetaState = layerMetaStates.flatMap { i < $0.count ? $0[i] : nil }
                    if let adjustedMetaState = restoredMetaState(
                        for: cache[i],
                        savedMetaState: savedMetaState
                    ) {
                        cache[i].metaState = adjustedMetaState
                    }
                }
                let tRestore1 = Date.timeIntervalSinceReferenceDate
                for i in 0..<cache.count {
                    let excess = cache[i].offset - effectivePrefix
                    if excess > 0 { cache[i].trim(excess) }
                }
                let tTrim = Date.timeIntervalSinceReferenceDate
                // Physically truncate trimmed cache arrays to eliminate stale data. (#47)
                for i in 0..<cache.count {
                    // Inlined supportsPhysicalTruncation (see note above) to avoid
                    // sending the non-Sendable cache element across a call boundary.
                    if cache[i].isTrimmable && cache[i].offset > 0
                        && !(cache[i] is RotatingKVCache)
                    {
                        cache[i].truncateToOffset()
                    }
                }
                let tRoundtrip = Date.timeIntervalSinceReferenceDate
                let suffixTokens = Array(inputTokens[effectivePrefix...])
                if let exactReplayLogits {
                    cachedPromptOutput = LMOutput(logits: exactReplayLogits)
                    generateInput = req.input
                } else {
                    generateInput = MLXPrefixReplayPolicy.replayInput(
                        from: req.input,
                        effectivePrefix: effectivePrefix
                    )
                }
                cachedTokens = effectivePrefix
                cacheOutcome = "hit"
                cacheRestoreTime = tRestore1 - tRestore0
                cacheTrimTime = tTrim - tRestore1
                cacheTruncateTime = tRoundtrip - tTrim
                logReplayBoundary(inputTokens: inputTokens, effectivePrefix: effectivePrefix)
                DebugLogger.log("[BatchScheduler] Prefix cache hit: \(effectivePrefix)/\(inputTokens.count) tokens cached, processing \(suffixTokens.count) suffix")
                print("[\(batchTs())] [PrefixCache] Prefill: mode=batch | outcome=hit | input_tokens=\(inputTokens.count) | cached_tokens=\(effectivePrefix) | suffix_tokens=\(suffixTokens.count) | radix_entries=\(radix.count) | lookup=\(String(format: "%.6f", cacheLookupTime ?? 0))s | restore=\(String(format: "%.6f", cacheRestoreTime ?? 0))s | trim=\(String(format: "%.6f", cacheTrimTime ?? 0))s | truncate=\(String(format: "%.6f", cacheTruncateTime ?? 0))s")
            }
        }

        let prefillStart = partial?.start ?? Date()

        // Set up per-sequence processor and sampler
        var logitProcessor = req.parameters.processor()
        let logitSampler = req.parameters.sampler()
        // Penalties apply to the complete conversation, including any prefix
        // restored from the radix cache. Seeding from only the uncached suffix
        // changes repetition/presence behavior on a cache hit.
        logitProcessor?.prompt(MLXArray(inputTokens)[.newAxis])

        // Hybrid recurrent state (DeepSeek compressor/indexer, Mamba, and
        // GatedDeltaNet) is not safely rewindable from a longer snapshot.
        // Interior boundaries remain useful for changed suffixes. The complete
        // prompt boundary is captured once, together with its raw logits,
        // after prefill below; do not also copy the prompt-minus-one boundary.
        let shouldCaptureReplayBoundary = Self.shouldCaptureReplayBoundary(
            prefixCacheEnabled: radixCache != nil,
            hasRecurrentLayers: Self.requiresReplayBoundarySnapshot(cache),
            isMultimodal: isMultimodal,
            inputTokenCount: inputTokens.count)
        var prefixCacheTokens: [Int]? = shouldCaptureReplayBoundary ? [] : nil
        var prefixCacheStates: [[MLXArray]]? = nil
        var prefixCacheMetaStates: [[String]]? = nil
        let result: LMOutput
        // Preserve cold cohort formation and the no-competing-request path.
        // Otherwise decoding the first newly admitted row while prefilling its
        // peers unnecessarily destroys their equal-position batch eligibility.
        let interleave = enablesPrefillInterleave && forceIndependentCaches && !isMultimodal
            && allowDecodeInterleave && !slots.isEmpty && !inputTokens.isEmpty
            && (type(of: model) != Qwen4ExpVL.self
                || (Self.isOrdinaryVLMTextAdmission(
                        input: req.input, usesSpeculativeSession: req.usesSpeculativeSession)
                    && slots.allSatisfy {
                        Self.permitsContinuousVLMTextSlot(
                            permitsDecodeGroup: $0.permitsUniformDecodeGroup,
                            hasModelState: $0.modelState != nil,
                            hasSpeculativeSession: $0.speculativeSession != nil,
                            hasRequestCaches: !$0.prefillCaches.isEmpty)
                    }))
        if let cachedPromptOutput {
            result = cachedPromptOutput
            // The restored radix entry already owns an immutable snapshot.
            // Avoid copying the same prompt state again when this slot finishes.
            prefixCacheStates = []
            prefixCacheMetaStates = []
        } else if shouldCaptureReplayBoundary || interleave {
            let finalBoundary = inputTokens.count - 1
            let capture: ((Int, [[MLXArray]], [[String]]) -> Void)? = shouldCaptureReplayBoundary
                ? { boundary, states, metadata in
                    if boundary < finalBoundary {
                        self.radixCache?.insert(tokens: Array(inputTokens.prefix(boundary)),
                            layerStates: states, layerMetaStates: metadata,
                            statesAreIndependentSnapshots: true)
                    }
                } : nil
            // The prefilling request is reserved but is not in `slots` until
            // its final logits and state are ready. This is one synchronous
            // scheduler stack, not a second model owner or recursive admission.
            // Same-thread chunk/decode hook design informed by David Dalcu's
            // MIT-licensed mlx-serve (src/generate.zig, src/scheduler.zig).
            let interleaveStepsBefore = independentDecodeSteps
            let afterChunk: ((Range<Int>) -> Void)? = interleave ? { _ in
                if self.cacheMode == .independent && !self.slots.isEmpty {
                    self.advanceIndependentDecode()
                }
            } : nil
            do {
                let prepared = try MLXReplayPrefill.prepareWithSnapshot(
                    model: model, cache: cache, inputTokens: inputTokens,
                    restoredPrefix: cachedTokens, prefillStepSize: req.parameters.prefillStepSize,
                    promptSnapshotBackoffTokens: qwenARReplayBackoffTokens,
                    retainCoarseAnchor: qwenARReplayCoarseAnchor,
                    captureCoarseAnchorInline: qwenARReplayInlineAnchor,
                    captureFinalSnapshot: false,
                    captureFinalCheckpoint: !shouldCaptureReplayBoundary,
                    checkpoint: capture,
                    checkCancellation: {
                        if self.isCancellationRequested(req.id) || self._isShutdown.withLock({ $0 }) {
                            throw CancellationError()
                        }
                    },
                    didCompleteChunk: afterChunk)
                result = prepared.output
                let interleavedChunks = independentDecodeSteps - interleaveStepsBefore
                if interleavedChunks > 0 {
                    // Audit opt-in activation once per admission, not per token.
                    print("[BatchScheduler] Prefill/decode interleave: chunks=\(interleavedChunks)")
                }
                if prepared.inlineCheckpointCount > 0 {
                    // One line per successful opt-in capture, never per token.
                    // Keep activation auditable without enabling hot-loop debug logging.
                    print("[BatchScheduler] Inline AR prefill checkpoints: captured=\(prepared.inlineCheckpointCount)")
                }
                // Unknown extra continuation state cannot be stored in radix.
                if result.state != nil { prefixCacheTokens = [] }
            } catch {
                failPendingRequest(req, error: error)
                return
            }
        } else {
            do {
                switch try model.prepare(
                    generateInput,
                    cache: cache,
                    windowSize: req.parameters.prefillStepSize)
                {
                case .tokens(let remaining):
                    let hostTokenIDs = model.consumesHostTokenIDs
                        ? remaining.tokens.reshaped(-1).asArray(Int.self)
                        : nil
                    result = model(
                        remaining[text: .newAxis],
                        cache: cache,
                        state: nil,
                        hostTokenIDs: hostTokenIDs)
                case .logits(let preparedOutput):
                    result = preparedOutput
                }
            } catch {
                failPendingRequest(req, error: error)
                return
            }
        }

        if shouldCaptureReplayBoundary && cachedPromptOutput == nil && result.state == nil {
            // Capture the state after the complete prompt, before the sampled
            // token is fed back into the model. Pair it with final-position raw
            // logits so exact replay can recover the same first-token decision.
            // Publish now so later admissions can reuse it while this request
            // is still decoding; RadixTreeCache snapshots all supplied arrays.
            let states = MLXPrefixReplayPolicy.snapshotLayerStates(cache)
            radixCache?.insert(
                tokens: inputTokens,
                layerStates: states,
                layerMetaStates: cache.map { $0.metaState },
                promptLogits: MLXPrefixReplayPolicy.promptBoundaryLogits(result.logits),
                statesAreIndependentSnapshots: true
            )
            prefixCacheTokens = []
            prefixCacheStates = []
            prefixCacheMetaStates = []
        }

        // Extract last-position logits and sample first token.
        // Use [0, -1, 0...] to collapse batch dim → [vocabSize] (scalar sample output).
        // This matches decode path (logits[i] → [vocabSize]) so stacked() shapes agree.
        let logits = result.logits[0, -1, 0...]
        let processed = logitProcessor?.process(logits: logits) ?? logits
        let tokenArray = logitSampler.sample(logits: processed)
        logitProcessor?.didSample(token: tokenArray)

        // Materialize cache and token
        var evalArrays: [MLXArray] = [tokenArray]
        evalArrays.append(contentsOf: cache.flatMap { $0.innerState() })
        if let s = result.state?.crossAttentionStates { evalArrays.append(s) }
        if let s = result.state?.positionDeltas { evalArrays.append(s) }
        eval(evalArrays)

        let firstToken = tokenArray.item(Int.self)
        let prefillTime = Date().timeIntervalSince(prefillStart)

        let unsupportedCacheTypes = cache.compactMap { layerCache -> String? in
            Self.supportsDenseBatchMerge(layerCache)
                ? nil
                : String(describing: type(of: layerCache))
        }
        let usesIndependentCaches = forceIndependentCaches
            || !unsupportedCacheTypes.isEmpty
        if usesIndependentCaches {
            let types = Array(Set(unsupportedCacheTypes)).sorted().joined(separator: ",")
            let reason = types.isEmpty
                ? "non-uniform offsets or multimodal positions"
                : "unsupported cache types: \(types)"
            if case .empty = cacheMode {
                cacheMode = .independent
            } else if case .independent = cacheMode {
                // All slots for one loaded model share the same cache family.
            } else {
                preconditionFailure(
                    "Cannot mix dense and native cache cohorts for one loaded model")
            }
            print(
                "[\(batchTs())] [BatchScheduler] Dense batch cache bypassed "
                    + "(\(reason)) — retaining native request caches")
        } else {
            mergeCacheIntoBatch(individualCache: cache, modelState: result.state)
        }

        // Only count the un-cached suffix in prompt_tokens_total so the
        // counter reflects tokens the GPU actually prefilled, not tokens
        // served from the radix cache. This matches vLLM semantics.
        let suffixPromptTokens = max(0, inputTokens.count - cachedTokens)
        StatsAggregator.shared.addPromptTokens(suffixPromptTokens)
        if cachedTokens > 0 {
            StatsAggregator.shared.cacheHit()
        } else if !isMultimodal {
            StatsAggregator.shared.cacheMiss()
        }

        let slot = SlotState(
            id: req.id,
            requestId: req.requestId,
            continuation: req.continuation,
            promptTokenCount: inputTokens.count,
            queuedAt: req.queuedAt,
            startTime: prefillStart,
            prefillTime: prefillTime,
            inputTokens: inputTokens,
            cachedTokens: cachedTokens,
            prefillCaches: cache,
            // Media-conditioned state must never be restored from a text-only
            // radix key. An empty key also prevents finishSlot from storing it.
            prefixCacheTokens: isMultimodal || radixCache == nil ? [] : prefixCacheTokens,
            prefixCacheStates: prefixCacheStates,
            prefixCacheMetaStates: prefixCacheMetaStates,
            modelState: result.state,
            lastTokenId: firstToken,
            lastTokenArray: tokenArray,  // already eval'd — used as model input for first decode step
            sampler: logitSampler,
            processor: logitProcessor,
            detokenizer: NaiveStreamingDetokenizer(tokenizer: tokenizer),
            maxTokens: req.parameters.maxTokens,
            ignoreEndOfSequence: req.ignoreEndOfSequence,
            toolRuntime: req.toolCallRuntimeConfig.map { config in
                ToolCallStreamingRuntime(
                    toolCallStartTag: config.startTag,
                    toolCallEndTag: config.endTag,
                    toolCallParser: config.parser,
                    tools: config.tools,
                    repairToolArguments: config.repairToolArguments,
                    applyFixToolArgs: { rtc in
                        config.repairToolArguments
                            ? Self.applyFixToolArgs(rtc, tools: config.tools)
                            : rtc
                    },
                    remapSingleKey: { key, toolName in
                        config.repairToolArguments
                            ? Self.remapSingleKey(key, toolName: toolName, tools: config.tools)
                            : key
                    }
                )
            },
            constraintRuntime: req.constraintRuntimeConfig,
            activeStops: req.stopSequences,
            thinkStartTag: req.thinkStartTag,
            thinkEndTag: req.thinkEndTag,
            templateOpenedThink: req.templateOpenedThink,
            jsonStopFilter: req.jsonStopFilter,
            computeLogprobs: req.parameters.computeLogprobs,
            topLogprobsCount: req.parameters.topLogprobsCount,
            temperatureForLogprobs: req.parameters.temperature
        )

        let firstTokenFinished = dispatchSampledToken(
            tokenArray,
            processedLogits: slot.computeLogprobs ? processed : nil,
            to: slot,
            processorAlreadyAdvanced: true,
            updateLastTokenArray: true)

        // Emit cached token count so the controller can include it in usage
        if cachedTokens > 0 {
            req.continuation.yield(StreamChunk(text: "", cachedTokens: cachedTokens))
        }
        if let constraintRuntime = req.constraintRuntimeConfig {
            DebugLogger.log("[BatchScheduler] Constrained slot \(slot.id.uuidString.prefix(8)) mode=\(constraintRuntime.mode)")
        }
        let radixEntries = radixCache.map { String($0.count) } ?? "nil"
        print("[\(batchTs())] [PrefixCache] Prefill complete: mode=batch | outcome=\(cacheOutcome) | input_tokens=\(inputTokens.count) | cached_tokens=\(cachedTokens) | suffix_tokens=\(inputTokens.count - cachedTokens) | radix_entries=\(radixEntries) | lookup=\(String(format: "%.6f", cacheLookupTime ?? 0))s | prefill=\(String(format: "%.3f", prefillTime))s")
        logCacheProfile(
            phase: "restore",
            mode: "batch",
            outcome: cacheOutcome,
            inputTokenCount: inputTokens.count,
            cachedTokenCount: cachedTokens,
            promptTime: prefillTime,
            lookupTime: cacheLookupTime,
            restoreTime: cacheRestoreTime,
            trimTime: cacheTrimTime,
            truncateTime: cacheTruncateTime
        )
        print("[\(batchTs())] [ChunkStats] stage=preliminary | stream=true | cached_tokens=\(cachedTokens) | prompt_tokens=pending | completion_tokens=pending | prompt_time=pending | generate_time=pending")

        slot.permitsUniformDecodeGroup = Self.permitsQwenDecodeGroup(
            enabled: enablesUniformDecodeGroups, independentCaches: forceIndependentCaches,
            isMultimodal: isMultimodal, hasModelState: result.state != nil)
        slots.append(slot)
        if slot.permitsUniformDecodeGroup { needsUniformDecodeGrouping = true }
        if firstTokenFinished {
            finishSlot(at: slots.count - 1)
            return
        }
        DebugLogger.log("[BatchScheduler] Prefilled slot req=\(slot.requestId) (B=\(slots.count), \(cachedTokens > 0 ? "cache hit \(cachedTokens) tokens" : "full prefill"), \(String(format: "%.0f", prefillTime * 1000))ms)")
    }

    // MARK: - Native-cache cohort decode

    /// Keep graph reclamation and token accounting identical for outer-loop
    /// ticks and ticks between prefill chunks. Otherwise long admissions can
    /// bypass the safety intervals even though their output is being streamed.
    private func advanceIndependentDecode(phaseAlignment: Bool = true) {
        let tickStart = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
        let profileRows = slots.count
        let activeCount = decodeIndependentSlots(phaseAlignment: phaseAlignment)
        let profileStart = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
        totalTokensGenerated += activeCount
        if activeCount > 0, totalTokensGenerated % 1024 < activeCount {
            Memory.clearCache()
        }
        if independentDecodeSteps % 512 == 0 {
            eval(slots.flatMap { $0.prefillCaches.flatMap { $0.innerState() } }
                + uniformDecodeGroups.flatMap { $0.caches.flatMap { $0.innerState() } })
        }
        independentDecodeSteps += 1
        if let profileStart {
            executionProfile?.record(.independentMaintenance, rows: activeCount,
                nanoseconds: DispatchTime.now().uptimeNanoseconds - profileStart)
        }
        if let tickStart {
            executionProfile?.record(.independentTotal, rows: profileRows,
                nanoseconds: DispatchTime.now().uptimeNanoseconds - tickStart)
        }
    }

    private func prepareUniformDecodeGroups() {
        guard enablesUniformDecodeGroups, !enablesRequestOwnedDecodeBatch,
              needsUniformDecodeGrouping else { return }
        retainedRequestBatch?.reset()
        needsUniformDecodeGrouping = false
        let candidates = slots.filter {
            $0.permitsUniformDecodeGroup && !groupedSlotIDs.contains($0.id) && $0.modelState == nil
                && $0.speculativeSession == nil && !$0.prefillCaches.isEmpty
        }
        for indices in UniformDecodeGroup.compatibleIndices(candidates.map(\.prefillCaches)) {
            let members = indices.map { candidates[$0] }
            guard let group = UniformDecodeGroup(
                slotIDs: members.map(\.id), requestCaches: members.map(\.prefillCaches))
            else { continue }
            uniformDecodeGroups.append(group)
            groupedSlotIDs.formUnion(group.slotIDs)
            // Do not retain a second, obsolete set of live recurrent/KV caches.
            // Prefix snapshots have separate ownership and are left untouched.
            for member in members { member.prefillCaches.removeAll() }
            print("[BatchScheduler] Compatible decode group: rows=\(group.slotIDs.count)")
        }
    }

    /// Advance every active request that owns a model-specific cache by one
    /// token. Graphs are built with each concrete cache intact, then submitted
    /// together so requests make fair progress without unsafe state coercion.
    /// This is the fail-closed concurrency path for hybrid or custom caches;
    /// architecture-specific dense adapters can still replace it later.
    @discardableResult
    private func decodeIndependentSlots(phaseAlignment: Bool) -> Int {
        var cancelledIndices = slots.indices.filter {
            isCancellationRequested(slots[$0].id)
        }
        for index in cancelledIndices.sorted().reversed() {
            finishSlot(at: index)
        }
        cancelledIndices.removeAll(keepingCapacity: true)
        if model is DeepseekV41Model {
            // Reject an exhausted request before it can advance a peer's
            // draft window or begin a shared verifier pass.
            for i in slots.indices.reversed() {
                let slot = slots[i]
                if let cache = slot.prefillCaches.first as? V41Sequence,
                   let error = cache.decodeError(for: slot.lastTokenId) {
                    failDeepseekSlot(at: i, error: error)
                }
            }
        }
        guard !slots.isEmpty else { retainedRequestBatch?.reset(); return 0 }
        var profileLap = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
        prepareUniformDecodeGroups()

        var groupedLogits: [UUID: MLXArray] = [:]
        if interleaveQwenDecodeRows, slots.count > 1, let qwen = model as? Qwen4ExpModel,
           slots.allSatisfy({ $0.modelState == nil && $0.speculativeSession == nil }),
           let logits = qwen.decodeInterleavedRows(
               tokens: slots.map(\.lastTokenId), caches: slots.map(\.prefillCaches))
        {
            for (slot, row) in zip(slots, logits) { groupedLogits[slot.id] = row }
        }
        var heldDeepseek = Set<UUID>()
        if let deepseek = model as? DeepseekV41Model, slots.count > 1 {
            let sequences = slots.compactMap { $0.prefillCaches.first as? V41Sequence }
            if sequences.count == slots.count {
                do {
                    // Drain already verified rows before starting another expensive
                    // forward. This keeps draft/target passes together across clients.
                    let ready = DeepseekV41Model.alignDrafts ? slots.indices.filter {
                        sequences[$0].alreadyVerified(slots[$0].lastTokenId)
                    } : []
                    let selected = ready.isEmpty ? Array(slots.indices) : ready
                    if !ready.isEmpty {
                        for i in slots.indices where !ready.contains(i) { heldDeepseek.insert(slots[i].id) }
                    }
                    let rows = try deepseek.decodeBatch(
                        tokens: selected.map { slots[$0].lastTokenId }, sequences: selected.map { sequences[$0] })
                    for (i, logits) in zip(selected, rows) { groupedLogits[slots[i].id] = logits }
                    if requestOwnedBatchRowsSeen.insert(slots.count).inserted {
                        print("[BatchScheduler] DeepSeek V4.1 request-owned decode rows=\(slots.count)")
                    }
                } catch {
                    for index in slots.indices.reversed() where !heldDeepseek.contains(slots[index].id) {
                        failDeepseekSlot(at: index, error: error)
                    }
                    return 0
                }
            }
        }
        if enablesRequestOwnedDecodeBatch, let adapter = model as? any RequestOwnedDecodeBatchModel {
            let candidates = slots.filter {
                $0.permitsUniformDecodeGroup && $0.modelState == nil && $0.speculativeSession == nil
                    && !$0.prefillCaches.isEmpty
            }
            let output: LMOutput?
            if candidates.count > 1 {
                let caches = candidates.map(\.prefillCaches)
                if let retainedAdapter = adapter as? any RetainedRequestOwnedDecodeBatchModel,
                   let retained = retainedRequestBatch?.prepare(rowIDs: candidates.map(\.id), caches: caches) {
                    output = retainedAdapter.decodeRequestBatch(
                        tokens: candidates.map(\.lastTokenId), caches: caches, state: retained)
                } else {
                    retainedRequestBatch?.reset()
                    output = adapter.decodeRequestBatch(tokens: candidates.map(\.lastTokenId), caches: caches)
                }
            } else {
                retainedRequestBatch?.reset()
                output = nil
            }
            if let output {
                precondition(output.state == nil, "Request-owned decode adapter omitted model state")
                for (row, member) in candidates.enumerated() {
                    groupedLogits[member.id] = output.logits[row, -1, 0...]
                }
                uniformGroupForwardCalls += 1
                uniformGroupSlotSteps += candidates.count
                if requestOwnedBatchRowsSeen.insert(candidates.count).inserted {
                    print("[BatchScheduler] Request-owned mixed-position decode: rows=\(candidates.count)")
                }
            } else {
                retainedRequestBatch?.reset()
            }
        } else {
            retainedRequestBatch?.reset()
        }
        if !uniformDecodeGroups.isEmpty {
            retainedRequestBatch?.reset()
            let byID = Dictionary(uniqueKeysWithValues: slots.map { ($0.id, $0) })
            for group in uniformDecodeGroups {
                let members = group.slotIDs.map { byID[$0]! }
                let tokens = stacked(members.map { $0.lastTokenArray.reshaped([]) })
                    .reshaped(members.count, 1)
                let output = model(
                    LMInput.Text(tokens: tokens), cache: group.caches, state: nil,
                    hostTokenIDs: model.consumesHostTokenIDs ? members.map(\.lastTokenId) : nil)
                // Opt-in Qwen text continuation (bare or vision-wrapped) keeps
                // state in concrete caches. Media/stateful slots are excluded.
                precondition(output.state == nil, "Uniform decode adapter omitted model state")
                for (row, member) in members.enumerated() {
                    groupedLogits[member.id] = output.logits[row, -1, 0...]
                }
                uniformGroupForwardCalls += 1
                uniformGroupSlotSteps += members.count
            }
        }

        let activeSlotIDs = slots.map(\.id)
        var sampledTokens: [MLXArray] = []
        var sampledLogits: [MLXArray?] = []
        sampledTokens.reserveCapacity(slots.count)
        sampledLogits.reserveCapacity(slots.count)

        var sharedQwenTokens: [UUID: Int] = [:]
        var heldQwenSlotIDs = Set<UUID>()
        if qwenMTPSharedVerification {
            let cohortStart = qwenMTPCohortDepth == nil ? nil : DispatchTime.now().uptimeNanoseconds
            let candidates = slots.compactMap { slot -> (slot: SlotState, session: Qwen4ExpMTPSession)? in
                guard !isCancellationRequested(slot.id),
                      case .qwen(let session) = slot.speculativeSession else { return nil }
                return (slot, session)
            }
            if qwenMTPPhaseAlignment && phaseAlignment {
                let heldIndices = Self.qwenMTPBoundaryHoldIndices(
                    candidates.map { $0.session.isAtVerificationBoundary })
                heldQwenSlotIDs = Set(heldIndices.map { candidates[$0].slot.id })
                qwenMTPHeldTokenTicks += heldQwenSlotIDs.count
            }
            let advancingCandidates = candidates.filter { !heldQwenSlotIDs.contains($0.slot.id) }
            if let controller = qwenMTPCohortDepth {
                let depth = controller.depth(activeRows: candidates.count)
                for candidate in candidates { candidate.session.selectCohortDepth(depth) }
            }
            qwenMTPPersistentState?.prune(activeRows: Set(candidates.map { $0.session.stateIdentity }))
            let preRepairStart = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
            if qwenMTPSharedHead {
                let repaired = Qwen4ExpMTPSession.prepareCompatibleHeadRepairs(
                    candidates.map(\.session), maximumRows: qwenMTPSubmissionWindow)
                qwenMTPSharedRepairRows += repaired.rows
            }
            if let preRepairStart {
                executionProfile?.record(.qwenMTPPreRepair, rows: candidates.count,
                    nanoseconds: DispatchTime.now().uptimeNanoseconds - preRepairStart)
            }
            for indices in Qwen4ExpMTPSession.compatibleVerificationGroups(
                advancingCandidates.map(\.session), maximumRows: qwenMTPSubmissionWindow,
                independentAttention: qwenMTPIndependentAttention)
            {
                let members = indices.map { advancingCandidates[$0] }.filter { !isCancellationRequested($0.slot.id) }
                let sessions = members.map(\.session)
                var qwenLap = executionProfile == nil ? nil : DispatchTime.now().uptimeNanoseconds
                let measureDepth = qwenMTPAdaptiveDepth || qwenMTPCohortDepth != nil
                let cyclesBefore = measureDepth ? sessions.map(\.verificationCycleCount) : []
                if qwenMTPSharedHead {
                    qwenMTPSharedDraftRows += Qwen4ExpMTPSession.prepareCompatibleDraftBatch(sessions)
                }
                for session in sessions { session.prepareDraftTokens() }
                if let qwenLapStart = qwenLap {
                    let now = DispatchTime.now().uptimeNanoseconds
                    executionProfile?.record(.qwenMTPDraft, rows: sessions.count,
                        nanoseconds: now - qwenLapStart)
                    qwenLap = now
                }
                if measureDepth {
                    for (i, session) in sessions.enumerated() where session.verificationCycleCount > cyclesBefore[i] {
                        qwenMTPDepthCycles[session.activeDraftDepth, default: 0] += 1
                    }
                }
                let shared = Qwen4ExpMTPSession.prepareCompatibleVerificationBatches(
                    sessions, independentAttention: qwenMTPIndependentAttention,
                    sharedVocabularyProjection: qwenMTPSharedVocabulary,
                    deferMappedPLEHostTokenIDs: qwenMTPSharedDeferredPLEIDs,
                    maximumRows: qwenMTPSubmissionWindow, persistentState: qwenMTPPersistentState)
                qwenMTPSharedVerificationBatches += shared.batches
                qwenMTPSharedVerificationRows += shared.rows
                if let qwenLapStart = qwenLap {
                    let now = DispatchTime.now().uptimeNanoseconds
                    executionProfile?.record(.qwenMTPVerify, rows: sessions.count,
                        nanoseconds: now - qwenLapStart)
                    qwenLap = now
                }
                if qwenMTPSharedHead {
                    for session in sessions {
                        if session.prepareNextToken() { qwenMTPPreparedCycles += 1 }
                        session.resolvePreparedVerification()
                    }
                    qwenMTPSharedRepairRows += Qwen4ExpMTPSession.prepareCompatibleHeadRepairs(
                        sessions, maximumRows: qwenMTPSubmissionWindow).rows
                }
                if let qwenLapStart = qwenLap {
                    let now = DispatchTime.now().uptimeNanoseconds
                    executionProfile?.record(.qwenMTPResolveRepair, rows: sessions.count,
                        nanoseconds: now - qwenLapStart)
                    qwenLap = now
                }
                for member in members {
                    if member.session.prepareNextToken() { qwenMTPPreparedCycles += 1 }
                    if let token = member.session.nextToken() { sharedQwenTokens[member.slot.id] = token }
                }
                if let qwenLapStart = qwenLap {
                    executionProfile?.record(.qwenMTPReadout, rows: sessions.count,
                        nanoseconds: DispatchTime.now().uptimeNanoseconds - qwenLapStart)
                }
                // All decisions in this bounded group are consumed before
                // submitting another group. Only token IDs are staged for the
                // existing ordered output dispatcher; never reorder its slots.
            }
            if let cohortStart {
                qwenMTPCohortDepth?.observe(activeRows: candidates.count,
                    emittedTokens: sharedQwenTokens.count,
                    elapsedSeconds: Double(DispatchTime.now().uptimeNanoseconds - cohortStart) / 1e9)
            }
        }

        for (slotIndex, slot) in slots.enumerated() {
            if !qwenMTPSharedVerification, qwenMTPSubmissionWindow > 1,
               slotIndex.isMultiple(of: qwenMTPSubmissionWindow)
            {
                // No suspension inside this bounded window. Request-owned
                // verification/repair state is consumed below in slot order;
                // AR and other model sessions retain their existing path.
                let window = slotIndex..<min(slots.count, slotIndex + qwenMTPSubmissionWindow)
                // Queue every head before every target in the window. Otherwise
                // the next request's PLE host read waits behind the preceding
                // target verifier and collapses the intended overlap.
                for ahead in window {
                    let candidate = slots[ahead]
                    if !isCancellationRequested(candidate.id),
                       case .qwen(let session) = candidate.speculativeSession
                    {
                        session.prepareDraftTokens()
                    }
                }
                for ahead in window {
                    let candidate = slots[ahead]
                    if !isCancellationRequested(candidate.id),
                       case .qwen(let session) = candidate.speculativeSession
                    {
                        if session.prepareNextToken() { qwenMTPPreparedCycles += 1 }
                    }
                }
            }
            if heldDeepseek.contains(slot.id) {
                sampledTokens.append(MLXArray(Int32(0)))
                sampledLogits.append(nil)
            } else if let token = sharedQwenTokens[slot.id] {
                sampledTokens.append(MLXArray(Int32(token)))
                sampledLogits.append(nil)
            } else if qwenMTPSharedVerification,
                      heldQwenSlotIDs.contains(slot.id) || isCancellationRequested(slot.id),
                      case .qwen = slot.speculativeSession {
                // The dispatcher skips held rows and checks cancellation before
                // consuming this placeholder; neither emits or counts a token.
                sampledTokens.append(MLXArray(Int32(0)))
                sampledLogits.append(nil)
            } else if let session = slot.speculativeSession,
               let token = session.nextToken()
            {
                sampledTokens.append(MLXArray(Int32(token)))
                sampledLogits.append(nil)
            } else if slot.speculativeSession == nil {
                let logits: MLXArray
                if let batched = groupedLogits[slot.id] {
                    logits = batched
                } else {
                    retainedRequestBatch?.reset()
                    let input = LMInput.Text(tokens: slot.lastTokenArray.reshaped([1, 1]))
                    let output = model(
                        input, cache: slot.prefillCaches, state: slot.modelState,
                        hostTokenIDs: model.consumesHostTokenIDs ? [slot.lastTokenId] : nil)
                    slot.modelState = output.state
                    logits = output.logits[0, -1, 0...]
                }
                // Preserve per-request sampling order even when forwards are
                // grouped; processors, grammar matchers and RNGs stay separate.
                let processed = slot.processor?.process(logits: logits) ?? logits
                let sampled = slot.sampler.sample(logits: processed)
                sampledTokens.append(sampled)
                sampledLogits.append(slot.computeLogprobs ? processed : nil)
            } else {
                preconditionFailure("Speculative session ended without a token")
            }
        }

        asyncEval(sampledTokens)
        if let start = profileLap {
            let now = DispatchTime.now().uptimeNanoseconds
            executionProfile?.record(.independentGraphSubmit, rows: activeSlotIDs.count,
                nanoseconds: now - start)
            profileLap = now
        }

        var completedIndices: [Int] = []
        for requestIndex in activeSlotIDs.indices {
            guard let slotIndex = slots.firstIndex(where: {
                $0.id == activeSlotIDs[requestIndex]
            }) else { continue }
            let slot = slots[slotIndex]

            if isCancellationRequested(slot.id) {
                completedIndices.append(slotIndex)
                continue
            }
            if (slot.prefillCaches.first as? V41Sequence)?.failure != nil {
                completedIndices.append(slotIndex)
                continue
            }
            if heldQwenSlotIDs.contains(slot.id) || heldDeepseek.contains(slot.id) { continue }
            let tokenArray = sampledTokens[requestIndex]
            if dispatchSampledToken(
                tokenArray,
                processedLogits: sampledLogits[requestIndex],
                to: slot,
                processorAlreadyAdvanced: false,
                updateLastTokenArray: true)
            {
                completedIndices.append(slotIndex)
            }
        }

        if let start = profileLap {
            let now = DispatchTime.now().uptimeNanoseconds
            executionProfile?.record(.independentReadout, rows: activeSlotIDs.count,
                nanoseconds: now - start)
            profileLap = now
        }
        for index in Set(completedIndices).sorted().reversed() {
            if let error = (slots[index].prefillCaches.first as? V41Sequence)?.failure {
                failDeepseekSlot(at: index, error: error)
            } else {
                finishSlot(at: index)
            }
        }
        if let start = profileLap {
            executionProfile?.record(.independentRetire, rows: activeSlotIDs.count,
                nanoseconds: DispatchTime.now().uptimeNanoseconds - start)
        }
        return activeSlotIDs.count - heldQwenSlotIDs.count - heldDeepseek.count
    }

    // MARK: - Batched Prefill

    /// Prefill multiple requests in a single batched forward pass (B=N).
    ///
    /// All requests must have fresh (empty) caches — no prefix cache hits.
    /// Uses left-padding to handle variable-length prompts in a dense array.
    /// `BatchKVCacheSimple` handles attention mask creation; `MambaCache` handles SSM masks.
    ///
    /// For cold-start concurrent arrivals (the primary use case), this replaces
    /// N sequential B=1 prefills with a single B=N forward pass.
    private func prefillBatch(_ requests: [PendingRequest]) {
        retainedRequestBatch?.suspend()
        defer { retainedRequestBatch?.resume() }
        let B = requests.count
        guard B > 0 else { return }

        // Verify cache types support batching
        let templateCache = model.newCache(parameters: requests[0].parameters)
        // Models with RotatingKVCache layers (Gemma 4) use individual prefill + merge.
        // MLX's lazy graph overflows SmallVector during batched prefill eval with
        // BatchRotatingKVCache. The decode loop handles them correctly in batch.
        // Individual prefill adds <1% overhead (63ms for 15 requests vs 17s decode).
        let hasRotatingLayers = templateCache.contains { $0 is RotatingKVCache }
        let hasDeepseekHybridLayers = templateCache.contains { $0 is DeepseekV4Cache }
        let requiresUniformOffsets = templateCache.contains { $0 is UniformBatchKVCache }
        let canBatch = !hasRotatingLayers
            && !hasDeepseekHybridLayers
            && !requiresUniformOffsets
            && templateCache.allSatisfy(Self.supportsDenseBatchMerge)
        if !canBatch {
            for req in requests { prefillOne(req) }
            return
        }

        let prefillStart = Date()

        // Phase 1: Prepare per-request data
        var allInputTokens: [[Int]] = []
        var logitProcessors: [LogitProcessor?] = []
        var logitSamplers: [LogitSampler] = []

        for req in requests {
            let inputTokens = req.input.text.tokens.reshaped(-1).asArray(Int.self)
            allInputTokens.append(inputTokens)

            var processor = req.parameters.processor()
            let sampler = req.parameters.sampler()
            processor?.prompt(req.input.text.tokens)
            logitProcessors.append(processor)
            logitSamplers.append(sampler)
        }

        // Phase 2: Left-pad and stack
        let lengths = allInputTokens.map { $0.count }
        let maxLen = lengths.max()!
        var leftPads: [Int] = []
        var paddedTokenRows: [[Int32]] = []

        for tokens in allInputTokens {
            let pad = maxLen - tokens.count
            leftPads.append(pad)
            paddedTokenRows.append(Array(repeating: Int32(0), count: pad) + tokens.map { Int32($0) })
        }

        let batchTokens = stacked(paddedTokenRows.map { MLXArray($0) })  // [B, maxLen]

        // Phase 3: Create batched caches
        // Attention layers -> BatchKVCacheSimple with leftPadding (handles causal+padding masks)
        // SSM layers -> MambaCache with leftPadding (handles SSM masks)
        // CacheList layers -> BatchCacheList (batches each sub-cache independently)
        let prefillCaches: [KVCache] = templateCache.map { layerCache in
            if let cl = layerCache as? CacheList {
                return BatchCacheList.forPrefill(template: cl, batchSize: B, leftPadding: leftPads) as KVCache
            } else if layerCache is ArraysCache {
                return MambaCache(leftPadding: leftPads) as KVCache
            } else if let rc = layerCache as? RotatingKVCache, rc.isBatchable {
                return BatchRotatingKVCache(batchSize: B, leftPadding: leftPads,
                                            maxCacheSize: rc.cacheSize, keep: rc.keepCount) as KVCache
            } else {
                return BatchKVCacheSimple(batchSize: B, leftPadding: leftPads) as KVCache
            }
        }

        // Phase 4: Single model forward pass
        if ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1" {
            print("[prefillBatch] B=\(B) maxLen=\(maxLen) tokens=\(batchTokens.shape) caches=\(prefillCaches.count) types=\(prefillCaches.prefix(3).map { type(of: $0) })")
            fflush(stdout)
        }
        let input = LMInput.Text(tokens: batchTokens)
        let result = model(
            input,
            cache: prefillCaches,
            state: nil,
            hostTokenIDs: model.consumesHostTokenIDs
                ? paddedTokenRows.flatMap { $0.map(Int.init) }
                : nil)

        // Phase 5: Per-request logit processing and sampling
        // With left-padding, position -1 is the last real token for all sequences
        let logits = result.logits  // [B, maxLen, vocabSize]
        var tokenArrays: [MLXArray] = []
        var processedLogits: [MLXArray] = []

        for i in 0..<B {
            let seqLogits = logits[i, -1, 0...]
            let processed = logitProcessors[i]?.process(logits: seqLogits) ?? seqLogits
            let tokenArray = logitSamplers[i].sample(logits: processed)
            logitProcessors[i]?.didSample(token: tokenArray)
            tokenArrays.append(tokenArray)
            processedLogits.append(processed)
        }

        // Materialize caches and tokens (MLX eval for GPU synchronization)
        var evalArrays: [MLXArray] = tokenArrays
        evalArrays.append(contentsOf: prefillCaches.flatMap { $0.innerState() })
        if let s = result.state?.crossAttentionStates { evalArrays.append(s) }
        if let s = result.state?.positionDeltas { evalArrays.append(s) }
        MLX.eval(evalArrays)

        let prefillTime = Date().timeIntervalSince(prefillStart)

        // Phase 6: Extract individual caches per request (for prefix cache save in finishSlot)
        var perRequestCaches: [[KVCache]] = (0..<B).map { _ in [KVCache]() }
        for cache in prefillCaches {
            if let bclCache = cache as? BatchCacheList {
                for i in 0..<B {
                    perRequestCaches[i].append(bclCache.extract(i) as KVCache)
                }
            } else if let brcCache = cache as? BatchRotatingKVCache {
                for i in 0..<B {
                    let (k, v, tokenCount) = brcCache.extract(i)
                    let individual = RotatingKVCache(maxSize: brcCache.maxCacheSize, keep: brcCache.keep)
                    individual.state = [k, v]
                    // Restore metaState with correct offset/idx from extraction
                    individual.metaState = [
                        "\(brcCache.keep)", "\(brcCache.maxCacheSize)",
                        "\(BatchRotatingKVCache.preAllocStep)", "\(tokenCount)", "\(tokenCount)"
                    ]
                    perRequestCaches[i].append(individual as KVCache)
                }
            } else if let bkvCache = cache as? BatchKVCacheSimple {
                for i in 0..<B {
                    let (k, v, _) = bkvCache.extract(i)
                    let individual = KVCacheSimple()
                    individual.state = [k, v]
                    perRequestCaches[i].append(individual as KVCache)
                }
            } else if let acCache = cache as? ArraysCache {
                let cacheState = acCache.state
                for i in 0..<B {
                    let individual = MambaCache()
                    if !cacheState.isEmpty {
                        individual.state = cacheState.map { $0[i ..< i + 1] }
                    }
                    perRequestCaches[i].append(individual as KVCache)
                }
            }
        }

        // Merge into decode batch
        if slots.isEmpty {
            // No existing decode slots -- use prefill caches directly for decode
            batchCaches = prefillCaches
            cacheMode = .batched
            batchState = result.state
        } else {
            // Existing decode slots -- merge individual caches into current batch
            for i in 0..<B {
                mergeCacheIntoBatch(individualCache: perRequestCaches[i], modelState: i == 0 ? result.state : nil)
            }
        }

        // Create SlotState for each request
        var finishAfterPrefill: [UUID] = []
        for i in 0..<B {
            let req = requests[i]
            let firstToken = tokenArrays[i].item(Int.self)

            let slot = SlotState(
                id: req.id,
                requestId: req.requestId,
                continuation: req.continuation,
                promptTokenCount: allInputTokens[i].count,
                queuedAt: req.queuedAt,
                startTime: prefillStart,
                prefillTime: prefillTime,
                inputTokens: allInputTokens[i],
                cachedTokens: 0,
                prefillCaches: perRequestCaches[i],
                prefixCacheTokens: radixCache == nil ? [] : nil,
                lastTokenId: firstToken,
                lastTokenArray: tokenArrays[i],
                sampler: logitSamplers[i],
                processor: logitProcessors[i],
                detokenizer: NaiveStreamingDetokenizer(tokenizer: tokenizer),
                maxTokens: req.parameters.maxTokens,
                ignoreEndOfSequence: req.ignoreEndOfSequence,
                toolRuntime: req.toolCallRuntimeConfig.map { config in
                    ToolCallStreamingRuntime(
                        toolCallStartTag: config.startTag,
                        toolCallEndTag: config.endTag,
                        toolCallParser: config.parser,
                        tools: config.tools,
                        repairToolArguments: config.repairToolArguments,
                        applyFixToolArgs: { rtc in
                            config.repairToolArguments
                                ? Self.applyFixToolArgs(rtc, tools: config.tools)
                                : rtc
                        },
                        remapSingleKey: { key, toolName in
                            config.repairToolArguments
                                ? Self.remapSingleKey(key, toolName: toolName, tools: config.tools)
                                : key
                        }
                    )
                },
                constraintRuntime: req.constraintRuntimeConfig,
                activeStops: req.stopSequences,
                thinkStartTag: req.thinkStartTag,
                thinkEndTag: req.thinkEndTag,
                templateOpenedThink: req.templateOpenedThink,
                jsonStopFilter: req.jsonStopFilter,
                computeLogprobs: req.parameters.computeLogprobs,
                topLogprobsCount: req.parameters.topLogprobsCount,
                temperatureForLogprobs: req.parameters.temperature
            )

            let firstTokenFinished = dispatchSampledToken(
                tokenArrays[i],
                processedLogits: slot.computeLogprobs ? processedLogits[i] : nil,
                to: slot,
                processorAlreadyAdvanced: true,
                updateLastTokenArray: true)

            if let constraintRuntime = req.constraintRuntimeConfig {
                DebugLogger.log("[BatchScheduler] Constrained slot \(slot.id.uuidString.prefix(8)) mode=\(constraintRuntime.mode)")
            }

            slots.append(slot)
            if firstTokenFinished {
                finishAfterPrefill.append(slot.id)
            }
        }

        for id in finishAfterPrefill {
            if let index = slots.firstIndex(where: { $0.id == id }) {
                finishSlot(at: index)
            }
        }

        let totalInputTokens = lengths.reduce(0, +)
        print("[\(batchTs())] [BatchScheduler] Batched prefill: B=\(B), maxLen=\(maxLen), totalTokens=\(totalInputTokens), leftPads=\(leftPads), time=\(String(format: "%.3f", prefillTime))s (\(String(format: "%.0f", Double(totalInputTokens) / prefillTime)) tok/s)")
        DebugLogger.log("[BatchScheduler] Batched prefill complete: B=\(B), \(String(format: "%.0f", prefillTime * 1000))ms")
        StatsAggregator.shared.addPromptTokens(totalInputTokens)
        // Batched prefill requires fresh (empty) caches — every request in
        // it is a cache miss by definition. Requests that hit the radix
        // cache go through prefillOne and are counted there.
        for _ in 0..<B { StatsAggregator.shared.cacheMiss() }
    }

    /// Merge a newly-prefilled individual cache into the batch.
    ///
    /// Handles CacheMode transitions:
    /// - empty → unbatched: Keep KVCacheSimple at B=1 (zero batch overhead)
    /// - unbatched → batched: Promote to BatchKVCacheSimple when B≥2
    /// - batched → batched: Extend existing BatchKVCacheSimple
    private func mergeCacheIntoBatch(individualCache: [KVCache], modelState: LMOutput.State?) {
        switch cacheMode {
        case .empty:
            // B=0 → B=1: Keep individual caches if all are simple/batchable types (zero overhead)
            let allSimple = individualCache.allSatisfy {
                $0 is UniformBatchKVCache
                || $0 is KVCacheSimple
                || Self.isPlainBatchableArraysCache($0)
                || $0 is CacheList
                || $0 is DeepseekV4Cache
                || ($0 as? RotatingKVCache)?.isBatchable == true
            }
            if allSimple {
                batchCaches = individualCache.map { layerCache in
                    if layerCache is UniformBatchKVCache {
                        return layerCache
                    } else if layerCache is ArraysCache && !(layerCache is CacheList) {
                        let copy = MambaCache()
                        copy.state = layerCache.state
                        return copy as KVCache
                    } else {
                        return layerCache  // Keep as KVCacheSimple, RotatingKVCache, or CacheList
                    }
                }
                cacheMode = .unbatched
            } else {
                // QuantizedKVCache etc. — promote to batch immediately
                batchCaches = individualCache.map { layerCache in
                    if layerCache is ArraysCache && !(layerCache is CacheList) {
                        let copy = MambaCache()
                        copy.state = layerCache.state
                        return copy as KVCache
                    } else if layerCache is CacheList {
                        return BatchCacheList.merge([layerCache], leftPadding: [0]) as KVCache
                    } else if let rc = layerCache as? RotatingKVCache, rc.isBatchable {
                        return BatchRotatingKVCache.merge([layerCache]) as KVCache
                    } else {
                        return BatchKVCacheSimple.merge([layerCache]) as KVCache
                    }
                }
                cacheMode = .batched
            }

        case .unbatched:
            // B=1 → B≥2: Promote existing + new to batch caches
            Stream.gpu.synchronize()  // Ensure B=1 cache arrays are fully evaluated
            batchCaches = zip(batchCaches, individualCache).map { existing, new in
                if let uniform = existing as? UniformBatchKVCache,
                   new is UniformBatchKVCache
                {
                    return uniform.mergedUniformBatch([existing, new])
                } else if existing is DeepseekV4Cache, new is DeepseekV4Cache {
                    return BatchDeepseekV4Cache.merge([existing, new]) as KVCache
                } else if let existingCL = existing as? CacheList, new is CacheList {
                    return BatchCacheList.merge([existingCL, new], leftPadding: [0, 0]) as KVCache
                } else if let existingAC = existing as? ArraysCache,
                   let newAC = new as? ArraysCache {
                    existingAC.extend(other: newAC)
                    return existingAC as KVCache
                } else if existing is RotatingKVCache || new is RotatingKVCache {
                    return BatchRotatingKVCache.merge([existing, new]) as KVCache
                } else {
                    return BatchKVCacheSimple.merge([existing, new]) as KVCache
                }
            }
            cacheMode = .batched

        case .batched:
            // B≥2 → B+1: Extend existing batch caches
            for layer in 0..<batchCaches.count where layer < individualCache.count {
                if let uniform = batchCaches[layer] as? UniformBatchKVCache,
                   individualCache[layer] is UniformBatchKVCache
                {
                    uniform.extendUniformBatch(with: individualCache[layer])
                } else if let batchDeepseek = batchCaches[layer] as? BatchDeepseekV4Cache,
                   let newDeepseek = individualCache[layer] as? DeepseekV4Cache {
                    batchDeepseek.extend(with: newDeepseek)
                } else if let batchBCL = batchCaches[layer] as? BatchCacheList,
                   let newCL = individualCache[layer] as? CacheList {
                    for subIdx in 0..<batchBCL.count where subIdx < newCL.count {
                        if let batchAC = batchBCL[subIdx] as? ArraysCache,
                           let newAC = newCL[subIdx] as? ArraysCache {
                            batchAC.extend(other: newAC)
                        } else if let batchBKV = batchBCL[subIdx] as? BatchKVCacheSimple {
                            let single = BatchKVCacheSimple.merge([newCL[subIdx]])
                            batchBKV.extend(with: single)
                        }
                    }
                } else if let batchAC = batchCaches[layer] as? ArraysCache,
                   let newAC = individualCache[layer] as? ArraysCache {
                    batchAC.extend(other: newAC)
                } else if let batchBRC = batchCaches[layer] as? BatchRotatingKVCache {
                    let single = BatchRotatingKVCache.merge([individualCache[layer]])
                    batchBRC.extend(with: single)
                } else {
                    let singleBatch = BatchKVCacheSimple.merge([individualCache[layer]])
                    (batchCaches[layer] as! BatchKVCacheSimple).extend(with: singleBatch)
                }
            }

        case .independent:
            preconditionFailure(
                "Native-cache cohorts must not enter dense cache merging")
        }

        // Merge request-local model state when a native model supports dense
        // cohorts. Multimodal native-cache requests remain independent, but
        // text-only VLM requests may still share a uniform cohort.
        if modelState != nil {
            let crossAttentionStates: MLXArray?
            if let existing = batchState?.crossAttentionStates,
               let added = modelState?.crossAttentionStates
            {
                crossAttentionStates = concatenated([existing, added], axis: 0)
            } else {
                crossAttentionStates = modelState?.crossAttentionStates
                    ?? batchState?.crossAttentionStates
            }

            let positionDeltas: MLXArray?
            if let existing = batchState?.positionDeltas,
               let added = modelState?.positionDeltas
            {
                positionDeltas = concatenated([existing, added], axis: 0)
            } else {
                positionDeltas = modelState?.positionDeltas
                    ?? batchState?.positionDeltas
            }
            batchState = .init(
                crossAttentionStates: crossAttentionStates,
                positionDeltas: positionDeltas)
        }
    }

    // MARK: - Slot Completion

    /// Finish a request that failed before it became an active slot. This is
    /// the prefill-side counterpart to `finishSlot(at:)` and balances every
    /// reservation, matcher, and metrics lifecycle exactly once.
    private func failPendingRequest(_ request: PendingRequest, error: Error) {
        clearCancellation(request.id)
        request.constraintRuntimeConfig?.matcherHandle?.release()
        request.continuation.finish(throwing: error)
        _inFlightCount.withLock { $0 = max(0, $0 - 1) }
        publishAdmission()
        StatsAggregator.shared.requestSucceeded(reason: error is CancellationError ? "abort" : "error")
        StatsAggregator.shared.requestCompleted()
    }

    // DeepSeek has independent caches, no shared dense rows, tool matcher
    // state or radix snapshots to persist. Never emit a success trailer.
    private func failDeepseekSlot(at index: Int, error: Error) {
        retainedRequestBatch?.reset()
        let slot = slots.remove(at: index)
        clearCancellation(slot.id)
        slot.constraintRuntime?.matcherHandle?.release()
        slot.continuation.finish(throwing: error)
        _inFlightCount.withLock { $0 = max(0, $0 - 1) }
        publishAdmission()
        StatsAggregator.shared.requestSucceeded(reason: error is CancellationError ? "abort" : "error")
        StatsAggregator.shared.requestCompleted()
        if slots.isEmpty { cacheMode = .empty }
    }

    /// Finish a completed slot: save prefix cache, yield timing info, remove from batch.
    private func finishSlot(at index: Int) {
        retainedRequestBatch?.reset()
        let debugTiming = ProcessInfo.processInfo.environment["AFM_DEBUG"] == "1"
        let finishStart = debugTiming ? Date() : Date.distantPast
        let slot = slots[index]
        let wasCancelled = isCancellationRequested(slot.id)
        let elapsed = Date().timeIntervalSince(slot.startTime)
        let generateTime = elapsed - slot.prefillTime

        if let trailingEvents = slot.toolRuntime?.finishIncompleteToolCall(), !trailingEvents.isEmpty {
            yieldToolRuntimeEvents(trailingEvents, to: slot)
        }
        let tail = Self.finishTextChunks(
            pendingText: slot.toolRuntime?.finishPendingText() ?? "",
            jsonStopFilter: &slot.jsonStopFilter,
            stopBuffer: &slot.stopBuffer,
            reasoningBuffer: &slot.reasoningBuffer,
            activeStops: slot.activeStops,
            maxStopLength: slot.maxStopLength,
            insideThink: &slot.insideThink,
            thinkStartTag: slot.thinkStartTag,
            thinkEndTag: slot.thinkEndTag,
            stoppedBySequence: &slot.stoppedBySequence,
            visibleBoundary: slot.visibleBoundary
        )
        for chunk in tail {
            slot.continuation.yield(chunk)
        }

        // Save prompt KV state to prefix cache before removal.
        // Use the original per-layer prefill caches (retained on the slot).
        let cacheStart = debugTiming ? Date() : Date.distantPast
        var saveTrimTime: Double? = nil
        var saveTruncateTime: Double? = nil
        var saveInsertTime: Double? = nil
        if let radix = radixCache, !slot.prefixCacheTokens.isEmpty, !wasCancelled {
            let tSave0 = Date.timeIntervalSinceReferenceDate
            // Use pre-snapshotted state from prefill time — immune to decode mutations.
            let layerStates = slot.prefillStates
            let layerMetaStates = slot.prefillMetaStates
            let tSaveTrim = tSave0
            let tSaveTruncate = tSave0
            radix.insert(
                tokens: slot.prefixCacheTokens,
                layerStates: layerStates,
                layerMetaStates: layerMetaStates
            )
            let tSaveInsert = Date.timeIntervalSinceReferenceDate
            saveTrimTime = tSaveTrim - tSave0
            saveTruncateTime = tSaveTruncate - tSaveTrim
            saveInsertTime = tSaveInsert - tSaveTruncate
            let activeLayers = layerStates.reduce(into: 0) { count, state in
                if !state.isEmpty { count += 1 }
            }
            let maxOffset = layerStates.map { $0.isEmpty ? 0 : $0[0].dim(2) }.max() ?? 0
            print(
                "[\(batchTs())] [PrefixCache] Save complete: mode=batch | stored_tokens=\(slot.prefixCacheTokens.count) | " +
                    "radix_entries=\(radix.count) | trim=\(String(format: "%.6f", saveTrimTime ?? 0))s | " +
                    "truncate=\(String(format: "%.6f", saveTruncateTime ?? 0))s | insert=\(String(format: "%.6f", saveInsertTime ?? 0))s | " +
                    "layers=\(layerStates.count) active_layers=\(activeLayers) max_offset=\(maxOffset)"
            )
            DebugLogger.log("[BatchScheduler] Prefix cache save: \(slot.prefixCacheTokens.count) tokens")
        }
        logCacheProfile(
            phase: "save",
            mode: "batch",
            outcome: saveInsertTime == nil ? "skip" : "save",
            inputTokenCount: slot.inputTokens.count,
            cachedTokenCount: slot.cachedTokens,
            promptTime: slot.prefillTime,
            trimTime: saveTrimTime,
            truncateTime: saveTruncateTime,
            insertTime: saveInsertTime
        )

        slot.continuation.yield(StreamChunk(
            text: "",
            promptTokens: slot.promptTokenCount,
            completionTokens: slot.tokenCount,
            cachedTokens: slot.cachedTokens,
            promptTime: slot.prefillTime,
            generateTime: generateTime,
            stoppedBySequence: slot.stoppedBySequence
        ))
        print("[\(batchTs())] [ChunkStats] stage=final | stream=true | cached_tokens=\(slot.cachedTokens) | prompt_tokens=\(slot.promptTokenCount) | completion_tokens=\(slot.tokenCount) | prompt_time=\(String(format: "%.3f", slot.prefillTime))s | generate_time=\(String(format: "%.3f", generateTime))s")
        slot.continuation.finish()
        slot.constraintRuntime?.matcherHandle?.release()
        _inFlightCount.withLock { $0 = max($0 - 1, 0) }
        publishAdmission()

        // ─── Per-request /metrics observations ────────────────────────────
        // Determine the OpenAI-style finished_reason from the slot's
        // terminal state. Order matters: stop-sequence first (stoppedBySequence
        // implies an explicit stop string match), then length-cap, otherwise
        // a clean stop (EOS / model-emitted end).
        let finishedReason: String
        if wasCancelled {
            finishedReason = "abort"
        } else if slot.stoppedBySequence {
            finishedReason = "stop"
        } else if let max = slot.maxTokens, slot.tokenCount >= max {
            finishedReason = "length"
        } else {
            finishedReason = "stop"
        }
        let completedAt = Date()
        StatsAggregator.shared.observeRequest(
            StatsAggregator.RequestObservation(
                queuedAt: slot.queuedAt.timeIntervalSince1970,
                startedAt: slot.startTime.timeIntervalSince1970,
                firstTokenAt: slot.firstTokenAt?.timeIntervalSince1970,
                completedAt: completedAt.timeIntervalSince1970,
                promptTokens: slot.promptTokenCount,
                generationTokens: slot.tokenCount,
                paramsN: 1,
                paramsBestOf: 1
            )
        )
        StatsAggregator.shared.requestSucceeded(reason: finishedReason)
        StatsAggregator.shared.requestCompleted()
        clearCancellation(slot.id)

        DebugLogger.log("[BatchScheduler] Finished slot req=\(slot.requestId) (\(slot.tokenCount) tok, \(String(format: "%.2f", elapsed))s, in-flight: \(_inFlightCount.withLock { $0 })/\(maxConcurrent))")

        // Remove from batch cache and state
        if groupedSlotIDs.remove(slot.id) != nil {
            for group in uniformDecodeGroups where group.slotIDs.contains(slot.id) {
                group.remove(slot.id)
            }
            uniformDecodeGroups.removeAll { $0.slotIDs.isEmpty }
        }
        let keepIndices = (0..<slots.count).filter { $0 != index }
        if keepIndices.isEmpty {
            if uniformGroupForwardCalls > 0 {
                print("[BatchScheduler] Compatible decode work: forwards=\(uniformGroupForwardCalls) slot_steps=\(uniformGroupSlotSteps)")
            }
            uniformGroupForwardCalls = 0
            uniformGroupSlotSteps = 0
            uniformDecodeGroups.removeAll()
            groupedSlotIDs.removeAll()
            needsUniformDecodeGrouping = false
            batchCaches = []
            batchState = nil
            cacheMode = .empty
        } else {
            switch cacheMode {
            case .unbatched:
                break  // B=1 finishing but keepIndices not empty — unreachable
            case .independent:
                // Each surviving slot owns its concrete cache and model state.
                break
            case .batched:
                let idxArray = MLXArray(keepIndices.map { Int32($0) })
                for layer in 0..<batchCaches.count {
                    if let uniform = batchCaches[layer] as? UniformBatchKVCache {
                        uniform.filterUniformBatch(keepIndices)
                    } else if let deepseekCache = batchCaches[layer] as? BatchDeepseekV4Cache {
                        deepseekCache.filter(keepIndices)
                    } else if let bclCache = batchCaches[layer] as? BatchCacheList {
                        // Filter each sub-cache inside the CacheList
                        for subIdx in 0..<bclCache.count {
                            if let bkvSub = bclCache[subIdx] as? BatchKVCacheSimple {
                                bkvSub.filter(keepIndices)
                            } else if let acSub = bclCache[subIdx] as? ArraysCache {
                                acSub.filter(batchIndices: idxArray)
                            }
                        }
                    } else if let brcCache = batchCaches[layer] as? BatchRotatingKVCache {
                        brcCache.filter(keepIndices)
                    } else if let bkvCache = batchCaches[layer] as? BatchKVCacheSimple {
                        bkvCache.filter(keepIndices)
                    } else if let acCache = batchCaches[layer] as? ArraysCache {
                        acCache.filter(batchIndices: idxArray)
                    }
                }
                if batchState != nil {
                    batchState = .init(
                        crossAttentionStates:
                            batchState?.crossAttentionStates.map { $0[idxArray] },
                        positionDeltas:
                            batchState?.positionDeltas.map { $0[idxArray] })
                }
                // Stay .batched — no demotion (overhead negligible at B=1 after filter)
            case .empty:
                break
            }
        }

        Stream.gpu.synchronize()
        if debugTiming {
            let totalTime = Date().timeIntervalSince(finishStart) * 1000
            let cacheTime = Date().timeIntervalSince(cacheStart) * 1000
            DebugLogger.log("[BatchScheduler] finishSlot timing: total=\(String(format: "%.1f", totalTime))ms cache_save=\(String(format: "%.1f", cacheTime))ms")
        }
        slots.remove(at: index)
        qwenMTPPersistentState?.prune(activeRows: Set(slots.compactMap { slot in
            guard case .qwen(let session) = slot.speculativeSession else { return nil }
            return session.stateIdentity
        }))
    }

    /// Materialize and publish one sampled token. Keeping this in one place
    /// makes every scheduler path use the exact logits that produced the token,
    /// publishes logprobs even when the streaming detokenizer buffers text, and
    /// finishes at the output cap without requiring another model forward.
    private func dispatchSampledToken(
        _ tokenArray: MLXArray,
        processedLogits: MLXArray?,
        to slot: SlotState,
        processorAlreadyAdvanced: Bool,
        updateLastTokenArray: Bool
    ) -> Bool {
        let token = tokenArray.item(Int.self)
        if !processorAlreadyAdvanced {
            slot.processor?.didSample(token: tokenArray)
        }

        if slot.firstTokenTime == 0 {
            let now = Date()
            slot.firstTokenTime = now.timeIntervalSince(slot.startTime)
            slot.firstTokenAt = now
        }

        let disposition = Self.tokenDisposition(
            tokenCount: slot.tokenCount,
            maxTokens: slot.maxTokens,
            tokenID: token,
            unknownTokenID: tokenizer.unknownTokenId,
            ignoreEndOfSequence: slot.ignoreEndOfSequence,
            eosTokenIDs: eosTokenIds,
            consecutiveSuppressedEndOfSequenceTokens:
                slot.consecutiveSuppressedEndOfSequenceTokens
        )
        if disposition == .stop || disposition == .length {
            return true
        }

        if updateLastTokenArray {
            slot.lastTokenArray = tokenArray
        }
        slot.lastTokenId = token
        if disposition == .suppress {
            slot.consecutiveSuppressedEndOfSequenceTokens += 1
            return false
        }

        slot.consecutiveSuppressedEndOfSequenceTokens = 0
        slot.tokenCount += 1
        StatsAggregator.shared.addGenTokens(1)
        if slot.computeLogprobs, let processedLogits {
            let resolved = resolveLogprob(computeTokenLogprobs(
                logits: processedLogits,
                tokenId: token,
                temperature: slot.temperatureForLogprobs,
                topK: slot.topLogprobsCount
            ))
            slot.continuation.yield(StreamChunk(text: "", logprobs: [resolved]))
        }

        slot.detokenizer.append(token: token)
        if let chunk = slot.detokenizer.next(),
           yieldTextChunk(chunk, for: slot)
        {
            return true
        }
        return slot.maxTokens.map { slot.tokenCount >= $0 } ?? false
    }

    /// Compute per-token logprob data from processed logits and sampled token.
    /// Matches the algorithm in Evaluate.swift convertToToken() for consistency.
    private func computeTokenLogprobs(
        logits: MLXArray, tokenId: Int, temperature: Float, topK: Int
    ) -> TokenLogprobData {
        var lpLogits = logits
        if lpLogits.dtype == .bfloat16 { lpLogits = lpLogits.asType(.float32) }
        if temperature > 0 { lpLogits = lpLogits / MLXArray(temperature) }
        let probs = softmax(lpLogits, axis: -1)
        let logProbs = log(probs)
        let flat = logProbs.reshaped(-1)

        let tokenLogprob = flat[tokenId].item(Float.self)

        var topIds = [Int]()
        var topLps = [Float]()
        if topK > 0 {
            let vocabSize = flat.dim(0)
            let n = Swift.min(topK, vocabSize)
            let sorted = argSort(flat, axis: -1)
            for i in 0..<n {
                let idx = sorted[vocabSize - 1 - i].item(Int.self)
                topIds.append(idx)
                topLps.append(flat[idx].item(Float.self))
            }
        }

        return TokenLogprobData(
            tokenId: tokenId,
            logprob: tokenLogprob,
            topTokenIds: topIds,
            topLogprobs: topLps
        )
    }

    /// Resolve a single TokenLogprobData to ResolvedLogprob.
    private func resolveLogprob(_ data: TokenLogprobData) -> ResolvedLogprob {
        let token = tokenizer.decode(tokens: [data.tokenId])
        let topTokens = zip(data.topTokenIds, data.topLogprobs).map { (id, lp) in
            (token: tokenizer.decode(tokens: [id]), tokenId: id, logprob: lp)
        }
        return ResolvedLogprob(
            token: token,
            tokenId: data.tokenId,
            logprob: data.logprob,
            topTokens: topTokens
        )
    }

    private func yieldTextChunk(_ chunk: String, for slot: SlotState) -> Bool {
        if let toolRuntime = slot.toolRuntime {
            let output = toolRuntime.process(piece: chunk)
            if output.handled {
                if let passthroughText = output.passthroughText, !passthroughText.isEmpty {
                    let stopResult = stopChunksToEmit(from: passthroughText, for: slot)
                    for emit in stopResult.chunks {
                        slot.continuation.yield(emit)
                    }
                    if stopResult.stopped {
                        slot.stoppedBySequence = true
                        return true
                    }
                }
                yieldToolRuntimeEvents(output.events, to: slot)
                return false
            }
        }
        let stopResult = stopChunksToEmit(from: chunk, for: slot)
        for emit in stopResult.chunks {
            slot.continuation.yield(emit)
        }
        if stopResult.stopped {
            slot.stoppedBySequence = true
        }
        return stopResult.stopped
    }

    private func stopChunksToEmit(from text: String, for slot: SlotState) -> (chunks: [StreamChunk], stopped: Bool) {
        if let chunks = slot.jsonStopFilter?.consume(text) {
            return (chunks, slot.jsonStopFilter?.stopped == true)
        }
        return Self.stopChunksToEmit(
            from: text,
            stopBuffer: &slot.stopBuffer,
            reasoningBuffer: &slot.reasoningBuffer,
            activeStops: slot.activeStops,
            maxStopLength: slot.maxStopLength,
            insideThink: &slot.insideThink,
            thinkStartTag: slot.thinkStartTag,
            thinkEndTag: slot.thinkEndTag,
            visibleBoundary: slot.visibleBoundary
        )
    }

    private func yieldToolRuntimeEvents(_ events: [ToolCallStreamingEvent], to slot: SlotState) {
        for chunk in Self.streamChunksToEmit(from: events) {
            slot.continuation.yield(chunk)
        }
    }

    static func streamChunksToEmit(from events: [ToolCallStreamingEvent]) -> [StreamChunk] {
        var chunks = [StreamChunk]()
        let deltas = deltaToolCallsToEmit(from: events)
        if !deltas.isEmpty {
            chunks.append(StreamChunk(text: "", toolCallDeltas: deltas))
        }
        for toolCall in completedToolCallsToEmit(from: events) {
            chunks.append(StreamChunk(text: "", toolCalls: [toolCall]))
        }
        return chunks
    }

    static func deltaToolCallsToEmit(from events: [ToolCallStreamingEvent]) -> [StreamDeltaToolCall] {
        var emitted = [StreamDeltaToolCall]()
        for event in events {
            if case .delta(let delta) = event {
                emitted.append(delta)
            }
        }
        return emitted
    }

    static func completedToolCallsToEmit(from events: [ToolCallStreamingEvent]) -> [ResponseToolCall] {
        var emitted = [ResponseToolCall]()
        for event in events {
            switch event {
            case .started, .delta:
                continue
            case .appendCollected(let toolCall):
                if !toolCall.function.arguments.isEmpty {
                    emitted.append(toolCall)
                }
            case .replaceCollected(_, let toolCall):
                emitted.append(toolCall)
            }
        }
        return emitted
    }

    /// EOF recovery is still visible response text. Apply the same stop policy
    /// before flushing, including a stop split between the old buffer and EOF.
    /// Tool arguments are emitted separately and never enter this text filter.
    static func finishTextChunks(
        pendingText: String,
        jsonStopFilter: inout MLXJSONStopFilter?,
        stopBuffer: inout String,
        reasoningBuffer: inout String,
        activeStops: [String],
        maxStopLength: Int,
        insideThink: inout Bool,
        thinkStartTag: String?,
        thinkEndTag: String?,
        stoppedBySequence: inout Bool,
        visibleBoundary: MLXReasoningVisibleBoundary = .init()
    ) -> [StreamChunk] {
        var chunks: [StreamChunk] = []
        if !pendingText.isEmpty, !stoppedBySequence {
            if let filtered = jsonStopFilter?.consume(pendingText) {
                chunks += filtered
                stoppedBySequence = jsonStopFilter?.stopped == true
            } else {
                let result = stopChunksToEmit(from: pendingText, stopBuffer: &stopBuffer,
                    reasoningBuffer: &reasoningBuffer,
                    activeStops: activeStops, maxStopLength: maxStopLength,
                    insideThink: &insideThink, thinkStartTag: thinkStartTag, thinkEndTag: thinkEndTag,
                    visibleBoundary: visibleBoundary)
                chunks += result.chunks
                stoppedBySequence = result.stopped
            }
        }
        if let tail = jsonStopFilter?.finish() {
            chunks += tail
            stoppedBySequence = stoppedBySequence || jsonStopFilter?.stopped == true
        }
        if !reasoningBuffer.isEmpty, !stoppedBySequence {
            // EOF resolves an incomplete delimiter as ordinary text in its
            // current channel. It must still pass through visible stop matching.
            let tail = reasoningBuffer
            reasoningBuffer = ""
            let result = stopChunksToEmit(from: tail, stopBuffer: &stopBuffer,
                reasoningBuffer: &reasoningBuffer,
                activeStops: activeStops, maxStopLength: maxStopLength,
                insideThink: &insideThink, thinkStartTag: nil, thinkEndTag: nil,
                visibleBoundary: visibleBoundary)
            chunks += result.chunks
            stoppedBySequence = result.stopped
        }
        if !activeStops.isEmpty, !stopBuffer.isEmpty, !stoppedBySequence {
            if insideThink, let thinkEndTag, !thinkEndTag.isEmpty {
                // Reasoning can end at the token cap without a closing tag.
                // The held prefix was visible *before* that block: close only
                // its transport framing, with zero generated-token credit,
                // rather than misclassifying the prefix as more reasoning.
                chunks.append(StreamChunk(syntheticText: thinkEndTag))
                insideThink = false
            }
            chunks.append(StreamChunk(text: stopBuffer))
        }
        stopBuffer = ""
        reasoningBuffer = ""
        return chunks
    }

    static func stopChunksToEmit(
        from text: String,
        stopBuffer: inout String,
        reasoningBuffer: inout String,
        activeStops: [String],
        maxStopLength: Int,
        insideThink: inout Bool,
        thinkStartTag: String?,
        thinkEndTag: String?,
        visibleBoundary: MLXReasoningVisibleBoundary = .init()
    ) -> (chunks: [StreamChunk], stopped: Bool) {
        // Preserve one emitted chunk per model chunk when stops are absent.
        // Buffering delimiter prefixes here changes streaming token accounting.
        guard !activeStops.isEmpty else {
            return ([StreamChunk(text: text)], false)
        }
        var chunks = [StreamChunk]()
        // Framing and visible stops have separate bounded buffers. A possible
        // delimiter is not searched for stops, and held visible text can match
        // a stop across an intervening reasoning block without leaking a prefix.
        reasoningBuffer += text
        while !reasoningBuffer.isEmpty {
            let delimiter = insideThink ? thinkEndTag : thinkStartTag
            let boundary = delimiter.flatMap { tag in
                tag.isEmpty ? nil : reasoningBuffer.range(of: tag)
            }
            let retained = delimiter.flatMap { tag in
                guard tag.count > 1 else { return nil as Int? }
                return (1..<tag.count).reversed().first {
                    reasoningBuffer.hasSuffix(String(tag.prefix($0)))
                }
            } ?? 0
            let segmentEnd = boundary?.lowerBound
                ?? reasoningBuffer.index(reasoningBuffer.endIndex, offsetBy: -retained)
            let segment = String(reasoningBuffer[..<segmentEnd])
            if insideThink {
                if !segment.isEmpty { chunks.append(StreamChunk(text: segment)) }
            } else {
                stopBuffer += visibleBoundary.visibleText(segment)
                var earliest: Range<String.Index>?
                for stop in activeStops where !stop.isEmpty {
                    if let match = stopBuffer.range(of: stop),
                       earliest == nil || match.lowerBound < earliest!.lowerBound {
                        earliest = match
                    }
                }
                if let earliest {
                    chunks.append(StreamChunk(
                        text: String(stopBuffer[..<earliest.lowerBound]), stoppedBySequence: true))
                    stopBuffer = ""
                    reasoningBuffer = ""
                    return (chunks, true)
                }
                if stopBuffer.count > maxStopLength {
                    let flushEnd = stopBuffer.index(stopBuffer.endIndex, offsetBy: -maxStopLength)
                    chunks.append(StreamChunk(text: String(stopBuffer[..<flushEnd])))
                    stopBuffer = String(stopBuffer[flushEnd...])
                }
            }
            if let boundary, let delimiter {
                // Both tags must reach the downstream reasoning translator.
                chunks.append(StreamChunk(text: delimiter))
                reasoningBuffer = String(reasoningBuffer[boundary.upperBound...])
                if insideThink { visibleBoundary.reasoningEnded() }
                insideThink.toggle()
                continue
            }
            reasoningBuffer = String(reasoningBuffer[segmentEnd...])
            break
        }

        return (chunks, false)
    }

    private static func remapSingleKey(_ key: String, toolName: String, tools: [RequestTool]?) -> String {
        guard let tools, !tools.isEmpty else { return key }
        let dummy: [String: any Sendable] = [key: ""]
        let remapped = MLXModelService.remapArgumentKeys(dummy, toolName: toolName, tools: tools)
        return remapped.keys.first ?? key
    }

    private static func applyFixToolArgs(_ rtc: ResponseToolCall, tools: [RequestTool]?) -> ResponseToolCall {
        guard let tools, !tools.isEmpty else { return rtc }
        guard let data = rtc.function.arguments.data(using: .utf8),
              let argsDict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return rtc }
        var sendableArgs = [String: any Sendable]()
        for (key, value) in argsDict { sendableArgs[key] = MLXModelService.asSendableJSON(value) }
        let remapped = MLXModelService.remapArgumentKeys(sendableArgs, toolName: rtc.function.name, tools: tools)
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
}
