import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXVLM

/// Shared exact-boundary prefill for request-owned hybrid/recurrent caches.
/// Never reconstruct an earlier recurrent state by trimming a later snapshot.
/// Callers own model serialization and must exclude multimodal input.
enum MLXReplayPrefill {
    /// The VLM wrapper delegates text forwards to the same Qwen language trunk.
    /// A growing tool transcript can retokenize the final newline, so retaining
    /// only the full prompt boundary defeats otherwise valid prefix reuse.
    /// Eligibility must already exclude media, quantized KV and disabled caches.
    static func supportsSerialTextBackoff(modelType: Any.Type, eligibleInput: Bool) -> Bool {
        eligibleInput && (modelType == Qwen4ExpModel.self || modelType == Qwen4ExpVL.self)
    }

    /// Only the serial text server opts in. Leave other chunk sizes, model
    /// wrappers and consumers on their existing completion boundaries.
    static func permitsSerialOverlap(
        modelType: Any.Type, step: Int, setting: String?
    ) -> Bool {
        modelType == Qwen4ExpModel.self && step == 1024 && setting != "0"
    }

    /// Keep one completed prompt chunk when a serial text request misses.
    /// A change more than 31 tokens before the end otherwise loses the
    /// entire recurrent prefix. Only capture a boundary we already visit.
    static func serialChunkBoundary(
        eligible: Bool, restoredPrefix: Int, checkpoints: [Int], step: Int, setting: String?
    ) -> Int? {
        guard eligible, setting != "0", restoredPrefix == 0, step > 0,
              checkpoints.count == 1, let nearEnd = checkpoints.first, nearEnd > step
        else { return nil }
        return ((nearEnd - 1) / step) * step
    }

    struct Snapshot {
        let boundary: Int
        let states: [[MLXArray]]
        let metadata: [[String]]
    }

    struct Prepared {
        let output: LMOutput
        let finalSnapshot: Snapshot?
        let inlineCheckpointCount: Int
    }
    enum CaptureError: Error { case invalidSnapshot }
    static let minimumCheckpointStride = 256
    static let maximumCheckpoints = 8

    static func boundaries(
        restoredPrefix: Int, finalBoundary: Int,
        minimumStride: Int = minimumCheckpointStride,
        maximumCheckpoints: Int = MLXReplayPrefill.maximumCheckpoints,
        promptSnapshotBackoffTokens: Int = 0,
        retainCoarseAnchor: Bool = false
    ) -> [Int] {
        guard restoredPrefix >= 0, finalBoundary > restoredPrefix,
              minimumStride > 0, maximumCheckpoints > 0 else { return [] }
        if promptSnapshotBackoffTokens > 0 {
            // Source: mlx-serve src/generate.zig, SSM_SNAPSHOT_BACKOFF.
            // finalBoundary already excludes the final token. A full-prompt
            // backoff of 31 corresponds to its 30-token prefill backoff.
            // One earlier checkpoint replaces the coarse interior grid; the
            // caller still captures the final boundary for cheap exact repeats.
            let boundary = finalBoundary - (promptSnapshotBackoffTokens - 1)
            guard boundary > restoredPrefix && boundary < finalBoundary else { return [] }
            // Bounded coverage experiment: keep only the last original grid
            // boundary before the near-end snapshot. This is real captured
            // recurrent state, never a trimmed descendant. Earlier divergences
            // can still miss; this does not preserve the entire coarse grid.
            if retainCoarseAnchor && maximumCheckpoints > 1,
               let anchor = boundaries(restoredPrefix: restoredPrefix,
                   finalBoundary: finalBoundary, minimumStride: minimumStride,
                   maximumCheckpoints: maximumCheckpoints).last(where: { $0 < boundary }) {
                return [anchor, boundary]
            }
            return [boundary]
        }
        let span = finalBoundary - restoredPrefix
        let roundedSpan = span / maximumCheckpoints + (span % maximumCheckpoints == 0 ? 0 : 1)
        let step = max(minimumStride, roundedSpan)
        var result: [Int] = []
        var consumed = step
        while consumed < span && result.count < maximumCheckpoints {
            result.append(restoredPrefix + consumed)
            if span - consumed <= step { break }
            consumed += step
        }
        return result
    }

    static func snapshot(_ state: [MLXArray]) -> [MLXArray] {
        // contiguous() alone can alias in-place rotating buffers.
        state.map { $0 * 1 }
    }

    static func prepare(
        model: any LanguageModel, cache: [KVCache], inputTokens: [Int],
        restoredPrefix: Int, radix: RadixTreeCache? = nil, prefillStepSize: Int = 512,
        promptSnapshotBackoffTokens: Int = 0,
        retainCoarseAnchor: Bool = false,
        captureCoarseAnchorInline: Bool = false,
        checkpoint: ((Int, [[MLXArray]], [[String]]) -> Void)? = nil,
        checkCancellation: (() throws -> Void)? = nil,
        didCompleteChunk: ((Range<Int>) -> Void)? = nil,
        isolation: isolated (any Actor)? = #isolation
    ) throws -> LMOutput {
        try prepareWithSnapshot(model: model, cache: cache, inputTokens: inputTokens,
            restoredPrefix: restoredPrefix, radix: radix, prefillStepSize: prefillStepSize,
            promptSnapshotBackoffTokens: promptSnapshotBackoffTokens,
            retainCoarseAnchor: retainCoarseAnchor,
            captureCoarseAnchorInline: captureCoarseAnchorInline,
            checkpoint: checkpoint, checkCancellation: checkCancellation,
            didCompleteChunk: didCompleteChunk, isolation: isolation).output
    }

    static func prepareWithSnapshot(
        model: any LanguageModel, cache: [KVCache], inputTokens: [Int],
        restoredPrefix: Int, radix: RadixTreeCache? = nil, prefillStepSize: Int = 512,
        promptSnapshotBackoffTokens: Int = 0,
        retainCoarseAnchor: Bool = false,
        captureCoarseAnchorInline: Bool = false,
        captureFinalSnapshot: Bool = false,
        captureFinalCheckpoint: Bool = true,
        serialTextReplay: Bool = false,
        checkpoint: ((Int, [[MLXArray]], [[String]]) -> Void)? = nil,
        checkCancellation: (() throws -> Void)? = nil,
        didCompleteChunk: ((Range<Int>) -> Void)? = nil,
        isolation: isolated (any Actor)? = #isolation
    ) throws -> Prepared {
        precondition(!inputTokens.isEmpty && restoredPrefix >= 0 && restoredPrefix < inputTokens.count)
        let finalBoundary = inputTokens.count - 1
        var consumed = restoredPrefix
        var state: LMOutput.State?
        var finalSnapshot: Snapshot?
        var inlineCheckpointCount = 0
        let checkpoints = radix != nil || checkpoint != nil
            ? boundaries(restoredPrefix: restoredPrefix, finalBoundary: finalBoundary,
                         promptSnapshotBackoffTokens: promptSnapshotBackoffTokens,
                         retainCoarseAnchor: retainCoarseAnchor) : []
        let adapter = captureCoarseAnchorInline ? model as? any InteriorPrefillCaptureModel : nil
        let inlineAnchor = captureCoarseAnchorInline && retainCoarseAnchor
            && checkpoints.count == 2 && adapter != nil ? checkpoints.first : nil
        let scheduledCheckpoints = inlineAnchor.map { anchor in checkpoints.filter { $0 != anchor } }
            ?? checkpoints
        // Only serial text replay has exclusive ownership through the next
        // forward pass. Batch callbacks must observe a completed chunk.
        let overlap = serialTextReplay && didCompleteChunk == nil && checkCancellation == nil
            && !captureCoarseAnchorInline && !captureFinalCheckpoint && !captureFinalSnapshot
            && promptSnapshotBackoffTokens > 0 && radix == nil && checkpoint != nil
            && permitsSerialOverlap(
                modelType: type(of: model), step: prefillStepSize,
                setting: ProcessInfo.processInfo.environment["AFM_QWEN4_REPLAY_OVERLAP"])
        // The batch and serial paths are mutually exclusive. Leave the
        // scheduling boundaries intact so a miss uses the same GEMM shapes
        // and a hit resumes from a real, complete recurrent state.
        let snapshotAnchor = inlineAnchor ?? serialChunkBoundary(
            eligible: overlap && (model as? Qwen4ExpModel)?.supportsQwen4ChunkReplay == true,
            restoredPrefix: restoredPrefix, checkpoints: checkpoints,
            step: prefillStepSize, setting: ProcessInfo.processInfo.environment["AFM_QWEN4_REPLAY_CHUNK"])
        var pending: [MLXArray] = []
        // Cancellation can leave the previous GPU submission in flight.
        defer { if !pending.isEmpty { eval(pending) } }
        for boundary in scheduledCheckpoints
            + [finalBoundary] {
            try Task.checkCancellation()
            try checkCancellation?()
            while boundary > consumed {
                try Task.checkCancellation()
                try checkCancellation?()
                // Snapshot spacing must not override the caller's memory bound.
                // In particular, long prompts must not grow each forward pass
                // to promptLength / maximumCheckpoints.
                var end = consumed + min(boundary - consumed, max(1, prefillStepSize))
                var captured: InteriorPrefillCapture?
                if let anchor = inlineAnchor, anchor > consumed, anchor < end {
                    let chunk = Array(inputTokens[consumed..<end])
                    captured = try adapter?.prefillCapturingBoundary(
                        LMInput.Text(tokens: MLXArray(chunk)[.newAxis]), cache: cache, state: state,
                        restoredPrefix: consumed, boundary: anchor - consumed,
                        hostTokenIDs: model.consumesHostTokenIDs ? chunk : nil)
                    // Nil promises no mutation. Preserve the old split path
                    // and its anchor coverage for every unsupported input.
                    if captured == nil { end = anchor }
                }
                let range = consumed..<end
                if let captured {
                    guard captured.output.state == nil,
                          captured.states.count == cache.count,
                          captured.metadata.count == cache.count else {
                        throw CaptureError.invalidSnapshot
                    }
                    state = captured.output.state
                    inlineCheckpointCount += 1
                } else {
                    let chunk = Array(inputTokens[range])
                    state = model(LMInput.Text(tokens: MLXArray(chunk)[.newAxis]),
                                  cache: cache, state: state,
                                  hostTokenIDs: model.consumesHostTokenIDs ? chunk : nil).state
                }
                // Allow at most one preceding chunk. Drain it before saving
                // any checkpoint, including when this is the final chunk.
                if !pending.isEmpty {
                    eval(pending)
                    pending.removeAll(keepingCapacity: true)
                }
                consumed = end
                if let anchor = snapshotAnchor, state == nil,
                   captured != nil || consumed == anchor {
                    try Task.checkCancellation()
                    try checkCancellation?()
                    let states = captured?.states ?? MLXPrefixReplayPolicy.snapshotLayerStates(cache)
                    let metadata = captured?.metadata ?? cache.map { $0.metaState }
                    radix?.insert(tokens: Array(inputTokens.prefix(anchor)),
                        layerStates: states, layerMetaStates: metadata,
                        statesAreIndependentSnapshots: true)
                    checkpoint?(anchor, states, metadata)
                }
                // Complete all state before another request can use the model.
                // The callback runs synchronously under the caller's GPU owner;
                // it must not recursively admit or decode this prefilling row.
                if consumed < boundary || didCompleteChunk != nil {
                    var arrays = cache.flatMap { $0.innerState() }
                    if let value = state?.crossAttentionStates { arrays.append(value) }
                    if let value = state?.positionDeltas { arrays.append(value) }
                    if overlap && state == nil {
                        asyncEval(arrays)
                        pending = arrays
                    } else {
                        eval(arrays)
                    }
                }
                didCompleteChunk?(range)
            }
            // LMOutput.State is not represented by RadixTreeCache. Fail closed
            // for models that keep additional continuation state outside KVCache.
            let needsCheckpoint = checkpoint != nil
                && (captureFinalCheckpoint || boundary < finalBoundary)
            if state == nil && boundary > 0
                && (radix != nil || needsCheckpoint
                    || (captureFinalSnapshot && boundary == finalBoundary)) {
                let states = MLXPrefixReplayPolicy.snapshotLayerStates(cache)
                let metadata = cache.map { $0.metaState }
                radix?.insert(tokens: Array(inputTokens.prefix(boundary)),
                              layerStates: states, layerMetaStates: metadata,
                              statesAreIndependentSnapshots: true)
                if captureFinalCheckpoint || boundary < finalBoundary {
                    checkpoint?(boundary, states, metadata)
                }
                if captureFinalSnapshot && boundary == finalBoundary {
                    finalSnapshot = Snapshot(boundary: boundary, states: states, metadata: metadata)
                }
            }
        }
        try Task.checkCancellation()
        try checkCancellation?()
        let finalToken = inputTokens[finalBoundary]
        let output = model(LMInput.Text(tokens: MLXArray([finalToken]).reshaped([1, 1])),
                     cache: cache, state: state,
                     hostTokenIDs: model.consumesHostTokenIDs ? [finalToken] : nil)
        return Prepared(output: output, finalSnapshot: output.state == nil ? finalSnapshot : nil,
            inlineCheckpointCount: inlineCheckpointCount)
    }
}
