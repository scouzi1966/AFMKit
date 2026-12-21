import AFMKitCore
import AFMKitServices
import MLXLMCommon
import XCTest

@testable import AFMKitMLX

final class MLXGenerationAdmissionTests: XCTestCase {
    private final class CapacityProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var occupied = 0
        private var peak = 0
        private var releases = 0

        func reserve() {
            lock.withLock {
                occupied += 1
                peak = max(peak, occupied)
            }
        }

        func release() {
            lock.withLock {
                occupied = max(0, occupied - 1)
                releases += 1
            }
        }

        var snapshot: (occupied: Int, peak: Int, releases: Int) {
            lock.withLock { (occupied, peak, releases) }
        }
    }

    private final class CompletionProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var completions = 0

        func complete() {
            lock.withLock { completions += 1 }
        }

        var count: Int { lock.withLock { completions } }
    }

    func testSchedulerIdentityMustMatchAndModelSwitchMustBeIdle() {
        XCTAssertTrue(MLXModelService.canUseScheduler(
            schedulerModelID: "model-a",
            currentModelID: "model-a",
            modelSwitchInProgress: false))
        XCTAssertFalse(MLXModelService.canUseScheduler(
            schedulerModelID: "model-a",
            currentModelID: "model-b",
            modelSwitchInProgress: false))
        XCTAssertFalse(MLXModelService.canUseScheduler(
            schedulerModelID: "model-a",
            currentModelID: "model-a",
            modelSwitchInProgress: true))
    }

    func testOnlyEligibleMTPStreamsBypassConcurrentScheduler() {
        XCTAssertFalse(MLXModelService.shouldUseStreamingScheduler(
            schedulerAvailable: true,
            mtpStreamEligible: true,
            schedulerCanPreserveLogprobVisibility: true))
        XCTAssertTrue(MLXModelService.shouldUseStreamingScheduler(
            schedulerAvailable: true,
            mtpStreamEligible: true,
            schedulerCanPreserveLogprobVisibility: true,
            schedulerOwnsGLMMTP: true))
        XCTAssertTrue(MLXModelService.shouldUseStreamingScheduler(
            schedulerAvailable: true,
            mtpStreamEligible: false,
            schedulerCanPreserveLogprobVisibility: true))
        XCTAssertFalse(MLXModelService.shouldUseStreamingScheduler(
            schedulerAvailable: true,
            mtpStreamEligible: false,
            schedulerCanPreserveLogprobVisibility: false))
    }

    func testQwenMTPSchedulerRetainsAvailabilityAndVisibilityGuards() {
        for available in [false, true] {
            for eligible in [false, true] {
                for visible in [false, true] {
                    for ownsQwen in [false, true] {
                        XCTAssertEqual(MLXModelService.shouldUseStreamingScheduler(
                            schedulerAvailable: available,
                            mtpStreamEligible: eligible,
                            schedulerCanPreserveLogprobVisibility: visible,
                            schedulerOwnsQwenMTP: ownsQwen),
                            available && visible && (!eligible || ownsQwen))
                    }
                }
            }
        }
    }

    func testGLMMTPSchedulerReplayUsesServiceModelIdentity() {
        let serviceModelID = "/Volumes/edata2/models/afm/GLM-5.3-Flash-AFM-MLX-4bit-MTP"
        let configurationName = "afm/GLM-5.3-Flash-AFM-MLX-4bit-MTP"

        XCTAssertNotEqual(serviceModelID, configurationName)
        XCTAssertEqual(
            BatchScheduler.glmMTPReplayModelID(
                serviceModelID: serviceModelID,
                configurationName: configurationName),
            serviceModelID)
        XCTAssertEqual(
            BatchScheduler.glmMTPReplayModelID(
                serviceModelID: nil,
                configurationName: configurationName),
            configurationName)
    }

    func testDeferredGLMMTPOutranksNewerARRivalsWhenDenseCohortDrains() {
        struct Item {
            let id: Int
            let usesGLMMTP: Bool
        }
        let existing = [
            Item(id: 1, usesGLMMTP: false),
            Item(id: 2, usesGLMMTP: true),
            Item(id: 3, usesGLMMTP: true),
            Item(id: 4, usesGLMMTP: false),
        ]
        let deferredGLM = [Item(id: 5, usesGLMMTP: true)]
        let deferredAR = [Item(id: 6, usesGLMMTP: false)]

        let ordered = BatchScheduler.prioritizedDeferredGLMMTPQueue(
            existing: existing,
            deferredGLM: deferredGLM,
            deferredAR: deferredAR,
            isGLMMTP: \.usesGLMMTP)

        XCTAssertEqual(ordered.map(\.id), [2, 3, 5, 1, 4, 6])
    }

    func testLaterAROnlyRequestUsesIndependentCohortPrefill() {
        XCTAssertTrue(BatchScheduler.shouldUseIndependentPrefill(
            cacheModeIsIndependent: true,
            acceptedContainsGLMMTP: false))
        XCTAssertTrue(BatchScheduler.shouldUseIndependentPrefill(
            cacheModeIsIndependent: false,
            acceptedContainsGLMMTP: true))
        XCTAssertFalse(BatchScheduler.shouldUseIndependentPrefill(
            cacheModeIsIndependent: false,
            acceptedContainsGLMMTP: false))
    }

    func testGLMMTPReplaySuppressesGenericSchedulerRadix() {
        XCTAssertTrue(MLXModelService.schedulerPrefixCaching(
            prefixCaching: true,
            hasGLMMTPReplayCache: false))
        XCTAssertFalse(MLXModelService.schedulerPrefixCaching(
            prefixCaching: true,
            hasGLMMTPReplayCache: true))
        XCTAssertFalse(MLXModelService.schedulerPrefixCaching(
            prefixCaching: false,
            hasGLMMTPReplayCache: false))
    }

    func testPrefixOnlyGLMDoesNotCreateMTPReplayCache() {
        XCTAssertTrue(MLXModelService.shouldCreateGLMMTPReplayCache(
            prefixCaching: true,
            mtpEnabled: true,
            usesEmbeddedMTP: true))
        XCTAssertFalse(MLXModelService.shouldCreateGLMMTPReplayCache(
            prefixCaching: true,
            mtpEnabled: false,
            usesEmbeddedMTP: true))
        XCTAssertFalse(MLXModelService.shouldCreateGLMMTPReplayCache(
            prefixCaching: true,
            mtpEnabled: true,
            usesEmbeddedMTP: false))
    }

    func testGreedySpeculationRequiresUnmodifiedArgmaxSemantics() {
        func eligible(
            _ parameters: GenerateParameters,
            hasTools: Bool = false,
            hasResponseFormat: Bool = false,
            wantsLogprobs: Bool = false,
            hasStopSequences: Bool = false,
            hasMedia: Bool = false
        ) -> Bool {
            MLXModelService.isGreedySpeculationEligible(
                parameters: parameters,
                hasTools: hasTools,
                hasResponseFormat: hasResponseFormat,
                wantsLogprobs: wantsLogprobs,
                hasStopSequences: hasStopSequences,
                hasMedia: hasMedia)
        }

        let greedy = GenerateParameters(temperature: 0)
        XCTAssertTrue(eligible(greedy))
        XCTAssertFalse(eligible(GenerateParameters()))
        XCTAssertFalse(eligible(GenerateParameters(
            temperature: 0, repetitionPenalty: 1.1)))
        XCTAssertFalse(eligible(GenerateParameters(
            temperature: 0, topK: 20)))
        XCTAssertFalse(eligible(GenerateParameters(
            temperature: 0, minP: 0.1)))
        XCTAssertFalse(eligible(GenerateParameters(
            temperature: 0, presencePenalty: 0.5)))
        XCTAssertFalse(eligible(GenerateParameters(
            temperature: 0, ignoreEndOfSequence: true)))
        XCTAssertFalse(eligible(greedy, hasTools: true))
        XCTAssertFalse(eligible(greedy, hasResponseFormat: true))
        XCTAssertFalse(eligible(greedy, wantsLogprobs: true))
        XCTAssertFalse(eligible(greedy, hasStopSequences: true))
        XCTAssertFalse(eligible(greedy, hasMedia: true))
    }

    func testSampledSpeculationRequiresCapableHeadAndKeepsUnsupportedContractsOnAR() {
        func eligible(_ parameters: GenerateParameters = GenerateParameters(),
                      supportsSampling: Bool = true,
                      tools: Bool = false, schema: Bool = false, logprobs: Bool = false,
                      stop: Bool = false, media: Bool = false) -> Bool {
            MLXModelService.isSpeculationEligible(
                parameters: parameters, supportsSampling: supportsSampling,
                hasTools: tools, hasResponseFormat: schema, wantsLogprobs: logprobs,
                hasStopSequences: stop, hasMedia: media)
        }
        XCTAssertTrue(eligible())  // temperature 0.6, topP 1: ordinary user defaults
        XCTAssertTrue(eligible(GenerateParameters(temperature: 1, topP: 0.95, seed: 42)))
        XCTAssertFalse(eligible(supportsSampling: false))
        XCTAssertFalse(eligible(GenerateParameters(topK: 20)))
        XCTAssertFalse(eligible(GenerateParameters(minP: 0.1)))
        XCTAssertFalse(eligible(GenerateParameters(repetitionPenalty: 1.1)))
        XCTAssertFalse(eligible(GenerateParameters(presencePenalty: 0.5)))
        XCTAssertFalse(eligible(GenerateParameters(ignoreEndOfSequence: true)))
        XCTAssertFalse(eligible(GenerateParameters(temperature: .nan)))
        XCTAssertFalse(eligible(GenerateParameters(topP: .nan)))
        XCTAssertFalse(eligible(tools: true))
        XCTAssertFalse(eligible(schema: true))
        XCTAssertFalse(eligible(logprobs: true))
        XCTAssertFalse(eligible(stop: true))
        XCTAssertFalse(eligible(media: true))
    }

    func testQwenToolSpeculationRequiresExplicitToolAdmission() {
        let greedy = GenerateParameters(temperature: 0)
        func eligible(allowsTools: Bool, schema: Bool = false,
                      logprobs: Bool = false, stop: Bool = false,
                      media: Bool = false) -> Bool {
            MLXModelService.isSpeculationEligible(
                parameters: greedy, supportsSampling: true,
                hasTools: true, allowsTools: allowsTools,
                hasResponseFormat: schema, wantsLogprobs: logprobs,
                hasStopSequences: stop, hasMedia: media)
        }
        XCTAssertFalse(eligible(allowsTools: false))
        XCTAssertTrue(eligible(allowsTools: true))
        XCTAssertFalse(eligible(allowsTools: true, schema: true))
        XCTAssertFalse(eligible(allowsTools: true, logprobs: true))
        XCTAssertFalse(eligible(allowsTools: true, stop: true))
        XCTAssertFalse(eligible(allowsTools: true, media: true))
    }

    func testSerialQwenMTPReplayLimitCoversAgentPromptsWithinByteBudget() {
        XCTAssertEqual(MLXModelService.qwenSerialMTPReplayPromptTokenLimit(nil), 16_384)
        XCTAssertEqual(MLXModelService.qwenSerialMTPReplayPromptTokenLimit("8192"), 8_192)
        XCTAssertEqual(MLXModelService.qwenSerialMTPReplayPromptTokenLimit("999999"), 16_384)
        XCTAssertEqual(MLXModelService.qwenSerialMTPReplayPromptTokenLimit("invalid"), 16_384)
        XCTAssertEqual(MLXModelService.qwenSerialMTPReplayPromptTokenLimit("0"), 0)
    }

    func testSuccessfulAndCancelledBatchSubmissionsReleaseCapacityExactlyOnce() {
        let capacity = CapacityProbe()

        for _ in 0..<2 {
            capacity.reserve()
            let lease = AFMGenerationLease(telemetryToken: AFMInferenceRequestToken()) {
                capacity.release()
            }
            AFMGenerationContext.$admissionLease.withValue(lease) {
                _ = MLXModelService.submittingAdmittedBatchRequest { "submitted" }
            }

            // Completion and cancellation share BatchScheduler's finishSlot
            // release path. A later caller release must be a no-op.
            capacity.release()
            lease.release()
        }

        let snapshot = capacity.snapshot
        XCTAssertEqual(snapshot.occupied, 0)
        XCTAssertEqual(snapshot.peak, 1)
        XCTAssertEqual(snapshot.releases, 2)
    }

    func testBatchSetupFailureLeavesCapacityReleaseWithCaller() {
        enum SetupFailure: Error { case expected }
        let capacity = CapacityProbe()
        capacity.reserve()
        let lease = AFMGenerationLease(telemetryToken: AFMInferenceRequestToken()) {
            capacity.release()
        }

        XCTAssertThrowsError(try AFMGenerationContext.$admissionLease.withValue(lease) {
            try MLXModelService.submittingAdmittedBatchRequest { () -> String in
                throw SetupFailure.expected
            }
        })
        lease.release()

        let snapshot = capacity.snapshot
        XCTAssertEqual(snapshot.occupied, 0)
        XCTAssertEqual(snapshot.releases, 1)
    }

    func testOperationOwningStreamCompletesExactlyOnceOnSuccess() async throws {
        let probe = CompletionProbe()
        let (source, continuation) = AsyncThrowingStream<Int, Error>.makeStream()
        let stream = MLXModelService.operationOwningStream(
            source, onFinish: { probe.complete() })

        continuation.yield(7)
        continuation.finish()
        var values: [Int] = []
        for try await value in stream { values.append(value) }

        XCTAssertEqual(values, [7])
        XCTAssertEqual(probe.count, 1)
    }

    func testOperationOwningStreamCompletesExactlyOnceOnError() async {
        enum ExpectedFailure: Error { case expected }
        let probe = CompletionProbe()
        let (source, continuation) = AsyncThrowingStream<Int, Error>.makeStream()
        let stream = MLXModelService.operationOwningStream(
            source, onFinish: { probe.complete() })

        continuation.finish(throwing: ExpectedFailure.expected)
        do {
            for try await _ in stream {}
            XCTFail("expected stream failure")
        } catch is ExpectedFailure {
            // Expected.
        } catch {
            XCTFail("unexpected error: \(error)")
        }
        XCTAssertEqual(probe.count, 1)
    }

    func testOperationOwningStreamCompletesExactlyOnceOnCancellation() async throws {
        let probe = CompletionProbe()
        let (source, continuation) = AsyncThrowingStream<Int, Error>.makeStream()
        let stream = MLXModelService.operationOwningStream(
            source, onFinish: { probe.complete() })
        let consumer = Task {
            for try await _ in stream {}
        }

        consumer.cancel()
        _ = try? await consumer.value
        continuation.finish()
        try await waitForCompletion(probe)
        XCTAssertEqual(probe.count, 1)
    }

    func testSerialAdmissionQueuesUntilCapacityAndRecordsQueueLatency() async throws {
        let collector = InferenceTelemetryCollector()
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let service = MLXModelService(
            resolver: MLXCacheResolver(),
            telemetryObserver: collector
        )
        let first = try await service.admitGeneration(timeout: .seconds(1))
        let waiter = Task {
            try await service.admitGeneration(timeout: .seconds(1))
        }

        try await waitForState(collector) {
            $0.runningRequests == 1 && $0.waitingRequests == 1
        }
        try await Task.sleep(for: .milliseconds(30))
        first.release()
        let second = try await waiter.value
        second.release()

        let snapshot = collector.metricsSnapshot()
        XCTAssertEqual(snapshot.acceptedRequestsTotal, 2)
        XCTAssertEqual(snapshot.terminalRequestsTotal, 2)
        XCTAssertEqual(snapshot.runningRequests, 0)
        XCTAssertEqual(snapshot.waitingRequests, 0)
        XCTAssertEqual(snapshot.queueLatency.count, 2)
        XCTAssertGreaterThan(snapshot.queueLatency.sum, 0.02)
    }

    func testSerialAdmissionTimeoutIsProviderFailure() async throws {
        let collector = InferenceTelemetryCollector()
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let service = MLXModelService(
            resolver: MLXCacheResolver(),
            telemetryObserver: collector
        )
        let occupied = try await service.admitGeneration(timeout: .seconds(1))

        do {
            _ = try await service.admitGeneration(timeout: .milliseconds(30))
            XCTFail("serial admission should honor its capacity timeout")
        } catch let error as AFMGenerationAdmissionError {
            XCTAssertEqual(error, .timedOut)
        }

        let snapshot = collector.metricsSnapshot()
        XCTAssertEqual(snapshot.acceptedRequestsTotal, 2)
        XCTAssertEqual(snapshot.terminalRequestsTotal, 1)
        XCTAssertEqual(snapshot.runningRequests, 1)
        XCTAssertEqual(snapshot.waitingRequests, 0)
        XCTAssertEqual(snapshot.failureCounts.first { $0.name == "inference" }?.count, 1)
        occupied.release()
    }

    func testSerialAdmissionCancellationMapsToAbort() async throws {
        let collector = InferenceTelemetryCollector()
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let service = MLXModelService(
            resolver: MLXCacheResolver(),
            telemetryObserver: collector
        )
        let occupied = try await service.admitGeneration(timeout: .seconds(1))
        let waiter = Task {
            try await service.admitGeneration(timeout: .seconds(1))
        }

        try await waitForState(collector) { $0.waitingRequests == 1 }
        waiter.cancel()
        do {
            _ = try await waiter.value
            XCTFail("cancelled serial admission must throw")
        } catch let error as AFMGenerationAdmissionError {
            XCTAssertEqual(error, .cancelled)
        }

        let snapshot = collector.metricsSnapshot()
        XCTAssertEqual(snapshot.terminalCounts.first { $0.name == "abort" }?.count, 1)
        XCTAssertEqual(snapshot.failureCounts.first { $0.name == "cancelled" }?.count, 1)
        occupied.release()
    }

    func testSerialAdmissionDrainSignalResumesAfterRelease() async throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let service = MLXModelService(
            resolver: MLXCacheResolver(),
            telemetryObserver: InferenceTelemetryCollector()
        )
        XCTAssertTrue(service.tryReserveSerialSlot())
        let waiter = Task {
            try await service.waitForSerialAdmissionsToDrain()
        }

        try await Task.sleep(for: .milliseconds(20))
        service.releaseSerialAdmissionState()
        try await waiter.value
    }

    func testCancelledSerialAdmissionDrainSignalDoesNotRequireRelease() async throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let service = MLXModelService(
            resolver: MLXCacheResolver(),
            telemetryObserver: InferenceTelemetryCollector()
        )
        XCTAssertTrue(service.tryReserveSerialSlot())
        let waiter = Task {
            try await service.waitForSerialAdmissionsToDrain()
        }

        try await Task.sleep(for: .milliseconds(20))
        waiter.cancel()
        do {
            try await waiter.value
            XCTFail("cancelled drain waiter must throw")
        } catch is CancellationError {
            // Expected: cancellation removes and resumes the stored continuation.
        }
        service.releaseSerialAdmissionState()
    }

    private func waitForState(
        _ collector: InferenceTelemetryCollector,
        predicate: (AFMInferenceMetricsSnapshot) -> Bool
    ) async throws {
        let deadline = ContinuousClock.now + .seconds(1)
        while ContinuousClock.now < deadline {
            if predicate(collector.metricsSnapshot()) { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTFail("telemetry state did not reach expected value")
    }

    private func waitForCompletion(_ probe: CompletionProbe) async throws {
        let deadline = ContinuousClock.now + .seconds(1)
        while ContinuousClock.now < deadline {
            if probe.count == 1 { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTFail("stream completion callback was not invoked")
    }
}
