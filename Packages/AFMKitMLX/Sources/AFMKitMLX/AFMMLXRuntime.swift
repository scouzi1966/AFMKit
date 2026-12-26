import Foundation
import AFMKitCore
import AFMOpenAICompat

public enum AFMMLXKernelEngine: String, CaseIterable, Sendable {
    case native
    case ds4

    public init(configuredValue: String?) {
        let normalized = configuredValue?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self = Self(rawValue: normalized ?? "") ?? .native
    }
}

public enum AFMMLXQwenNGramResidency: String, CaseIterable, Sendable {
    case mapped
    case prewarm

    public init(configuredValue: String?) {
        let normalized = configuredValue?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self = Self(rawValue: normalized ?? "") ?? .mapped
    }
}

public struct AFMMLXRuntimeConfiguration: Sendable {
    public var kvBits: Int?
    public var enablePrefixCaching: Bool
    public var kernelEngine: AFMMLXKernelEngine
    public var qwenNGramResidency: AFMMLXQwenNGramResidency
    private var qwenNGramMmapCompatibilityValue: Bool
    /// Retained for source compatibility. Qwen Next checkpoints now load their
    /// declared n-gram sidecar automatically, so this value has no runtime effect.
    @available(*, deprecated, message: "Qwen Next n-gram sidecars are loaded automatically")
    public var qwenNGramMmapEnabled: Bool {
        get { qwenNGramMmapCompatibilityValue }
        set { qwenNGramMmapCompatibilityValue = newValue }
    }
    public var mtpEnabled: Bool
    public var mtpDepth: Int
    public var mtpModelID: String?
    public var eagle3DrafterPath: String?
    public var maxConcurrent: Int
    public var toolCallParser: String?
    public var enableGrammarConstraints: Bool
    public var prefillStepSize: Int?
    public var kvEvictionPolicy: String
    public var fixToolArguments: Bool
    public var forceVLM: Bool
    public var cacheProfilePath: String?
    public var trace: Bool
    public var gpuCapturePath: String?
    public var gpuTraceDuration: Int?
    public var gpuProfile: Bool
    public var gpuProfileBandwidth: Bool
    public var defaultChatTemplateKwargs: [String: AFMJSONValue]?
    public var forceDisableThinking: Bool

    public init(
        kvBits: Int? = nil,
        enablePrefixCaching: Bool = true,
        kernelEngine: AFMMLXKernelEngine = .native,
        qwenNGramResidency: AFMMLXQwenNGramResidency = .mapped,
        qwenNGramMmapEnabled: Bool = false,
        mtpEnabled: Bool = false,
        mtpDepth: Int = 3,
        mtpModelID: String? = nil,
        eagle3DrafterPath: String? = nil,
        maxConcurrent: Int = 0,
        toolCallParser: String? = nil,
        enableGrammarConstraints: Bool = false,
        prefillStepSize: Int? = nil,
        kvEvictionPolicy: String = "none",
        fixToolArguments: Bool = false,
        forceVLM: Bool = false,
        cacheProfilePath: String? = nil,
        trace: Bool = false,
        gpuCapturePath: String? = nil,
        gpuTraceDuration: Int? = nil,
        gpuProfile: Bool = false,
        gpuProfileBandwidth: Bool = false,
        defaultChatTemplateKwargs: [String: AFMJSONValue]? = nil,
        forceDisableThinking: Bool = false
    ) {
        self.kvBits = kvBits
        self.enablePrefixCaching = enablePrefixCaching
        self.kernelEngine = kernelEngine
        self.qwenNGramResidency = qwenNGramResidency
        self.qwenNGramMmapCompatibilityValue = qwenNGramMmapEnabled
        self.mtpEnabled = mtpEnabled
        self.mtpDepth = mtpDepth
        self.mtpModelID = mtpModelID
        self.eagle3DrafterPath = eagle3DrafterPath
        self.maxConcurrent = max(0, maxConcurrent)
        self.toolCallParser = toolCallParser
        self.enableGrammarConstraints = enableGrammarConstraints
        self.prefillStepSize = prefillStepSize
        self.kvEvictionPolicy = kvEvictionPolicy
        self.fixToolArguments = fixToolArguments
        self.forceVLM = forceVLM
        self.cacheProfilePath = cacheProfilePath
        self.trace = trace
        self.gpuCapturePath = gpuCapturePath
        self.gpuTraceDuration = gpuTraceDuration
        self.gpuProfile = gpuProfile
        self.gpuProfileBandwidth = gpuProfileBandwidth
        self.defaultChatTemplateKwargs = defaultChatTemplateKwargs
        self.forceDisableThinking = forceDisableThinking
    }

    public init(providerConfiguration configuration: AFMProviderConfiguration) {
        self.init()
        apply(configuration)
    }

    public mutating func apply(_ configuration: AFMProviderConfiguration) {
        if let value = configuration.integer("kvBits") {
            kvBits = value
        }
        if let value = configuration.bool("enablePrefixCaching") {
            enablePrefixCaching = value
        }
        if let value = configuration.string("mlxKernels") ?? configuration.string("kernelEngine") {
            kernelEngine = AFMMLXKernelEngine(configuredValue: value)
        }
        if let value = configuration.string("qwenNGramResidency") {
            qwenNGramResidency = AFMMLXQwenNGramResidency(configuredValue: value)
        }
        if let value = configuration.bool("qwenNGramMmapEnabled") {
            qwenNGramMmapCompatibilityValue = value
        }
        if let value = configuration.bool("mtpEnabled") {
            mtpEnabled = value
        }
        if let value = configuration.integer("mtpDepth") {
            mtpDepth = value
        }
        if let value = configuration.string("mtpModelID") {
            mtpModelID = value
        }
        if let value = configuration.string("eagle3DrafterPath") {
            eagle3DrafterPath = value
        }
        if let value = configuration.integer("maxConcurrent") {
            maxConcurrent = max(0, value)
        }
        if let value = configuration.string("toolCallParser") {
            toolCallParser = value
        }
        if let value = configuration.bool("enableGrammarConstraints") {
            enableGrammarConstraints = value
        }
        if let value = configuration.integer("prefillStepSize") {
            prefillStepSize = value
        }
        if let value = configuration.string("kvEvictionPolicy") {
            kvEvictionPolicy = value
        }
        if let value = configuration.bool("fixToolArguments") {
            fixToolArguments = value
        }
        if let value = configuration.bool("forceVLM") {
            forceVLM = value
        }
        if let value = configuration.string("cacheProfilePath") {
            cacheProfilePath = value
        }
        if let value = configuration.bool("trace") {
            trace = value
        }
        if let value = configuration.string("gpuCapturePath") {
            gpuCapturePath = value
        }
        if let value = configuration.integer("gpuTraceDuration") {
            gpuTraceDuration = value
        }
        if let value = configuration.bool("gpuProfile") {
            gpuProfile = value
        }
        if let value = configuration.bool("gpuProfileBandwidth") {
            gpuProfileBandwidth = value
        }
        if let value = configuration.bool("forceDisableThinking") ?? configuration.bool("noThinking") {
            forceDisableThinking = value
        }
    }

    public func apply(to service: MLXModelService) {
        service.kvBits = kvBits
        service.enablePrefixCaching = enablePrefixCaching
        service.kernelEngine = kernelEngine
        service.qwenNGramResidency = qwenNGramResidency
        service.qwenNGramMmapCompatibilityValue = qwenNGramMmapCompatibilityValue
        service.mtpEnabled = mtpEnabled
        service.mtpDepth = mtpDepth
        service.mtpModelID = mtpModelID
        service.eagle3DrafterPath = eagle3DrafterPath
        service.maxConcurrent = maxConcurrent >= 2 ? maxConcurrent : 0
        service.toolCallParser = toolCallParser
        service.enableGrammarConstraints = enableGrammarConstraints
        // Leaving the setting absent is semantically different from assigning
        // the service's current value: the latter marks it as an explicit user
        // override and prevents architecture-specific tuning after model load.
        if let prefillStepSize {
            service.prefillStepSize = prefillStepSize
        }
        service.kvEvictionPolicy = kvEvictionPolicy
        service.fixToolArgs = fixToolArguments
        service.forceVLM = forceVLM
        service.cacheProfilePath = cacheProfilePath
        service.trace = trace
        service.gpuCapturePath = gpuCapturePath
        service.gpuTraceDuration = gpuTraceDuration
        service.gpuProfile = gpuProfile
        service.gpuProfileBandwidth = gpuProfileBandwidth
        service.defaultChatTemplateKwargs =
            defaultChatTemplateKwargs?.mapValues(Self.anyValue)
        service.forceDisableThinking = forceDisableThinking
    }

    private static func anyValue(_ value: AFMJSONValue) -> Any {
        switch value {
        case .null:
            return NSNull()
        case .bool(let value):
            return value
        case .integer(let value):
            return value
        case .number(let value):
            return value
        case .string(let value):
            return value
        case .array(let values):
            return values.map(anyValue)
        case .object(let values):
            return values.mapValues(anyValue)
        }
    }
}

public final class AFMMLXRuntime: @unchecked Sendable {
    public let modelID: String
    private let declaredDescriptor: AFMModelDescriptor
    public var descriptor: AFMModelDescriptor {
        service.loadedModelDescriptor(model: modelID) ?? declaredDescriptor
    }
    public let service: MLXModelService

    private let configuration: AFMMLXRuntimeConfiguration
    let initializesSchedulerOnLoad: Bool

    public init(
        modelID: String,
        configuration: AFMMLXRuntimeConfiguration = .init(),
        resolver: MLXCacheResolver = .init(),
        telemetryObserver: any AFMInferenceTelemetryObserving,
        service providedService: MLXModelService? = nil
    ) {
        let service = providedService ?? MLXModelService(
            resolver: resolver,
            telemetryObserver: telemetryObserver
        )
        configuration.apply(to: service)

        self.configuration = configuration
        self.initializesSchedulerOnLoad = true
        self.service = service
        self.modelID = service.normalizeModel(modelID)
        self.declaredDescriptor = AFMMLXModelDescriptor.describe(
            modelID: self.modelID,
            resolver: resolver
        )
    }

    public convenience init(
        modelID: String,
        configuration: AFMMLXRuntimeConfiguration = .init(),
        resolver: MLXCacheResolver = .init(),
        service providedService: MLXModelService? = nil
    ) {
        self.init(
            modelID: modelID,
            configuration: configuration,
            resolver: resolver,
            telemetryObserver: AFMInferenceTelemetryRelay(),
            service: providedService
        )
    }

    /// Attach AFMKit lifecycle and model metadata to a service that the host has
    /// already configured. Request adapters must not reapply provider defaults.
    public init(
        modelID: String,
        attaching service: MLXModelService,
        resolver: MLXCacheResolver = .init()
    ) {
        self.configuration = AFMMLXRuntimeConfiguration(
            enablePrefixCaching: service.enablePrefixCaching,
            kernelEngine: service.kernelEngine,
            mtpEnabled: service.mtpEnabled,
            mtpDepth: service.mtpDepth,
            mtpModelID: service.mtpModelID,
            maxConcurrent: service.maxConcurrent,
            enableGrammarConstraints: service.enableGrammarConstraints,
            forceDisableThinking: service.forceDisableThinking
        )
        self.initializesSchedulerOnLoad = false
        self.service = service
        self.modelID = service.normalizeModel(modelID)
        self.declaredDescriptor = AFMMLXModelDescriptor.describe(
            modelID: self.modelID,
            resolver: resolver
        )
    }

    public convenience init(
        modelID: String,
        providerConfiguration: AFMProviderConfiguration,
        resolver: MLXCacheResolver = .init(),
        telemetryObserver: any AFMInferenceTelemetryObserving,
        service providedService: MLXModelService? = nil
    ) {
        self.init(
            modelID: modelID,
            configuration: AFMMLXRuntimeConfiguration(
                providerConfiguration: providerConfiguration
            ),
            resolver: resolver,
            telemetryObserver: telemetryObserver,
            service: providedService
        )
    }

    public convenience init(
        modelID: String,
        providerConfiguration: AFMProviderConfiguration,
        resolver: MLXCacheResolver = .init(),
        service providedService: MLXModelService? = nil
    ) {
        self.init(
            modelID: modelID,
            providerConfiguration: providerConfiguration,
            resolver: resolver,
            telemetryObserver: AFMInferenceTelemetryRelay(),
            service: providedService
        )
    }

    public func load(
        progress: (@Sendable (Progress) -> Void)? = nil,
        stage: (@Sendable (MLXLoadStage) -> Void)? = nil
    ) async throws -> AFMModelDescriptor {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        _ = try await service.ensureLoaded(
            model: modelID,
            progress: progress,
            stage: stage
        )
        if initializesSchedulerOnLoad && configuration.maxConcurrent >= 2 {
            try await service.initScheduler()
        }
        return service.loadedModelDescriptor(model: modelID) ?? descriptor
    }

    public func prewarm(
        messages: [Message] = [Message(role: "user", content: "warmup")],
        maxTokens: Int = 4
    ) async throws {
        _ = try await load()
        let result = try await service.generateStreaming(
            model: modelID,
            messages: messages,
            temperature: 0,
            maxTokens: maxTokens,
            topP: nil,
            repetitionPenalty: nil,
            topK: nil,
            minP: nil,
            presencePenalty: nil,
            seed: nil,
            logprobs: nil,
            topLogprobs: nil,
            tools: nil,
            parallelToolCalls: nil,
            stop: nil,
            responseFormat: nil,
            chatTemplateKwargs: nil,
            preserveStructuralTags: false,
            requestId: "afmkit-prewarm"
        )
        for try await _ in result.stream {
            try Task.checkCancellation()
        }
    }

    public func unload(
        verbose: Bool = false,
        timeoutSeconds: TimeInterval = 30
    ) async {
        await service.shutdownAndReleaseResources(
            verbose: verbose,
            timeoutSeconds: timeoutSeconds
        )
    }
}

extension AFMProviderConfiguration {
    func bool(_ key: String) -> Bool? {
        guard case .bool(let value) = values[key] else { return nil }
        return value
    }

    func integer(_ key: String) -> Int? {
        guard case .integer(let value) = values[key] else { return nil }
        return value
    }

    func string(_ key: String) -> String? {
        guard case .string(let value) = values[key] else { return nil }
        return value
    }
}

extension AFMMLXRuntimeConfiguration {
    /// Resolve the plan for this model first. DeepSeek worker environments
    /// must be fixed before process startup. Never mutate them per request.
    public func applying(_ plan: AFMInferenceProfile.Plan) throws -> Self {
        try plan.validateEnvironment(ProcessInfo.processInfo.environment)
        var result = self
        result.prefillStepSize = plan.prefillStepSize
        result.enablePrefixCaching = plan.prefixCaching
        result.kvBits = plan.kvBits
        result.maxConcurrent = plan.concurrent
        result.mtpEnabled = plan.mtp
        result.mtpDepth = plan.mtpDepth
        result.mtpModelID = plan.assistant
        return result
    }
}
