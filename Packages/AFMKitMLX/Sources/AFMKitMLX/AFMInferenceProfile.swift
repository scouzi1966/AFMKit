import Foundation
import MLXLLM
#if canImport(Metal)
import Metal
#endif

/// Profiles affect execution only. Sampling, reasoning, context and output limits
/// remain independent. Resolve before constructing the first MLX runtime.
public enum AFMInferencePreset: String, Codable, CaseIterable, Sendable {
    case quality, balanced, speed
}

public struct AFMProfileError: LocalizedError, Sendable {
    public let errorDescription: String?
    public init(_ message: String) { errorDescription = message }
}

/// Portable, editable policy. Never accept environment variables or launch
/// arguments in a profile. Omitted fields inherit the selected preset.
public struct AFMInferenceProfile: Codable, Sendable, Equatable {
    public var version: Int = 1
    public var base: AFMInferencePreset
    public var model: String?
    public var prefillStepSize: Int?
    public var prefixCaching: Bool?
    public var concurrent: Int?
    public var kvBits: Int?
    public var mtp: Bool?
    public var mtpDepth: Int?
    public var assistant: String?

    public init(base: AFMInferencePreset = .balanced) { self.base = base }

    public func validate() throws {
        guard version == 1 else { throw AFMProfileError("Unsupported profile version") }
        if let step = prefillStepSize, !(1...32768).contains(step) {
            throw AFMProfileError("Profile prefillStepSize must be between 1 and 32768")
        }
        if let concurrent, !(0...256).contains(concurrent) {
            throw AFMProfileError("Profile concurrent must be between 0 and 256")
        }
        if let kvBits, ![4, 8].contains(kvBits) {
            throw AFMProfileError("Profile kvBits must be 4 or 8. Omit it for native precision.")
        }
        if let depth = mtpDepth, !(1...32).contains(depth) {
            throw AFMProfileError("Profile mtpDepth must be between 1 and 32")
        }
        if let assistant, assistant.isEmpty || assistant.contains("\0") {
            throw AFMProfileError("Invalid profile assistant")
        }
        if mtp == false && (mtpDepth != nil || assistant != nil) {
            throw AFMProfileError("Remove assistant and mtpDepth when disabling MTP")
        }
    }

    public struct Hardware: Sendable {
        public let device: String
        public let workingSet: UInt64
        public init(device: String, workingSet: UInt64) {
            self.device = device
            self.workingSet = workingSet
        }
        public static var current: Self {
            #if canImport(Metal)
            if let device = MTLCreateSystemDefaultDevice() {
                return .init(device: device.name, workingSet: device.recommendedMaxWorkingSetSize)
            }
            #endif
            return .init(device: "Unknown", workingSet: 0)
        }
    }

    public enum Family: String, Codable, Sendable {
        case qwen4, muse, deepseek1214, other
        /// Require checkpoint metadata. A repository name alone never authorizes
        /// an approximate path or loading an additional set of weights.
        public static func identify(directory: URL?) -> Self {
            guard let directory,
                  let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
                  let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let text = config["text_config"] as? [String: Any] else { return .other }
            switch (config["model_type"] as? String, text["num_hidden_layers"] as? Int,
                    text["hidden_size"] as? Int, text["vocab_size"] as? Int) {
            case ("deepseek_v41", 40, 5120, 129280)
                where AFMDeepseekV41Layout.supportsDSpark(config):
                return (try? AFMDeepseekV41Layout.flashConfiguration(config)) == nil ? .other : .deepseek1214
            case ("muse_glimmer", 52, 6656, 202048)
                where (config["quantization"] as? [String: Any])?["bits"] as? Int == 4:
                return .muse
            case ("qwen4_moe", 40, 2048, 248320): return .qwen4
            default: return .other
            }
        }
    }

    public struct Plan: Encodable, Sendable {
        public let base: AFMInferencePreset
        public let family: Family
        public let device: String
        public fileprivate(set) var prefillStepSize: Int?
        public fileprivate(set) var prefixCaching: Bool
        public fileprivate(set) var concurrent: Int
        public fileprivate(set) var kvBits: Int?
        public fileprivate(set) var mtp: Bool
        public fileprivate(set) var mtpDepth: Int
        public fileprivate(set) var assistant: String?
        public fileprivate(set) var environment: [String: String] = [:]
        public fileprivate(set) var notes: [String] = []
        public var approximate: Bool { environment["AFM_V41_CED_PREFILL"] == "1" }

        /// DeepSeek reads some switches at process initialization. The caller
        /// must start a dedicated worker with this plan's environment.
        public func validateEnvironment(_ actual: [String: String]) throws {
            // Before a first download the family can still resolve to DeepSeek.
            // An inherited CED flag would silently bypass the selected policy.
            guard family == .deepseek1214 || family == .other else { return }
            let keys = Set(actual.keys).union(environment.keys)
            let conflicts = keys.filter {
                $0.hasPrefix("AFM_V41_") && $0 != "AFM_V41_STATS" && actual[$0] != environment[$0]
            }
            guard conflicts.isEmpty else {
                throw AFMProfileError("Conflicting DeepSeek settings: " + conflicts.sorted().joined(separator: ", "))
            }
        }

        public var summary: String {
            let method = approximate ? "bounded prefill (approximate)" : "standard prefill"
            let step = prefillStepSize.map(String.init) ?? "auto"
            let draft = environment["AFM_V41_DSPARK"].map { "DSpark depth \($0)" }
                ?? (mtp ? "MTP depth \(mtpDepth)" : "ordinary decode")
            let kv = kvBits.map { "\($0)-bit" } ?? "native"
            return "\(method) \(step) · \(draft) · KV \(kv) · prefix \(prefixCaching ? "on" : "off") · clients \(max(1, concurrent))"
        }
    }

    private static func localDFlashAssistant(_ path: String) throws -> String {
        let directory = URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
        guard Qwen4ExpMTPGenerator.isDFlashDirectory(directory) else {
            throw AFMProfileError("Provide a local DFlash2 assistant directory with a compatible config.json.")
        }
        return directory.path
    }

    private func initialPlan(base: AFMInferencePreset, family: Family, hardware: Hardware) -> Plan {
        Plan(base: base, family: family, device: hardware.device,
             prefillStepSize: prefillStepSize, prefixCaching: prefixCaching ?? true,
             concurrent: concurrent ?? 0, kvBits: kvBits, mtp: mtp ?? false,
             mtpDepth: mtpDepth ?? 1, assistant: assistant)
    }

    /// Preview unmodified CLI settings. The balanced label represents the
    /// default UI selection only. Use resolve for a managed launch.
    public func manualPlan(family: Family, hardware: Hardware = .current) -> Plan {
        var plan = initialPlan(base: .balanced, family: family, hardware: hardware)
        if !plan.mtp { plan.assistant = nil }
        plan.notes.append("Using CLI defaults and manual options. No preset applied.")
        return plan
    }

    public func resolve(modelID: String, family: Family, hardware: Hardware = .current) throws -> Plan {
        try validate()
        guard model == nil || model == modelID else {
            throw AFMProfileError("This profile belongs to a different model")
        }
        var plan = initialPlan(base: base, family: family, hardware: hardware)
        let ultra = hardware.device == "Apple M3 Ultra"
        switch family {
        case .deepseek1214:
            guard kvBits == nil, mtp != true, assistant == nil, mtpDepth == nil, prefixCaching != true else {
                throw AFMProfileError("DeepSeek 1214 profiles use native KV, no prefix caching and their own DSpark policy")
            }
            plan.prefixCaching = false
            if base == .speed && ultra && hardware.workingSet >= 336 * 1024 * 1024 * 1024 {
                guard (concurrent ?? 8) <= 8, (prefillStepSize ?? 8192) <= 8192 else {
                    throw AFMProfileError("DeepSeek speed supports up to 8 clients and 8192 tokens per step")
                }
                plan.environment = Self.deepSeekSpeed
                plan.prefillStepSize = prefillStepSize ?? 8192
                plan.concurrent = concurrent ?? 8
                plan.notes.append("Experimental bounded prefill can change answers. Select balanced for full prompt processing.")
            } else {
                if base == .speed {
                    plan.notes.append("Using full prefill. The tested speed path needs M3 Ultra and a 336 GiB Metal working set.")
                }
                guard (concurrent ?? 1) <= 1, (prefillStepSize ?? 512) <= 512 else {
                    throw AFMProfileError("Full DeepSeek prefill supports one client and steps up to 512")
                }
                plan.prefillStepSize = prefillStepSize ?? 512
                plan.concurrent = concurrent ?? 1
            }
        case .muse:
            guard (concurrent ?? 1) <= 1, (mtpDepth ?? 1) <= 15 else {
                throw AFMProfileError("Muse runs serially and supports draft depths 1 through 15")
            }
            if let assistant, mtp == true || (mtp == nil && ultra && base != .quality) {
                plan.assistant = try Self.localDFlashAssistant(assistant)
                plan.mtp = true
                // Verification width can change BF16 target decisions. The
                // three-token preset stalled in long XHigh reasoning on M3 Ultra.
                let presetDepth: Int
                switch (base, ultra) {
                case (.balanced, true):
                    // Automatic and chunked prefill take different numerical
                    // paths. Keep the previous depth for custom chunk sizes.
                    presetDepth = prefillStepSize == nil ? 5 : 3
                case (.speed, true): presetDepth = 7
                default: presetDepth = 3
                }
                plan.mtpDepth = mtpDepth ?? presetDepth
                plan.notes.append("Muse assistance is for greedy text only. Other requests use ordinary decoding.")
                if plan.mtpDepth >= 7 {
                    plan.notes.append("Experimental draft depth. Check long answers for completion.")
                }
            } else if mtp == true || assistant != nil {
                throw AFMProfileError("Use --mtp with --mtp-model pointing to a local Muse assistant")
            } else if base == .speed {
                plan.notes.append("Ordinary decoding. To enable assistance supply a local --mtp-model (separate 5.54 GB download).")
            }
        case .qwen4:
            if let assistant, plan.mtp {
                plan.assistant = try Self.localDFlashAssistant(assistant)
                guard plan.mtpDepth <= 7 else {
                    throw AFMProfileError("Qwen4 DFlash2 supports draft depths 1 through 7")
                }
            }
            if !plan.mtp { plan.notes.append("Ordinary Qwen4 decoding. Use --mtp only with a compatible checkpoint or draft model.") }
        case .other:
            if base == .speed {
                plan.notes.append("No qualified speed preset for this checkpoint. Using standard execution.")
            }
        }
        if !plan.mtp && (mtpDepth != nil || assistant != nil) {
            throw AFMProfileError("The draft settings need --mtp or a compatible Muse preset")
        }
        return plan
    }

    // The measured M3 Ultra 1214 recipe. Keep diagnostic logging and request
    // policy (including --no-think) separate from computation settings.
    private static let deepSeekSpeed: [String: String] = {
        let switches = """
        ALIGN ATTN BATCH BATCH_DRAFT BLOCK CED_PREFILL DEEP_LOOKUP DIRECT_PREFILL
        DRAFT_PRENORM DRAFT_Q8 INDEX INDEX_TILE JOIN_TAIL MULTI MX4 MX8 MX_PREFILL
        MX_RUNS MX_SMALL MX_SMALL_DOWN PACK_ATTN PARALLEL_DRAFT PIPELINE READ_AHEAD
        ROWS SELECT TILE_DENSE TILE_HEAD WIDE_PREFILL
        """
        var result = Dictionary(uniqueKeysWithValues: switches.split(whereSeparator: { $0.isWhitespace })
            .map { ("AFM_V41_" + $0, "1") })
        result["AFM_V41_DSPARK"] = "5"
        result["AFM_V41_CONFIDENCE"] = "0.32"
        result["AFM_V41_COPY_LIMIT"] = "47"
        return result
    }()
}
