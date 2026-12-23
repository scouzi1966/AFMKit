// Flash DiT adapter conventions from ACE-Music/ACE-Music-V1-Flash v0.4.0,
// acemusic/lora.py and acemusic/backend/mlx/lora.py (Apache-2.0).
import CryptoKit
import Foundation
import MLX

/// An immutable, local Flash audio adapter. The application grants access to
/// bytes, never a path supplied by a prompt, preset or model configuration.
public struct ACEDiTAdapter: Equatable, Sendable {
    public static let maximumBytes = 256 * 1024 * 1024
    public static let maximumConfigurationBytes = 256 * 1024

    /// Optional public text for sharing. Treat imported metadata as unverified.
    public struct Publication: Sendable, Equatable {
        public let name: String
        public let creator: String?

        public init(name: String, creator: String? = nil) throws {
            for field in [name, creator].compactMap({ $0 }) {
                guard field.utf8.count <= 160, !field.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                      field.rangeOfCharacter(from: .controlCharacters) == nil else {
                    throw ACEDiTError("Use short, single-line public adapter details.")
                }
            }
            self.name = name
            self.creator = creator
        }
    }

    public let publication: Publication?
    private static let format = "ace-flash-dit-lora-v1"
    private static let model = "ACE-Music/ACE-Music-V1-Flash"

    static func exportMetadata(rank: Int, publication: Publication?) -> [String: String] {
        var meta = ["afmkit_format": format, "base_model": model, "target": "dit",
                    "rank": String(rank), "alpha": String(rank)]
        meta["name"] = publication?.name
        meta["creator"] = publication?.creator
        meta["license"] = "ace-music-v1-flash-community-license"
        meta["modification"] = "Trained Flash audio LoRA by AFMKit. Base weights unchanged."
        return meta
    }

    /// Identifies the file and optional PEFT configuration, independent of strength.
    public let fingerprint: String
    public private(set) var strength: Float
    public var layerCount: Int { pairs.count }
    private let bytes: Data
    private let pairs: [Pair]

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.fingerprint == rhs.fingerprint && lhs.strength == rhs.strength
    }

    public func scaled(to strength: Float) throws -> Self {
        var copy = self
        copy.strength = try Self.checked(strength)
        return copy
    }

    private static func checked(_ strength: Float) throws -> Float {
        guard strength > 0, strength <= 2 else {
            throw ACEDiTError("Choose a LoRA strength above zero and up to 200%.")
        }
        return strength
    }

    private struct Configuration: Decodable {
        var peft_type: String?
        var base_model_name_or_path: String?
        var lora_alpha: Float?
        var use_rslora: Bool?
        var use_dora: Bool?
        var alpha_pattern: [String: Float]?
        var fan_in_fan_out: Bool?
        var modules_to_save: [String]?
    }

    private struct Tensor: Sendable {
        let kind: String
        let shape: [Int]
        let range: Range<Int>

        func array(in bytes: Data) -> MLXArray {
            let dtype: DType = kind == "BF16" ? .bfloat16 : kind == "F16" ? .float16 : .float32
            return MLXArray(bytes.subdata(in: range), shape, dtype: dtype)
        }

        // Validate the actual data before starting a potentially long composition.
        func validate(in bytes: Data) throws {
            let finite = bytes.withUnsafeBytes { raw in
                if kind == "F32" {
                    for offset in stride(from: range.lowerBound, to: range.upperBound, by: 4) {
                        if !raw.loadUnaligned(fromByteOffset: offset, as: Float.self).isFinite { return false }
                    }
                } else {
                    let mask: UInt16 = kind == "F16" ? 0x7c00 : 0x7f80
                    for offset in stride(from: range.lowerBound, to: range.upperBound, by: 2) {
                        if raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self) & mask == mask { return false }
                    }
                }
                return true
            }
            guard finite else { throw ACEDiTError("LoRA contains non-finite weights.") }
        }

        func scalar(in bytes: Data) -> Float {
            bytes.withUnsafeBytes { raw in
                if kind == "F32" { return raw.loadUnaligned(fromByteOffset: range.lowerBound, as: Float.self) }
                let bits = raw.loadUnaligned(fromByteOffset: range.lowerBound, as: UInt16.self)
                return kind == "F16" ? Float(Float16(bitPattern: bits)) : Float(bitPattern: UInt32(bits) << 16)
            }
        }
    }

    private struct Pair: Sendable {
        let name: String
        let a, b: Tensor
        let scale: Float
    }

    /// Supply the adjacent adapter_config.json for a PEFT adapter_model.safetensors.
    /// Single-file adapters can instead specify alpha per layer or in the metadata.
    public init(safetensors data: Data, configuration: Data? = nil, strength: Float = 1) throws {
        self.strength = try Self.checked(strength)
        let invalid = ACEDiTError("Choose a valid Flash DiT LoRA in safetensors format.")
        guard (9...Self.maximumBytes).contains(data.count),
              (configuration?.count ?? 0) <= Self.maximumConfigurationBytes else { throw invalid }
        let size = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard size <= 1_048_576, size < data.count - 8 else { throw invalid }
        let start = 8 + Int(size)
        let header = data.dropFirst(8).prefix(Int(size))
        guard var entries = try JSONSerialization.jsonObject(with: header) as? [String: Any],
              entries.count <= 24 * 8 * 3 + 1 else { throw invalid }
        // MLX writes JSON null when there is no metadata. PEFT may omit the key.
        let raw = entries.removeValue(forKey: "__metadata__")
        let metadata: Any = raw is NSNull ? [String: String]() : (raw ?? [String: String]())
        guard let meta = metadata as? [String: String], !entries.isEmpty else { throw invalid }
        if let format = meta["afmkit_format"] {
            guard format == Self.format, meta["base_model"] == Self.model, meta["target"] == "dit",
                  let rank = Int(meta["rank"] ?? ""), (1...64).contains(rank),
                  meta["alpha"] == String(rank), configuration == nil else {
                throw ACEDiTError("Incompatible AFMKit sound adapter. Choose the standalone Flash file.")
            }
            publication = try meta["name"].map {
                try Publication(name: $0, creator: meta["creator"])
            }
        } else {
            publication = nil
        }
        let config = try configuration.map { try JSONDecoder().decode(Configuration.self, from: $0) } ?? Configuration()
        let base = (config.base_model_name_or_path ?? meta["base_model"] ?? "").lowercased()
        guard (config.peft_type ?? "LORA") == "LORA", config.use_dora != true,
              config.fan_in_fan_out != true, config.alpha_pattern?.isEmpty != false,
              config.modules_to_save?.isEmpty != false, !base.contains("yue2"), !base.contains("acestep-v15"),
              meta["target"].map({ $0.lowercased() == "dit" }) ?? true else {
            throw ACEDiTError("Choose a standard ACE Music V1 Flash DiT LoRA for the audio model.")
        }

        // Check sizes, offsets and coverage before constructing any MLX arrays.
        var parts = [String: [String: Tensor]]()
        var tensors = [Tensor]()
        for (key, entry) in entries {
            let (name, side) = try Self.target(key)
            guard let item = entry as? [String: Any], let kind = item["dtype"] as? String,
                  ["F16", "BF16", "F32"].contains(kind),
                  let shape = item["shape"] as? [Int], shape.count <= 2,
                  shape.allSatisfy({ (1...6144).contains($0) }),
                  side == "alpha" ? shape.reduce(1, *) == 1 : shape.count == 2,
                  let offsets = item["data_offsets"] as? [Int], offsets.count == 2,
                  offsets[0] >= 0, offsets[0] < offsets[1], offsets[1] <= data.count - start,
                  offsets[1] - offsets[0] == shape.reduce(kind == "F32" ? 4 : 2, *),
                  parts[name]?[side] == nil else { throw invalid }
            let tensor = Tensor(kind: kind, shape: shape, range: (start + offsets[0])..<(start + offsets[1]))
            parts[name, default: [:]][side] = tensor
            tensors.append(tensor)
        }
        var next = start
        for tensor in tensors.sorted(by: { $0.range.lowerBound < $1.range.lowerBound }) {
            guard tensor.range.lowerBound == next else { throw invalid }
            next = tensor.range.upperBound
        }
        guard next == data.count else { throw invalid }
        let snapshot = data.startIndex == 0 ? data : Data(data)
        var pairs = [Pair]()
        for name in parts.keys.sorted() {
            try Task.checkCancellation()
            guard let part = parts[name], let a = part["A"], let b = part["B"], a.shape[0] == b.shape[1],
                  [b.shape[0], a.shape[1]] == Self.flashShape(name) else {
                throw ACEDiTError("Incomplete or incompatible Flash DiT LoRA pair for \(name).")
            }
            for tensor in part.values { try tensor.validate(in: snapshot) }
            if meta["afmkit_format"] != nil, meta["rank"] != String(a.shape[0]) || part["alpha"] != nil {
                throw invalid
            }
            let rank = Float(a.shape[0])
            let alpha = part["alpha"]?.scalar(in: snapshot) ?? config.lora_alpha ??
                (meta["alpha"] ?? meta["lora_alpha"]).map { Float($0) ?? .nan }
            let factor = alpha.map { $0 / (config.use_rslora == true ? sqrt(rank) : rank) } ??
                Float(meta["lora_scale"] ?? "1") ?? .nan
            guard factor.isFinite, factor > 0 else { throw invalid }
            pairs.append(Pair(name: name, a: a, b: b, scale: factor))
        }
        self.pairs = pairs
        bytes = snapshot
        var hash = SHA256()
        hash.update(data: snapshot)
        if let configuration { hash.update(data: configuration) }
        fingerprint = hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func target(_ key: String) throws -> (String, String) {
        var name = key[...]
        for prefix in ["base_model.model.", "diffusion_model.", "model.", "transformer."] where name.hasPrefix(prefix) {
            name = name.dropFirst(prefix.count)
        }
        let suffixes = [(".lora_down.weight", "A"), (".lora_up.weight", "B"), (".alpha", "alpha")] +
            ["A", "B"].flatMap { side in
                [".default.weight", ".weight", ".default", ""].map { (".lora_" + side + $0, side) }
            }
        guard let (suffix, side) = suffixes.first(where: { name.hasSuffix($0.0) }) else {
            throw ACEDiTError("Unsupported Flash DiT LoRA tensor.")
        }
        return ("model.transformer." + name.dropLast(suffix.count) + ".weight", side)
    }

    // Fail early on LM adapters, even when the file has no target metadata.
    private static func flashShape(_ name: String) -> [Int]? {
        let p = name.split(separator: ".", omittingEmptySubsequences: false)
        guard p.count == 7, p[2] == "layers", let i = Int(p[3]), (0..<24).contains(i), String(i) == p[3] else { return nil }
        let full = (i + 1).isMultiple(of: 4)
        switch (p[4], p[5]) {
        case ("mlp", "gate_proj"), ("mlp", "up_proj"): return [6144, 2048]
        case ("mlp", "down_proj"): return [2048, 6144]
        case ("self_attn", "q_proj") where full: return [4096, 2048]
        case ("self_attn", "k_proj") where full, ("self_attn", "v_proj") where full: return [512, 2048]
        case ("self_attn", "o_proj") where full: return [2048, 2048]
        case ("linear_attn", "in_proj_qkv") where !full: return [6144, 2048]
        case ("linear_attn", "in_proj_z") where !full, ("linear_attn", "out_proj") where !full: return [2048, 2048]
        case ("linear_attn", "in_proj_a") where !full, ("linear_attn", "in_proj_b") where !full: return [16, 2048]
        default: return nil
        }
    }

    /// Merge into a freshly loaded backbone, one projection at a time. Never write back to disk.
    func merge(into weights: inout [String: MLXArray]) throws {
        for pair in pairs {
            try Task.checkCancellation()
            guard let base = weights[pair.name], base.shape == [pair.b.shape[0], pair.a.shape[1]] else {
                throw ACEDiTError("Missing or incompatible LoRA target \(pair.name).")
            }
            let delta = matmul(pair.b.array(in: bytes).asType(.float32), pair.a.array(in: bytes).asType(.float32))
            let merged = (base.asType(.float32) + delta * (pair.scale * strength)).asType(base.dtype)
            // Evaluating here bounds the live graph and checks overflow in the destination dtype.
            let finite = MLX.isFinite(merged).all()
            try checkedEval(merged, finite)
            guard finite.item(Bool.self) else {
                throw ACEDiTError("LoRA overflow. Try a lower strength.")
            }
            weights[pair.name] = merged
        }
    }
}
