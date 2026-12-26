import Foundation

/// Built-ins are immutable. Custom profiles are local JSON documents with a
/// restricted name and schema, independent of any server launch credentials.
public struct AFMInferenceProfileStore: Sendable {
    public let directory: URL

    public init(directory: URL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".afm/profiles", isDirectory: true)) {
        self.directory = directory
    }

    public static func isCustomName(_ name: String) -> Bool {
        name.range(of: #"\A[a-z0-9][a-z0-9_-]{0,47}\z"#, options: .regularExpression) != nil &&
            AFMInferencePreset(rawValue: name) == nil && name != "pick"
    }

    public func file(for name: String) throws -> URL {
        guard Self.isCustomName(name) else {
            throw AFMProfileError("Choose a new profile name of 1–48 lowercase letters, digits, hyphens or underscores. Start with a letter or digit.")
        }
        return directory.appendingPathComponent(name + ".json")
    }

    public func names() throws -> [String] {
        let builtins = AFMInferencePreset.allCases.map(\.rawValue)
        guard FileManager.default.fileExists(atPath: directory.path) else { return builtins }
        let entries = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isRegularFileKey])
        return builtins + entries.compactMap { url -> String? in
            let name = url.deletingPathExtension().lastPathComponent
            guard url.pathExtension == "json", Self.isCustomName(name),
                  (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { return nil }
            return name
        }.sorted()
    }

    public func load(_ name: String) throws -> AFMInferenceProfile {
        if let base = AFMInferencePreset(rawValue: name) { return .init(base: base) }
        let url = try file(for: name)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              attrs[.type] as? FileAttributeType == .typeRegular,
              let size = attrs[.size] as? Int, size <= 65536 else {
            throw AFMProfileError("Unknown or invalid profile '\(name)'. Use --profile-list.")
        }
        let data = try Data(contentsOf: url)
        let allowed = Set(["version", "base", "model", "prefillStepSize", "prefixCaching",
                           "concurrent", "kvBits", "mtp", "mtpDepth", "assistant"])
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              Set(object.keys).isSubset(of: allowed) else {
            throw AFMProfileError("Unknown profile fields. Allowed keys are \(allowed.sorted().joined(separator: ", ")).")
        }
        let result = try JSONDecoder().decode(AFMInferenceProfile.self, from: data)
        try result.validate()
        return result
    }

    @discardableResult
    public func saveCopy(_ profile: AFMInferenceProfile, named name: String) throws -> URL {
        let url = try file(for: name)
        try profile.validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(profile)
        guard data.count <= 65536 else { throw AFMProfileError("Profile exceeds 64 KiB") }
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        // Publish the completed file without an overwrite race.
        let tmp = directory.appendingPathComponent(".\(UUID().uuidString).tmp")
        try data.write(to: tmp, options: .withoutOverwriting)
        defer { try? fm.removeItem(at: tmp) }
        try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: tmp.path)
        try fm.linkItem(at: tmp, to: url)
        return url
    }
}
