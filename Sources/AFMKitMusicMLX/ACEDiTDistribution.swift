import CryptoKit
import Foundation

/// The Flash agreement is supplied by the host so packaging needs no network
/// access. Review the license and notice together before adding a new revision.
public struct ACEFlashAgreement: Sendable {
    public static let source = "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE"
    fileprivate let bytes: Data

    public init(_ bytes: Data) throws {
        guard bytes.count == 14_145, SHA256.hash(data: bytes).map({ String(format: "%02x", $0) }).joined()
                == "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16" else {
            throw ACEDiTError("Use the unchanged ACE Music v1 Flash agreement from \(Self.source).")
        }
        self.bytes = bytes
    }
}

extension ACEDiTTrainer.Result {
    /// Create a new, self-contained adapter folder. Hosts can use a platform
    /// sharing service or compress this folder for download. No network I/O.
    public func writeDistribution(to folder: URL, agreement: ACEFlashAgreement) throws {
        let files = FileManager.default
        guard folder.isFileURL, !files.fileExists(atPath: folder.path) else {
            throw ACEDiTError("Choose a new local folder for the sound adapter.")
        }
        try Task.checkCancellation()
        let stage = folder.deletingLastPathComponent().appendingPathComponent(UUID().uuidString, isDirectory: true)
        try files.createDirectory(at: stage, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? files.removeItem(at: stage) }
        let notice = """
        ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.

        """
        let readme = """
        # Flash sound adapter

        Based on ACE Music v1 Flash. [ACE Music](https://acemusic.ai)

        AFMKit trained the additional LoRA weights in Sound.safetensors for the
        last diffusion block. You need a local ACE Music v1 Flash model and a
        compatible player. See LICENSE and NOTICE before using or redistributing.

        In a compatible JamDial build, open Studio → Song → Compose → Advanced
        Studio → Sound adapter. Choose this folder. Start at 100% strength.
        A song card can reference this adapter by its SHA-256 fingerprint.

        SHA-256 `\(adapter.fingerprint)`

        """
        try write(to: stage.appendingPathComponent("Sound.safetensors"))
        try agreement.bytes.write(to: stage.appendingPathComponent("LICENSE"), options: .withoutOverwriting)
        try Data(notice.utf8).write(to: stage.appendingPathComponent("NOTICE"), options: .withoutOverwriting)
        try Data(readme.utf8).write(to: stage.appendingPathComponent("README.md"), options: .withoutOverwriting)
        try Task.checkCancellation()
        try files.moveItem(at: stage, to: folder)
    }
}
