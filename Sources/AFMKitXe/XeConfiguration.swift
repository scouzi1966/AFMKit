import AFMKitCore
import Foundation

/// Select the provider paired with the native libraries loaded by the host process.
public enum XeBackend: String, Hashable, Sendable {
    case vulkan
    case sycl
}

/// Hosts choose the local weights and hardware. Neither can come from a chat request.
public struct XeConfiguration: Sendable, Hashable {
    public let modelID: String
    public let file: URL
    public let pciAddress: String
    public let contextSize: Int
    public let backend: XeBackend

    public init(modelID: String, file: URL, pciAddress: String, contextSize: Int = 4096,
                backend: XeBackend = .vulkan) throws {
        guard !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              file.isFileURL, !file.path.utf8.contains(0),
              pciAddress.range(of: #"\A[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[01][0-9a-fA-F]\.[0-7]\z"#,
                               options: .regularExpression) != nil,
              (32...131072).contains(contextSize) else {
            throw AFMError.invalidRequest("Expected a model ID, local GGUF, PCI address and context size 32...131072.")
        }
        self.modelID = modelID
        self.file = file
        self.pciAddress = pciAddress.lowercased()
        self.contextSize = contextSize
        self.backend = backend
    }

    public var descriptor: AFMModelDescriptor {
        AFMModelDescriptor(
            providerID: "xe", modelID: .init(rawValue: modelID), displayName: modelID,
            capabilities: [.text, .streaming], contextWindow: contextSize,
            privacyBoundary: .device, requiresNetwork: false,
            metadata: ["backend": .string(backend.rawValue), "pciAddress": .string(pciAddress)]
        )
    }
}
