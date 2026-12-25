#if Xe
import AFMKitCore
import CAFMKitLlama
import Foundation

public struct XeDevice: Sendable, Hashable {
    public let name: String
    public let description: String
    public let pciAddress: String
    public let memoryBytes: Int
    public let backend: XeBackend

    // llama.cpp registers backends process-wide. Never tear them down under another model.
    private static let initialized: Void = llama_backend_init()

    private static func enumerate() -> [(XeDevice, OpaquePointer)] {
        _ = initialized
        return (0..<ggml_backend_dev_count()).compactMap { index in
            guard let device = ggml_backend_dev_get(index) else { return nil }
            var props = ggml_backend_dev_props()
            ggml_backend_dev_get_props(device, &props)
            guard props.type == GGML_BACKEND_DEVICE_TYPE_GPU, let pci = props.device_id,
                  let name = props.name else { return nil }
            let deviceName = String(cString: name)
            let backend: XeBackend
            if deviceName.hasPrefix("Vulkan") { backend = .vulkan }
            else if deviceName.hasPrefix("SYCL") { backend = .sycl }
            else { return nil }
            let info = XeDevice(name: deviceName, description: String(cString: props.description),
                                pciAddress: String(cString: pci).lowercased(), memoryBytes: props.memory_total,
                                backend: backend)
            return (info, device)
        }
    }

    public static func available() -> [XeDevice] { enumerate().map(\.0) }

    static func resolve(_ address: String, backend: XeBackend) throws -> OpaquePointer {
        guard let match = enumerate().first(where: { $0.0.backend == backend && $0.0.pciAddress == address }) else {
            throw AFMError.unavailable("No \(backend.rawValue) GPU at \(address).")
        }
        return match.1
    }
}

/// Non-Sendable by design. Each instance and its KV state belong to one provider actor.
final class XeRuntime {
    let model: OpaquePointer
    let context: OpaquePointer
    let vocabulary: OpaquePointer
    let limit: Int

    init(_ config: XeConfiguration, embedding: Bool = false) throws {
        let gpu = try XeDevice.resolve(config.pciAddress, backend: config.backend)
        var devices: [OpaquePointer?] = [gpu, nil]
        let loaded = devices.withUnsafeMutableBufferPointer { buffer in
            var params = llama_model_default_params()
            // Avoid the non-mapped async upload path that faulted with 32B on Mesa 25.2.8.
            params.use_mmap = true
            params.devices = buffer.baseAddress
            params.split_mode = LLAMA_SPLIT_MODE_NONE
            params.main_gpu = 0
            params.n_gpu_layers = Int32.max
            return llama_model_load_from_file(config.file.path, params)
        }
        guard let loaded else { throw AFMError.loadingFailed("Cannot load \(config.file.lastPathComponent).") }
        guard let vocab = llama_model_get_vocab(loaded),
              llama_model_has_decoder(loaded), !llama_model_has_encoder(loaded),
              config.contextSize <= llama_model_n_ctx_train(loaded) else {
            llama_model_free(loaded)
            throw AFMError.loadingFailed("Expected a decoder-only model within its training context.")
        }
        var params = llama_context_default_params()
        params.n_ctx = UInt32(config.contextSize)
        params.n_batch = UInt32(min(config.contextSize, 2048))
        params.n_ubatch = min(512, params.n_batch)
        params.n_threads = Int32(min(8, ProcessInfo.processInfo.activeProcessorCount))
        params.n_threads_batch = params.n_threads
        params.embeddings = embedding
        if embedding { params.pooling_type = LLAMA_POOLING_TYPE_LAST }
        guard let ctx = llama_init_from_model(loaded, params) else {
            llama_model_free(loaded)
            throw AFMError.loadingFailed("Could not initialize \(config.backend.rawValue) context.")
        }
        model = loaded
        vocabulary = vocab
        context = ctx
        limit = config.contextSize
    }

    deinit {
        llama_free(context)
        llama_model_free(model)
    }

    func tokens(_ text: String, template: Bool = false) throws -> [Int32] {
        guard let bytes = Int32(exactly: text.utf8.count) else { throw AFMError.invalidRequest("Input too large.") }
        var result = [Int32](repeating: 0, count: limit)
        let count = llama_tokenize(vocabulary, text, bytes, &result, Int32(limit), true, template)
        guard count >= 0 else { throw AFMError.invalidRequest("Tokenized input exceeds context.") }
        return Array(result.prefix(Int(count)))
    }

    func reset() {
        llama_memory_clear(llama_get_memory(context), true)
    }

    func decode(_ tokens: [Int32]) throws {
        guard !tokens.isEmpty else { throw AFMError.invalidRequest("Empty token sequence.") }
        let batchSize = Int(llama_n_ubatch(context))
        for start in stride(from: 0, to: tokens.count, by: batchSize) {
            try Task.checkCancellation()
            var chunk = Array(tokens[start..<min(tokens.count, start + batchSize)])
            let status = chunk.withUnsafeMutableBufferPointer { buffer in
                llama_decode(context, llama_batch_get_one(buffer.baseAddress, Int32(buffer.count)))
            }
            guard status == 0 else { throw AFMError.generationFailed("Decode failed (\(status)).") }
            // The next llama_decode clears the host buffer for pooled embeddings.
            // Finish any queued device-to-host copy before that buffer is freed.
            // The final result getter already synchronizes.
            if start + chunk.count < tokens.count { llama_synchronize(context) }
        }
    }
}
#endif
