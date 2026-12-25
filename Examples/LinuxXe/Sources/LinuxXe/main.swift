import AFMKitCore
import AFMKitInference
import AFMKitXe
import AFMOpenAICompat
import Foundation

func run(_ args: [String]) async throws {
    if args.first == "import-mlx" {
        guard (3...4).contains(args.count),
              let format = XeMLXImporter.Format(rawValue: args.count == 4 ? args[3] : "q4_1") else {
            throw AFMError.invalidRequest("Usage: LinuxXe import-mlx CHECKPOINT_DIRECTORY NEW_GGUF [q4_1|f16]")
        }
        let output = URL(fileURLWithPath: args[2])
        try XeMLXImporter.convert(checkpoint: URL(fileURLWithPath: args[1]), to: output, format: format)
        print(output.path)
        return
    }
    if args == ["devices"] {
        for device in XeDevice.available() {
            print("\(device.pciAddress)  \(device.name)  \(device.description)  \(device.memoryBytes >> 20) MiB")
        }
        return
    }
    guard args.count == 4, ["chat", "embed", "bench"].contains(args[0]) else {
        throw AFMError.invalidRequest("Usage: LinuxXe devices | import-mlx DIR NEW_GGUF [q4_1|f16] | (chat|embed|bench) PCI_ADDRESS LOCAL_GGUF TEXT")
    }
    let name = ProcessInfo.processInfo.environment["AFMKIT_XE_BACKEND"] ?? "vulkan"
    guard let backend = XeBackend(rawValue: name) else {
        throw AFMError.invalidRequest("AFMKIT_XE_BACKEND must be vulkan or sycl.")
    }
    let config = try XeConfiguration(modelID: "local", file: URL(fileURLWithPath: args[2]),
                                     pciAddress: args[1], backend: backend)
    if args[0] == "embed" {
        let embeddings = try XeEmbeddingBackend(configuration: config)
        let result = try await embeddings.embed([args[3]])
        print("Dimensions: \(embeddings.nativeDimension), tokens: \(result.tokenCounts[0])")
        print("First 8 components: \(result.vectors[0].prefix(8))")
        return
    }

    let registry = AFMProviderRegistry()
    try registry.register(XeProvider(models: [config]))
    let engine = try AFMEngine(providerID: "xe", modelID: "local", registry: registry)
    try await engine.load()
    let messages = [Message(role: "user", content: args[3])]
    if args[0] == "bench" {
        try await benchmark(engine, messages: messages, backend: backend, config: config)
        await engine.unload()
        return
    }
    for try await delta in engine.streamRespond(to: messages, .init(temperature: 0, maxTokens: 128)) {
        FileHandle.standardOutput.write(Data(delta.utf8))
    }
    print()
    await engine.unload()
}

do {
    try await run(Array(CommandLine.arguments.dropFirst()))
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
