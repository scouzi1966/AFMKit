# Integrate a Swift host

## Install the minimum dependency graph

Use the root [Package.swift](../Package.swift). The directories in `Packages/` are source targets of the same Swift package. For a clone, initialize the pinned `vendor/ds4` submodule with `git submodule update --init --recursive`. Vendored MLX is ordinary source. Avoid adding a second independent copy of the MLX graph.

Use Swift tools 6.1 or newer. The macOS deployment floor is 26. On iOS 16+ the audited surface is limited to `AFMKitCore`, `AFMOpenAICompat` and `AFMKitInference`. A provider must come from the host there. The three Foundation Models products require the compiler gate and runtime checks in [Providers](PROVIDERS.md).

This is a complete manifest for a macOS consumer. Put application code in `Sources/ChatHost/`. For parity with AFM 0.9.22 change the exact pin to `0.1.24`. For paired development substitute `.package(name: "AFMKit", path: "../AFMKit")` in the dependency list.

```swift
// swift-tools-version: 6.1
import PackageDescription

let package = Package(
    name: "ChatHost",
    platforms: [.macOS("26.0")],
    dependencies: [
        .package(url: "https://github.com/scouzi1966/AFMKit.git", exact: "0.1.25")
    ],
    targets: [
        .executableTarget(name: "ChatHost", dependencies: [
            .product(name: "AFMKitCore", package: "AFMKit"),
            .product(name: "AFMOpenAICompat", package: "AFMKit"),
            .product(name: "AFMKitInference", package: "AFMKit"),
            .product(name: "AFMKitMLX", package: "AFMKit")
        ])
    ]
)
```

## Generate a first answer

The following helper takes a **previously installed** model. Resolve files first to avoid accidentally selecting a remote ID. Check [provider-specific sidecar behavior](PROVIDERS.md) separately for offline deployments. For an interactive app, keep one engine loaded for repeated calls, own it for the session, cancel active generation before switching models and unload once at the end.

```swift
import AFMKitCore
import AFMKitInference
import AFMKitMLX
import AFMOpenAICompat

func answer(modelID: String, prompt: String) async throws -> AFMResponse {
    guard let local = AFMMLXModelStore().localDirectory(for: modelID) else {
        throw AFMError.unavailable("Select a downloaded checkpoint.")
    }
    let registry = AFMProviderRegistry()
    try registry.register(AFMMLXProviderFactory())
    let engine = try AFMEngine(
        providerID: AFMMLXProviderFactory.providerID,
        modelID: AFMModelID(rawValue: local.path),
        configuration: .init(values: [
            "enablePrefixCaching": .bool(true),
            "maxConcurrent": .integer(1)
        ]),
        registry: registry
    )
    do {
        let descriptor = try await engine.load()
        print(descriptor.displayName, descriptor.capabilities)
        let result = try await engine.respond(
            to: [Message(role: "user", content: prompt)],
            GenerationConfig(temperature: 0, maxTokens: 512, reasoningEnabled: false)
        )
        await engine.unload()
        return result
    } catch {
        await engine.unload()
        throw error
    }
}
```

`AFMResponse.content` is the visible answer. Inspect `finishReason`, `reasoningContent`, `toolCalls`, `logprobs`, `promptTokens`, `cachedPromptTokens`, `completionTokens`, `reasoningTokens` and metadata separately. A length stop or a pending tool call can yield empty content. Check whether reasoning consumed the budget before assuming a broken download.

The [quickstart](../Examples/AFMKitQuickstart/Sources/AFMKitQuickstart/main.swift) demonstrates provider selection and a complete event switch. Its manifest links `AFMKitApple` even on the MLX route, so build it with Swift 6.4 and the appropriate SDK. With consent for any missing model downloads, run from the repo root using the executable target's actual name.

```sh
swift run -c release --package-path Examples/AFMKitQuickstart AFMKitQuickstart mlx mlx-community/Qwen3-0.6B-4bit "Give one word for frozen water."
```

## Maintain correct stream state

Use `AFMEngine.streamEvents` when the UI needs progressive output. This reducer assumes the caller owns a loaded engine. It only handles the visible answer and deliberately returns the terminal reason to its caller.

```swift
func visibleAnswer(engine: AFMEngine, prompt: String) async throws -> (String, AFMFinishReason) {
    var answer = ""
    var reason: AFMFinishReason = .unknown
    for try await event in engine.streamEvents(
        to: [Message(role: "user", content: prompt)],
        GenerationConfig(maxTokens: 1024)
    ) {
        try Task.checkCancellation()
        switch event {
        case .text(let action, let value, _):
            if action == .replace { answer = value } else { answer += value }
        case .completed(let finish):
            reason = finish
        default:
            break
        }
    }
    return (answer, reason)
}
```

For a complete client, apply these rules.

- Maintain independent text and reasoning buffers. A replacement supersedes the accumulated value in that channel. Do not append a full regenerated snapshot. Keep private reasoning out of logs and user-visible text unless intentionally exposed by the product.
- Store usage, metadata and token probabilities separately. A stream can throw. On cancellation stop consuming, cancel the owning task, await its completion and free the model through the host lifecycle. Distinguish `.stop`, `.length`, `.toolCalls`, `.cancelled`, `.contentFilter`, `.error` and `.unknown`.
- For `.toolCall`, correlate by call ID. Collect `.started` and `.argumentsDelta` events, discard `.retracted` and wait for a completed, accepted call. Validate name, schema, argument sizes, permissions and replay protection before execution. Append the assistant call and matching tool result with its original ID. Preserve names where a template requires them. Limit rounds, deadlines and total output. Treat tool output as untrusted input.
- Use `GenerationConfig.tools` and `responseFormat` only on a compatible route. Validate returned JSON independently, including schemas and required fields. A partial output, unsupported constraint or parser repair cannot authorize an action.
- The engine's [OpenAI adaptation](../Sources/AFMKitInference/AFMOpenAICompatibility.swift) accepts `Message` objects and converts supported parts to Core. It is not an HTTP listener. Check payload types and media size before decoding data URLs.

## Select the correct layer

| Change | Contract and verification |
| --- | --- |
| Sampling or budgets for one request | `GenerationConfig` defaults to provider selection for optional fields. Temperature, topP, topK, minP, repetitionPenalty, presencePenalty, seed, logprobs, topLogprobs, maxTokens, reasoningEnabled, stop, tools and responseFormat are optional. Metadata defaults empty. `ignoreEndOfSequence` defaults false and requires a hard bound when enabled. Validate support per provider. |
| Typed provider integration | `AFMRequest(messages: [AFMMessage(role: .user, text: "Hello")])` goes directly to an `AFMModel`. Use `AFMGenerationOptions` and `AFMToolDefinition`. Core events are `.responseText` and `.reasoningText`. The engine facade translates these to `.text` and `.reasoning` and handles stop normalization. |
| Loading, caching, scheduling and kernel choice | Set provider configuration before construction. The engine constructor requires a positive `maximumConcurrentRequests` and defaults to 1. This value alone does not configure the MLX batch scheduler. Measure actual admission under load. |
| New provider | Implement `AFMProviderFactory` and `AFMModel`. Make IDs unique, declare privacy and capabilities honestly, handle availability, load, buffered and streamed requests, terminal errors and unload. Return `AnyAFMModel` from the factory. Register once in a scoped registry. Test with isolated state and deterministic fake output before real hardware. |
| Tool or wire schema change | Update [compatibility DTOs](../Sources/AFMOpenAICompat) and engine conversion tests. Verify the maclocal-api route separately if needed. Preserve backwards compatibility for IDs, usage and streamed deltas. |

See [Core](../Sources/AFMKitCore), [Inference](../Sources/AFMKitInference) and [the verification guide](VERIFICATION.md) for the types and test boundaries.
