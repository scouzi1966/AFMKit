# Choose and configure a provider

Build on [the engine example](SDK.md). Start by identifying the exact provider ID, model ID or local path, checkpoint revision and quantization. Record network requirements separately for acquiring assets and running inference.

| Provider ID | Factory | What to load |
| --- | --- | --- |
| `mlx` | `AFMMLXProviderFactory` | An MLX-compatible checkpoint, typically a Hub repository ID or local snapshot |
| `dwarfstar` | `AFMDwarfStarProviderFactory` | A compatible ds4 checkpoint or GGUF path. A remote repository must first be resolved to suitable local assets. |
| `apple.foundation-models` | `AFMFoundationProviderFactory` | `apple.system.default` for local Apple Intelligence, `apple.private-cloud-compute` for Apple cloud inference |

The [matrix](matrix.json) gives every canonical MLX architecture in the checked-in sets and the curated repository IDs. A name match or inclusion in a picker is insufficient for an execution guarantee.

## Acquire and inspect MLX weights

```swift
import AFMKitMLX

func prepareInstalledOrApproved(id: String, allowDownload: Bool) async throws -> Bool {
    let store = AFMMLXModelStore()
    if store.localDirectory(for: id) == nil {
        guard allowDownload else { return false }
        _ = try await store.preflightRemoteArchitecture(for: id)
        _ = try await store.downloadModelPackage(for: id) { progress in
            if progress.totalUnitCount > 0 {
                print(progress.completedUnitCount, progress.totalUnitCount)
            }
        }
    }
    guard let local = store.localDirectory(for: id) else { return false }
    _ = try AFMMLXModelArchitecture.preflightConfiguration(in: local, modelID: id)
    return true
}
```

- Before downloading, check access, licensing, destination, free space for remaining shards and temporary files, memory headroom and whether another cache already holds the same revision. For managed deployments verify the expected revision and checksums separately. Preflight parses metadata and can reject a draft-only architecture, unsupported layout or blocked Metal path. It does not validate all weights.
- `AFMMLXModelCatalog.defaultModelID` is `mlx-community/Qwen3-VL-4B-Instruct-5bit`. This is a catalog default. A host can supply its own selection. The architecture mapping and loader live in [AFMMLXModelArchitecture](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXModelArchitecture.swift) and [MLXModelService](../Packages/AFMKitMLX/Sources/AFMKitMLX/Models/MLXModelService.swift). Use `canonicalModelType` for aliases, then the actual configuration. `afmoe` is blocked. Do not bypass the check.
- `AFMMLXModelStore` also exposes `loadReference`, `modelPresentation`, `isAvailableLocally`, `modelSelectionOptions` and `descriptor`. Compare the selected ID with the resolved directory, then the loaded descriptor. Inspect tokenizer, chat template, vision processor and any separately declared draft or n-gram assets. Test real text and a known image independently.
- `Xet` is enabled by default. To opt out in the consuming manifest set `traits: []` on the root dependency. Exact pins may still resolve, and other dependencies may enable the trait. Check [the Xet gate](../Scripts/check-xet-trait.sh). Completed DwarfStar downloads can be reused. New work uses `afm-dwarfstar-v2` and an older partial download may consume space alongside a restarted one.
- Display indeterminate progress until a real total is known. Inspect [AFMDownloadProgressUserInfo](../Sources/AFMKitCore/AFMDownloadProgress.swift) for active files, transports, completed and total files. Keep byte totals distinct from file counts. Recheck the final path and loading before declaring success. Before authorized deletion unload, inspect `removablePackageDirectory(for:)`, check ownership and use `deleteLocalModelPackage(for:)` only on the confirmed package.

## Configure MLX before load

In 0.1.26 and later, resolve an [inference profile](../docs/INFERENCE_PROFILES.md) from checkpoint metadata and hardware before loading. Inspect `plan.approximate` and `plan.notes`. DeepSeek Speed may skip decoder work and change answers. Use full prefill unless the caller requests that tradeoff. Launch any required dedicated worker with `plan.environment` before runtime initialization. Applying a plan does not set the process environment. Muse assistance needs a compatible local assistant. Qwen4 profiles keep ordinary decode by default.

[Runtime configuration](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXRuntime.swift) exposes the typed initializer and the narrower dictionary adapter. See `derived.settings.AFMMLXRuntimeConfiguration` for every initializer field, and `derived.mlxProviderKeys` for recognized scalar keys. A typo or wrong value type can leave the default in effect. `defaultChatTemplateKwargs` is a typed option. The factory descriptor advertises a subset of the parser's keys.

| Dial | Default and effect |
| --- | --- |
| Kernel and sidecar | `kernelEngine = .native`, also accepts `.ds4` where supported. `mlxKernels` takes precedence over `kernelEngine` in the dictionary. This changes kernel selection within MLX. `qwenNGramResidency = .mapped`, alternatively `.prewarm`. The deprecated mmap switch has no runtime effect. |
| Prefill | Leave `prefillStepSize` nil for [architecture policy](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXGenerationPlanner.swift). Default 1024, `qwen4_exp` 4096, `apertus` and `muse_glimmer` 2048. Explicit values override recommendations. Model implementations can impose smaller chunks. Changing boundaries can change output. |
| Cache | `enablePrefixCaching = true` where supported, `kvBits = nil` and `kvEvictionPolicy = "none"`. KV precision is independent of weight precision. Verify prompt replay and changed suffixes. Disable cache for cold prefill comparisons. |
| Concurrency | `maxConcurrent = 0`. Values below 2 disable scheduler startup. Higher values request a scheduler only for compatible models. Check memory and response isolation for each active client count. |
| Drafting | `mtpEnabled = false`, `mtpDepth = 3` in the typed SDK initializer, `mtpModelID` and `eagle3DrafterPath` nil. Check the actual model-specific depth and sidecar. EAGLE3 is a separate dense Gemma4 text path. Qwen 3.8 can prefetch a matching missing head in the background even when MTP is disabled. Review [resource policy](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXMTPRuntimePolicy.swift) before promising zero downloads. |
| Output | `forceVLM`, `forceDisableThinking`, `enableGrammarConstraints` and `fixToolArguments` default false. `toolCallParser` is unset. `noThinking` is an alias for `forceDisableThinking`. Test structured output and reasoning boundaries against the actual template. |
| Diagnostics | `cacheProfilePath`, `gpuCapturePath`, `gpuTraceDuration` unset. `trace`, `gpuProfile` and `gpuProfileBandwidth` off. Enable only the necessary instrumentation and disable it before timed runs. Use private paths. |

For direct lifecycle control use `AFMMLXRuntime(modelID:configuration:)`, then `load`, `prewarm` if needed and `unload`. Prefer the [provider facade](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXProvider.swift) for portable applications. A local execution boundary still permits downloads or user-supplied media fetched by the host. Preserve [media validation](../Packages/AFMKitMLX/Sources/AFMKitMLX/AFMMLXMediaSecurityPolicy.swift), including URL, redirect, address, MIME, item, byte and decoded pixel limits. The MLX policy allows at most eight items, 20 MiB per item and 40 MiB aggregate. A model can impose stricter constraints.

### Model-specific decisions

- **Muse Glimmer 1.5** uses the vision factory for text and images, with no video. The template accepts `reasoning_effort` values `low`, `medium`, `high` and `xhigh`. Omission preserves its default. Disabling thinking maps to low. The [Muse instructions](../README.md#muse-glimmer-15) describe the optional 5.54 GB local assistant. For the documented M3 Ultra experiment set `mtpEnabled: true`, `mtpDepth: 7` and `mtpModelID` to the assistant folder with `config.json` and `model.safetensors`. Greedy text may use it. Sampling, tools, media, stop sequences and constrained output take the ordinary path. Check completions because batched verification can change rounding.
- **[Qwen4 35B](../docs/QWEN4_35B_M3_ULTRA.md)** benchmarked `mlx-community/Qwen4-35B-A3B-4bit` with ordinary decode. Use the same weights and template for a control. Loading a vision tower with text requests does not measure image encoding. Treat another quant or draft head as a separate test. **[Qwen3.8 Flash Next](../docs/QWEN38_FLASH_NEXT_PERFORMANCE.md)** has distinct [layout](../docs/QWEN_NEXT_CHECKPOINT_LAYOUT.md) and [experimental options](../docs/QWEN_NEXT_OPT_IN_MATRIX.md). Do not transfer tuned values across families.
- **[DeepSeek V4.1 Flash 1214](../docs/DEEPSEEK_V41_FLASH.md)** uses native MLX with all 48 original shards available for the model lifetime. Plan for roughly 475 GiB of storage, 280 GiB of packed weights and at least 290 GiB of recommended Metal working set plus OS headroom. Use one text sequence, 512-token prefill steps and no prefix caching. Budget at most 32,768 prompt and generated tokens combined. This snapshot excludes converted quants, DSpark, DSML tools, images and prefix snapshots on this path.
- **[GLM-5.3 Flash](../docs/GLM53_FLASH.md)** can fall back to text when multimodal assets are incomplete. Use depth 1 for its qualified embedded predictor. See [Apertus](../docs/APERTUS.md) for a distinct generation policy. Read the actual test record before extrapolating to other weights.

## DwarfStar

Use [AFMDwarfStarCheckpointCatalog](../Packages/AFMKitDwarfStar/Sources/AFMKitDwarfStar/AFMDwarfStarCheckpoint.swift) to inspect GGUF metadata. The accepted GGUF architecture is `deepseek4`. Checkpoint directories need `model_type = deepseek_v4` and a compatible layout. For authorized remote acquisition call `try await AFMDwarfStarHubResolver().resolve(repositoryID: repo, requestedPath: path)`. Pass the local result as `modelPath` or the model ID. Avoid guessing by extension or repository name.

[AFMDwarfStarRuntimeConfiguration](../Packages/AFMKitDwarfStar/Sources/AFMKitDwarfStar/AFMDwarfStarProvider.swift) defaults to context 32,768, prefill chunk 0, power 100%, prefix caching off and one client. DSpark has no support path by default. With matching assets the draft token count defaults to 5 and is clamped to 1–16, confidence threshold defaults to 0.7 and is clamped to 0–1, strict mode defaults false. Check resource loading and test cancellation, admission and tool parsing. Keep these options separate from native V4.1.

## Apple and Foundation Models bridges

Compile `AFMKitApple`, `AFMKitFoundationModelsMLX` and `AFMKitFoundationModelsDwarfStar` only with Swift 6.4+ and the appropriate SDK. Gate runtime use on macOS 27+. Register `AFMFoundationProviderFactory()` and use its `onDeviceModelID` or `privateCloudComputeModelID`. Call `availability()` before load and report the actual reason when unavailable. Configuration keys include `systemPrompt` and `reasoningLevel` with automatic, light, moderate or deep. The private cloud route exposes light, moderate and deep reasoning. The on-device descriptor advertises no reasoning levels. Both routes require registered native tools to advertise tool calling. See [FoundationProvider](../Sources/AFMKitApple/FoundationProvider.swift).

For Private Cloud Compute, verify the signed process and provisioning profile carry `com.apple.developer.private-cloud-compute`, check availability and quota and obtain permission to send the task to the cloud. Do not silently change the privacy boundary. See [Apple contract](../docs/APPLE_PROVIDER_CONTRACT.md).

If the host already uses Apple's `LanguageModel` interface, select `MLXLanguageModel` or `DwarfStarLanguageModel` and its executor for a local backend. Verify transcript translation, tool results, cancellation and the final lease release. A Foundation Models interface alone does not tell you which backend actually served the request.
