# Inference profiles for AFMKitMLX

`AFMInferenceProfile` resolves a named execution policy using the local checkpoint and Metal device. It never changes prompt text, sampling, reasoning effort or generation limits. It does not install process environment variables.

## Resolve before loading

```swift
import AFMKitMLX

let modelID = "mlx-community/Qwen4-35B-A3B-4bit"
let store = AFMMLXModelStore()
let directory = store.localDirectory(for: modelID)
let family = AFMInferenceProfile.Family.identify(directory: directory)
let policy = try AFMInferenceProfileStore().load("balanced")
let plan = try policy.resolve(modelID: modelID, family: family)

print(plan.summary)
for note in plan.notes { print(note) }
let configuration = try AFMMLXRuntimeConfiguration().applying(plan)
let runtime = AFMMLXRuntime(modelID: modelID, configuration: configuration)
```

Use a complete local snapshot. A missing or unknown configuration chooses standard execution. Resolving does not download weights. Re-resolve after a download, when selecting another checkpoint or on a different Mac. A preview verifies profile and metadata constraints. The model loader still validates the actual weights.

For a CLI preview without a selected or saved profile, use `policy.manualPlan(family: family)` on the raw CLI options. Its Balanced label is a UI default. No preset is applied. An assistant path alone leaves MTP disabled. Explicit MTP defaults to depth 1 here.

## Process lifetime

The native DeepSeek backend caches some switches at process initialization. Use a fresh worker for each different DeepSeek policy. Pass `plan.environment` to the worker at launch. Check for conflicts with inherited `AFM_V41_*` keys first. The check also runs for unknown families because a first download can resolve to DeepSeek. The SDK's `applying` method verifies that the worker has the intended environment. Changing these values inside an existing service can leave previously initialized kernels running with different settings.

```swift
import Foundation

let inherited = ProcessInfo.processInfo.environment
let workerEnvironment = inherited.merging(plan.environment) { current, _ in current }
try plan.validateEnvironment(workerEnvironment)
// Assign workerEnvironment to Process.environment before launching your worker.
```

Never copy arbitrary settings from a request into the process environment. Only the qualified M3 Ultra DeepSeek Speed plan supplies environment entries. It requires the original [DeepSeek 1214](DEEPSEEK_V41_FLASH.md) layout and at least 336 GiB of recommended Metal working set. Its bounded prefill is approximate and can change answers. For detailed diagnostics, enable `AFM_V41_STATS=1` in the worker. Full prefill stays the default.

## Built-ins and custom policies

- **Quality** keeps ordinary decoding and full prompt processing by default.
- **Balanced** uses full prompt processing. On M3 Ultra it selects depth 5 for eligible Muse requests with automatic prefill and a compatible local assistant. With a custom prefill step it retains depth 3. An explicit depth still takes precedence.
- **Speed** permits bounded prefill on qualified DeepSeek systems or an experimental depth of 7 with a local Muse assistant. Qwen4 keeps ordinary decoding by default on all three presets. See the [M3 Ultra measurements](QWEN4_35B_M3_ULTRA.md).

The caller can override supported settings before resolution. For Qwen4 and Muse, a managed external assistant must be a local directory whose `config.json` declares exactly `["DFlash2DraftModel"]` in `architectures`. Qwen4 DFlash2 accepts depths 1 through 7 and Muse accepts 1 through 15. Leave the assistant unset to use Qwen4's embedded head with explicit MTP.

The SDK does not change model quantization or automatically find a Muse assistant. Muse execution uses greedy text assistance only for eligible requests. Other requests use ordinary decoding. Model capabilities, sufficient memory and the availability of local assets remain prerequisites.

```swift
var custom = AFMInferenceProfile(base: .balanced)
custom.model = modelID
custom.concurrent = 2
custom.prefillStepSize = 1024
_ = try custom.resolve(modelID: modelID, family: family)
let profiles = AFMInferenceProfileStore()
try profiles.saveCopy(custom, named: "my-chat")
```

The default store uses versioned JSON in `~/.afm/profiles`. A saved copy cannot overwrite a built-in or another file. Use a separate directory in sandboxed applications and tests. Restrict file access to your user and treat assistant paths as trusted local configuration. Keep UI choices and any per-model preferences in your application. Never switch the current model in the middle of a request.
