# AFMKit

AFMKit is a provider SDK for Swift applications. It supplies provider-neutral
model contracts, OpenAI-compatible DTOs, Apple Foundation Models integration,
and optional MLX and DwarfStar runtime adapters without importing the
maclocal-api server, CLI, WebUI, or transport layer.

The canonical boundaries, interfaces, dependency ledger, runtime diagrams, and
decisions are in [`Architecture/`](Architecture/README.md).

## Package architecture

The root Swift package exposes the following products, depending on the compiler.

| Area | Public products | Dependency boundary |
| --- | --- | --- |
| Core and Apple | `AFMKitCore`, `AFMOpenAICompat`, `AFMKitInference`, `AFMEvalKit`, `AFMKitApple`, `AFMKitEmbeddings`, `AFMKitSpeech`, `AFMKitSpeechSynthesis`, `AFMKitVision`, `AFMKitServices` | Provider-neutral contracts and independently selectable Apple services. |
| Music | `AFMKitMusic`, `AFMKitMusicMLX` | Single songs, continuous jazz and an optional in-process ACE Music renderer for Apple silicon. |
| DwarfStar | `AFMKitDwarfStar`, `AFMKitFoundationModelsDwarfStar` | Exact-pinned Hub/Xet dependencies, the AFM-owned ds4 adapter/resources, and an Xcode 27-only `LanguageModel` bridge. |
| MLX | `AFMKitMLX`, `AFMKitMLXAudio`, `AFMKitMLXImage`, `AFMKitFoundationModelsMLX` | The exact AFM-compatible MLX graph, provider-neutral local audio and image generation, and the Xcode 27 bridge. |

The root manifest uses Swift tools 6.1, keeps a macOS 26 deployment floor, and
declares an iOS 16 deployment floor for the basic provider-neutral layer.
With Xcode 26 (Swift 6.3), the root package exposes `AFMKitCore`,
`AFMOpenAICompat`, `AFMKitInference`, `AFMEvalKit`, the five service products,
`AFMKitMusic`, `AFMKitMusicMLX`, `AFMKitMLX`, `AFMKitMLXAudio`, and `AFMKitMLXImage`. Xcode 27 (Swift 6.4)
also exposes `AFMKitApple`, `AFMKitFoundationModelsMLX`, and
`AFMKitFoundationModelsDwarfStar`; those products import
macOS 27 Foundation Models APIs and remain runtime-gated to macOS 27. CI checks
both product matrices with `Scripts/check-sdk-product-exposure.sh`.

The supported iOS surface is intentionally narrow: `AFMKitCore`,
`AFMOpenAICompat`, and `AFMKitInference`. An arm64 iOS Simulator consumer
compiles these three products in CI without compiling any concrete provider or
service module. Music, Speech, Vision, MLXAudio, MLXImage, Services, DwarfStar, MLX, Apple
Foundation Models, and their bridges have not completed independent iOS audits
and must not yet be selected by iOS targets. Their macOS behavior is unchanged.
Broader iOS work is tracked in
[#23](https://github.com/scouzi1966/AFMKit/issues/23).

Provider source remains organized under `Packages/`, but those directories are
targets of the root manifest rather than independently versioned packages.
Existing Swift imports and product names remain compatible.

A Core-only consumer needs only the public root package:

```swift
.package(url: "https://github.com/scouzi1966/AFMKit.git", exact: "0.1.0")
```

Starting in 0.1.18, the `Xet` trait is enabled by default. To use HTTPS
downloads through Git LFS for MLX and DwarfStar, disable the default traits
in the consuming Swift 6.1+ package.

```swift
.package(url: "https://github.com/scouzi1966/AFMKit.git", exact: "0.1.18", traits: [])
```

SwiftPM can still resolve the pinned Xet packages. Other dependencies can
also enable Hugging Face’s Xet trait, so check the final app’s linked code
when packaging matters. Run `Scripts/check-xet-trait.sh` to compare both
configurations in an isolated consumer.

DwarfStar reuses completed model downloads in the existing Hub cache. New
downloads use `afm-dwarfstar-v2` under the configured cache directory so that
older app versions can continue downloading safely. An unfinished download
from an older version restarts in the new directory and can temporarily
require space for both copies.

Consumers select runtime products from that same package dependency.

```swift
.product(name: "AFMKitDwarfStar", package: "AFMKit")
.product(name: "AFMKitMLX", package: "AFMKit")
.product(name: "AFMKitMLXAudio", package: "AFMKit")
```

[Inference profiles](docs/INFERENCE_PROFILES.md) explain how to resolve model-specific Quality, Balanced, Speed and custom policies before loading MLX.

[DeepSeek V4.1 Flash 1214](docs/DEEPSEEK_V41_FLASH.md) documents the native
MLX text runtime, its checkpoint format, memory requirements and test fixtures.

## Generate music in a Swift app (experimental)

Add the `AFMKitMusic` and `AFMKitMusicMLX` products from this package to a macOS 26+
Apple silicon app. [MusicDemo](Examples/MusicDemo) is a complete standalone SwiftPM
consumer. It has no AFM executable, web server, Python or service dependency.

```swift
import Foundation
import AFMKitMusic
import AFMKitMusicMLX

func makeSong(models: URL, destination: URL) async throws {
    let renderer = try NativeACEMusic(modelDirectory: models)
    let wave = try await renderer.song(prompt: "Mellow acoustic jazz", duration: 30, seed: 1966)
    try wave.write(to: destination, options: .withoutOverwriting)
}
```

For continuous jazz, keep the renderer alive and call
`try await MusicRadio(generator: renderer).play(bpm: 96)` from a cancellable task.
Cancel that task to stop. For a finite recording, pass `sections: 3, muted: true, output: url`.
Radio generates related scores and blends overlapping performances. An instrumental
score that supplies tempo, meter and key goes straight to music token generation with
the original caption. Songs and incomplete scores still use the language model to plan.
The player can repeat the last four bars when rendering falls behind. The progress
callback reports repeats and underruns. A renderer handles one request at a time.
Use `await renderer.unload()` to release its references to the models between sessions.

For a song with room for a natural ending, give the planner a target and
the sampler a separate window. The original song and radio entry points keep
their 180-second ceiling. The opt-in performance API accepts up to 600 seconds.

```swift
var timing = ACEGenerationSettings()
timing.songMinimum = 1
timing.songMaximum = 210
timing.followSongForm = true
let renderer = try NativeACEMusic(modelDirectory: models, bits: 8, settings: timing,
                                  memoryPolicy: .staged)
let take = try await renderer.performance(prompt: "Acoustic jazz with a final piano chord",
                                          duration: 180, seed: 42)
if take.stopReason == .tokenLimit, take.samples.count >= 166 * 96_000 {
    let alternate = try await renderer.retakeEnding(of: take, keeping: 164, seed: 43)
    // Audition alternate.samples against take.samples before choosing an ending.
}
```

For a flexible song with a target length, set `refreshSongContext = true`
and leave `followSongForm` unset. Supply the BPM, meter and duration bounds.
The composer rereads the plan and the accepted music codes once near the end.
This can change the remaining music and adds a bounded prefill during composition.
The sampler continues with the same random state. No second audio render is
required. The usual lead time is eight bars, doubled for fast vocals when
eight bars are under 16 seconds and the song is long enough. Fixed timing,
scored music and existing settings without this option keep their usual path.
Listen to the last lyric and the chord release before choosing a performance.

Samples are interleaved 48 kHz stereo floats. A token limit indicates that
sampling ran out of space. Listen to judge whether the lyric or chord resolved.
Choose a musical join with room for the transition. A retake preserves the
prefix up to the chosen stereo frame and synthesizes the ending with overlapping
context on the 25 Hz music grid. Use the same renderer before unloading.
Scored, fixed-duration and equal-bound performances always keep their exact
length and do not support retakes. With song form enabled and no bounds, the
target is the sampling ceiling. Pass `retainForRetake: false`
to omit the acoustic reference when no alternate will be needed. Staged
loading trades reload time for lower memory use between model stages.
Set `AFMKIT_TEST_ACE_ROOT` to the local model directory for the live retake test.

Choose the root of a trusted local Flash installation on a mounted external disk.
The default language model is `lm-mlx-4bit/`. Set `AFMKIT_MUSIC_BITS=8` before
launch to use `lm-mlx-8bit/` instead. Set it to `4` or unset it to switch back.
Both models can share a root. The selected folder must contain its tokenizer and
`loop/`. The root must also contain `dit/` with `tokenizer/` and `decoder/`.
The SDK reads the selection at initialization and fails if the requested assets
are missing. It never downloads model files.
Keep the disk mounted for the session. A sandboxed app should retain access to the
user-selected directory while generating audio.

```sh
cd Examples/MusicDemo
swift run -c release MusicDemo "/Volumes/YourDisk/ACE-Music-V1-Flash" jazz.wav 30
```

Native songs target 0.08–180 seconds and return 48 kHz stereo 24-bit PCM WAV.
The model can end a song early. Native generation uses the selected Flash language
model, full-context diffusion transformer and waveform decoder. Sampling and peak
handling differ from the reference service, so a seed does not imply identical audio
across renderers. For a lightweight client of an existing loopback service, link just
`AFMKitMusic` and use `ACEMusic(port: 23765)` as the generator.

### Optional Flash sound adapter

The native renderer accepts one local Flash DiT LoRA using the
[ACE Music v0.4.0 conventions](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.0/docs/INSTALL.md#lora).
Supply reviewed, size-limited data and the adjacent PEFT configuration if present.

```swift
let adapter = try ACEDiTAdapter(safetensors: weightsData, configuration: configData, strength: 0.75)
let renderer = try NativeACEMusic(modelDirectory: root, bits: 8, ditAdapter: adapter)
```

Use standard linear PEFT A/B or down/up pairs for the Flash diffusion backbone.
Supported tensors are F16, BF16 and F32. Files are capped at 256 MiB and configuration
at 256 KiB. Strength is greater than zero and at most 2. Persist the fingerprint and
strength separately if a recording needs to be reproduced. An adapter never modifies
the checkpoint. Release the old renderer and construct another with no adapter to
restore the original sound. Staged mode merges on each diffusion load.
Language model adapters remain unsupported.

Set `AFMKIT_TEST_ACE_ADAPTER_ROOT` to a local Flash snapshot with the 8-bit language
model to exercise baseline, adapted and restored renders in `ACEDiTAdapterTests`.
The projection fitting test uses synthetic data and checks the file round trip.

### Train a Flash sound adapter on Metal

The experimental Swift trainer uses MLX on Apple silicon. It learns the
acoustic sound of selected examples by fitting low-rank changes to the gate,
up and down projections of the final Flash diffusion block. The music planner,
other layers and checkpoint files stay unchanged. This path has no Python
runtime, cloud service or automatic dataset collection.

#### Run the example

From the AFMKit checkout, choose a trusted local Flash root. Set the bit depth
to match the installed language model. [quartet.json](Examples/MusicDemo/quartet.json)
renders two short training takes and a separate validation take. Only the adapter
is saved. Use your own prompts, lyrics, durations in seconds and seeds to try
other sounds. Keep the JSON private.

```sh
cd Examples/MusicDemo
export AFMKIT_MUSIC_BITS=8
MODEL="/Volumes/YourDisk/ACE-Music-V1-Flash"
swift run -c release TrainSoundAdapter "$MODEL" quartet.json Quartet.safetensors
```

#### Use the Swift API

Enable training retention when making a take. Hold the example in memory and
unload the renderer before training. The following example measures fit on the
training take. For a more useful test, also pass independent takes in the
trainer's optional `validation` array.

```swift
import Foundation
import AFMKitMusicMLX

func fitSound(root: URL, destination: URL) async throws {
    let renderer = try NativeACEMusic(modelDirectory: root, bits: 8, memoryPolicy: .staged)
    let take = try await renderer.performance(
        prompt: "Piano trio with brushes", duration: 12, seed: 811,
        retainForRetake: false, retainForTraining: true)
    let example = try take.trainingExample()
    await renderer.unload()
    let result = try await ACEDiTTrainer().train(
        modelDirectory: root, examples: [example],
        configuration: .init(rank: 8, steps: 48),
        publication: try .init(name: "Quiet trio")
    ) { print($0) }
    print(result.initialProbeLoss, result.selectedProbeLoss, result.selectedStep)
    try result.write(to: destination)
}
```

- Existing datasets can use `ACEDiTTrainingExample(codes:latents:caption:lyrics:bpm:key:meter:)`.
  Supply 25 music codes per second with 128 pre-decoder floats per code. WAV,
  MP3 and previously saved song cards alone lack those aligned features.
- Supply 1–64 training takes and up to 8 validation takes. Each step trains
  on one randomly cropped excerpt with fresh noise. The default excerpt spans
  250 frames (10 seconds). The trainer uses Adam with global norm clipping.
  Cancel the calling Swift task to stop at a cancellation check.
- The trainer scores checkpoints on fixed excerpts at three noise levels.
  A lower prediction error measures fit, not sound quality. Check `improved`
  before promoting a result and audition the base and adapted renders using
  the same settings and seed. A validation take used to select a checkpoint
  is no longer an independent final listening test.

#### Share an adapter

The standalone file is for local use. For a portable folder, supply the unchanged
[Flash agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE).
The trainer verifies its digest offline. Review the agreement, the rights to
your training data and applicable distribution permissions before sharing.

```sh
swift run -c release TrainSoundAdapter "$MODEL" quartet.json Quartet --package /path/to/LICENSE
ditto -c -k --keepParent Quartet Quartet.zip
```

In Swift, use `result.writeDistribution(to: folder, agreement: try ACEFlashAgreement(bytes))`.
The folder includes a single `Sound.safetensors`, LICENSE, NOTICE and a README
with the file's SHA-256 fingerprint. The six learned tensors, optional public
name and creator, and model metadata travel with the file. The package omits
prompts, lyrics, audio, paths, optimizer state and base weights. Treat learned
weights as potentially sensitive. A fingerprint checks file identity when
compared with a trusted source. It does not authenticate a creator.

Unzip the folder and choose it in a compatible JamDial build under
**Studio → Song → Compose → Advanced Studio → Sound adapter**. Keep the file
alongside any card that references it. Removing the adapter restores the base
sound. The demo and trainer use [ACE Music](https://acemusic.ai) v1 Flash.

Set `AFMKIT_TEST_ACE_TRAINING_ROOT` to the Flash 8-bit model root to run the
live training and re-render test. Also set `AFMKIT_TEST_ACE_AGREEMENT` to the
local agreement file to exercise the distribution folder and overwrite checks.

The Swift implementation adapts [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bcd16f844619e1e64dbceabc0e8018a17cb61d8d)
under [Apache 2.0](docs/licenses/ACE-Music.txt). The
[model weights](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) are distributed
separately under their own terms.

## Apple service host requirements

Service products carry no bundled resources or third-party dependencies. A host
using `AFMKitSpeech` must provide `NSSpeechRecognitionUsageDescription` in its
own Info.plist and the user must authorize Speech Recognition. NaturalLanguage
embeddings and speech/voice services may download Apple-managed assets.

`AFMKitSpeechSynthesis` writes WAV and CAF in-process. AAC currently invokes the
system `/usr/bin/afconvert` tool after synthesis. Sandboxed applications that
cannot launch subprocesses should request WAV or CAF; replacing that AAC path
with an in-process resampler/encoder is tracked separately.

## Provider-free evaluation contracts

`AFMEvalKit` contains evaluation schemas, strict validation, deterministic
scoring, throughput metrics, aggregate output-token budgets, report models and
HTML/JSON rendering. It depends only on `AFMOpenAICompat` and Foundation and
does not load or select a model. Hosts continue to own suite discovery and
defaults, bundled suites, CLI planning, execution, signals, persistence paths,
and browser launching. Validation applies equally to decoded and
programmatically constructed suites, including bounded nested generation
configuration, tool names, response formats, stop strings, and expectations.

## Local development

```bash
git clone --recurse-submodules https://github.com/scouzi1966/AFMKit.git
cd AFMKit
swift test
Scripts/test-api-gate.sh
Scripts/check-api-baselines.sh
```

### Muse Glimmer 1.5

Use the [MLX 4-bit checkpoint](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit)
for text and image input. The `muse_glimmer` vision factory also handles
text-only requests. Glimmer 1.5 selects row-major image positions with
`vision_config.use_ij_pos_encoding`. The original Glimmer grid uses xy order.

The 1.5 template accepts `reasoning_effort` values `low`, `medium`, `high` and
`xhigh`. Omitting effort preserves its default. Disabling thinking selects
`low`, since this checkpoint always reasons. The provider separates reasoning
from user-visible text and retains structured ATEM calls and named tool results.
Video input is unsupported.

Ordinary decoding uses the main checkpoint alone. To enable speculative
decoding for greedy text, download the
[official Muse 1.5 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
separately (5.54 GB of weights). Set `mtpEnabled` to `true`, `mtpModelID` to
the local folder containing `config.json` and `model.safetensors`, and
`mtpDepth` to `7` for the M3 Ultra configuration. The loader packs the
assistant projections to 4-bit in memory. It leaves the files on disk intact.

The target model verifies the draft and supplies every emitted token. Batched
verification can round differently from single-token generation, so greedy
answers can differ. Sampling, tools, media, stop sequences and constrained
output use the ordinary generation path.

On M3 Ultra, set `AFM_MUSE_PIPELINE=1` before launch to try overlapping
Metal execution with Swift graph construction during assistant verification.
This opt-in targets the 52-layer model with BF16 activations, one text
request and a draft depth of 3 or 7. To include depth 5 (Balanced), also
set `AFM_MUSE_PIPELINE_BALANCED=1`. Depth 5 submits each layer separately.
The other depths continue to submit groups of four.

Independently, `AFM_MUSE_SHORTLIST=1` lets the Muse 1.5 assistant select
its top 16 candidates on Metal without sorting all 202,048 logits. This
path requires BF16 logits and a single request. It preserves the order of
tied scores. Other shapes and data types use the original selection path.

Set `AFM_MUSE_TRANSITIONS=1` to score the Muse 1.5 assistant's candidate
transitions in parallel on M3 Ultra. For draft depths 3 through 7 with
16 candidates per position, the GPU scores every possible predecessor
from the prior shortlist and follows the winning tokens in order.
Other shapes use the sequential selector.

These options leave ordinary decoding, prompt processing and the draft
acceptance rule unchanged. Omit them to use the standard implementation.

### GLM-5.3-Flash checkpoint note

The vendored MLX Swift runtime includes text-generation support for
`model_type: glm5_next`, the architecture published as
[`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash). The
official upstream repository publishes FP8 Transformers shards rather than an
MLX-quantized checkpoint. AFMKit therefore expects an MLX conversion such as
[`Vontra/GLM-5.3-Flash-MLX-4bit-MTP`](https://huggingface.co/Vontra/GLM-5.3-Flash-MLX-4bit-MTP);
it does not claim that the original FP8 distribution can be loaded directly on
Apple Silicon. AFMKit includes the GLM language decoder, tool format, and the
self-contained `glm5_next_vision` image/video tower and processor. Vision is
enabled only when the converted checkpoint has a complete, shape-validated
vision namespace plus the official processor and boundary-token metadata; an
incomplete multimodal conversion remains a text-only runtime. The checkpoint's
embedded MTP layer is tracked separately in
[#44](https://github.com/scouzi1966/AFMKit/issues/44).

The AFM-compatible MLX, MLX C, Swift bindings, and language-model sources live
under `vendor/MLX`. They are ordinary source snapshots with their upstream
licenses and provenance, not submodules or separately authenticated packages.
Release qualification accepts only these two repository-relative package paths;
all other dependencies remain exact public HTTPS pins.

## Qualification

The checked-in API baselines use Xcode 27 build `27A5228h`, macOS SDK 27.0
build `26A5388f`, and the compiler identity in
`docs/api-baselines/toolchain.env`. Baseline coverage discovers all sixteen modules
from the root manifest. The current DwarfStar baseline contains 42 normalized
public symbols.

Public CI also proves that a fresh Core consumer builds without credentials and
that a minimal arm64 iOS Simulator consumer compiles the three supported basic
products at the iOS 16 deployment floor.
Trusted PR qualification consumes only an immutable artifact
from the exact successful workflow run. Candidate manifests and locks are inert
inputs whose dependency graph must equal the trusted default-branch graph before
the trusted qualification manifest compiles the candidate. The allowlisted artifact
contains the vendored MLX sources and licenses required by that graph. Candidate
compiler processes are sandboxed from unrelated repository caches, and
candidate test sources are compiled but never executed on the privileged runner.
Candidate scripts and plugins never run there. Compiled products, caches, and the
downloaded candidate artifact are destroyed before the job exits.

Full release validation runs all package/API/security gates, the root Release
tests, and fresh downstream builds for all sixteen products:

```bash
Scripts/validate-release.sh
```

The release dependency gate verifies that all external dependencies remain
exact-pinned and match `Package.resolved` without forcing unrelated products
into `AFMKitMLX` consumers. Clean downstream MLX build measurements and their
minimal fixture are documented in
[`docs/MLX_CONSUMER_BUILD.md`](docs/MLX_CONSUMER_BUILD.md).
The active Qwen3.8 Flash Next performance investigation, reproduced reference
curve, kernel-source mapping, cache constraints, and remaining decode budget are
documented in
[`docs/QWEN38_FLASH_NEXT_PERFORMANCE.md`](docs/QWEN38_FLASH_NEXT_PERFORMANCE.md).
The separate PR #123 request-banked attention experiment remains off by default;
its launch preset, prerequisites, known quality regression and rollback are in
[`docs/QWEN_NEXT_BANKED_ATTENTION_OPT_IN.md`](docs/QWEN_NEXT_BANKED_ATTENTION_OPT_IN.md).

Release qualification creates one AFMKit tag only after all tests pass.
SwiftPM release tags reject SemVer build metadata. Prerelease GitHub releases are
created with `prerelease=true` and `make_latest=false`. See
[`docs/RELEASING.md`](docs/RELEASING.md).

## Provider boundaries

`AFMKitMLX` enters through `AFMMLXModel`, which implements `AFMModel` and the
provider-specific `AFMMLXOpenAIChatServing` facade. HTTP routing, Prometheus,
files, request orchestration, and benchmark compatibility stay in maclocal-api.
Advanced MLX engine types remain public for specialized consumers but are not the
stable cross-provider contract.

`AFMKitMLXAudio` owns MLX audio model discovery, explicit download with progress,
shared-cache resolution, deletion, loading, synthesis, streaming, cancellation,
telemetry, and WAV encoding. `AFMMLXAudioRuntime.load` is local-only by default;
hosts retain control of user consent by calling `AFMMLXAudioModelStore.download`
or opting into `downloadIfNeeded` only after approval.

`AFMKitDwarfStar` enters through `AFMDwarfStarProviderFactory`,
`AFMDwarfStarModel`, and `AFMDwarfStarRuntimeConfiguration`. AFMKit pins an
unmodified `antirez/ds4` submodule and owns the Swift/C adapter, resources,
checkpoint projection, and provider lifecycle.

On Xcode 27, `AFMKitFoundationModelsDwarfStar` exposes that provider through
Apple's `LanguageModel` and `LanguageModelExecutor` protocols. Provider-neutral
transcript and event translation lives in `AFMKitApple`, so DwarfStar does not
depend on MLX. Runtime leases retain a shared compatible DwarfStar engine until
the final executor releases it.

`AFMKitApple` is exposed by the manifest only with Xcode 27 or newer while the
package keeps its macOS 26 deployment floor. It owns reusable availability,
quota, signed-host entitlement validation, reasoning, and session behavior. The
host app owns signing, provisioning, entitlements, tools, user consent, UI, and
application state.

The downstream provider example is documented in
[`Examples/AFMKitQuickstart/README.md`](Examples/AFMKitQuickstart/README.md). The
durable migration plan is in [`docs/TRANSITION_PLAN.md`](docs/TRANSITION_PLAN.md).
