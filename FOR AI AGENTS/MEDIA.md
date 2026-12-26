# Select a service for the requested output

These macOS products can be used independently of chat. Add the relevant root products to the consumer target and import the corresponding modules. See [matrix.json](matrix.json) for the initializer fields, module paths and test targets. Resolve permissions and network consent before requesting assets. Keep private recordings, transcripts, images and prompts out of shared logs.

## Apple services

| Task | Entry point | Operational details |
| --- | --- | --- |
| Vector retrieval | [AFMKitEmbeddings](../Sources/AFMKitEmbeddings) | `EmbeddingModelRegistry().shippedModels()` includes `apple-nl-contextual-en` and `apple-nl-contextual-multi`. Prepare `NLContextualEmbeddingBackend` to acquire Apple-managed assets if needed. Read the backend's actual dimension and input limit. Persist the model ID and vector size with the index. Re-embed before changing models. |
| Audio to text | [AFMKitSpeech](../Sources/AFMKitSpeech/SpeechService.swift) | Add `NSSpeechRecognitionUsageDescription` to the host and obtain Speech Recognition authorization. `transcribe(from:)` returns text. `transcribeWithDetails` supports timed words, segments, SRT and VTT. Default locale is `en-US`. Handle denied access and empty audio explicitly. |
| Text to speech | [AFMKitSpeechSynthesis](../Sources/AFMKitSpeechSynthesis/SpeechSynthesisService.swift) | Enumerate `SpeechSynthesisService.listVoices(locale:)`. `TTSRequestOptions` defaults to alloy, en-US, speed 1, AAC. Accept nonempty text up to 4096 characters and speed 0.25–4. WAV and CAF are in process. AAC calls `/usr/bin/afconvert`, which a sandbox may block. |
| Extract or analyze a document | [AFMKitVision](../Sources/AFMKitVision/VisionService.swift) | `VisionService` supports OCR, tables, barcodes, classification, saliency and autocrop. For OCR use `extractTextWithDetails` when positions matter. Defaults are accurate recognition, correction enabled, 50 pages, 4096 maximum image dimension and 25 MiB file limit. Check `VisionRequestOptions.supportedExtensions` before decoding. Test orientation and page order. |
| Combined service host | [AFMKitServices](../Sources/AFMKitServices) | Re-exports all four services and adds telemetry such as `InferenceTelemetryCollector`. Import individual products when only one service is needed. Keep per-request timings separate from host ingress statistics. |

```swift
import AFMKitEmbeddings
import AFMKitSpeech
import AFMKitVision

func embedDocument(path: String) async throws -> EmbedResult {
    let text = try await VisionService().extractText(from: path)
    let backend = try NLContextualEmbeddingBackend(modelID: EmbeddingModelRegistry.defaultModelID)
    try await backend.prepare()
    return try await backend.embed([text])
}

func subtitles(audioPath: String) async throws -> String {
    let result = try await SpeechService().transcribeWithDetails(
        from: audioPath, options: SpeechRequestOptions(locale: "en-US"))
    return result.formatAsVTT()
}
```

The embedding example is for a short nonempty document. Split longer text into stable, bounded passages before indexing. Verify truncation counts and retrieve the expected passage with a known query.

## Local speech with MLX

[AFMKitMLXAudio](../Packages/AFMKitMLXAudio/Sources/AFMKitMLXAudio) is a separate synthesis runtime. The family identifiers are `qwen3_tts`, `qwen3`, `orpheus`, `csm`, `soprano` and `pocket_tts`. Check the actual family for voice, language and reference-audio support. Only use authorized reference samples with a matching transcript.

```swift
import Foundation
import AFMKitMLXAudio

func localWAV(id: String, text: String) async throws -> Data {
    let runtime = AFMMLXAudioRuntime()
    do {
        _ = try await runtime.load(modelID: id, downloadIfNeeded: false)
        let result = try await runtime.synthesize(AFMMLXAudioRequest(text: text))
        let wav = try result.wavData()
        await runtime.unload()
        return wav
    } catch {
        await runtime.unload()
        throw error
    }
}
```

Loading is local-only by default. To provision a missing model after approval, use `try await AFMMLXAudioModelStore().download(modelID: id)` and show progress. For playback use `stream`, preserving the supplied sample rate and the order of `.audio` chunks. Handle `.token`, `.metrics` and `.completed` separately. The default streaming interval is 2 seconds. Stop with `cancelActiveGeneration()` and unload when done. Verify nonempty samples, duration, audible content and a clean stop. Never delete an external model directory to repair a cache entry.

## Generate or edit images

[AFMKitMLXImage](../Packages/AFMKitMLXImage/Sources/AFMKitMLXImage/FluxKleinImageService.swift) exposes `FluxKleinImageService` through Core's `AFMImageGenerating`. It loads local files lazily and serializes requests. Place the complete snapshot beneath `cacheDirectory/modelID`. Default repository `mlx-community/FLUX.2-klein-4B-bf16` stores BF16 weights. The runtime can quantize the transformer to int4 (default) or int8 after loading. Peak load memory can therefore exceed steady-state memory. The default step count is 4.

```swift
import Foundation
import AFMKitCore
import AFMKitMLXImage

func sampleImage(root: URL) async throws -> [AFMGeneratedImage] {
    let service = FluxKleinImageService(configuration: .init(cacheDirectory: root))
    do {
        let images = try await service.generateImages(for: .init(
            prompt: "A green glass bottle on linen", width: 512, height: 512, seed: 42))
        await service.unload()
        return images
    } catch {
        await service.unload()
        throw error
    }
}
```

For edits use `editImages(for:)` with `AFMImageEditRequest(prompt:images:width:height:count:seed:)` and validated image bytes. Limit input dimensions and output count at the host. Decode the output and verify the requested size and visible edit. The root package has no dedicated MLXImage test target in this snapshot. Add a consumer smoke test when touching this path.

## Compose music or continuous radio

Music is experimental. `AFMKitMusic` defines `MusicGenerating` and `MusicRadio`. Choose one renderer.

- `ACEMusic(port: 23765)` uses a separately managed local ACE service. Confirm the service identity, both MLX backends and availability. Handle busy, timeout and invalid-audio failures without issuing duplicate jobs.
- `NativeACEMusic` in [AFMKitMusicMLX](../Sources/AFMKitMusicMLX/NativeACEMusic.swift) runs in process. Point it at an existing Flash root with the selected `lm-mlx-4bit` or `lm-mlx-8bit` tree including tokenizer and loop assets, `dit` with tokenizer, and `decoder`. Construction validates local files. The first request loads weights. The directory-only initializer reads `AFMKIT_MUSIC_BITS`, default 4. Explicit bits must be 4 or 8. Choose `.resident` for repeated use or `.staged` to trade reloads for memory.

```swift
import Foundation
import AFMKitMusic
import AFMKitMusicMLX

func shortTake(models: URL) async throws -> Data {
    let renderer = try NativeACEMusic(modelDirectory: models, bits: 4)
    do {
        let wav = try await renderer.generate(
            prompt: "A slow instrumental waltz for cello and piano", duration: 30, seed: 42)
        await renderer.unload()
        return wav
    } catch {
        await renderer.unload()
        throw error
    }
}
```

- Native `generate` accepts WAV, defaults to 30 seconds and caps the ordinary song path at 180 seconds. For a longer take use `performance`, inspect its stop reason and audition the ending. `retakeEnding` preserves a chosen prefix. Retain the original until an alternate has been accepted.
- `ACEGenerationSettings` defaults to flexible duration. Use fixed duration or a paired minimum and maximum within 1–600 seconds. Lower bound must not exceed upper bound. Optional tempo is 20–300 BPM, meter 1–16 and key such as `C major`. Call `validate()`. For 0.1.25's `refreshSongContext` follow the [song timing recipe](../README.md#generate-music-in-a-swift-app-experimental).
- Create `MusicRadio(generator: renderer)` for continuous sections. `play` defaults to 96 BPM, 24 bars, no section limit, unmuted, no file. For a bounded check choose an explicit seed and section count, set `muted: true`, and supply an authorized new output URL if recording. Validate 70–160 BPM, 16–48 bars and a nonempty prompt up to 3800 UTF-8 bytes. Recording requires a finite section count, a new WAV path and at most 7200 planned seconds. Verify transitions and cancellation, then release retained resources.
- **0.1.25** adds `ACEDiTAdapter` and `ACEDiTTrainer` for acoustic adaptation. The base checkpoint and music planner remain unchanged. Use rights-cleared training examples, separate validation material and a fresh output path. The trainer defaults to rank 8, 100 steps, learning rate 0.0003, excerpt 250 frames and seed 42. Compare untouched, adapted and restored renders with identical settings. Recreate the renderer without the adapter to restore. Respect the Flash agreement when distributing. See [training and sharing](../README.md#train-a-flash-sound-adapter-on-metal) and [TrainSoundAdapter](../Examples/MusicDemo/Sources/TrainSoundAdapter/TrainSoundAdapter.swift). Keep private prompts, lyrics and recordings local.
