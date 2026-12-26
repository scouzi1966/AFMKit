# AFMKit guide for coding agents

AFMKit is the Swift provider SDK. An app can embed a model behind a common chat interface, use an Apple service independently, or generate images, speech and music locally. Start with the user's output and privacy boundary, then select the smallest product that meets them. The host owns UI, persistence, networking, authentication, tools, consent and deployment.

For the `afm` executable, HTTP routes, flags, TUI, WebUI, Homebrew or server benchmarks, follow the [maclocal-api agent guide](https://github.com/scouzi1966/maclocal-api/blob/main/FOR%20AI%20AGENTS/AGENTS.md). A Swift DTO or runtime setting alone does not establish CLI or API support.

## Route the task

| User needs | Read first | Start with |
| --- | --- | --- |
| Package setup, a first answer, chat streaming, tool calls, a new provider | [SDK](SDK.md) | `AFMProviderRegistry` and `AFMEngine` |
| Choose a model, download assets, control memory, tune prefill, use vision or speculative decoding | [Providers](PROVIDERS.md) | `AFMMLXModelStore` and `AFMMLXRuntimeConfiguration` |
| Apple on device, Private Cloud Compute, local Foundation Models bridges, DeepSeek GGUF | [Providers](PROVIDERS.md) | Match the factory and runtime boundary before loading |
| Embeddings, OCR, transcription, Apple or MLX speech, image edits, songs or radio | [Media and services](MEDIA.md) | Select an independent service or renderer |
| Tests, diagnosis, performance and quality evidence, API changes or releases | [Verification](VERIFICATION.md) | Reproduce with a pinned checkout and one minimal case |
| Exact products, entry points, architecture routes, configuration keys and Swift defaults | [Machine-readable matrix](matrix.json) | Search `products`, `providers`, `checkpoints` and `derived` |
| Dependency rationale or ownership | [Architecture](../Architecture/README.md) | Compare with the live [manifest](../Package.swift) |

## Establish the version first

This guide was checked against `b55d2f46405ef44a49fd77f883f06aa422293bda` on main, also tagged `v0.1.25`. AFM 0.9.22 pins AFMKit `0.1.24`. The newer snapshot adds Flash adapter and training APIs and song context refresh. Check the consumer's `Package.swift`, `Package.resolved` and any local path override before recommending them. The two projects use different version numbers. Do not apply pending PR behavior to a tagged binary.

1. Record `git rev-parse HEAD` and `git status --short --branch`. If changing code, preserve unrelated edits. Check the actual toolchain with `swift --version` and `xcodebuild -version` on macOS.
2. Inspect the product in the root manifest and its source. The normalized [API baselines](../docs/api-baselines) describe the reviewed public declarations. Check source for defaults, availability, errors and implementation details. If source and the guide differ, report the discrepancy.
3. Before promising a capability, verify the precise checkpoint, local assets, device, runtime availability, loaded descriptor and a representative request. A recognized architecture is only a candidate.
4. Record what ran and what remains untested. Keep prompts, tokens, user content and model files out of commits. Obtain consent for network downloads, cloud inference, deletion or publication if the task has not already authorized them.

## Query the checkout offline

Run from the repository root with Python 3.9+ and the standard library. No compiler, GPU, downloads or credentials are needed.

```sh
python3 'FOR AI AGENTS/reference.py' check
python3 'FOR AI AGENTS/reference.py' api AFMKitInference AFMEngine
python3 'FOR AI AGENTS/reference.py' api AFMKitMLX AFMMLXRuntimeConfiguration.init
python3 'FOR AI AGENTS/reference.py' api AFMKitCore AFMModelCapabilities
```

`api [module [substring]]` emits JSON Lines with module, symbol path and Swift declaration. Omit both arguments to enumerate every baseline symbol. Search the path case-insensitively. Declarations may be overloaded. Read the source for protocol semantics, attributes and isolation.

`check` compares the matrix with manifest products and test targets, entry points, normalized symbol counts, source paths, MLX architecture sets and aliases, capability flag names, curated models, audio families, MLX configuration keys and selected initializers. It does not run a model or prove that the baselines are current. When maintaining this guide, review affected handwritten records and examples, then use `python3 'FOR AI AGENTS/reference.py' refresh` to rewrite only the matrix from its manual fields and regenerated `derived` section. Inspect the diff and run `check`. The extractor targets the current Swift formatting, so inspect any source refactor and extend it for new settings. Never edit a public API baseline just to satisfy this guide.
