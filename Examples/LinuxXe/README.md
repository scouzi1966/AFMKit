# AFMKit on Linux with Intel Xe

This standalone SwiftPM app uses AFMKit in process. It discovers discrete Vulkan
GPUs, streams a chat response through `AFMEngine`, and embeds text through
`XeEmbeddingBackend`. It opens no network service and requires no Python runtime.
The hardware checks use an Intel Arc Pro B70 with Mesa on Ubuntu 24.04 x86-64.

## 1. Build the portable SDK

Run from the repository root with Swift 6.2.3 on Linux. The default graph provides
`AFMKitCore`, `AFMOpenAICompat`, `AFMKitInference`, `AFMKitEmbeddings` contracts,
`AFMEvalKit` and Xe configuration types. No GPU or model is required for this check.

```bash
Scripts/test-linux.sh -j 12
```

The script tests a temporary copy of the manifest linked to the actual source and
test directories. Running `swift test` directly at the root on Linux can remove
the Apple graph's tracked `Package.resolved` because Linux resolves no external
Swift packages.

## 2. Build the optional native provider

Install Git, CMake, a C++ compiler, pkg-config, Vulkan development files, glslc,
SPIR-V headers and your GPU's Vulkan driver. On Ubuntu the relevant package names
include `build-essential`, `libvulkan-dev`, `glslc`, `spirv-headers` and
`mesa-vulkan-drivers`. Use a driver that recognizes your GPU and a user with
access to its render node.

```bash
Scripts/build-linux-xe.sh
export PKG_CONFIG_PATH="$PWD/.build-xe/native/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$PWD/.build-xe/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
swift build -c release --package-path Examples/LinuxXe
app=Examples/LinuxXe/.build/release/LinuxXe
"$app" devices
```

The build script fetches an exact upstream revision into `.build-xe` and installs
locally. For offline builds set `LLAMA_CPP_DIR` to an existing clean checkout of
that revision. To change the build location set `AFMKIT_XE_BUILD` and use the two
exports printed by the script. The [consumer manifest](Package.swift) opts into
the `Xe` trait. Applications can use the same trait and import only the products
they need. Keep the selected llama.cpp libraries on the runtime search path.

## 3. Run a model on one device

Use a PCI address from `devices`. The example below uses the second card on the
qualification host. Set the file paths to trusted local GGUF weights. The tested
files are [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)
and [Qwen3-Embedding-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF).

```bash
export AFMKIT_XE_PCI=0000:6c:00.0
export AFMKIT_XE_CHAT=/models/Qwen3-0.6B-Q8_0.gguf
export AFMKIT_XE_EMBED=/models/Qwen3-Embedding-0.6B-Q8_0.gguf
"$app" chat "$AFMKIT_XE_PCI" "$AFMKIT_XE_CHAT" "What is the capital of France?"
"$app" embed "$AFMKIT_XE_PCI" "$AFMKIT_XE_EMBED" "A Swift application"
Scripts/test-linux.sh -c release -j 12 --traits Xe
```

Hardware tests skip each missing model variable. When a path is set they require
a matching GPU. They check registry selection, one-shot and streaming agreement,
stop sequences, token budgets, cancellation, unavailable hardware, normalization,
retrieval ordering and text versus token-ID parity. The checks assume the two
fixture models above. See [the app](Sources/LinuxXe/main.swift) for the full API.

## Scope and behavior

- The host registers a catalog of local files with `XeProvider`. Requests cannot
  override paths or devices. The adapter supplies a single GPU to llama.cpp,
  disables splitting and requests full layer offload. Check the native logs for
  actual offload. Tokenization, sampling and some operations can still use the CPU.
- Each chat model serializes requests and clears its KV state between prompts.
  Pass the complete transcript each time. `unload()` releases the model. Cancellation
  is cooperative between batches and token steps.
- Chat supports plain text and llama.cpp's built-in template subset. The default
  sampler is greedy. Positive temperatures enable sampling. Qwen3 ChatML uses
  non-thinking mode. Tool calls, requested reasoning, grammar constraints, log
  probabilities and multimodal input are unsupported. Model output is plain text.
- Embeddings use last-token pooling for decoder-only models with L2 normalization.
  Supply task instructions in the query text. Token-ID inputs include any desired
  special tokens. Oversized inputs fail without truncation. Release references to
  the embedding backend and resolver to free the model.
- Apple Foundation Models, NaturalLanguage, MLX and the other Apple service
  implementations remain on Apple platforms. Linux does not load those adapters.

## B70 qualification

The Linux release suite passed 72 XCTest cases and 9 Swift Testing cases on
Swift 6.2.3 and Ubuntu 24.04 with both fixtures enabled. The native loader
reported 29 of 29 layers offloaded to the selected B70 for each model.
The chat smoke test returned “Paris” in both modes. Embedding vectors had
1,024 components. The query in `HardwareTests` scored 0.735 against the
Paris passage and 0.111 against the violin passage. These are smoke checks
on two small models. Broader performance and quality remain unmeasured.

| Local test fixture | SHA-256 |
| --- | --- |
| Qwen3-0.6B-Q8_0.gguf | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Qwen3-Embedding-0.6B-Q8_0.gguf | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` |
