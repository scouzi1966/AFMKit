# AFMKit on Linux with Intel Xe

This standalone SwiftPM app uses AFMKit in process. It discovers discrete GPUs by
PCI address, streams a chat response through `AFMEngine`, and embeds text through
`XeEmbeddingBackend`. It opens no network service and requires no Python runtime.
We tested Vulkan (Mesa) and SYCL (oneAPI) on an Intel Arc Pro B70 running Ubuntu
24.04 x86-64. See the [8B to 32B benchmarks](Benchmarks/README.md) for throughput
and time to first text.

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

Choose one backend per process. Use a fresh shell for each build so that the
dynamic loader finds the correct libraries. Both builds need Git, CMake, pkg-config,
a C++ compiler and access to the GPU render node.

### Vulkan (default)

Install Vulkan development files, glslc,
SPIR-V headers and your GPU's Vulkan driver. On Ubuntu the relevant package names
include `build-essential`, `libvulkan-dev`, `glslc`, `spirv-headers` and
`mesa-vulkan-drivers`.

```bash
export AFMKIT_XE_BACKEND=vulkan
Scripts/build-linux-xe.sh
export PKG_CONFIG_PATH="$PWD/.build-xe/native/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$PWD/.build-xe/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
swift build -c release --package-path Examples/LinuxXe
app=Examples/LinuxXe/.build/release/LinuxXe
"$app" devices
```

### SYCL with oneDNN

Install Intel's Level Zero GPU runtime, oneAPI DPC++ compiler, UMF, TBB, oneMKL,
oneDNN, `tar` and `patch`. The following settings worked with the versions in the
[benchmark report](Benchmarks/README.md). They disable the persistent SYCL cache,
the V2 Level Zero adapter and graph capture. Preserve them when running the app.

```bash
export ONEAPI_ROOT=/opt/intel/oneapi
for component in umf compiler tbb mkl dnnl; do
    source "$ONEAPI_ROOT/$component/latest/env/vars.sh"
done
export AFMKIT_XE_BACKEND=sycl ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export SYCL_UR_USE_LEVEL_ZERO_V2=0 SYCL_CACHE_PERSISTENT=0
export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 ZES_ENABLE_SYSMAN=1
export GGML_SYCL_DISABLE_GRAPH=1 GGML_SYCL_DISABLE_DNN=0
Scripts/build-linux-xe.sh
export PKG_CONFIG_PATH="$PWD/.build-xe-sycl/native/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$PWD/.build-xe-sycl/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
swift build -c release --package-path Examples/LinuxXe --scratch-path "$PWD/Examples/LinuxXe/.build-sycl"
app=Examples/LinuxXe/.build-sycl/release/LinuxXe
"$app" devices
```

The build script fetches an exact upstream revision into `.build-xe` or
`.build-xe-sycl` and installs locally. For SYCL it applies a PCI metadata patch
to a private source snapshot. Devices without PCI information are skipped.
For offline builds set `LLAMA_CPP_DIR` to an existing clean checkout of
that revision. To change the build location set `AFMKIT_XE_BUILD` and use the two
exports printed by the script. The [consumer manifest](Package.swift) opts into
the `Xe` trait. Applications can use the same trait and import only the products
they need. Keep the selected llama.cpp libraries on the runtime search path.

## 3. Run a model on one device

Use a PCI address from `devices`. On multi-GPU machines you can also restrict
visibility before startup with `ZE_AFFINITY_MASK` (SYCL) or
`GGML_VK_VISIBLE_DEVICES` (Vulkan). Check the address again after masking.
The example below uses the second card on the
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
In a Swift application pass `backend: .sycl` or `backend: .vulkan` to
`XeConfiguration`. The CLI and tests read `AFMKIT_XE_BACKEND` to choose that
argument. A missing backend or PCI address fails the load.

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
  implementations remain on Apple platforms. The Linux Xe provider reads GGUF.
  Use [the native Swift importer](MLX.md) for supported 4-bit MLX Llama 3 and
  Qwen3 chat checkpoints. The same GGUF works with either backend.

## B70 qualification

The Linux release suite passed 79 XCTest cases and 9 Swift Testing cases
on each backend with Swift 6.2.3, Ubuntu 24.04, both GGUF fixtures and
the optional MLX import test enabled. The native loader
reported 29 of 29 layers offloaded to the selected B70 for each model.
The chat smoke test returned “Paris” on both backends. Embedding vectors had
1,024 components. The query in `HardwareTests` scored 0.735 against the Paris
passage and 0.111 against the violin passage on Vulkan. SYCL scored 0.733 and
0.110 respectively. These are smoke checks
on two small models. The [larger model tests](Benchmarks/README.md) measure
performance and check a deterministic output prefix. Model quality needs a
separate evaluation.

| Local test fixture | SHA-256 |
| --- | --- |
| Qwen3-0.6B-Q8_0.gguf | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Qwen3-Embedding-0.6B-Q8_0.gguf | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` |
