# One Intel Arc Pro B70 · Qwen3 Q4_K_M

On this card and software stack, **use SYCL with oneDNN for throughput**.
Vulkan remains the default for the simpler toolchain. Each pair ran on the
same physical 32 GiB B70, one backend at a time. The host has another GPU,
which was excluded from these processes. The host was shared, with some
CPU compilation and file conversion during the 32B measurements.

## Engine throughput

Values are arithmetic means of five warm samples in tokens per second.
Each cell shows **Vulkan / SYCL**. PP measures prompt processing. TG128
generates 128 tokens from an empty context in a separate test. These are
single-sequence, synthetic llama-bench workloads. Loading time is excluded.

| Model | PP512 | PP2048 | TG128 | SYCL TG speedup | Peak resident GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B  | 1,149.90 / 2,692.31 | 961.15 / 2,173.66 | 36.72 / 74.20 | 2.02× | 5.74 / 5.32 |
| 14B | 644.68 / 1,627.20 | 560.17 / 1,375.41 | 20.99 / 43.45 | 2.07× | 10.18 / 9.13 |
| 32B | 273.02 / 682.38 | 232.24 / 614.76 | 9.68 / 20.79 | 2.15× | 18.83 / 19.56 |

[Native samples](native.jsonl) include individual timings and standard deviations.
All samples are retained. The largest variations were in SYCL prompt processing
on 8B at 2048 tokens and 32B at 512 tokens. For example, the latter had four
runs near 719 tokens/s and one at 536.4. Treat small differences cautiously.
Memory is the largest observed per-process DRM resident VRAM value across the
three tests, sampled from `/proc/PID/fdinfo` approximately every 250 ms. It may
miss short peaks. Every positive reading was on PCI device `0000:6c:00.0`.

## AFMKit streaming

These measurements use the [Swift example](../Sources/LinuxXe/Benchmark.swift)
through `AFMEngine.streamEvents`. Each request starts with an empty KV cache.
One complete warm-up was discarded, then three trials were averaged. Timing
starts before the streaming request and ends when the stream closes. Time to
first text ends at the first nonempty text event. Throughput includes prompt
formatting, prefill, sampling, decoding and event delivery. It excludes model
load. Each column shows **Vulkan / SYCL**.

| Model | First text (ms) | Total for 64 tokens (ms) | Output tokens/s |
| --- | ---: | ---: | ---: |
| 8B | 253 / 104 | 2,014 / 985 | 31.78 / 64.99 |
| 14B | 467 / 195 | 3,492 / 1,688 | 18.33 / 37.91 |
| 32B | 1,059 / 435 | 7,558 / 3,454 | 8.47 / 18.53 |

[All 18 requests](streaming.jsonl) produced identical text for a simple
counting prompt. The formatted input was 37 tokens. Greedy decoding stopped
at the 64-token cap, partway through the requested list. This checks the
streaming path. It does not measure model quality or long-context throughput.

## Build and hardware checks

- Ubuntu 24.04 x86-64, Linux 7.0.0-44-generic, Swift 6.2.3.
  Both native benches used unmodified [llama.cpp 35bee031](https://github.com/ggml-org/llama.cpp/tree/35bee031e17ed2b2e8e7278b284a6c8cd120d9f8).
  The Swift SYCL build also exposes the PCI address via a metadata patch.
- Vulkan used GCC 13.3.0 and Intel Mesa 25.2.8. GGML reported FP16 and
  KHR cooperative matrices enabled, integer dot product disabled.
- SYCL used IntelLLVM 2026.1.1, oneDNN 3.11.4, Level Zero driver 1.15.39122,
  FP16 and oneDNN enabled. The [quickstart](../README.md) sets the tested
  runtime flags. This stack crashed in preliminary runs with the persistent
  SYCL cache or the V2 Level Zero adapter. We disabled both and SYCL graphs.
- The driver masks exposed only the second GPU as Vulkan0 or SYCL0. A separate
  SYCL PCI query verified the mapping. Native logs confirmed offload of 37/37,
  41/41 and 65/65 layers. Some work such as tokenization still runs on the CPU.
- We enabled memory mapping on **both** native 32B runs after the non-mapped
  Vulkan upload crashed inside Mesa. AFMKit uses mapping for every size.
  For the 32B Vulkan streaming run only, we also set
  `GGML_VK_FORCE_MAX_ALLOCATION_SIZE=2147483648` and
  `GGML_VK_FORCE_MAX_BUFFER_SIZE=2147483648`. The limits alone did not fix
  non-mapped loading.

### XMX check

In separate SYCL PP512 runs, oneDNN verbose output reported GPU matmuls
using `jit:gemm:any` with FP16 inputs. We enabled `ONEDNN_VERBOSE=1`,
`ONEDNN_JIT_DUMP=1` and `DNNL_JIT_DUMP=1` with `-p 512 -n 0 -r 1`.
Intel Graphics Assembler disassembly for Xe2 showed `dpas.8x8` instructions
in every dumped GEMM kernel (4 for 8B, 4 for 14B and 5 for 32B). One example
from 8B was `dpas.8x8 (16|M0) r106:f r106:f r72:hf r7.0:hf`.
This is evidence of [XMX matrix operations](https://www.intel.com/content/www/us/en/developer/articles/technical/use-new-built-in-ai-acceleration-engines.html)
during prefill. The measurements compare complete backends. They do not
isolate the contribution of XMX, establish its utilization, or attribute
the generation speedup to any one instruction. Vulkan also had cooperative
matrices available.

## Reproduce

Use the [quickstart](../README.md) in a fresh shell for each backend. Set
`LLAMA_CPP_DIR` to the clean pinned checkout, `models` to the GGUF directory
and `index` to the physical GPU ordinal for that backend. The example assumes
Bash and the same host mapping. Verify the PCI address with the Swift app
after masking. Keep the native bench and Swift library search paths separate.

```bash
models=/models
index=1
bench="$PWD/.build-bench-$AFMKIT_XE_BACKEND"
if [[ $AFMKIT_XE_BACKEND = sycl ]]; then
    export ZE_AFFINITY_MASK="$index"
    device=SYCL0
    opts=(-DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL=ON
          -DGGML_SYCL_DNN=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON)
else
    export GGML_VK_VISIBLE_DEVICES="$index"
    device=Vulkan0
    opts=(-DGGML_VULKAN=ON)
fi
"$app" devices
cmake -S "$LLAMA_CPP_DIR" -B "$bench" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF "${opts[@]}"
cmake --build "$bench" --target llama-bench --parallel 8

prompt='List the integers from 1 through 100 in order, separated by commas and spaces. Output only the list.'
for size in 8 14 32; do
    model="$models/Qwen3-${size}B-Q4_K_M.gguf"
    mapped=0
    if [[ $size = 32 ]]; then mapped=1; fi
    LD_LIBRARY_PATH="$bench/bin:${LD_LIBRARY_PATH}" "$bench/bin/llama-bench" \
        -m "$model" -mmp "$mapped" -ngl 99 -dev "$device" -sm none -t 8 -fa 1 \
        -ctk f16 -ctv f16 -b 512 -ub 512 -p 512,2048 -n 128 -r 5 -v -o jsonl
    (
        if [[ $size = 32 && $device = Vulkan0 ]]; then
            export GGML_VK_FORCE_MAX_ALLOCATION_SIZE=2147483648 GGML_VK_FORCE_MAX_BUFFER_SIZE=2147483648
        fi
        "$app" bench "$AFMKIT_XE_PCI" "$model" "$prompt"
    )
done
```

The example writes generated text to stdout as JSONL. Use public test prompts.

| GGUF source | SHA-256 of the Q4_K_M file |
| --- | --- |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` |
| [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B-GGUF) | `efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689` |
