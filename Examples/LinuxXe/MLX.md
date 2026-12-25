# Importing MLX checkpoints on Linux

AFMKit can convert supported MLX safetensors directories into GGUF using
Swift on the CPU. Import once and reuse the file on either Vulkan or SYCL.
The importer runs offline and needs no Python, MLX installation, model code
or GPU. The Apple MLX provider is unchanged.

## Command line

Build the [LinuxXe example](README.md) and use its environment. The example
links the selected native inference libraries, even for the import command.
Choose an existing destination directory and a new filename.

```bash
checkpoint=/models/Llama-3.2-3B-Instruct-4bit
output=/models/llama3-mlx-Q4_1.gguf
"$app" import-mlx "$checkpoint" "$output"
"$app" chat "$AFMKIT_XE_PCI" "$output" "What is the capital of France? Reply with just the city name."
```

The default `q4_1` keeps the original 4-bit codes. It rearranges them into
GGML blocks of 32 and repeats the source scale and bias for each block.
The optional `f16` format expands the values with FP16 multiplication and
addition. Both formats use FP16 scale and bias values, so incoming BF16
coefficients can round. Expanding a quantized checkpoint cannot restore
precision lost during the original quantization.

```bash
"$app" import-mlx "$checkpoint" /models/llama3-mlx-f16.gguf f16
```

## Swift API

`XeMLXImporter` is in the Linux `AFMKitXe` library, including builds without
the `Xe` trait. The trait is required for inference. Import is synchronous.
Run it off the UI thread and pass the resulting file to `XeConfiguration`.

```swift
import AFMKitXe
import Foundation

let source = URL(fileURLWithPath: "/models/Llama-3.2-3B-Instruct-4bit")
let file = URL(fileURLWithPath: "/models/llama3-mlx-Q4_1.gguf")
try XeMLXImporter.convert(checkpoint: source, to: file, format: .q4_1)
let model = try XeConfiguration(modelID: "llama3", file: file,
                                pciAddress: "0000:6c:00.0", backend: .sycl)
```

Use a trusted, stable local snapshot. The reader memory-maps the safetensors
files and writes converted weights in batches of up to 4 MiB. Allow room for
the entire output file. The destination filesystem must support hard links.
A successful import publishes a complete new file. Existing files are never
replaced. The importer checks for task cancellation between batches.

## Supported layouts

- Dense Llama 3 chat or Qwen3 chat with full attention, SiLU and a compatible
  byte-level BPE tokenizer. The runtime uses llama.cpp's built-in template
  support. Missing or unsupported templates can prevent chat.
- MLX affine 4-bit matrices packed in U32, group size 32, 64 or 128. Each
  matrix must include its FP16 or BF16 scales and biases. Norms may be
  FP16, BF16 or FP32. The two tested checkpoints use groups of 64.
- Local `config.json`, `tokenizer.json`, `tokenizer_config.json`, a chat
  template in that config or `chat_template.jinja`, and either
  `model.safetensors` or shards listed in `model.safetensors.index.json`.
- Other model families, MoE, multimodal weights, adapters, mixed-precision
  matrices, other quantization formats and custom tokenizer code are out
  of scope. Use a compatible prebuilt GGUF for those models where available.

## Single-B70 checks

We loaded both output formats through AFMKit on the same Intel Arc Pro B70
at `0000:6c:00.0`. Each combination offloaded 29/29 layers and answered
the Paris prompt correctly. File sizes below are decimal GB.

| Source snapshot | Coefficients | Q4_1 | FP16 |
| --- | --- | ---: | ---: |
| [Llama 3.2 3B Instruct](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/tree/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e) | FP16 | 2.016 | 6.434 |
| [Qwen3 0.6B](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | BF16 | 0.379 | 1.198 |

For Llama we compared the native export to a separate reference produced
by MLX LM 0.30.5 CPU dequantization to FP16 followed by the pinned
[llama.cpp converter](https://github.com/ggml-org/llama.cpp/blob/35bee031e17ed2b2e8e7278b284a6c8cd120d9f8/convert_hf_to_gguf.py).
All 255 FP16 export tensor payloads matched byte for byte, including the
FP32 norms and rotary factors. All 22 architecture and tokenizer fields
matched. File-level metadata differs. Independently unpacking Q4_1 and
applying the same FP16 arithmetic recovered all 3,212,574,720 matrix
values. This check is specific to the Llama fixture. Inference kernels
can still produce different results due to their arithmetic.

[Streaming samples](Benchmarks/mlx-streaming.jsonl) use the same
[counting prompt and warm-up](Benchmarks/README.md) as the Qwen3 benchmarks.
Within each model, the three trials on each backend and format produced
identical text. Llama reached the 64-token limit. Qwen3 abbreviated the
list with an ellipsis and stopped at 59 tokens. These are consistency
checks, with no general accuracy claim.

To exercise import and chat together in the hardware suite, add the following
to the LinuxXe quickstart environment. The test creates and removes a
temporary Q4_1 file.

```bash
export AFMKIT_XE_MLX="$checkpoint"
Scripts/test-linux.sh --traits Xe -c release --filter HardwareTests.testImportedMLXChat
```
