# Using an MLX checkpoint on Linux Xe

The Apple MLX provider continues to load MLX models on Apple platforms.
The Linux Xe provider accepts local GGUF files. Prefer a GGUF export from
the original full-precision weights where available. For a model available
only in MLX format, an offline export can preserve its fine-tuning.

## Tested case

We used [mlx-community/Llama-3.2-3B-Instruct-4bit](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/tree/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e).
The checkpoint packs 4-bit weights with a scale and bias per group of 64.
The [pinned converter](https://github.com/ggml-org/llama.cpp/blob/35bee031e17ed2b2e8e7278b284a6c8cd120d9f8/convert_hf_to_gguf.py)
does not handle this representation directly. We used
[MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py)
on a CPU to unpack the weights into FP16 safetensors and then converted to
FP16 GGUF. This expands the file to 6.43 GB and cannot recover information
lost in the original quantization. Quantizing again can introduce further error.

AFMKit loaded all 29 layers on a single B70 with each backend. Vulkan and
SYCL both returned “Paris” to the prompt below. This is a loading and chat
smoke test. It establishes neither accuracy parity with Apple MLX nor support
for other architectures, tokenizer layouts or quantization formats.

## Reproduce the offline export

The conversion tools use Python. Run them on a separate machine if needed.
Only the final GGUF is needed for inference on the B70. Use a local checkpoint
directory and a new output directory. We used separate environments for
MLX LM 0.30.5 with MLX CPU 0.30.4 and Transformers 5.0.0rc3, and for the pinned
llama.cpp converter with PyTorch 2.8.0 and Transformers 4.55.4.

```bash
checkpoint=/models/Llama-3.2-3B-Instruct-4bit
export_dir=/models/llama3-unpacked
gguf=/models/Llama-3.2-3B-Instruct-mlx4-f16.gguf
export HF_HUB_OFFLINE=1

# In the MLX LM environment
mlx_lm.convert --hf-path "$checkpoint" --mlx-path "$export_dir" --dequantize --dtype float16

# Keep the original tokenizer. Transformers 5 exported a TokenizersBackend
# class name that the Transformers 4 environment could not load.
cp "$checkpoint"/{tokenizer.json,tokenizer_config.json,special_tokens_map.json} "$export_dir/"

# In the llama.cpp conversion environment, set LLAMA_CPP_DIR to the pinned checkout.
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$export_dir" --outtype f16 --outfile "$gguf"
```

Using the [LinuxXe quickstart](README.md) environment for either backend, run

```bash
"$app" chat "$AFMKIT_XE_PCI" "$gguf" "What is the capital of France? Reply with just the city name."
```
