# DeepSeek V4.1 Flash 1214 on Apple Silicon

AFMKitMLX accepts the [official DeepSeek 1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
for native text inference. Point the MLX provider at a complete local snapshot.
Keep all 48 original SafeTensors shards available for the lifetime of the model.
The snapshot occupies about 475 GiB. The packed text backbone uses about
280 GiB of Metal memory. The loader checks that the device's recommended
working set is at least 290 GiB. Extra memory is needed for inference and macOS.

The macOS file cache can already contain hundreds of GiB of expert data
after a download, checksum pass or earlier launch. During loading, AFMKit
requests uncached reads for the text weights. After copying each expert bank
it asks macOS to release the complete file pages inside that bank's byte
ranges. This is a best-effort operation on a read-only mapping. Boundary
pages, gaps and the separately opened Engram tables retain their normal
cache behavior. No system-wide cache or memory setting changes.

## Running with the AFM CLI

Build AFM against this checkout by setting `MACLOCAL_AFMKIT_PATH` to this
package directory when running AFM's `Scripts/swiftpm-reliable.sh`. To run
the server with a local model and reasoning disabled, use

```sh
afm mlx -m "$MODEL_DIR" --hostname 127.0.0.1 --port 19998 \
    --no-think --disable-prefix-caching --concurrent 1 --prefill-step-size 512
```

The first implementation supports one text sequence at a time, including
streamed responses. Its limit is 32,768 total tokens. The 1214 prompt
encoder supports system, user and assistant text turns and numeric reasoning
budgets. It treats marker strings embedded in user text as literal content.
Image input, DSML tool calls, DSpark, prefix snapshots and converted
quantizations are outside this implementation.

### Prompt processing

With the default settings the entire prompt goes through the encoder and
decoder, with up to 512 tokens per chunk. AFM preserves explicit system
messages and leaves a user-only prompt unchanged.

For faster long prompts, set `AFM_V41_CED_PREFILL=1` before starting the
server and use `--prefill-step-size 1024`. This option retains the global
keys and index for every position at layer 20. Layers 20 through 39 run
local attention and the feed-forward network only for the final 128 prompt
tokens. It applies only to a fresh sequence. This is an approximation.
Starting the decoder with empty local windows can change logits and answers.

## Implementation

- The loader checks the Flash layout, data types, shapes and byte ranges
  before allocating the expert banks. It expands the tiled E8M0 scales
  for MXFP8 operations and assembles the packed MXFP4 experts by numeric ID.
  The 384 routed experts per layer stay packed. Each token selects six.
- The query and KV projections share an input, as do the shared expert's
  gate and up projections. The loader stacks each pair of packed matrices
  and their corresponding scales. The activation is rounded once per pair.
- Single-token generation compiles the fixed-shape projections on either
  side of attention per model layer. Position is a dynamic input. Cache
  updates, Engram lookups and the variable-length attention banks remain
  outside the compiled functions. Fused Metal kernels combine the six
  routed outputs with the shared expert using FP32 accumulation.
- Small differences in floating-point evaluation can change greedy
  continuations. Compare fixed-answer tests in addition to throughput.
- Each request owns sliding windows for all 40 layers. Layers 2, 8, 14 and
  20 produce compressed keys and values. The index refreshes independently
  at layers 24, 28, 32 and 36. For long contexts layer 20 selects candidate
  blocks before later indexers select individual positions.
- The four residual streams carry the pre-mix from the preceding sublayer.
  The last FFN supplies the mix for the final normalization. A Metal kernel
  reads the original BF16 head and accumulates logits in FP32.
- Engram at layers 1 and 14 uses the three preceding token IDs across chunk
  boundaries. Swift derives and checks the full compressed vocabulary map.
  Positional reads fetch the selected rows and scales from the original
  files. Disk latency and OS page cache state affect throughput.

## Testing

Set `AFM_V41_TEST_MODEL` to the local model directory to include the
official tokenizer and full shard schema tests. The remaining tests use
small fixtures. The following command runs the focused suite on macOS.

```sh
AFM_V41_TEST_MODEL="$MODEL_DIR" \
MACAFM_MLX_METALLIB="$PWD/Packages/AFMKitMLX/Sources/AFMKitMLX/Resources/default.metallib" \
swift test -c release --filter 'AFMMLXModelArchitectureTests|DeepseekV41'
```

The model and prompt reference files are [inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/model.py),
[inference/engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/engram.py)
and [encoding/encoding.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/encoding.py).
