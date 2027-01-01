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

By default the model runs one text sequence at a time and supports
streaming. Each sequence has a limit of 32,768 total tokens. The 1214 prompt
encoder supports system, user and assistant text turns and numeric reasoning
budgets. It treats marker strings embedded in user text as literal content.
Image input, DSML tool calls, prefix snapshots and converted
quantizations are outside this implementation.

### Prompt processing

With the default settings the entire prompt goes through the encoder and
decoder, with up to 512 tokens per chunk. AFM preserves explicit system
messages and leaves a user-only prompt unchanged.

For a fresh sequence without a draft model, try the experimental
`AFM_V41_ALIGNED_CONE=1` setting in a dedicated process. Use the same
512-token step as the control. Omit `--profile`, since DeepSeek profiles
manage their own environment.

```sh
AFM_V41_ALIGNED_CONE=1 afm mlx -m "$MODEL_DIR" --hostname 127.0.0.1 --port 19998 \
    --no-think --disable-prefix-caching --concurrent 1 --prefill-step-size 512
```

This preserves the original prompt chunks and builds the global keys and
index from every position. For each decoder layer it keeps every chunk
that can affect the final 128 states, allowing 127 additional positions
per layer of lookback. At layer 20 this covers at least the last 2,541
tokens, or the entire prompt if shorter. Resumed sequences, draft decoding
and bounded replay do not use this setting. Leave the other experimental
prefill switches unset when comparing against the default. Matching outputs
on the test prompts do not guarantee identical answers for every prompt.

For faster long prompts, set `AFM_V41_CED_PREFILL=1` before starting the
server and use `--prefill-step-size 1024`. This option retains the global
keys and index for every position at layer 20. Layers 20 through 39 run
local attention and the feed-forward network only for the final 128 prompt
tokens. It applies only to a fresh sequence. This is an approximation.
Starting the decoder with empty local windows can change logits and answers.

### Experimental verified decoding

Set `AFM_V41_DSPARK` to a depth from 1 through 5 to use the three draft
layers in the official checkpoint. Zero or unset leaves speculation off.
This mode requires a recommended Metal working set of at least 302 GiB
and room for temporary buffers. It needs no separate model download.
For example, with an AFM binary built against this checkout, run

```sh
AFM_V41_DSPARK=5 AFM_V41_ROWS=1 AFM_V41_CED_PREFILL=1 \
afm mlx -m "$MODEL_DIR" --hostname 127.0.0.1 --port 19998 \
    --no-think --disable-prefix-caching --concurrent 1 --prefill-step-size 4096
```

Remove `AFM_V41_CED_PREFILL=1` for full prompt processing. The two options
are independent. Bounded prefill normally accepts steps up to 4,096 tokens.

Each request tracks accepted tokens, sliding windows and partially filled
compression groups. The draft proposes a continuation, then the target
computes logits for the block in one pass. Rejection discards the unused
suffix. A repeated span can supply up to 31 proposals from the request's
own confirmed text. Disable this optimization with `AFM_V41_LOOKUP=0`.

For temperature 1 and top-p 1 without other filters or logprob requests,
the service combines the probability of accepting the proposal with the
remaining target probability mass. This preserves the target distribution
in exact arithmetic. Use `AFM_V41_RESIDUAL=0` to sample the target logits
directly. Other sampling configurations already use direct verification.
A fixed seed can produce different text across modes. Batch shapes can
also change floating-point rounding.

`AFM_V41_ROWS=1` caches immutable Engram rows across requests for the life
of the model. Each of two tables holds at most 262,144 rows, about 136 MiB
in total including row IDs. The cache contains no prompt text or KV state.
Keep the original shard files unchanged while the model is loaded.

### Experimental single-token scheduling

Set `AFM_V41_SUBMIT_EACH=1` before launching a development binary to
submit each layer during ordinary single-token generation. This lets
Metal start while Swift prepares the next layer. The default submits
every fourth layer and at layer index 13. Multi-token prompt chunks,
speculative models and verification keep their existing schedule.

For an A/B test, hold the Engram row cache, prefill settings, weights,
prompt, sampling parameters and output budget fixed. Restart the server
between runs and compare generated tokens as well as throughput.

On a 512 GiB M3 Ultra with Flash 1214, changing only this switch raised
median decode from 31.86 to 32.35 tokens/s on three mixed 4,096-token
prompts. Prefill was 591.66 and 592.06 tokens/s respectively. One
32,256-token trial improved from 30.90 to 31.26 decode tokens/s.
All six timed outputs and three warmups matched between runs. These
small samples do not establish performance on other workloads.

Both runs used 512 output tokens per timed prompt, a single client,
`--no-think --disable-prefix-caching --concurrent 1 --prefill-step-size 512`
and the following settings in a dedicated process.

```sh
export AFM_V41_ALIGNED_CONE=1 AFM_V41_ROWS=1
export AFM_V41_READ_AHEAD=1 AFM_V41_PIPELINE=1
export AFM_V41_ATTN=1 AFM_V41_SELECT=1
```

### Short prompt tiles and local windows on Flash 1214

Two independent options target ordinary prefill with a 512-token step.
Both default to off and bypass the draft model.

- `AFM_V41_PROMPT_TILE=8` groups sorted expert routes into tiles of
  eight rows for 256–512 input tokens on the GPU. Each token has six
  routes. Gate and up read the original BF16 input through a common
  permutation. Down writes the results in token order. The kernels use
  the existing MXFP4 weights and FP32 accumulation.
- `AFM_V41_KV_EDGE=1` stops at the local KV window of the final active
  decoder layer when no later layer needs its output. This also works
  with `AFM_V41_ALIGNED_CONE=1`. Compressed KV producers, verification
  and chunks that return logits keep their normal attention path.

### Grouped expert prefill on Flash 1214

Set `AFM_V41_EXPERT_GROUP=8` to share routed expert tiles across up to
eight consecutive 512-token chunks. Use `4` for a smaller working set.
This experiment is off by default. It requires `AFM_V41_ALIGNED_CONE=1`,
`AFM_V41_PROMPT_TILE=8` and `AFM_V41_KV_EDGE=1`. Use
`--prefill-step-size 512` on a fresh, unbounded GPU text request with
drafting disabled. Groups with fewer than two full chunks, partial tails,
cache continuations and single-token decode use the usual path.

Each chunk keeps its own attention selection and causal prefix. The
router, shared experts and stream mixing retain their 512-row projection
shapes. Larger groups can improve prompt throughput at the cost of
higher peak memory. Check headroom before enabling this option.

### Single-token attention on Flash 1214

Set `AFM_V41_SPLIT_ONE=1` to try the split softmax on a single BF16
decode row once the local window has 128 keys and the indexer selects
512 fully visible keys. The Metal path includes the attention sink in the
denominator and writes separate local and shared probabilities. The
single-token switch is independent of `AFM_V41_ATTN`. It leaves masked
rows, short histories, packed batches and draft verification alone.

### Grouped attention output on Flash 1214

Set `AFM_V41_GROUPED_OUTPUT=1` before launch to test a Metal kernel
for the single-token `attn.wo_a` projection. It accepts one BF16 input
of shape `[1, 8, 4096]` and uses the original packed FP8 weights and
expanded 32-by-32 exponent tiles. Four adjacent output channels reuse
input loads. Each SIMD lane accumulates eight products before scaling,
matching the MLX vector reduction on the tested M3 Ultra. The option
defaults to off. Draft-enabled models, other projections and multi-row
inputs retain the existing implementation.

The same M3 Ultra binary was tested with the option off and on. Both
runs used per-layer submission, the aligned cone, Engram row caching,
read-ahead, pipelining, split attention and selection, with no prefix
cache or speculation. Each prompt generated 512 tokens. Median decode
for three mixed 4,096-token prompts rose from 32.15 to 32.92 tokens/s.
One 32,256-token prompt went from 31.05 to 31.88 tokens/s. The two
greedy trials at 4K rose from 32.46 to 33.13 tokens/s. All nine response
hashes including warmups matched the control. Check output equality again
when changing the checkpoint, hardware or MLX revision.

### Paired expert projections on Flash 1214

Set `AFM_V41_PAIRED_DECODE=1` before launching a dedicated server to
test the gate and up projections in one Metal dispatch. Each SIMD group
reuses a single activation for four channels in both MXFP4 banks. The
kernel follows MLX's 16-input lane reduction and rounds each result to
BF16 before the existing routed activation. The option is off by default.
It requires one BF16 row, six routed experts and a target loaded without
a draft. The existing multi-token, draft and CPU paths are unchanged.

On a 512 GiB M3 Ultra with the 1214 weights, the grouped-output setting
above and 512 generated tokens per timed request, toggling the new switch
in the same binary gave these medians.

| Input and sampling | Trials | Off, decode tokens/s | On, decode tokens/s |
| --- | ---: | ---: | ---: |
| 4,096 mixed | 3 | 32.95 | 33.26 |
| 4,096 greedy | 2 | 33.09 | 33.32 |
| 32,256 mixed | 2 | 31.89 | 32.12 |

All seven timed responses and three warmups matched the control by hash.
Both runs passed 19 answer and retrieval checks. These small gains apply
to this configuration. Test other checkpoints before enabling it.

### Single-token dense and routed down projections on Flash 1214

Two additional Metal paths are available for a target loaded without
a draft. Both are off by default. Set either variable before launch.

* `AFM_V41_SINGLE_DENSE=1` reuses the grouped FP8 reduction on aligned
  two-dimensional projections with one BF16 input row. The loader
  expands the 32-by-32 exponent tiles across their output rows.
* `AFM_V41_ROUTED_DOWN=1` computes the MXFP4 down projection for six
  unsorted routes. Each route has its own 2,304-element input. Its SIMD
  lanes accumulate eight products per iteration before applying the scale.

On the 512 GiB M3 Ultra, both measurements used the same executable,
`AFM_V41_SUBMIT_EACH=1`, grouped output, paired projections and the
single-client settings above. Both new variables changed together.
Each timed response had 512 generated tokens.

| Input and sampling | Trials | Both off, decode tokens/s | Both on, decode tokens/s |
| --- | ---: | ---: | ---: |
| 4,096 mixed | 3 | 33.45 | 33.95 |
| 4,096 greedy | 2 | 33.39 | 34.08 |
| 32,256 mixed | 2 | 32.05 | 32.76 |

The seven timed responses and three warmups matched by hash. Each run
passed 19 answer and retrieval checks. Median mixed prefill measured
592.22 and 591.92 tokens/s at 4,096 tokens, respectively. Recheck output
equality on other hardware or checkpoints.

### Fused residual update and narrower paired projection

Two additional experiments are off by default on Flash 1214.

* `AFM_V41_FUSED_RESIDUAL=1` combines the six expert outputs and the shared
  output, rounds the sum to BF16, then expands the four residual streams in
  the same kernel. It applies to one BF16 row on GPU without a draft.
* `AFM_V41_NARROW_PAIR=1` computes two output columns per SIMD group
  instead of four when `AFM_V41_PAIRED_DECODE=1` selects the paired kernel.

On a 512 GiB M3 Ultra, we tested both together against the same binary
with both off. Both runs used full prefill in 512-token steps, one client,
no prefix reuse or draft, and the grouped, paired, single-dense and
routed-down paths above. Each timed response contained 512 tokens.

| Prompt and sampling | Trials | Decode off / on (tokens/s) | Prefill off / on (tokens/s) |
| --- | ---: | ---: | ---: |
| 4,096 mixed | 3 | 33.96 / 34.54 | 594.44 / 594.07 |
| 4,096 greedy | 2 | 34.17 / 34.70 | 591.74 / 591.21 |
| 32,256 mixed | 2 | 32.71 / 33.36 | 752.24 / 751.90 |

The seven timed outputs and three warmups matched by hash, and both
runs passed 19 checks. The small prefill differences do not establish
a gain. These measurements do not apply to bounded prefill or DSpark.

### M3 Ultra throughput experiment

Use a development binary built against this checkout. This configuration
uses the original target weights. It also uses approximate bounded prefill,
so check output quality on your own prompts. It allows up to eight requests
in one server. Prompts enter in sequence. Active requests can share a
batched decode while retaining independent attention windows, sampling
state and token histories. Prefix caching stays off.

Set `MODEL_DIR` to the directory containing the original shards. The loader
requires a recommended Metal working set of 336 GiB with this combination
of extra weight layouts and wider prefill. Leave space for macOS and other
applications. The assignments below affect this command alone.

```sh
env \
    AFM_V41_ALIGN=1 AFM_V41_ATTN=1 AFM_V41_BATCH=1 \
    AFM_V41_BATCH_DRAFT=1 AFM_V41_BLOCK=1 AFM_V41_CED_PREFILL=1 \
    AFM_V41_CONFIDENCE=0.32 AFM_V41_COPY_LIMIT=47 AFM_V41_DEEP_LOOKUP=1 \
    AFM_V41_DIRECT_PREFILL=1 AFM_V41_DRAFT_PRENORM=1 AFM_V41_DRAFT_Q8=1 \
    AFM_V41_DSPARK=5 AFM_V41_INDEX=1 AFM_V41_INDEX_TILE=1 \
    AFM_V41_JOIN_TAIL=1 AFM_V41_MULTI=1 AFM_V41_MX4=1 \
    AFM_V41_MX8=1 AFM_V41_MX_PREFILL=1 AFM_V41_MX_RUNS=1 \
    AFM_V41_MX_SMALL=1 AFM_V41_MX_SMALL_DOWN=1 AFM_V41_PACK_ATTN=1 \
    AFM_V41_PARALLEL_DRAFT=1 AFM_V41_PIPELINE=1 AFM_V41_READ_AHEAD=1 \
    AFM_V41_ROWS=1 AFM_V41_SELECT=1 AFM_V41_STATS=1 \
    AFM_V41_TILE_DENSE=1 AFM_V41_TILE_HEAD=1 AFM_V41_WIDE_PREFILL=1 \
    afm mlx -m "$MODEL_DIR" --hostname 127.0.0.1 --port 19998 \
    --no-think --disable-prefix-caching --concurrent 8 --prefill-step-size 8192
```

The optional Q8 vocabulary projection is limited to the draft model. The
target scores every proposal against its original BF16 vocabulary matrix.
The `BLOCK` option integrates [block verification](https://arxiv.org/abs/2403.10444)
into the existing unfiltered temperature-one sampling path. Other sampling
modes receive target logits directly. The `SELECT` option ranks attention
scores on the GPU and returns the same 512 indices in bank order. The
`WIDE_PREFILL` option raises the chunk cap to 8,192 only with direct
attention, bounded prefill and at least 8,192 input tokens. A lower step size
reduces peak memory. `PARALLEL_DRAFT` submits draft work early and reuses
the draft softmax for inverse-CDF sampling of a full vocabulary.
The `STATS` option logs proposal counts and timing without token content.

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
