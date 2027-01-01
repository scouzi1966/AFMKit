# Qwen4-35B-A3B community MLX decode on M3 Ultra

## Sharing work across requests during decode

`AFM_QWEN4_GROUPED_ROWS=1` is an experimental opt-in for the interleaved
decoder. With two to eight compatible text requests, each Metal projection
can read a tile of quantized weights once for several independent input
vectors. Compatible blocks keep those rows together for residual mixing,
routing and expert execution. Each request still chooses its own experts
and retains its own convolution, recurrent state, positions, sparse selection
and attention cache. The first layer, PLE and unsupported blocks keep the
per-request path. The single-row kernels specialize away the row offsets.

Use a dedicated server process with the community 4-bit checkpoint. These
are the complete settings used for the standard streaming test. Restart
the server to change settings. Leave `AFM_QWEN4_GROUPED_ROWS` unset to
disable the new path. There is no change to CLI defaults.

```sh
export AFM_QWEN4_DIRECT_PREFILL=1 AFM_QWEN4_PIPELINE=1
export AFM_QWEN4_PREFILL_HEAD_TILE=1 AFM_QWEN4_WIDE_SELECTION=1
export AFM_QWEN4_INTERLEAVED_DECODE=1 AFM_QWEN4_LEAN_EXPERTS=1
export AFM_QWEN4_PLAN_CACHE=1 MLX_BFS_MAX_WIDTH=128
export AFM_QWEN4_BOUND_PREFILL=1 AFM_QWEN4_SHARE_HEAD=1
export AFM_QWEN4_GROUPED_ROWS=1
unset AFM_QWEN4_BURST
afm mlx -m "$MODEL_PATH" --no-think --disable-prefix-caching --concurrent 8
```

Set `MODEL_PATH` to the local snapshot before running the example. Keep
the standard scheduling policy for interactive streams. To prioritize
whole-batch completion, set `AFM_QWEN4_BURST=1` before launch. With burst
collection enabled and prefill bounded, turning grouping on raised median
aggregate output at 4K from 95.01 to 98.74, 102.73 to 111.21 and 105.55 to
117.75 tokens/s for two, four and eight clients respectively. These are
three-trial medians on the same M3 Ultra binary with 256 output tokens
per request, including prefill and queueing.

### Additional M3 Ultra experiments

Add either of these optional switches to the grouped configuration above.
Both default to off.

- `AFM_QWEN4_SUBMIT_EACH=1` submits each completed layer during grouped
  decode. This lets Metal start while Swift builds the next layer.
- `AFM_QWEN4_BATCH_POSITIONS=1` reuses rotary position calculations
  within a single grouped step when position sharing is available. Each
  request supplies its own absolute offset. Keys, values, recurrent state
  and expert choices remain private to each request.

With both switches and burst collection enabled, the eight-client 4K
median rose from 117.52 to 118.43 aggregate output tokens/s in three
trials per setting. The difference is small. Position sharing alone
showed no consistent speed benefit.

To reduce queued prefill memory, also set `AFM_QWEN4_COMPACT_PREFILL=1`
with `AFM_QWEN4_BOUND_PREFILL=1`. This submits two layers at a time and
waits for the oldest of four groups. In the same eight-client test, adding
this option reduced sampled peak process footprint from 39.63 to 35.57
GiB. Effective prefill fell from 2,922 to 2,886 tokens/s. Leave it off
when prefill speed matters most.

### Experimental burst scheduling and memory limits

These switches default to off. Set them on a dedicated development server
before launch. Measure each separately against your workload.

- `AFM_QWEN4_FAIR_BURST=1` rotates between cold text requests after each
  cache-only prompt chunk. Once a request starts streaming, its decode
  can advance before the next prompt chunk. Earlier requests can wait
  longer for their first token. Use the grouped configuration above with
  `AFM_QWEN4_BURST=1` and `AFM_QWEN4_INTERLEAVED_DECODE=1`. The scheduler
  requires 2–8 requests and separate caches. The ordinary scheduler
  handles prefix caching, speculative sessions, media, masked prompts,
  continuous admission and batches with active decodes.
- `AFM_QWEN4_TIGHT_PREFILL=1` with `AFM_QWEN4_BOUND_PREFILL=1` submits
  one layer at a time and waits after four layers. It takes precedence
  over compact mode. It can reduce peak footprint at a cost to prefill
  throughput. Prompt chunk lengths and model precision stay unchanged.

In a 512 GiB M3 Ultra sweep, the grouped configuration above also used
`AFM_QWEN4_SUBMIT_EACH=1`, `AFM_QWEN4_BATCH_POSITIONS=1` and
`AFM_QWEN4_BURST=1`. Adding fair scheduling reduced the longest gap
between nonempty streaming events across all 12 concurrent cases.
With eight clients at 128K the gap fell from 322 s to 0.49 s, while
median time to first text rose from 210 s to 366 s. The last client
received text after 367 s instead of 371 s. Use this mode for a batch
that can wait for its first tokens. Avoid it when early responses matter.

The sweep generated 256 tokens per request with three rounds at 4K
and one each at 16K, 64K and 128K. All 90 outputs, including the
single-client controls, matched the previous build. Separately, at 4K
with four clients, adding tight prefill reduced sampled peak process
footprint from 38.94 to 32.62 GiB. Effective prefill fell from 2,980 to
2,813 tokens/s, measured through the last client's first visible text.

### Unbounded prefill

Setting `AFM_QWEN4_BOUND_PREFILL=0` with burst collection enabled let the
eight-client 4K batch reach 119.34 tokens/s. It also raised peak measured
server footprint at 128K and eight clients from 70.0 to 76.1 GiB. Earlier
clients can wait a long time between their first and second tokens while
later prompts run. For example, at 4K and four clients the median stream
rate was 72.33 tokens/s with standard scheduling and 46.01 with unbounded
burst collection. These results apply to the tested request pattern and
checkpoint. They do not establish speedups for MTP, vision or other quants.

### Starting earlier or releasing unused prompt buffers

Both switches below are off by default. They apply only inside
`AFM_QWEN4_FAIR_BURST=1` with the prerequisites above. They do not
change the CLI, weights, prompt widths or sampling. Set them before launch.

* `AFM_QWEN4_TRIM_AFTER_BURST=1` releases unused MLX allocations once
  after a cold burst has finished prefill and still has active streams.
  This clears the process-wide MLX allocator cache. Live request state
  stays allocated. Use a dedicated process. Keep the bounded prefill
  and full rotation settings when steady streaming matters.
* `AFM_QWEN4_EARLY_BURST=1` starts a smaller group first. In a pair,
  one request leads. With three to eight requests, the first group
  contains half the clients rounded down plus one. An open spot admits
  the next queued request. The scheduler advances active streams at
  least once every four prompt turns and before each final chunk.
  Prompt sizes must be within one step of each other, greater than one
  step, with a common step of 128 through 1,024 tokens. Other bursts keep
  the full rotation. A turn limit gives no wall-clock latency guarantee.

The M3 Ultra test used the community 4-bit weights and the grouped
configuration with burst collection, per-layer submission and batch
positions. Each client generated 256 tokens. The following settings
extend that configuration.

```sh
export AFM_QWEN4_BURST=1 AFM_QWEN4_FAIR_BURST=1
export AFM_QWEN4_SUBMIT_EACH=1 AFM_QWEN4_BATCH_POSITIONS=1
export AFM_QWEN4_BOUND_PREFILL=1 AFM_QWEN4_TRIM_AFTER_BURST=1
unset AFM_QWEN4_EARLY_BURST
```

At four clients and 4K, trimming reduced the median process footprint
during concurrent decode from 38.40 to 30.49 GiB. Sampling began
100 ms after all clients saw text and ended at the first completion.
Peak footprint stayed close to 39 GiB. This setting does not reduce
the memory required to load the model or start the burst.

To reproduce the separate latency experiment, keep trimming enabled,
set `AFM_QWEN4_EARLY_BURST=1` and set `AFM_QWEN4_BOUND_PREFILL=0`.
The second change allows more work in flight and can raise peak memory.
At eight clients and 4K, median first text fell from 10.16 to 6.76 s
and peak footprint rose from 39.84 to 41.81 GiB. At 128K the median
fell from 365.71 to 227.15 s. The last client still waited about 367 s.
Median stream speed after first text fell from 28.20 to 1.76 tokens/s
at that length because early streams shared time with prompt processing.
Two clients at 128K also lost about 2.7% in effective prefill. Prefer
the full rotation for long interactive streams. All 90 timed responses
per configuration matched the full-rotation control across 4K, 16K,
64K and 128K at one, two, four and eight clients.

### Reading routed rows directly and reserving less cache space

Set either option before launch. Both default to off.

- `AFM_QWEN4_ROUTE_TILE=16` uses 16-row Metal tiles in the 4-bit
  community model's expert projections. Gate and up read each token
  through the sorted route indices, avoiding an eightfold copy of the
  input. Down reuses the tile plan. The path requires BF16 activations,
  affine groups of 64, 256 experts, eight routes per token and a single
  prompt chunk with 128–8,192 rows. It works with either route sort.
  Setting `AFM_QWEN4_PREFILL_REDUCE=0` also bypasses this path.
- `AFM_QWEN4_RESERVE_OUTPUT=1` lets the scheduler pass the requested
  output limit to the initial reservation for fresh, rotated text
  prompts when `AFM_QWEN4_PLAN_CACHE=1` is active. Requests for 1–1,024
  output tokens reserve that many extra positions before rounding.
  Missing or out-of-range limits retain the 1,024-position allowance.
  The cache can still grow as needed.

### Counting expert routes during prefill

`AFM_QWEN4_COUNT_ROUTES=1` enables an experimental stable ordering for
the 256-expert 4-bit path. Each group of 256 routes computes local ranks.
An exclusive prefix sum of per-expert counts supplies global offsets.
The existing sort handles fewer than 1,024 routes or a partial group.
Single-token decode keeps its existing path.

On the 512 GiB M3 Ultra, changing only this flag in the same executable
raised median effective prefill by 0.16% across 16 context and client
combinations. All 90 completions matched by hash. In ten repeated 4K
bursts per setting with eight clients, median aggregate throughput went
from 119.84 to 120.02 tokens/s, while median time to first text increased
from 9.94 to 10.08 seconds. The change remains off by default because
the throughput difference was small and latency varied.

### Fusing QSA scores during prompt processing

Set `AFM_QWEN4_FUSED_SCORES=1` before launching the server to test the
four-head QSA score kernel. The default is off. For an ordinary GPU
prefill with one row of at least 128 tokens, it keeps the FP32 matrix
multiplication, then combines the positive scores across the four heads
and subtracts the existing tie-break bias in one Metal dispatch. It
leaves the block budget, selection and attention calculation unchanged.
One-token decode and verification use the original path.

The 512 GiB M3 Ultra ran the community 4-bit checkpoint with the bounded
full rotation and trimming settings above. Only the score option changed
between runs of the same executable. Each request generated 256 tokens
with zero cache hits. Time to first visible text is measured from the
common burst start.

| Prompt | Clients | Median first text off / on, s | Effective prefill off / on, tokens/s | Peak footprint off / on, GiB |
| --- | ---: | ---: | ---: | ---: |
| 4K | 8 | 9.97 / 9.98 | 2,974.90 / 2,973.91 | 39.83 / 39.82 |
| 128K | 1 | 46.57 / 45.57 | 2,814.40 / 2,875.97 | 47.95 / 47.94 |
| 128K | 8 | 365.63 / 358.28 | 2,854.75 / 2,913.32 | 75.84 / 75.61 |

All 90 timed responses matched the control by hash across 4K, 16K,
64K and 128K with one, two, four and eight clients. The 4K cells used
three bursts each and the longer cells used one. Peak footprint rose in
seven of 16 cells. Use the separate buffer pool option below to reduce
unused buffers. The score kernel alone gave no consistent memory savings.

### Limiting unused buffers and testing packed expert reads

Both options below are off by default. Set either or both before launching
a dedicated AFM server. Restart the process after changing them.

* `AFM_MLX_BUFFER_POOL_MB=4096` lowers the process-wide limit on unused
  MLX buffers to 4 GiB. The value is in MiB. AFM ignores non-positive,
  invalid or above-default values. An explicit SDK `cacheLimitBytes`
  takes precedence. This does not limit live weights, KV state or overall
  process memory. Other models in the process share the limit.
* `AFM_QWEN4_PACKED_PREFILL=1` reads two 32-bit words per lane in the
  Metal JIT expert tile loader. It preserves the FP32 affine calculation,
  BF16 conversion and reduction order. The existing tile selection limits
  this path to aligned 4-bit, group-64 projections with 256 experts and
  2,048 by 512 or 512 by 2,048 geometry. Disabling expert tiles disables
  this option too.

These are measurements from the same M3 Ultra binary using the bounded
full rotation and trimming settings above. Each of eight clients generated
256 tokens from a separate 4K prompt. Values are medians of three bursts.
Effective prefill includes the wait for the last client to receive text.
Peak memory is sampled process footprint.

| Options | Effective prefill, tokens/s | Total output, tokens/s including prefill | Median first text, s | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| Neither | 2,973.64 | 119.57 | 9.58 | 39.83 |
| 4 GiB pool | 2,962.36 | 119.17 | 9.99 | 38.95 |
| Packed reads | 2,992.55 | 120.07 | 10.29 | 39.96 |
| Both | 2,967.25 | 119.47 | 10.35 | 38.97 |

Across 4K, 16K, 64K and 128K with one, two, four and eight clients,
the pool alone lowered measured peaks by 0.87 to 2.68 GiB and reduced
median effective prefill by 0.25% across the 16 paired comparisons.
Packed reads alone improved median effective prefill by 0.18%. Most
differences were small and the longer prompts had one burst per setting.
Each configuration matched all 90 control output hashes. These results
do not establish a general latency improvement.

A separate single-client check ran each setting in forward and reverse
order with 14 timed 4K prompts per setting. The 4 GiB pool alone lowered
median sampled peak footprint from 39.04 to 36.88 GiB. Median stream
rate was 168.32 tokens/s with neither option, 168.97 with the pool only
and 167.83 with both. With both options, effective prefill fell from
2,899.61 to 2,892.76 tokens/s. Leave both unset for the previous behavior.

## Bounding queued work and sharing vocabulary weight reads

The preceding M3 Ultra experiment added two independent opt-ins to the settings
in the next two sections. Both are disabled by default. Set these before
launching the dedicated server and restart to change them.

```sh
export AFM_QWEN4_BOUND_PREFILL=1 AFM_QWEN4_SHARE_HEAD=1
unset AFM_QWEN4_BURST
```

* The prefill option retains a small dependency every eight layers of the
  existing asynchronous prefill path. At the next boundary it waits on that
  dependency to limit the number of queued operations. It keeps the existing
  prompt chunk size. On the 4-bit 35B model, changing chunk sizes changed
  greedy responses. Leave the step size at its normal value.
* The head option requires interleaved independent decode. On the tested
  248,320 by 2,048 affine 4-bit vocabulary projection it shares packed
  weight reads across two to eight bfloat16 rows, preserving the individual
  vector reduction order. Other shapes use the original projections.
  The M3 test compares every logit with separate projections at each width.

The above settings preserve ordinary admission. On the M3 at 4K and four
clients, median streaming after first text rose from 60.1 to 64.0 tokens/s
and peak process footprint fell from 40.8 to 38.8 GiB over three trials.
At 128K and eight clients, one sweep peaked at 66.8 GiB versus 73.8 GiB
previously. At short lengths the prefill limit can reduce prompt throughput.

For workloads prioritizing the last waiting client's first text, separately
test `AFM_QWEN4_BURST=1`. This existing switch lets the idle scheduler
collect more requests within its bounded admission window. At 4K and four
clients this reduced the last wait from 9.0 to 5.6 seconds on the same
candidate. Median stream rate fell to 40.4 tokens/s because early clients
waited for more prompt processing. The effect can be larger at long context.
Leave burst collection off for interactive streaming.

## Concurrent decode and cache allocation on M3 Ultra

The second December 27 sweep used the same 4-bit checkpoint and the four
prefill and selection switches below. It added the following three optional
SDK switches. Each defaults to off. Restart the server to change settings.

| Variable | Behavior with value `1` |
| --- | --- |
| `AFM_QWEN4_INTERLEAVED_DECODE` | For two to eight eligible ordinary text requests, submit two layers at a time across rows. Keep the vocabulary projection, sparse selection and mutable cache separate for every request. Check row ownership before updating any layer. |
| `AFM_QWEN4_LEAN_EXPERTS` | Skip the extra concatenated gate/up weight cache. The model still uses its quantized expert weights. A short warmup can otherwise materialize an additional 11.25 GiB on the tested checkpoint. |
| `AFM_QWEN4_PLAN_CACHE` | For eligible fresh prompts of 2,048 to 262,144 tokens, allocate for the prompt plus 1,024 continuation tokens. Round compressed banks in block units. Bound later growth instead of doubling large banks. Visible lengths and selection budgets stay unchanged. |

The independent-row path bypasses dense merging of equal-length requests.
This matters when a server admits only three of four simultaneous prompts
before decode. Changing which rows use dense matrix multiplication can
change greedy answers. Compare with serial generation on identical prompts.
The new path does not handle MTP sessions or the vision wrapper. Keep the
experimental mixed-position grouping and initial burst switches unset.

The scheduler now skips retaining prompt snapshots when there is no prefix
cache save key. This applies automatically to requests with caching disabled.
The live decode cache is still updated. Replaying a saved prefix with caching
enabled is a separate validation case.

To reproduce the concurrent sweep, set these variables **in addition** to
the four flags in the next section. `MLX_BFS_MAX_WIDTH` controls scheduling
in the process-wide MLX runtime. Use a dedicated server process.

```sh
export AFM_QWEN4_INTERLEAVED_DECODE=1 AFM_QWEN4_LEAN_EXPERTS=1
export AFM_QWEN4_PLAN_CACHE=1 MLX_BFS_MAX_WIDTH=128
```

On this workload the sampled peak process footprint at 128K and eight
clients dropped from 112.4 GiB to 73.8 GiB. At 4K, the three-run medians
for two, four and eight clients reached 95.0, 96.0 and 101.5 aggregate
output tokens/s including prompt processing. The concurrent 4K cases
still trail oMLX. Measure the full cohort, the per-request stream and
the first visible text separately.

## Experimental exact Qwen4 path on M3 Ultra

Use these process settings together to reproduce the December 27 test on
`mlx-community/Qwen4-35B-A3B-4bit` at revision
`8f55c0174eea7d6ee46ccaefdc1b59b219800209`. Use an AFM binary built with
this SDK checkout. The published AFM 0.9.23 binary is the control.
Leave the variables unset for the normal path. Restart the process between
runs because several settings are read once.

```sh
AFM_QWEN4_DIRECT_PREFILL=1 AFM_QWEN4_PIPELINE=1 \
AFM_QWEN4_PREFILL_HEAD_TILE=1 \
AFM_QWEN4_WIDE_SELECTION=1 /path/to/afm mlx -m /Volumes/models/Qwen4-35B-A3B-4bit \
  --hostname 127.0.0.1 --port 9999 --no-think --disable-prefix-caching --concurrent 4
```

Prefix caching is disabled for the cold-prompt comparison only.
Recheck warm prefix hits separately. Use the concurrent matrix in
`maclocal-api/Scripts/benchmarks/QWEN4_PLAIN.md` and compare deterministic
responses with an unmodified server on identical prompts and client counts.

| Variable | What changes when enabled |
| --- | --- |
| `AFM_QWEN4_DIRECT_PREFILL` | For supported BF16 gathers with at least 8,192 keys, eight query heads per KV head and compression ratio four, load selected K/V pairs directly into SIMD registers. Keep causal boundaries, tile order and partial tails. |
| `AFM_QWEN4_PIPELINE` | Overlap cache-only text chunks in model preparation. The penultimate recurrent layer bounds submissions and the last cache-only chunk synchronizes before the remainder. |
| `AFM_QWEN4_PREFILL_HEAD_TILE` | For a compatible 4-bit affine head and at least 128 remaining rows, project only the final 32 to 63 rows. Keeping a complete tile avoids a switch to the single-row reduction. Only the final logits are returned. |
| `AFM_QWEN4_WIDE_SELECTION` | Allow the compact single-row Metal selector to handle up to 16,384 score entries. Larger rows keep the general selection path. |

The selector still runs at every retrieval step. No step reuses a stale
selection. The experiment preserves the attention budget and request-owned
cache state. It does not change the CLI, the model weights or any profile.

### Separate scheduling experiment

Leave `AFM_QWEN4_BURST` unset for the comparison above. Set it to `1`
only to investigate time until the **last** request receives first text.
For a partially filled initial batch of ordinary Qwen4 text requests, the
scheduler collects arrivals until full, after a quiet window or after four
windows. Active cohorts keep their existing admission rules.

At 128K and four clients on the M3 Ultra, this reduced the time until all
four clients saw text from about 190 to 185 seconds. Median streaming
throughput fell from 24.9 to 3.7 tokens/s because early clients waited
through later prefills. The two settings both produced 5.32 aggregate
output tokens/s including prefill. Do not enable this setting for interactive
traffic on the strength of the first-token metric alone.

## December 21, 2026 M3 Ultra retest with AFMKit `3991962`

For the MLX Community 4-bit model, ordinary decode exceeded the 10%
target against both reference servers at both output lengths. This
applies to the 4,448–4,449-token workload. Prefill and total request
time are separate measurements.

| Generated tokens | Engine | Samples | Decode tok/s | Client tok/s | Prefill tok/s | First text (s) | Total (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | AFM | 9 | 171.55 | 169.91 | 2,931 | 1.536 | 3.033 |
| 256 | oMLX 0.8.7 | 12 | 150.75 | 150.20 | 2,803 | 1.595 | 3.292 |
| 256 | MLX-Serve 26.12.6 | 12 | 144.00 | 143.32 | 2,860 | 1.557 | 3.334 |
| 1,024 | AFM | 9 | 170.26 | 169.82 | 2,871 | 1.567 | 7.600 |
| 1,024 | oMLX 0.8.7 | 12 | 151.42 | 151.28 | 2,799 | 1.597 | 8.359 |
| 1,024 | MLX-Serve 26.12.6 | 12 | 143.96 | 143.74 | 2,858 | 1.558 | 8.675 |

AFM's decode leads over oMLX were 13.80% and 12.45%. The corresponding
leads over MLX-Serve were 19.13% and 18.27%. Client rates measured from
first visible text to stream completion also cleared 10%. AFM prefill
was 0.48% to 4.57% faster than the two references. At 1,024 output
tokens MLX-Serve showed text about 10 ms earlier.

Each launch used the same model snapshot, stream settings and tutorial
prompts as the earlier tests. Run one short warm-up, then a full-size
warm-up with a different first word. Use the three timed requests per
launch and pool their individual measurements for each median. Use
256 tokens for the short warm-up in the 256-output test and 128 in
the 1,024-output test. All timed requests started with zero cached
tokens. We appended one launch of each reference engine to the three
used for `696b12c`. In the last round AFM ran between the two references
and reached 171.20 and 169.86 tokens/s. Its 18 timed text hashes matched
the corresponding AFM v0.9.21 answers. Reference engines produced
different answers. These are throughput tests with capped generations.

At 48 and 1,698 input tokens with 256 generated tokens, the leads
over oMLX were 9.00% and 8.36%. Both workloads stay within the dense
attention budget. At 8,848 input tokens, AFM reached 169.82 tokens/s,
16.00% ahead of oMLX and 17.74% ahead of MLX-Serve. These additional
lengths used three AFM requests and six per reference.

Giving the four 256-output workloads equal weight, the geometric mean
of AFM's decode speed ratios was 11.74% above oMLX and 17.63% above
MLX-Serve. The client-observed leads were 10.80% and 16.78%. This is
a descriptive average across these four prompt lengths.

The shared lookup and recurrent optimizations also sped up ordinary
decode with the two oQ checkpoints. At the same input length and 256
generated tokens, oQ4e reached 127.10 tokens/s versus 125.75 and 120.41.
oQ6e reached 106.61 versus 116.42 and 113.61. Each comparison uses
three fresh requests per engine, with oMLX first and MLX-Serve second
in the reference figures. MTP was disabled for these comparisons.

The following controls each used the binary introducing that change,
with one setting disabled and three 256-output requests. Small timing
differences can vary by launch.

| AFMKit | Change | Median with change | Control | Control tok/s |
| --- | --- | ---: | --- | ---: |
| `c36a8a3` | Combine the recurrent output gate, normalization and projection | 165.345 | `AFM_QWEN4_GDN_OUTPUT=0` | 163.90 |
| `d0c0167` | Pick the greedy token from 485 tiles of 512 scores | 166.405 | `AFM_QWEN4_TILED_ARGMAX=0` | 165.76 |
| `63dc812` | Share position values across sparse layers during decode | 167.095 | `AFM_QWEN4_DECODE_QSA_POSITIONS=0` | 165.98 |
| `3991962` | Normalize and rotate an index query in one SIMD group | 172.060 | `AFM_QWEN4_QSA_QUERY=0` | 167.38 |

The enabled medians in this table use the first two launches per build.
The [MLX-Serve position cache](https://github.com/ddalcu/mlx-serve/blob/a00efdb9d1a65c1dbfd7ba9433ed2ab041bad42c/src/plugins/qwen4_exp/qsa/indexer.zig#L236)
reuses pooled key angles. AFM's existing shared verification tables now
also cover ordinary single-token text decode on M3 Ultra. Query and
pooled key positions keep separate offsets. Explicit image coordinates
and imported key histories retain their position checks. For the
four 128-wide BF16 query heads, each lane normalizes four consecutive
values. The first 64 positions in each head exchange rotary pairs
eight lanes apart. This preserves the separate BF16 rounding steps.

The release-mode executable pairs maclocal-api `ffef0d9` with AFMKit
`3991962`. Its SHA-256 is
`3924ab21aab883432c4a899c6e2bbc80af755430526fb63f679bd2ffa4fbe5e9`.
The focused suite passed 119 tests and skipped 11. Separate runs passed
11 CPU lookup tests and five tests with each oQ checkpoint. The skipped
cases included six opt-in CPU tests exercised separately, three Qwen
Next fixture checks and two timing diagnostics.

## Earlier split attention comparison

The M3 Ultra runs paired maclocal-api `ffef0d9` with AFMKit `bb98131`
for the split attention kernel and `6582420` for the earlier
cache and decode measurements below.

**Four sparse reads per step.** The split kernel now loads four key and
value fragments before processing their scores. It keeps the original
32 softmax chains per head and the order of all FP32 updates. Separate
key and value strides also work with interleaved heads. The eight-read
schedule used by [MLX-Serve](https://github.com/ddalcu/mlx-serve/blob/a00efdb9d1a65c1dbfd7ba9433ed2ab041bad42c/src/kernels/attention/qsa_decode_parts.metal#L54)
ran slower in the AFM trials.

With the same MLX Community 4-bit snapshot, each server received a
short warm-up and a matched warm-up, then three fresh 4,448–4,449-token
prompts. The medians below pool two launches per engine, with the
order of the reference servers reversed on the repeat. All measured
requests reported zero cached tokens. These are ordinary decode
tokens/s with greedy text generation and thinking off.

| Generated tokens | AFM | oMLX 0.8.7 | MLX-Serve 26.12.6 | AFM lead vs oMLX | AFM lead vs MLX-Serve |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 159.27 | 152.41 | 144.80 | 4.50% | 9.99% |
| 1,024 | 157.02 | 151.76 | 143.74 | 3.47% | 9.24% |

At 256 generated tokens AFM reached 2,917 prefill tokens/s, with
1.543 s to first visible text and 3.152 s total. Client decode was
158.05 tokens/s. The 10% goal against both engines remains open.
All twelve 4K answers matched the previous AFM build. The engines
generated different answers. The new AFM executable had SHA-256
`e8afd29aa058e0972a1914a71c731dec2734a18c2afd2a212265933a7c0ba5b6`.

### Follow-up with AFMKit `696b12c`

On the same machine, the next release-mode build reached 164.06
tokens/s with 256 generated tokens and 162.90 with 1,024. Each AFM
median covers six uncached responses from two launches. Each reference
median includes the six earlier requests and three new requests from
one more launch. We kept the same prompt lengths, weights and settings.

| Generated tokens | AFM | oMLX 0.8.7 | MLX-Serve 26.12.6 | AFM lead vs oMLX | AFM lead vs MLX-Serve |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 164.06 | 152.15 | 144.20 | 7.83% | 13.78% |
| 1,024 | 162.90 | 151.69 | 143.89 | 7.39% | 13.21% |

**4-bit hyper-connections.** Both [oMLX](https://github.com/jundot/omlx/blob/70b48f6a02321430db2276d0fd7d0454724db2a0/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py#L985)
and [MLX-Serve](https://github.com/ddalcu/mlx-serve/blob/a00efdb9d1a65c1dbfd7ba9433ed2ab041bad42c/src/sdk/blocks/hc/hc_decode2.zig#L1)
can combine a pending residual update, normalization and part of the
projection in one GPU dispatch. AFM now computes all four streams in
each group on M3 Ultra. This preserves the order of the original FP32
sums, the BF16 gates and the separate eager and traced mean constants.
The 256-token median with `AFM_QWEN4_PENDING_BANKS=0` was 158.54 in a
three-request control with the same executable.

**Mixed precision.** [oMLX can join the embedding shards](https://github.com/jundot/omlx/blob/70b48f6a02321430db2276d0fd7d0454724db2a0/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L5285)
to avoid a host wait during decode. AFMKit `3c1b4db` keeps the original
128 buffers for each tensor family. Each hash head can reach at most
nine consecutive shards, so the GPU can select a row without a host
read or a temporary copy of the full table. The ordinary decode medians
for oQ4e and oQ6e were 124.21 and 104.06 tokens/s. The three-request
controls with `AFM_QWEN4_SHARDED_LOOKUP=0` reached 106.45 and 92.62.
MTP was off. Both remain below the earlier oMLX ordinary decode rates
of 125.75 and 116.42 tokens/s.

All 33 timed responses matched AFMKit `bb98131` on the corresponding
weights and prompt. This includes the shorter and longer prompts and
both oQ checkpoints. The new build passed 111 focused tests with ten
skips. Separate runs passed 11 CPU lookup tests and five tests with
each oQ checkpoint. The executable SHA-256 was
`4da10d3e861c607cc71fbb7eeed112ab8cd6606683c65f8d102878fa5df697c9`.

### Earlier cache and decode measurements with AFMKit 6582420

**Reusing a shared prompt.** With prefix caching enabled, the 40-layer,
2,048-wide Qwen4 MoE text model can now save one additional recurrent
state on a serial cache miss. It uses the last complete 1,024-token chunk
before the near-end snapshot. This preserves the original prefill splits.
Changing more than the last 31 tokens can now reuse work when the new
prompt shares that chunk. The entry uses memory and counts against the
existing cache limit. Set `AFM_QWEN4_REPLAY_CHUNK=0` to disable it.
The optimization requires serial prefill overlap and does not change
vision or batch scheduling.

On the 512 GB M3 Ultra, we primed each server with a common opening
and then changed the leading word of the final Swift tutorial request.
For 4,452–4,453 input tokens and 256 generated tokens, AFM reused 4,096
tokens and returned first text in 244 ms. Median total times across
two launches and six follow-ups per engine were 1.890 s for AFM,
2.154 s for oMLX 0.8.7 and 3.324 s for MLX-Serve 26.12.6 without MTP
or PLD. The same AFM build took 3.163 s with the extra entry disabled.
The six answers matched full recomputation. oMLX reused more tokens
and finished sooner on the shorter and longer shared prompts.

**Fresh prompts.** The same 4-bit snapshot with the uncached tutorial
requests below reached 2,937 prefill and 155.93 decode tokens/s at
4,448–4,449 tokens. The packaged AFM v0.9.21 control reached 2,740 and
148.69 respectively. AFM now uses eight lanes per packed gated-delta
row on M3 Ultra and selects larger command buffers during Qwen4 prompt
normalization. Set `AFM_QWEN4_PREFILL_BUFFERS=0` for the previous buffer
limits. The historical explicit `1` still enables broader shape detection.

The earlier split kernel paired sparse addresses without changing
softmax order. The 4-bit embedding path reads eight head tables per
dispatch in their original layout. Set `AFM_QWEN4_HEAD_LOOKUP=0` to use
individual lookups. Dedicated 8-bit affine projections also cover the
mixed-precision oQ4e and oQ6e checkpoints. Their ordinary decode rates
rose from 40.59 to 104.96 and from 39.05 to 92.17 tokens/s respectively,
with identical output on the three measured requests per checkpoint.
The opt-in MTP throughput profile changed all six longer responses.

## Hyper-connection benchmark

The test used a 512 GB M3 Ultra and `mlx-community/Qwen4-35B-A3B-4bit`.
One process served one request at a time. Each engine received a short
warm-up and three requests with different first words, 4,448–4,449 prompt
tokens, and 256 generated tokens. Rates below are medians of each server's
reported prefill and decode rates. Server timing boundaries can differ.
AFM ran in release mode with thinking off and without speculative decoding.
The vision comparison loaded the vision tower and sent the same text requests.
It does not measure image encoding.

| Server | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: |
| AFM control with new projections disabled | 2,526.54 | 62.29 |
| AFM optimized | 2,512.86 | 97.62 |
| AFM optimized repeat | 2,522.95 | 97.95 |
| AFM optimized with `--vlm` | 2,532.66 | 97.56 |
| mlx-serve 26.12.2 (earlier run) | 2,835.70 | 127.10 |
| oMLX 0.8.5 (earlier run) | 2,815.14 | 148.35 |

Client streaming medians were 62.05 and 97.25 tokens/s for the control and
optimized AFM. Across the warm-up, three long requests and four short
prompts, the visible output hashes matched the control for both text runs
and the vision-enabled run. The image probe correctly identified a blue
circle on the left and a red square on the right. The selected Swift suite
passed 44 tests, including a direct comparison of the mixed outputs and
injection gates against native MLX. These checks do not establish general
model accuracy or speculative decoding parity.

## Source comparison

- [oMLX 0.8.5](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py#L1308)
  can combine residual update, normalization and the down projection in one
  launch, then perform the up projection and stream mix in another. Its
  [decoder](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L4940)
  submits the first six layers individually and then every third layer.
  Its attention prologue can group Q, K, V and index projections.
- [mlx-serve 26.12.2](https://github.com/ddalcu/mlx-serve/blob/c05df81c58d671a718e067b63ebba7e2d2f86f6d/src/sdk/blocks/hc/hc_decode2.zig)
  splits the down projection by stream. Its second kernel combines the
  partial sums before applying the activation and mixing streams. Its
  [serial decode](https://github.com/ddalcu/mlx-serve/blob/c05df81c58d671a718e067b63ebba7e2d2f86f6d/src/plugins/qwen4_exp/forward.zig#L2194)
  defaults to no intermediate layer submissions.
- These are available source paths. The benchmark did not trace which
  specializations the competitor binaries selected. Copying either submission
  schedule into the first AFM kernel experiment changed decode by less than
  1.1 tokens/s. Combining the down and injection work had a much larger effect.

## AFM implementation

The community conversion stores 256 low-rank rows and four injection rows
together. AFM's loader exposes separate slices. One Metal kernel now reads
both slices, applies SiLU to the low-rank output and computes the four
injection gates. The next kernel combines the up projection, sigmoid and
stream mean. Normalization retains its existing path. Both kernels use
the existing BF16 sigmoid table. The four-value input sums round in BF16
before FP32 accumulation. Promoting those operands early changed the
generated text on all four benchmark requests.

The fast path requires a single BF16 token, four 2,048-wide streams,
rank 256 and affine 4-bit weights with groups of 64. It returns to the
existing graph for other layouts and explicit verification policies.
Set `AFM_QWEN4_HC_DECODE=0` before launching AFM to reproduce the control.
No new CLI options or weight conversion are needed.

An isolated test measured 62.30 tokens/s for the control, 85.81 when only
using the fused injection result and 97.65 with both kernels. Independently
packing the GDN, attention and shared-expert input projections reduced
throughput to 94.92 with both kernels, so this change was dropped.

## Sparse attention and shared expert follow-up

The control keeps the hyper-connection optimizations above and disables
only the three changes below. Measurements use the same settings as above,
with 150, 400 or 800 repetitions in the request generator. No prompt tokens
were cached. Each rate is the server median of three 256-token completions.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,471.27 | 108.82 |
| 1,698–1,699 | Optimized | 2,510.71 | 110.93 |
| 4,448–4,449 | Control | 2,520.91 | 97.70 |
| 4,448–4,449 | Optimized | 2,525.60 | 102.66 |
| 4,448–4,449 | Optimized repeat | 2,513.26 | 102.55 |
| 4,448–4,449 | Optimized with `--vlm` | 2,531.74 | 102.53 |
| 8,848–8,849 | Control | 2,416.05 | 97.04 |
| 8,848–8,849 | Optimized | 2,448.52 | 100.40 |

At 4,448–4,449 input tokens, client streaming decode rose from 97.33 to
102.27 tokens/s. Visible text hashes matched each corresponding control
at all three lengths, including the additional JSON, Swift, arithmetic and
translation requests. The image probe identified both objects in order.
All 55 selected tests passed, including comparisons for partial blocks,
capacity-strided KV storage, tied scores and the shared expert gate.

- The shared expert gate uses a dedicated single-SIMD affine 4-bit kernel
  for a 2,048-wide BF16 token with group size 64.
- Once more than 512 complete four-token blocks exist, the 16-query-head,
  two-KV-head path can dispatch the 32 softmax chains per head separately.
  A second kernel merges FP32 partials in the original reduction order.
- Short singleton selection scans four eight-bit digits, keeping the same
  score bias and tie order. Beyond 2,048 visible blocks the wide selector
  remains active. This is separate from the optional fused scoring kernel.

To reproduce this control, prefix the server invocation with
`AFM_QWEN4_BYTE_RADIX=0 AFM_QWEN4_SPLIT_QSA=0 AFM_QWEN4_SHARED_GATE=0`.
To reproduce the shorter or longer trials, change the 400 in the prompt
generator to 150 or 800. Keep the default prefill step for parity.
In an earlier screen, `--prefill-step-size 4096` increased prefill from
2,533 to 2,742 tokens/s but changed all three long completions. The
default and explicit CLI override behavior remain unchanged.

## Overlapping prefill with graph construction

AFM submits the intermediate stream or its pending residual components
after every four layers, allowing Metal to begin work while Swift builds
the next group. The default applies to single-request BF16 prefill with
40 layers, an 8,192-wide stream and at least 128 tokens in the current
chunk. Decode, compiled traces and MTP verification retain their previous
schedules. The CLI prefill step and prompt boundaries are unchanged.

For the control, start the same binary with
`AFM_QWEN4_PREFILL_ASYNC_LADDER=0`. Leave the earlier optimizations on.
The measurements below use the same M3 Ultra and request generator.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,506.02 | 111.01 |
| 1,698–1,699 | Overlap | 2,546.58 | 111.15 |
| 4,448–4,449 | Control | 2,520.90 | 102.54 |
| 4,448–4,449 | Overlap | 2,603.00 | 102.86 |
| 4,448–4,449 | Overlap repeat | 2,600.32 | 102.95 |
| 4,448–4,449 | Overlap with `--vlm` | 2,605.34 | 102.49 |
| 8,848–8,849 | Control | 2,448.60 | 100.17 |
| 8,848–8,849 | Overlap | 2,511.31 | 100.63 |

The middle prompt gained 3.3% in prefill. Decode differences were under
0.5% at each length. All 56 selected tests passed. The visible output
hashes matched each paired control across the warm-up, all long requests
and four additional prompts. A separate image request identified a blue
circle on the left and a red square on the right. The vision row above
measures text requests with the tower loaded.

## Parallel hyper-connection decode

The 256 down-projection rows and four injection rows each span 8,192
inputs. The new kernel assigns a 512-thread group to each row. It stores
FP32 partials in threadgroup memory, then uses the first 32 threads to
accumulate them in the previous lane order. This preserves the different
16-value and eight-value dot products for down and injection.

On the same M3 Ultra, start the server with `AFM_QWEN4_PARALLEL_HC=0`
for the previous kernel. Leave prefill overlap and the other optimizations
enabled. The server rates below are medians of three uncached requests per
configuration after warm-up, without MTP.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,555.06 | 111.07 |
| 1,698–1,699 | Parallel | 2,568.14 | 129.88 |
| 4,448–4,449 | Control | 2,603.80 | 103.03 |
| 4,448–4,449 | Parallel | 2,601.13 | 118.47 |
| 4,448–4,449 | Parallel repeat | 2,605.08 | 118.53 |
| 4,448–4,449 | Parallel with `--vlm` | 2,603.39 | 118.35 |
| 8,848–8,849 | Control | 2,512.83 | 100.51 |
| 8,848–8,849 | Parallel | 2,511.70 | 115.81 |

At the middle length decode improved 15.0%. Client streaming medians
rose from 102.64 to 118.02 tokens/s. All 56 selected tests passed,
including equality checks for the mix and injection gates against the
previous kernel and native MLX. All sampled text hashes matched their
paired controls. The vision row uses text with the tower loaded. A
separate image request identified both colored shapes in order.

A separate experiment co-scheduled the shared expert with the eight
routed experts. The best variant reached 103.66 tokens/s against 103.00
with the previous projection kernel. This experiment was dropped.

## Compiled normalization and linear attention

The largest gain in this round came from matching the exact constants in
MLX's generated Metal. For 2,048-wide groups, the vendored MLX compiler
prints the reciprocal as `0.0004882812` in the traced graph. The eager path
uses `0.00048828125`. Using the eager reciprocal or contracting the multiply
and epsilon addition changed all four sampled completions in the compiled
path. The new kernel uses the printed value only for the compiled BF16
single-token MLP read with four streams and epsilon 1e-6. Recheck the
compiled normalization regression test when updating MLX.

The second change combines convolution, activation, Q/K normalization,
gates and the recurrent update on the 16-key-head, 32-value-head decode
path. The [mlx-serve recurrence](https://github.com/ddalcu/mlx-serve/blob/c05df81c58d671a718e067b63ebba7e2d2f86f6d/src/kernels/gdn/decode_k1.metal)
inspired the scheduling. AFM keeps its BF16 L2 normalization and FP32
state update. Each 16-row group prepares its own inputs, and one group
per channel writes the rolling convolution history.

The [mlx-serve sparse attention kernel](https://github.com/ddalcu/mlx-serve/blob/c05df81c58d671a718e067b63ebba7e2d2f86f6d/src/kernels/attention/qsa_decode_parts.metal)
loads blocks of K/V ahead of the softmax update. The
[oMLX up projection](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py#L213)
partitions the four streams across threads. Neither strategy produced
a consistent gain in the AFM experiments. Direct sigmoid evaluation
and a paired A/B projection were also dropped.

Use `AFM_QWEN4_COMPILED_HC_NORM=0 AFM_QWEN4_FUSED_RECURRENCE=0` before
the server command for the prior control. Each switch disables just the
named optimization. Rates are server medians for three uncached prompts
after warm-up with MTP and thinking disabled.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,567.16 | 129.85 |
| 1,698–1,699 | Both | 2,560.35 | 141.50 |
| 4,448–4,449 | Control | 2,602.27 | 118.55 |
| 4,448–4,449 | Recurrence only | 2,604.15 | 120.15 |
| 4,448–4,449 | Normalization only | 2,602.62 | 125.68 |
| 4,448–4,449 | Both | 2,609.21 | 127.48 |
| 4,448–4,449 | Both, repeat | 2,605.15 | 126.28 |
| 4,448–4,449 | Both with `--vlm` | 2,605.71 | 127.57 |
| 8,848–8,849 | Control | 2,513.32 | 115.84 |
| 8,848–8,849 | Both | 2,514.06 | 124.41 |

Client streaming decode rose from 118.09 to 127.00 tokens/s at the
middle length. All 58 selected tests passed, including comparison to
the traced mean over 32 inputs and exact output, convolution history
and recurrent state comparisons across four successive steps. All
paired text hashes matched in the sample. Vision timing used text with
the tower loaded. A separate image request identified both shapes in
the correct order. These tests do not establish MTP performance.

## Packed expert routing and expert-aligned prefill

For the BF16 top-eight path, one sort now provides both the expert IDs
and the inverse permutation. A vector gather copies the selected token
rows. After the down projection, a kernel reads those rows in the original
route order, multiplies by the scores and sums in BF16. This avoids two
32 MiB intermediate arrays per layer for a 1,024-token chunk. That figure
describes tensor sizes, not measured peak memory savings. The reduction
follows the scheduling idea in [mlx-serve's expert kernel](https://github.com/ddalcu/mlx-serve/blob/c05df81c58d671a718e067b63ebba7e2d2f86f6d/src/kernels/moe/verify_expert_reduce.metal).
AFM handles four columns per thread. The Swift dispatch requires batch
one, 32–8,192 rows and the matching community projections. Verification
and single-token decode skip this dispatch.

The vendored MLX Metal backend normally computes a full matrix tile for
each expert touching that tile. AFM starts a new sequence of 16-row
windows at each expert boundary. Each threadgroup owns window starts in
its original row interval. The last load stays within the input and only
the owned rows are written. This uses sorted IDs without padding or
changing the reduction over the input channels. The JIT specialization
applies to any matching sorted 256-expert affine 4-bit group-64 BF16
projection between 2,048 and 512 channels, in either direction, with
at least 1,024 routed rows divisible by 16. The NAX path is unchanged.

In a same-run screen at 4,448–4,449 tokens the control reached 2,607.98
prefill tokens/s, packed routing alone reached 2,643.58, and the combined
path reached 2,706.29. Increasing the tile height to 32 rows dropped
throughput to 2,300.79. Only the 16-row schedule was retained.

To reproduce the earlier control, prefix the server command below with
`AFM_QWEN4_PREFILL_REDUCE=0 AFM_QWEN4_EXPERT_TILES=0`. Either variable
can be used independently. For the shorter and longer workloads change
the repetition count in the client from 400 to 150 and 800 respectively.

The final release build produced these server medians on the M3 Ultra
after one warm-up and three uncached requests per configuration. Each
request generated 256 tokens at temperature zero with thinking and MTP
off. The vision row uses text with the vision tower loaded.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,551.54 | 141.82 |
| 1,698–1,699 | Optimized | 2,639.95 | 142.18 |
| 4,448–4,449 | Control | 2,604.75 | 127.46 |
| 4,448–4,449 | Optimized | 2,704.81 | 127.27 |
| 4,448–4,449 | Optimized, repeat | 2,705.60 | 127.30 |
| 4,448–4,449 | Optimized with `--vlm` | 2,709.97 | 127.80 |
| 8,848–8,849 | Control | 2,514.98 | 124.45 |
| 8,848–8,849 | Optimized | 2,608.06 | 124.19 |

All paired visible text hashes matched, including the repeat and the
vision-enabled requests. The separate image probe returned a blue circle
on the left and a red square on the right. The new Swift tests compare
the packed rows, inverse permutation and weighted result to MLX, and
check expert boundaries in both projection directions. Run them with
`swift test --filter Qwen4ExpQSADecodePolicyTests`.

## Single-token expert routing and sparse selection

The [oMLX router](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/qwen35_moe_router.py#L402)
spreads the unquantized expert projection across more of the GPU. AFM
uses one SIMD group for each of the 256 rows of the 2,048-wide BF16
matrix and keeps the original MLX lane arithmetic. The top-eight kernel
then packs each BF16 logit and its reverse expert index into an integer
key. A SIMD maximum picks the highest logit, breaking ties in favor of
the lower index. The kernel preserves BF16 probability rounding and
the original summation order.

For 513–4,096 visible four-token blocks and a 512-block budget, the
selector keeps up to four consecutive scores per thread. It applies
the index bias, finds the cutoff in four byte passes and packs the
counts above and at that cutoff into one prefix scan. This emits IDs
in cache order. Other sizes retain the previous selector.

To reproduce the control, set all three variables before launching AFM.
Each one can also disable its optimization independently.

```sh
export AFM_QWEN4_ROUTER_PROJECTION=0
export AFM_QWEN4_REGISTER_ROUTER=0
export AFM_QWEN4_COMPACT_QSA=0
```

Run the optimized build in a fresh shell without these overrides. Use
the client below with 150, 400 or 800 repetitions for the three lengths.
The table reports release server medians from three uncached 256-token
requests after a warm-up. Thinking and MTP were disabled. The vision
row measures text with the vision tower loaded.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,646.07 | 142.02 |
| 1,698–1,699 | Optimized | 2,640.79 | 144.56 |
| 4,448–4,449 | Control | 2,705.42 | 127.50 |
| 4,448–4,449 | Optimized | 2,709.23 | 131.41 |
| 4,448–4,449 | Optimized repeat | 2,711.64 | 131.10 |
| 4,448–4,449 | Optimized with `--vlm` | 2,700.26 | 131.11 |
| 8,848–8,849 | Control | 2,610.11 | 124.33 |
| 8,848–8,849 | Optimized | 2,604.62 | 130.41 |

The corresponding client streaming median for the middle length rose
from 127.01 to 130.90 tokens/s. All 63 selected Swift tests passed.
The new checks compare the projection with MLX Linear, expert IDs and
scores with the previous router, and selected blocks with the biased
radix reference at nine widths, including tied and near-tied scores.
Run them with `swift test --filter Qwen4ExpQSADecodePolicyTests`.
All paired visible output hashes matched. A separate image request
identified the blue circle and red square in the correct order.

## Quantized expert decode

The [oMLX routed expert implementation](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/qwen35_moe_routed_decode.py#L110)
uses two rows per SIMD group for its single-token down projection.
On this M3 Ultra, AFM also benefited from two down rows. One row
worked better for the gate and up projections. The new Metal kernels
unpack four weights at a time while retaining AFM's four FP32
accumulators, lane order, BF16 activation and eight-way score reduction.
Only Qwen4's one-token, eight-route, group-64 affine path with 256
experts and 2,048 by 512 projections requests these routed kernels.
Prefill and speculative verification retain their existing dispatch.

The shared expert computes its scalar gate, gate and up projections
and SwiGLU in one launch. A second launch computes its down projection
and applies the scalar gate. Leaving the final addition separate allows
the shared branch to run independently of the routed branch.

To reproduce the control, prefix the server command below with
`AFM_QWEN4_EXPERT_DECODE=0 AFM_QWEN4_SHARED_DECODE=0`. The first
setting disables the routed change and the second disables the shared
change. Use 150, 400 or 800 repetitions in the client below. The table
reports release server medians after one warm-up and three uncached
requests of 256 generated tokens each. Thinking and MTP were off.
The vision row uses text with the vision tower loaded.

| Prompt tokens | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Control | 2,630.71 | 142.92 |
| 1,698–1,699 | Both | 2,636.81 | 150.54 |
| 4,448–4,449 | Control | 2,698.89 | 129.36 |
| 4,448–4,449 | Routed only | 2,697.35 | 134.69 |
| 4,448–4,449 | Shared only | 2,693.78 | 130.96 |
| 4,448–4,449 | Both | 2,701.09 | 134.45 |
| 4,448–4,449 | Both, repeat | 2,698.71 | 135.40 |
| 4,448–4,449 | Both with `--vlm` | 2,699.99 | 135.30 |
| 8,848–8,849 | Control | 2,595.41 | 128.97 |
| 8,848–8,849 | Both | 2,596.67 | 134.24 |

Most of the measured improvement came from routed experts. At the middle
length the two combined runs bracket the routed-only result, so this
sample cannot establish an additional gain from the shared path there.
All 65 selected Swift tests passed, including exact comparisons of both
routed stages against the prior kernels and the shared branch against
composed MLX operations. Run those checks with
`swift test --filter Qwen4ExpQSADecodePolicyTests`. All paired visible
text hashes matched. A separate image probe identified the blue circle
on the left and the red square on the right.

## Single-token attention and recurrent projections

For the community Qwen4 text backbone, a Metal SIMD group now computes
one output row of selected affine 4-bit projections during compiled
single-token decode. Each lane processes 16 inputs at a time, preserving
MLX's four-term BF16 sums and FP32 accumulation order. The kernel requires
BF16 input and quantization parameters, group size 64, no linear bias and
one of four supported weight shapes. Prefill, batches and verification
retain their existing dispatch. Set `AFM_QWEN4_SINGLETON_QMV=0` before
starting AFM to run the same build with this path disabled.

The M3 Ultra run used the release CLI from `935002e` with a local
AFMKit checkout. The previous binary used AFMKit `8fc748e`. The disabled
and enabled rows use the same new executable. The prompt below uses
150, 400 or 800 repetitions after warm-up. Each row is the median of
three uncached 256-token completions with thinking and MTP off.

| Prompt tokens | Configuration | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| 1,698–1,699 | Disabled | 2,555.05 | 151.56 |
| 1,698–1,699 | Enabled | 2,645.92 | 155.39 |
| 4,448–4,449 | Previous binary | 2,694.18 | 136.76 |
| 4,448–4,449 | Enabled | 2,710.88 | 139.43 |
| 4,448–4,449 | Enabled with `--vlm` | 2,696.63 | 138.80 |
| 4,448–4,449 | Enabled repeat | 2,696.16 | 139.75 |
| 4,448–4,449 | Disabled | 2,696.60 | 137.15 |
| 4,448–4,449 | oMLX 0.8.5 | 2,803.87 | 148.11 |
| 8,848–8,849 | Enabled | 2,578.52 | 138.40 |
| 8,848–8,849 | Disabled | 2,610.92 | 136.19 |

The same-binary decode gains ranged from 1.6% to 2.5%. Prefill varied
in both directions. At the middle length the client measured 138.90
and 139.22 tokens/s for AFM and 147.60 for oMLX. The engines produced
different text, so the comparison covers throughput on the same prompts.

All 66 selected Swift tests passed. The new test compares all four
shapes with native MLX for four input patterns each and checks fallback
for two-token inputs. Visible text matched within every AFM pair. The
previous binary, new binary and vision-enabled run also matched on four
short checks. A separate image request identified the blue circle on
the left and the red square on the right.

## Plain oMLX comparison on December 8, 2026

Both servers used the same existing MLX checkpoint at revision
`8f55c0174eea7d6ee46ccaefdc1b59b219800209` on the 512 GB M3 Ultra.
The reference was the unmodified oMLX 0.8.5 wheel with a fresh base
directory. AFM used its release text server. Neither server was given
a draft model or an MTP option. No weight conversion was needed.

Each process received one warm-up and three different uncached prompts,
one request at a time. Temperature was zero and thinking was disabled.
Every measured completion had 256 tokens. The servers produced different
text, so this measures the same prompts, not an identical sequence of
tokens. Streaming chunks also differed. Use server rates for decode
and wall time for the complete request.

The experimental compact QSA selector could finish a radix search as soon as the entire
cutoff bucket fits. At that point every key in the bucket qualifies, even
if its low bits are zero. If a tie straddles the cutoff, scanning proceeds
through the last byte and the existing stable tie rule applies. The early exit was removed after the repeat below.
The selector is inactive below 513 complete four-token blocks.

Grouping attention and recurrent projections reached 139.21 tokens/s
between controls of 140.56 and 139.91 at 4,448–4,449 prompt tokens.
Separately staging the attention scores reached 137.40 and 137.19
against 140.05 and 139.87 with early selection alone. Neither variant
was retained. All four visible AFM hashes matched across these trials.

At 1,698–1,699 prompt tokens, oMLX decoded 167.58 tokens/s and AFM
155.56. At 8,848–8,849 tokens the rates were 143.31 and 138.23.
In the latter comparison, median first visible text arrived at 3.125 s
for oMLX and 3.478 s for AFM. Median elapsed times were 4.904 s and
5.353 s. These are three-request medians from one process per engine.

A second long-prompt run varied only the AFM CLI prefill step. The
2,048-token override saved about 0.14 s per request but all three
long output hashes differed from the control, as they did for 4,096
and 8,192. The two default runs reproduced the original hashes.
The experiment keeps the existing prefill policy.

| Prefill step | Prefill tokens/s | Decode tokens/s | Elapsed seconds |
| --- | ---: | ---: | ---: |
| Default | 2,610.00 | 139.29 | 5.311 |
| 2,048 | 2,703.24 | 139.45 | 5.176 |
| 4,096 | 2,652.82 | 139.55 | 5.238 |
| 8,192 | 2,511.05 | 139.76 | 5.424 |
| Default repeat | 2,607.85 | 139.08 | 5.316 |


### Paired control at 4,448–4,449 prompt tokens

Each row is the median of three requests on a fresh server, in launch
order. The AFM control and early exit used the same release executable.
The paired workspace passed 67 focused Swift tests.
AFM reproduced all three measured output hashes across all four launches.

| Server | Prefill tokens/s | Decode tokens/s | First text seconds | Total seconds |
| --- | ---: | ---: | ---: | ---: |
| oMLX 0.8.5 | 2,813.06 | 151.10 | 1.589 | 3.280 |
| AFM control | 2,710.06 | 139.81 | 1.659 | 3.512 |
| AFM early exit | 2,711.24 | 139.81 | 1.659 | 3.510 |
| AFM early exit | 2,700.71 | 139.39 | 1.665 | 3.522 |
| AFM control | 2,689.50 | 139.80 | 1.672 | 3.517 |
| oMLX 0.8.5 | 2,809.99 | 150.38 | 1.591 | 3.293 |

Two earlier oMLX runs gave 145.83 and 138.86 tokens/s. The table
is a paired sample, not a prediction for every run. The AFM shortcut
tied the control once and lost 0.41 tokens/s on repeat. The branch
retains the cutoff and tie test inputs without changing runtime code.
For the next experiment, isolate prompt processing at fixed chunk
boundaries. At the longest length the first-text gap accounted for
0.353 s of the 0.449 s elapsed gap.

Run the paired maclocal-api script against a freshly started server.
When the server lists aliases, append `--model` with the served ID.

```sh
python3 Scripts/benchmarks/benchmark_qwen4_plain.py --port 8080 --repetitions 400
```

## Fixed-boundary prefill experiments on December 8, 2026

The Mac ran the same release CLI, 4-bit checkpoint, three prompt prefixes
and 256-token responses as the plain oMLX comparison. Each server had a
warm-up. The numbers below are medians of three uncached completions per
configuration. AFM kept the same prompt chunk sizes and sampling options.
These are throughput screens. Small differences can reflect run variation.

- The 16 × 32 × 32 expert tile with two SIMD groups reached 2,715 and
  2,707 prefill tokens/s at 4,448–4,449 tokens. Seven alternative tile
  configurations reached 2,566–2,694. Two single-SIMD variants reached
  2,638 and 2,667. Three direct-register weight-loading variants reached
  2,570–2,615 against controls of 2,712 and 2,713. Keep the existing tile.
- Allowing the 16-row kernel to process an eight-row remainder changed
  prefill from 2,657 to 2,678 at 1,698 tokens, 2,719 to 2,719 at 4,448
  and 2,617 to 2,611 at 8,848. All nine output hashes matched. The
  larger prompts showed no consistent benefit.
- Stable 256-bin routing measured 2,726 and 2,727 against 2,725 and
  2,721 for MLX sorting in the same build. Submitting after layer one
  as well as every fourth layer reached 2,733. Submitting every layer
  reached 2,726. The extra routing kernels did not save enough end-to-end
  time to justify maintaining them.

### Overlapping the next prompt chunk

Serial Qwen4 text replay normally waits for every intermediate chunk's
cache tensors before starting the next forward pass. The candidate submits
the tensors asynchronously and retains one pending set. It waits after
constructing the next forward pass, before publishing a checkpoint or
submitting another pending set. An early return or cancellation drains
pending work. The same tokens enter each forward pass in both modes.

The initial screen measured 2,714 to 2,738 and 2,695 to 2,728 prefill
tokens/s on 4,448–4,449 tokens. At 8,848–8,849 tokens the rates were
2,612 and 2,628. The 256-token completions and two additional 64-token
replay responses per server matched within each pair. The repeat reused
the full prompt. Appending a request for a Python comparison reused
4,417 or 8,817 tokens at the saved boundary.

The final version requires an explicit serial server call, Qwen4ExpModel,
a configured 1,024-token step and the existing text replay checkpoint
path. It excludes the vision wrapper, batch callbacks and alternate step
sizes. Set `AFM_QWEN4_REPLAY_OVERLAP=0` before starting AFM for the
synchronous control. No CLI or checkpoint changes are required.

| Prompt tokens | Server | Prefill tokens/s | Decode tokens/s | First text seconds | Total seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,448–4,449 | oMLX 0.8.5 | 2,820.47 | 149.71 | 1.585 | 3.299 |
| 4,448–4,449 | AFM control | 2,717.77 | 139.66 | 1.655 | 3.511 |
| 4,448–4,449 | AFM overlap | 2,724.76 | 139.00 | 1.650 | 3.493 |
| 4,448–4,449 | AFM overlap repeat | 2,738.02 | 139.31 | 1.642 | 3.500 |
| 4,448–4,449 | AFM control repeat | 2,712.17 | 139.28 | 1.658 | 3.521 |
| 8,848–8,849 | AFM overlap | 2,628.30 | 138.27 | 3.398 | 5.255 |
| 8,848–8,849 | AFM control | 2,607.68 | 138.66 | 3.425 | 5.276 |
| 8,848–8,849 | oMLX 0.8.5 | 2,847.61 | 148.46 | 3.118 | 4.835 |

All 103 selected Swift tests passed. The final AFM pairs matched on
nine uncached completions and six replay comparisons, including cache
hit lengths. The final trial used a paired local AFMKit checkout and
release executable SHA-256
`52fc3dcdf63a570b1bfeb8526e92f53355eec5304e6474de78b3c819838989c5`.
The 18–21 ms median improvement is modest. The test did not establish
a decode speedup, measure peak memory or exercise concurrent load.
The servers generated different text on the same prompts.

## Plain decode on December 9, 2026

The release CLI used the same Qwen4-35B-A3B 4-bit MLX snapshot and M3
Ultra as the fixed-boundary prefill measurements. All launches used one
request at a time with temperature zero, thinking disabled, no MTP and
no draft model. Each server received one warm-up and three different
uncached requests generating 256 tokens apiece. The numbers are medians.

The first screen varied how many output rows each expert group handles,
how many SIMD groups process the gate and up matrices together, and how
the GPU unpacks affine weights. The best run reached 139.85 tokens/s
between controls of 138.77 and 139.87. None of those changes were retained.

Two changes to the four-stream hyper-connection were more promising.

- Each lane now prepares its eight rank-256 activation values once and
  reuses them for all four up projections. It finishes all four dot products
  before looking up their sigmoid gates. The stream products and ordered
  additions still round to BF16. This reached 141.01 tokens/s against
  140.14 and 139.48 in the first screen.
- A pending layer write now feeds the same GPU kernel that normalizes
  the four streams. The kernel returns both the updated residual and
  the normalized values. It keeps the separate eager and compiled mean
  constants. This reached 141.23 tokens/s against 138.74 and 139.54.
  The compiled and eager changes individually reached 140.48 and 140.47.

The controls below set `AFM_QWEN4_VECTOR_HC_UP=0` and
`AFM_QWEN4_PENDING_HC_NORM=0` before launching the same AFM binary.
The default candidate uses both changes. No checkpoint conversion or
CLI changes are needed.

| Prompt tokens | AFM control | AFM with both changes | Stock oMLX 0.8.5 |
| --- | ---: | ---: | ---: |
| 1,698–1,699 | 155.51 | 158.50 | 167.56 |
| 4,448–4,449 | 138.77 | 142.84 | 151.25 |
| 4,448–4,449 repeat | 139.46 | 141.45 | — |
| 8,848–8,849 | 138.74 | 141.34 | 148.67 |

These are server-reported decode tokens/s. The repeat reversed the
AFM launch order. The gains ranged from 1.4% to 2.9%. Across the four
pairs, all 12 uncached text hashes matched. After the three uncached
requests, each AFM server received the last prompt again and then the
same prompt with a request for a Python comparison appended. All eight
64-token replay comparisons matched in visible text and cache-hit length.
The repeat used the complete prompt and the extension reused 1,667,
4,417 or 8,817 tokens. The engines produced different text, so the oMLX
column compares the same prompts and output lengths only.

The two-change executable had SHA-256
`ee68ffb92e859cf3542506279f245cf36abdb25c2594ff2a0df12435f9e64dd1`.
The paired workspace passed 104 focused tests, including checks against
the old up projection, MLX operations, the separately injected residual
and both normalization modes. The Mac used the release CLI with a local
AFMKit override. The published consumer pin is updated separately.

### Parallel shared expert

Two SIMD groups now compute the shared expert gate and up projections
in parallel. The final addition remains separate. To reproduce the
two-change path set `AFM_QWEN4_PARALLEL_SHARED=0`. For the original
control set all three switches to zero.

| Prompt tokens | AFM control | Two changes | All three | Gain over control |
| --- | ---: | ---: | ---: | ---: |
| 1,698–1,699 | 155.38 | — | 160.41 | 3.2% |
| 4,448–4,449 | 139.72 | 143.04 | 143.81 | 2.9% |
| 4,448–4,449 repeat | 139.04 | 142.25 | 143.50 | 3.2% |
| 8,848–8,849 | 138.62 | — | 141.82 | 2.3% |

The final executable had SHA-256
`1f37b9a3ef5c0d0472b784ac4c934649cb19c1881680b55f6a9eef8f6dd0de14`.
All 12 uncached text hashes and eight replay hashes and cache-hit lengths
matched the controls. Stock oMLX was measured in the preceding run.
Using that reference, AFM trailed by 4.9–5.1% on the middle prompts.
The shared expert alone added 0.77 and 1.25 tokens/s in these two trials.

### Further decode experiments on the M3 Ultra

These runs used the same 4,448–4,449 token prompts and 256-token
completions as above. Each row has two controls, measured before and
after the candidates in the same executable. Rates are median decode
tokens/s across three uncached requests after warm-up.

| Experiment | First control | Variants in launch order | Second control |
| --- | ---: | --- | ---: |
| Routed experts | 143.79 | Parallel gate and up 142.24, weight before barrier 143.35, both 141.34 | 143.90 |
| Hyper-connection | 143.97 | One SIMD group per stream 141.53, then 256 / 128 / 1,024 bank threads 143.03 / 140.04 / 142.86 | 143.11 |
| Attention and recurrent projections | 143.32 | 2 / 4 / 8 SIMD groups per output row 142.05 / 142.72 / 143.39 | 143.83 |

The bank thread tests used the original vector up projection. The last
experiment split a row into 512-input chunks and accumulated partials
in the original order, limiting the group count to four for 2,048 inputs.
None of the ten variants beat both controls. All three builds passed
104 focused tests each. For the ten variants, all 30 uncached output
hashes and 20 replay comparisons (text hash and cached tokens) matched
the corresponding initial controls. No experimental kernels from these
screens were retained.

### Metal command buffer scheduling

With the experimental projection changes removed, AFM reported the
M3 Ultra defaults of 128 operations and 512 MB. These are per-buffer
limits for MLX accounting, not a cap on total GPU memory. Each pair in
the first column sets `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER`
at launch. Stock oMLX ran last with no overrides.

| Operations / MB | Prefill tokens/s | Decode tokens/s | First text (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| AFM default | 2,738.68 | 143.75 | 1.6414 | 3.4479 |
| 128 / 512 | 2,732.90 | 143.63 | 1.6450 | 3.4389 |
| 128 / 1,024 | 2,730.50 | 142.32 | 1.6473 | 3.4538 |
| 128 / 4,096 | 2,857.19 | 140.63 | 1.5742 | 3.4176 |
| 64 / 4,096 | 2,750.46 | 141.53 | 1.6346 | 3.4466 |
| 256 / 8,192 | 2,979.84 | 140.55 | 1.5107 | 3.3416 |
| 64 / 256 | 2,700.70 | 133.86 | 1.6650 | 3.5790 |
| AFM default repeat | 2,741.19 | 143.62 | 1.6412 | 3.4440 |
| Stock oMLX 0.8.5 | 2,819.06 | 150.71 | 1.5852 | 3.2780 |

The 256 / 8,192 setting saved 131 ms to first text but cost 3.20
decode tokens/s relative to the initial default. All six explicit AFM
settings and the repeat matched the initial AFM text and cache checks.
The two servers produced different text on the same prompts.

### Earlier opt-in prompt scheduling

Launch the release CLI with `AFM_QWEN4_PREFILL_BUFFERS=1` to test
larger buffers during prompt processing. Leave the variable unset for
the default. No checkpoint conversion, draft model or new CLI option
is required. Only use this experiment with the tested Qwen4 layout in
a dedicated process. The switch applies process-wide and detects tensor
shapes, so a different model with matching activations can also trigger it.

The Metal encoder tracks contiguous BF16 outputs of shape
`[1, rows, 8192]` per stream. With the M3 Ultra Qwen4 limits of 128
operations and 512 MB, it temporarily uses 256 operations and 8,192 MB
for 128 or more rows. A shorter matching output or graph finalization
clears the flag. Other starting limit pairs stay unchanged.

| Prompt tokens | Setting | Prefill tokens/s | Decode tokens/s | First text (s) | Total (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,698–1,699 | Default | 2,665.39 | 160.35 | 0.6458 | 2.2576 |
| 1,698–1,699 | Opt-in | 2,935.37 | 160.05 | 0.5872 | 2.1998 |
| 4,448–4,449 | Default | 2,739.91 | 143.52 | 1.6410 | 3.4387 |
| 4,448–4,449 | Opt-in | 2,976.58 | 144.28 | 1.5125 | 3.2898 |
| 4,448–4,449 repeat | Default | 2,739.74 | 142.66 | 1.6410 | 3.4515 |
| 4,448–4,449 repeat | Opt-in | 2,934.77 | 144.12 | 1.5339 | 3.3302 |
| 8,848–8,849 | Default | 2,629.18 | 142.95 | 3.3973 | 5.1975 |
| 8,848–8,849 | Opt-in | 2,839.06 | 143.00 | 3.1491 | 4.9458 |

The short and repeated middle trials launched the opt-in server first.
The same executable served both settings. All 12 visible text hashes
and eight replay checks matched. The paired workspace passed 104 focused
tests with the default environment. The release benchmark exercised
the opt-in path. Binary SHA-256 was
`398c554d96a8f4b0f777b8d77b83567f47cd09cd39212363cda2a9b8948e7e02`.

Against stock oMLX in the preceding run, the middle prompts finished
12–52 ms later overall. Decode alone remained 4.3–4.4% slower. Longer
generations can widen the total time difference.

## Vector router on December 10, 2026

The Qwen4 router projects a 2,048-element BF16 activation to 256 logits
once per layer, 40 times per generated token. The new kernel loads four
adjacent BF16 values at once and unrolls the 16 iterations per lane.
It preserves the order of the 64 products per lane, the shuffle reduction,
and BF16 output rounding. The existing shape, dtype, layer and device
guards still apply. Set `AFM_QWEN4_VECTOR_ROUTER=0` to select the scalar
kernel. The checkpoint is unchanged.

All AFM runs below used the same release executable, prompt scheduling
enabled, a fixed 256-token warm-up and three uncached requests per row.
The middle repeat reversed the order of the AFM launches. The build
included only the router change. Grouping the four recurrent inputs was
slower in an earlier screen and was discarded.

| Prompt tokens | Generated | Router | Decode tokens/s | First text (s) | Total (s) |
| --- | ---: | --- | ---: | ---: | ---: |
| 1,698–1,699 | 256 | Scalar | 160.10 | 0.5860 | 2.2016 |
| 1,698–1,699 | 256 | Vector | 165.34 | 0.5872 | 2.1540 |
| 4,448–4,449 | 1,024 | Scalar | 143.13 | 1.5386 | 8.6966 |
| 4,448–4,449 | 1,024 | Vector | 147.49 | 1.5368 | 8.4862 |
| 4,448–4,449 | 1,024 | Stock oMLX 0.8.5 | 152.20 | 1.5937 | 8.3034 |
| 4,448–4,449 | 1,024 | Vector repeat | 147.03 | 1.5493 | 8.5216 |
| 4,448–4,449 | 1,024 | Scalar repeat | 143.02 | 1.5391 | 8.7116 |
| 8,848–8,849 | 256 | Scalar | 143.12 | 3.1397 | 4.9343 |
| 8,848–8,849 | 256 | Vector | 147.01 | 3.1303 | 4.8773 |

The 1,024-token runs saved 190–210 ms per request. The remaining decode
gap to stock oMLX was 3.1–3.4%. The two servers generated different text.
All 12 uncached AFM visible text hashes and eight replay hashes and hit
lengths matched the scalar controls. The paired workspace passed 104
focused tests including exact comparison of both router implementations
with an MLX linear layer. Release executable SHA-256 was
`28c7832ebef110208e3616bc575bec4a68334d7ec664158f33252b2556146442`.

## Qwen4 DFlash2 experiment on M3 Ultra

The existing `mlx-community/Qwen4-35B-A3B-4bit` checkpoint works as a
DFlash2 target without an embedded MTP module. Use the local directory
containing the original BF16 `config.json` and `model.safetensors` from
[RadixArk's Qwen4 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8).
The experiment uses AFM's existing text speculative decoding switches.

```sh
afm mlx -m mlx-community/Qwen4-35B-A3B-4bit --no-think \
  --mtp --mtp-depth 3 --mtp-model /Volumes/edata2/afm-release-artifacts/qwen4-dflash-20261208/draft \
  --hostname 127.0.0.1 --port 8080
```

The Swift implementation quantizes draft linear layers to affine 4-bit
groups of 64 at load time. Each request captures five mixed attention
inputs, projects only the committed prefix and retains up to 2,048
context rows per draft layer. The target supplies the token embeddings,
vocabulary projection and final decisions. DFlash2 requests bypass
embedded-head batching and prompt-state replay. Other models and ordinary
decoding keep their existing paths.

The server benchmarks below use the reproduction script in this document
with one warm-up, three distinct 4,448–4,449-token prompts, no cached
prompt tokens, greedy sampling, thinking disabled and 256 output tokens.
The oQ4e runs pair the original [oQ4e weights](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1)
with the standard model's tokenizer, processor and chat template to avoid
executing checkpoint Python code. All measured oMLX runs used 0.8.6rc1.

| Engine and target | Mode | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| oMLX standard 4-bit | Ordinary | 2,802.57 | 154.74 |
| oMLX standard 4-bit | DFlash2 | 2,835.20 | 189.90 |
| oMLX oQ4e | Ordinary | 2,769.58 | 120.07 |
| oMLX oQ4e | Lightning MTP | 2,696.34 | 159.21 |
| oMLX oQ4e | DFlash2 | 2,797.34 | 181.36 |
| AFM standard 4-bit | Ordinary | 2,677.45 | 139.61 |
| AFM standard 4-bit | DFlash2 strict, depth 3 | 2,569.99 | 100.19 |
| AFM standard 4-bit | DFlash2 throughput-v2, depth 3 | 2,553.51 | 137.73 |

**Keep this experimental.** The native Swift drafter runs on the existing
4-bit checkpoint, but neither verifier improves on ordinary AFM. The
throughput profile accepted 507 of 777 proposed tokens on the timed
prompts. Its batched verification changed all four streaming responses
and two of the four short checks compared with ordinary AFM. Strict
verification evaluates the target one token at a time and stops at the
first mismatch. With default prefix caching, it matched the warm-up,
all three timed prompts and three of four short checks.

Reversing the short requests moved the mismatch from the translation
to the arithmetic prompt. In that order, ordinary AFM reused seven
prefix tokens on requests two through four. The drafter reused none.
There is no cross-engine output equivalence claim. oMLX matched its
own ordinary output for each target in this sample. The two quantizations
produced different text.

With `AFM_QWEN_PREFIX_REPLAY_BACKOFF=0` on both AFM processes, all
eight visible text hashes matched, including all four short checks.
No cached prompt tokens were reported. Ordinary AFM reached 139.05
tokens/s and strict DFlash2 reached 100.07 tokens/s. This control
isolates prefill geometry. It does not qualify batched verification.

The release binary used an AFMKit checkout based on `f1cc92c` paired
with the maclocal-api CLI sources from `935002e` via the local package
override. Forty focused tests passed, including configuration rejection,
sliding masks, prompt boundaries and selected target rollback tests.
A broader test invocation was interrupted. Neither a full suite nor
a packaged release was qualified.

## Reproduce the AFM requests

With the paired release build of maclocal-api, start the text server.
Repeat with `--vlm` appended after stopping the first process.

```sh
afm mlx -m mlx-community/Qwen4-35B-A3B-4bit --no-think --verbose --hostname 127.0.0.1 --port 8080
```

Run this in a second terminal. Compare output hashes for the same prompt
across builds. A hash match only covers the visible text in this sample.

```sh
python3 - <<'PY'
import hashlib, json, statistics, urllib.request as u
url = "http://127.0.0.1:8080/v1/"
model = json.load(u.urlopen(url + "models"))["data"][0]["id"]
prompt = "Write a detailed Swift tutorial on sorting algorithms with five complete code examples. Include a discussion of complexity after every example."
rates = []
for i, word in enumerate(["Warm", "Alpha", "Bravo", "Charlie"]):
    text = word + "\n" + "The quick brown fox jumps over the lazy dog.\n" * (400 if i else 0) + prompt
    body = dict(model=model, messages=[dict(role="user", content=text)], temperature=0,
                max_tokens=256, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))
    req = u.Request(url + "chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, usage = "", {}
    with u.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                content += choice.get("delta", {}).get("content") or ""
    assert content and usage["completion_tokens"] == 256
    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0
    r = usage["prompt_tokens_per_second"], usage["completion_tokens_per_second"]
    print(word, usage["prompt_tokens"], r, hashlib.sha256(content.encode()).hexdigest())
    if i:
        rates.append(r)
print("Median prefill and decode", *map(statistics.median, zip(*rates)))
PY
```
