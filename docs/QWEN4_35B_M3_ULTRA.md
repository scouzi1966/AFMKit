# Qwen4-35B-A3B community MLX decode on M3 Ultra

## Measurement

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

For the remaining gap, profile sparse attention separately above and below
the 2,048-token budget. At the benchmark length, compression by four leaves
over 1,100 blocks. The optional fused score path in
`Qwen4ExpQSAGather.swift` caps visible blocks at 256, so enabling its flag
cannot select that path here. The effect on throughput still needs measurement.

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
