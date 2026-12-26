# Verification and fault isolation

## Pick a test boundary

Record the Git SHA, package pin or path override, compiler, OS, GPU, recommended Metal working set, model revision, quantization, runtime options and cache state. Use an isolated build directory for independent workstreams. Check for active model workers and confirm available memory and storage before a large load.

| Change | Smallest useful check | Broader evidence |
| --- | --- | --- |
| Documentation, API discovery | `python3 'FOR AI AGENTS/reference.py' check` and query the affected declaration | Recheck source, product gates and examples. The reference check only inspects tracked inputs. |
| Registry or streaming | `swift test --filter AFMKitInferenceTests` | Core and compatibility suites, fake provider tests and one real provider. Test replacement, a stop spanning chunks, tool retraction, cancellation and unload. |
| Model formatting or preflight | `swift test --filter MuseGlimmer15Tests` or `swift test --filter DeepseekV41ReasoningTests` as applicable | Real checkpoint control and candidate with matching templates. Check images and tool history independently. |
| Apple service or bridge | Find the module's `testTarget` in the matrix | Use a provisioned, signed macOS host to test permission denied, unavailable, success and interruption. |
| MLX kernels or scheduler | Shape and numerical parity tests on the target device | Release-mode hardware runs with one and several clients, cancellation, cache replays, context boundary and repeated load/unload. |
| API, packaging or dependencies | `Scripts/check-api-baseline-coverage.sh` and `Scripts/check-release-dependency-policy.sh` | [Public CI](../.github/workflows/ci.yml), API diff, both compiler matrices, fresh downstream consumer and an iOS basic-layer build |
| Release | [Release handbook](../docs/RELEASING.md) and [qualified toolchain](../docs/api-baselines/toolchain.env) | On an authorized isolated runner inspect and run `Scripts/validate-release.sh`. It cleans build outputs. Release publication requires separate authorization. |

For a broad local pass use `swift test` and `swift test -c release` with suitable Xcode and dependencies. Filtering tests can still compile the broader package. CI distinguishes XCTest from Swift Testing. Verify actual test counts, failures, skips and retries. A zero-match filter is not a pass. Root tests live in [Tests](../Tests) and provider suites under `Packages/*/Tests`. Check the current manifest for products and targets. Some earlier prose still lists sixteen products, omitting the two music products.

Use [the API gate](../Scripts/test-api-gate.sh) and [baseline checker](../Scripts/check-api-baselines.sh) on the pinned toolchain. The [MLX consumer fixture](../Tests/Fixtures/AFMKitMLXConsumer) and [build guide](../docs/MLX_CONSUMER_BUILD.md) exercise a smaller consumer graph. Recheck [iOS](../Scripts/check-ios-core-consumer.sh), [DwarfStar resources](../Scripts/check-dwarfstar-resources.sh) and [Xet](../Scripts/check-xet-trait.sh) as applicable. Workflows that compile an untrusted artifact in isolation do not establish runtime behavior. Keep secrets and signing identities out of candidate code and logs.

## Measure quality before making speed claims

1. Pin both commits and the exact weight files, tokenizer, template, seed, sampling, reasoning mode, output budget, stop conditions and draft assets. Warm each engine equally, then run multiple repetitions in alternating order. Isolate the GPU from unrelated work. Mark historical results as historical.
2. Separate model download, load, warm-up, cold prefill, cached replay and decode. Test a shared prefix with a changed suffix to detect stale responses. Record prompt and cached token counts. For uncached throughput use processed prompt tokens divided by measured prefill seconds. Prefer instrumented timings over subtracting unrelated client delays.
3. From request dispatch measure first generated token, first **visible answer** token and final completion separately with a monotonic clock. Ignore empty deltas, role headers, tool metadata and reasoning when timing the first visible text. If no answer appears, report it missing along with the finish reason. Report generated tokens per second with the timing boundary and inclusion of reasoning stated. When timing first-to-last token arrivals, divide the number of intervals, `N - 1`, by elapsed seconds. Never equate event count to token count.
4. Save visible text and finish status privately for each run. Compare exact output where deterministic, check factual or task-specific correctness independently, parse expected JSON and verify tool names, IDs and arguments. Check repetition, truncation, unexpected reasoning leakage and context-limit errors. Include a representative long answer. A faster truncated output fails a completion test.
5. Report medians, variation, sample count, failures, peak memory and whether each optimization actually activated. Separate individual latency from aggregate throughput. Use an ordinary greedy control before adding a draft model. Compare matching checkpoints on the same hardware first. Include different quants or devices in separately labeled comparisons.

Hardware runs need the actual assets. [DeepSeek checkpoint tests](../Packages/AFMKitMLX/Tests/AFMKitMLXTests/DeepseekV41CheckpointTests.swift) read `AFM_V41_TEST_MODEL`. Check the [memory and storage requirements](../docs/DEEPSEEK_V41_FLASH.md) first. The optional ACE adapter integration uses `AFMKIT_TEST_ACE_ADAPTER_ROOT` and a Flash snapshot with 8-bit language weights. A skipped checkpoint test leaves that path unverified.

## Evaluate a structured suite

`AFMEvalKit` validates, scores and renders. The host selects and runs the model, handles cancellation and owns files. Validate both decoded and programmatically created cases. Keep cross-case matching disabled unless the suite intentionally needs it.

```swift
import Foundation
import AFMEvalKit

func checkedSuite(data: Data, defaults: AFMEvaluationParameters) throws -> AFMEvaluationSuite {
    let suite = try AFMEvaluationValidator.decode(data)
    try AFMEvaluationRunPolicy.validatePlannedOutput(suites: [suite], baseParameters: defaults)
    return suite
}
```

Validate all selected suites together for the aggregate budget. Each case must allow 1–32,768 output tokens. The planning fallback is 256, with a one-million-token aggregate ceiling. Also enforce the actual model's remaining context. Merge base, suite and case parameters in order. Use `AFMEvaluationScorer.score(output:toolCallNames:expectations:)`, retain the case outcomes, build `AFMEvaluationRunReport` and export through `AFMEvaluationReportWriter.jsonEncoder` or `html(for:)`. Review reports for sensitive text before sharing. See [the implementation](../Sources/AFMEvalKit).

## Diagnose by symptom

| Symptom | First checks |
| --- | --- |
| Missing product or module | Verify the consuming target dependencies, actual pin, compiler gate, SDK and deployment target. The quickstart links Apple even on its MLX path. |
| Load fails before inference | Inspect the resolved snapshot, commit, completeness, model type, tokenizer, sidecars, memory budget, packaged `default.metallib` and ds4 submodule as relevant. Avoid deleting an entire cache. |
| Download at zero or unexpectedly large | Distinguish metadata resolution from byte progress. Inspect per-file counters, active transports, actual destination, old partial downloads, free space and optional assistant weights. |
| Wrong engine or mode | Compare declared provider, selected model path, loaded descriptor, factory and request eligibility. Check for a local path override or stale installed executable in the host project. |
| Slow or empty visible answer | Check thinking mode, stop matching, emitted reasoning, first visible text time, maximum tokens and pending tool calls. Compare cold with warm runs and disable diagnostics during measurement. |
| Cache or batching changes output | Reproduce with one request, prefix caching off, native KV and ordinary decode. Restore one dial at a time. Test identical replay, altered suffix, uneven prompts and cancellation of one client while others finish. |
| Apple availability or quality mismatch | Verify OS and device support, signed entitlements, quota, selected cloud boundary, locale assets and permissions. Do not silently reroute to a different provider. |

For a release report, stage only the necessary redacted evidence outside the repository. Keep generated reports and archives out of Git. If retention is authorized, publish a curated optional release asset with an inventory, baseline identity, totals, known failures and SHA-256, then verify the uploaded digest. Use CI artifacts only for temporary evidence.
