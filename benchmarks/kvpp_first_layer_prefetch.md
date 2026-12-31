# KVPP first-layer prefetch experiment

**Task for the NPU runner** — Profile the baseline, implement the timing change in a separate experimental commit, then compare both revisions. This handoff contains the plan only. Comparing the handoff commit directly with its parent would measure identical code.

## Question and baseline

Can an earlier broadcast of the first local target layer reduce exposed wait and end-to-end latency without changing KV contents, collective order or workspace size?

Pin A to `f82469a6061502d4ced2969021dac4d18fde2e23`. Start B on `experiment/kvpp-first-layer-prefetch`. Use separate worktrees or images. Check the imported `vllm_ascend.__file__` in each worker environment and record both runtime SHAs. Use the same model revision, tokenizer, CANN, driver, torch, torch_npu, vLLM, NPU topology and request trace throughout.

- **A, current schedule.** In `vllm_ascend/worker/v2/model_states/default.py`, `prepare_attn` calls `KVPPRuntime.prepare_forward`. With history and no layerwise store, `schedule_forward` already submits the first broadcast. Later layers have the preceding layer's computation to hide communication. Native projections may overlap with transfer. Fused preprocess can require KV sooner.
- **B, earlier first broadcast.** Without a connector, start once in `NPUModelRunner._prepare_inputs_impl` in `vllm_ascend/worker/v2/model_runner.py`. First try the point after `_update_seq_lens_cpu` where the global request mapping is available. Confirm block assignment, page initialization and prior writes are ordered before the ready event. If needed, move to the first safe point before `partition_batch` and record it. Reuse the same history and block selection logic. Keep the original path for callers that bypass the early point and prevent duplicate scheduling.
- **C, separate layerwise experiment.** Compare against A with the same Mooncake configuration. The current first `wait_for_layer` starts a prefetch and immediately waits. After this step's connector metadata is bound, events are reset and pages are ready, enqueue the owner's first required load once. Initiate the first prefetch on every rank as soon as both scheduler and connector state are ready. Preserve `wait_for_layer_load_ready` before broadcast and the normal attention hook. Cover both a real load and a no-load step. Do not simply remove `not self.layerwise`. In `ascend_store/layerwise/pool_worker.py` the readiness observer does not submit loads, and the existing independent first-load optimization excludes KVPP.

Keep B and C independently measurable. Leave first-layer replication for a separate capacity experiment. It changes the memory budget.

## Correctness gates

1. Use the global batch before PCP partitioning. Select historical physical IDs only after this step's block table updates. Include partially filled blocks, deduplicate shared prefixes, and read fresh bytes even if IDs repeat. Preserve the full-layer path.
2. Skip no-history, dummy, profiling, null-block warmup and no-forward steps. Check alternating history/no-history batches, a block boundary, slot reuse and a failed prefetch followed by cleanup. Avoid leaking an outstanding future into another step.
3. Preserve `cache_ready`, the transfer stream, `done.synchronize()` in `vllm_ascend/distributed/kvpp.py` and the wait before the first KV access in MLA/SFA. Keep subsequent one-layer lookahead, scratch ownership and draft exclusion unchanged. Check identical collective order and payload sizes on every rank for A versus the candidate.
4. Extend the scheduler tests for one early submission, fallback, failure and ordering. For C, check delayed owner readiness, stale events, no duplicate loads and nested `MultiConnector`. Compare greedy token IDs for every paired request. Investigate any mismatch or hang before drawing performance conclusions.

Run from the repository root in the appropriate test environment. The two-card test uses a pruned DeepSeek model. C also needs the eight-card GLM setup and a working Mooncake store. Report skips and missing hardware separately.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
    tests/ut/worker/test_kvpp.py tests/ut/worker/test_kvpp_cache.py \
    tests/ut/worker/v2/test_kvpp_blocks.py tests/ut/distributed/test_kvpp.py \
    tests/ut/core/test_kvpp_cache_placement.py
python -m pytest -sv tests/e2e/pull_request/two_card/test_kvpp.py
# For C
python -m pytest -sv tests/SIT/cases/features/kv_pool/test_kvpp_mooncake_layerwise.py
```

## Matched workloads

Start with colocated TP2, EP enabled, PP1, PCP1, eager MRv2, async scheduling, no speculation, no connector. Use `vllm-ascend/DeepSeek-V3.2-W8A8-Pruning` with Ascend quantization for a reproducible first pass. Confirm on the intended deployment model and topology before generalizing. Record any unsupported case.

Use block size 128, 512 allocated blocks, maximum model length 16384, maximum sequences 4, chunked prefill with 2048 tokens per step, seed 42, temperature 0 and ignore EOS. Verify the actual block count. If capacity forces a different value, fix it across the pair and report it. Replay identical token IDs and request order at concurrency 1 and 4. Use unique initial blocks for cold prompts. Reset or isolate prefix state between trials.

| Case | Input and output tokens | Check |
| --- | --- | --- |
| Cold control | 512 in, 1 out, prefix caching off | Zero history broadcasts on the initial forward |
| Chunked prefill | 8192 in, 1 out, prefix caching off | Separate the first chunk from history-bearing chunks |
| Prefix hit | 8192 in, 1 out, caching on | Prime a 7168-token prefix outside timing, vary the suffix, verify cached tokens |
| Decode | 8192 in, 64 out, prefix caching off | Separate TTFT from inter-token latency and steady-state steps |

Run A/B twice per case, once with each of these fixed configurations. Pair the same mode across revisions. Never attribute a payload reduction to earlier launch.

```json
{"enable_kvpp": true, "kvpp_active_block_broadcast": false}
```

```json
{"enable_kvpp": true, "kvpp_active_block_broadcast": true}
```

For C use TP8, eager, `AscendStoreConnector`, `backend=mooncake`, `kv_role=kv_both`, `use_layerwise=true` and `load_async=false`. Use the integration test's write/reload sequence. Clear local prefix state while keeping the store warm and verify external hits. Compare A/C separately for a reload and a local history step without a GET. Keep the same model and pool settings within each pair.

## Measurement and decision

- Capture short, separate NPU traces for A and each candidate on owner and receiver ranks. Mark step, rank and local layer ordinal. Trace input preparation, connector bind, GET submit/ready when applicable, `start_layer_prefetch`, ready event, pack, HCCL broadcast, scatter, completion, `wait_for_layer` entry/exit and first KV access. Include layer 1 as a steady-state comparison when available.
- Measure host time in `Future.result()` separately from device idle time before KV access. Check the transfer starts earlier on device and the critical rank stalls less. Inspect whether waiting moved to CPU input preparation, connector load, block selection or a later layer. Avoid adding synchronizations for timing.
- Disable tracing for performance runs. Use 5 paired rounds, alternating A/B then B/A. Warm each arm with 10 unmeasured request batches and measure 30 batches per round. Apply the same protocol to A/C. Keep warmup prefixes disjoint from measured prompts except for deliberate priming. Save per-request data and per-round summaries.
- Report median and p95 TTFT, inter-token latency for decode, step time by phase, output tokens/s, peak HBM, active/allocated blocks, bytes per broadcast and observed cache hits. Report first-layer host wait and device gap separately in microseconds. Show paired deltas and run-to-run spread.
- Recommend a candidate only with matching outputs and collectives, a smaller exposed first-layer stall, and a reproducible end-to-end improvement beyond run-to-run variation without a meaningful control, memory or throughput regression. A shorter host wait alone is insufficient. Record neutral and negative results.

Return the candidate diff, exact commands, environment, seed, raw data and trace locations, plus a row per workload and mode. Keep large traces outside Git and redact host details and credentials.

| Pair and SHAs | Model / NPUs | Mode / case / concurrency | First wait / gap (us) | TTFT / ITL p50, p95 (ms) | Tokens/s | HBM (GiB) | Correctness | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pending | | | | | | | | |
