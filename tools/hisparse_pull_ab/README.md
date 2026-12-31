# HiSparse Host Pull on two A3 machines

Run **quick mode** for this handoff. It targets two hours on two 16-card A3 nodes. Keep the complete results on the D node and return only the four lines from `report.py --short`. Do not publish code, logs or comments.

Keep Prefill (P) running on A. Start Decode (D) and the proxy four times, in the order below. A is the baseline and B contains the optimization. One driver invocation completes all measured waves for a deployment. Each wave uses new cold prompts and generates 128 tokens per request.

| Step | D and proxy | 32K, concurrency 32 | 4K, concurrency 8 | Measured requests |
| --- | --- | ---: | ---: | ---: |
| 1 | probe-A | 2 waves | 0 | 64 |
| 2 | probe-B | 2 waves | 0 | 64 |
| 3 | clean-B | 3 waves | 1 wave | 104 |
| 4 | clean-A | 3 waves | 1 wave | 104 |

This gives **336 measured requests** across 168 A/B pairs, plus eight warmups. The two probe repetitions test address preparation. The three clean repetitions measure client TTFT, TPOT and throughput with the original timing path. The single 4K wave per arm checks for a large slowdown at lower load. Repetitions share a model process, so they cannot establish variation across launches.

Budget about 50 minutes for serving startup and switches, 20 for probes, 30 for clean waves and 20 for setup, reporting and margin. Time the first launch and wave, then update the estimate. Two hours is a target. Preserve completed files if interrupted and report the remaining steps. Never drop a wave to meet the estimate.

## Revisions and isolation

Use one idle 16-card A3 node for Prefill (P) and one for Decode (D), including the proxy and driver on D. Start from this branch in the fork. Use the site's working Ascend environment, trusted local GLM-5.3 W8A8C8 weights and an identical vLLM build on both nodes. The reference vLLM revision is in `.github/vllm-main-verified.commit`. Save the exact versions, weight identifier, card topology, host pool size, service commands and imports with the results. Keep existing development trees and services untouched.

On D, set `LAB` to a new absolute scratch path outside the repository. Keep the tools on the branch tip. Use four independent detached worktrees for serving.

```bash
set -eu
TOOLS="$PWD/tools/hisparse_pull_ab"
A=21be5ae443174aca9667ed84dd1abeb535c5b9e7
B=6740d03fd9075b340bb98815266afebf6caadf0c
OUT="$LAB/results"
mkdir -p "$OUT"
git worktree add --detach "$LAB/clean-A" "$A"
git worktree add --detach "$LAB/clean-B" "$B"
git worktree add --detach "$LAB/probe-A" "$A"
git worktree add --detach "$LAB/probe-B" "$B"
python "$TOOLS/instrument.py" "$LAB/probe-A"
python "$TOOLS/instrument.py" "$LAB/probe-B"
for dir in "$LAB"/probe-* "$LAB"/clean-*; do
    git -C "$dir" status --short
    (cd "$dir" && python -c 'import vllm_ascend as a, vllm as v; print(a.__file__, v.__file__)')
done
(cd "$LAB/clean-B" && python -m pytest -q tests/ut/distributed/kv_transfer/kv_p2p/test_hisparse_pd.py)
```

Use A on P throughout. The only permitted probe changes are to the D Pull worker and the example proxy. Check that the plugin and worker actually load from each active checkout, including spawned workers. Supply the site's compatible native extension build to each checkout. Keep shared packages fixed. Do not combine this change with other patches.

## Start the services

Source the site's CANN, HCCL and MemFabric setup on each node. Verify free devices, network interfaces, available host pages and port ownership. Use the working local launch manager. The Bash commands below give the workload settings. Set `MODEL`, `P_IP` and `D_IP` for the site. Save stdout and stderr from all ranks as unbuffered, plain INFO logs in fresh files. Use a separate log for the proxy. Avoid log rotation and other traffic.

```bash
export PYTHONUNBUFFERED=1
export PYTHONPATH="$TREE${PYTHONPATH:+:$PYTHONPATH}"
cd "$TREE"
common=(serve "$MODEL" --served-model-name glm-ab --tensor-parallel-size 16
    --data-parallel-size 1 --enable-expert-parallel --block-size 128
    --max-model-len 34816 --max-num-batched-tokens 4096 --max-num-seqs 32
    --enable-prefix-caching --quantization ascend --kv-cache-dtype int8
    --seed 1234 --stream-interval 1 --enable-prompt-tokens-details)
```

Use TP16, DP1 and PP/PCP/DCP1 on both nodes. Keep the same graph settings, CPU affinity and memory limits. Disable speculation. Check option names against the installed CLI. If cached-token reporting is unavailable, document that gap and verify actual P hits separately.

On P, use ordinary SFA with a single token-fused MLA source and no HiSparse connector.

```bash
vllm "${common[@]}" --host "$P_IP" --port 8001 \
    --attention-config '{"indexer_kv_dtype":"int8"}' \
    --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":28000,"kv_connector_extra_config":{"transfer_backend":"memfabric","use_layerwise":false}}'
```

On D, choose `TREE="$LAB/$phase-$arm"` before running the common setup. Use a fixed, sufficient Host pool. The example uses 64 GiB. Confirm actual capacity and hardware-specific allocation options before timing.

```bash
vllm "${common[@]}" --host "$D_IP" --port 8002 \
    --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
    --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true}}' \
    --kv-transfer-config '{
      "kv_connector":"MultiConnector","kv_role":"kv_consumer",
      "kv_connector_extra_config":{"connectors":[
        {"kv_connector":"HiSparseConnector","kv_role":"kv_consumer",
         "kv_connector_extra_config":{"host_pool_gib":64}},
        {"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":28100,
         "kv_connector_extra_config":{"transfer_backend":"memfabric","use_layerwise":false,"pull_transfer_mode":"request"}}
      ]}}' >"$D_LOG" 2>&1
```

After P and D are healthy, launch this proxy from the same D tree in another process.

```bash
python "$TREE/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" \
    --host 127.0.0.1 --port 8000 --prefiller-hosts "$P_IP" --prefiller-ports 8001 \
    --decoder-hosts "$D_IP" --decoder-ports 8002 >"$PROXY_LOG" 2>&1
```

## Run the quick comparison

Use this branch's current driver and report together. Keep the two serving revisions pinned as shown above. Run the plan command before allocating devices. It prints the activation order and sends no requests.

```bash
python "$TOOLS/run.py" --plan
```

1. Start P once on A. For each table row set `phase` to `probe` or `clean` and `arm` to `A` or `B`. Set `TREE="$LAB/$phase-$arm"`, `D_LOG="$OUT/$phase-$arm.d.log"` and `PROXY_LOG="$OUT/$phase-$arm.proxy.log"` **before** launching D and its proxy. Use fresh shells or remove the previous checkout from the import path. Confirm both services are healthy.
2. Run the following command once on D for that row. Reuse `OUT` across all four rows. Quick mode handles repetitions internally. Omit `--round`.

    ```bash
    python "$TOOLS/run.py" --mode quick --phase "$phase" --arm "$arm" \
        --decode-log "$D_LOG" --proxy-log "$PROXY_LOG" --out "$OUT"
    ```

3. Drain requests before moving to the next row. Use the local manager to stop only the D and proxy processes started for that row. Verify P health and the new D handshake. Keep P, card allocations and launch settings fixed.
4. Once all four rows finish, generate the summaries below. Run `report.py` from the same tools directory used for collection.

Each deployment warms up once at each input length. Within a pair, the model, sampling settings, request IDs and prompt tokens match. Each deployment sends a fresh `cache_salt` so the long-lived P instance cannot reuse the other arm's prompts. The input digest excludes only the salt. Confirm that the serving stack honors it. Check actual cached lengths, retries, recomputes, memory pressure, token parity and failed transfers. Stop and diagnose unexpected hits. Check that IDs 1000 through 7999 are ordinary vocabulary IDs for the local model.

Inspect the first cold probe immediately. If the worker sees no shared token-fused mappings, check the layout and loaded paths. Flat or split MLA, Push and single-node inference do not exercise this change. If the deployment genuinely has no reuse, report `NO PATH` with the layout and pair counts. Keep the intended deployment fixed.

The four `quick-<phase>-<arm>.jsonl` files are exclusive and flushed after every wave. To resume, keep completed deployments, archive the incomplete file and its logs outside `OUT`, correct the cause and restart that entire deployment. If a setting changed, repeat the matching arm too. A truncated file cannot produce a complete comparison.

## Read the results

```bash
python "$TOOLS/report.py" "$OUT" >"$OUT/summary.txt"
python "$TOOLS/report.py" "$OUT" --short
```

Check `details.json` for `mode=quick`, six paired waves and 336 measured requests. Keep the JSON, logs and longer summary locally. The four lines describe the 32K case except for the first line, which covers all cases. Times are milliseconds. A/B always means baseline/candidate, including when B ran first. Each latency value is the median across per-wave statistics. Within a wave P95 uses the nearest rank.

- `QUICK` identifies the two-hour plan. `diff` counts unequal token sequences. `warn` covers missing cache evidence, unexpected hits, transfer geometry or reuse problems and a 4K control slowdown above 5%. `reg` counts clean 32K metrics that deteriorate by more than 5% in at least two of three pairs. A single 4K observation is a warning only.
- `PRE` gives CPU preparation P50 A/B, median percentage saved and P95 wins out of two. Timing covers address generation and concatenation before READ. Inspect bucket shapes, bytes, range counts, shared list pairs and READ times in the retained files. `PD` measures P response parsing completion to the first D response bytes at the proxy. `RX` measures D enqueue through receive completion, taking the slowest rank per request. PD and RX are probe P95 changes in percent.
- `TTFT` gives clean P50 A/B followed by P95 A/B from client send to first generated token ID. The proxy forwards the D stream. Keep both pairs of absolute values in the handoff.
- `GAP` measures the first-to-second token interval. `TPOT` divides the time from first to last token by 127 intervals. `RPS` is requests per second over the full wave. Short mode reports median paired percentage changes for P95 GAP, P95 TPOT and RPS. Negative latency changes and positive RPS changes are favorable.

`CHECK` calls for investigation. `REVIEW` means the automated screens passed, including at least 30% median preparation savings and two P95 wins. Verify a handoff or CPU benefit beyond normal variation before making a performance claim. Limit TTFT and throughput conclusions to clean runs. This screen covers cold prompts only.

If blocked, return the phase, arm, wave and first actionable error. Keep all raw data on site.

## Optional full comparison

Use this only when the full matrix is requested. Use a separate empty `OUT`. The full mode preserves the original 20 invocations and 6,840 measured requests. Run `probe` then `clean`, each with rounds `1 AB, 2 BA, 3 AB, 4 BA, 5 AB`. Start both nodes from the same empty cache state for each invocation with a verified drain and prefix reset or fresh services. Use the phase, arm and round from the plan in each driver command.

```bash
python "$TOOLS/run.py" --mode full --plan
python "$TOOLS/run.py" --mode full --phase "$phase" --arm "$arm" --round "$round" \
    --decode-log "$D_LOG" --proxy-log "$PROXY_LOG" --out "$OUT"
# After all 20 invocations
python "$TOOLS/report.py" "$OUT" --mode full >"$OUT/summary.txt"
python "$TOOLS/report.py" "$OUT" --mode full --short
```

Full mode covers 4K and 32K at concurrency 1, 8, 16 and 32 with cold, half and full prefixes. Eight-token primers are outside the measured waves. Expect 240 paired waves. The P95 win and sustained regression thresholds are four of five. The full reader also accepts original untagged round files.
