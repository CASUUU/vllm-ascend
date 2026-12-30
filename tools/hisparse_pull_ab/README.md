# HiSparse Host Pull on two A3 machines

Run the complete comparison below. Keep raw results on the machines. Return only the four lines from `report.py --short` and a short exception note if needed. No repository changes or publication are part of the run.

The question is whether reusing a page mapping across layers reduces real Decode CPU preparation and improves the P/D handoff without changing tokens or hurting time to first token (TTFT), time per output token (TPOT) or throughput. The primary case is a cold 32,768-token prompt at concurrency 32. Record every control even if it shows no gain.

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

## Execute every paired round

Run `probe` first and `clean` second. In each phase use five paired rounds with order `1 AB, 2 BA, 3 AB, 4 BA, 5 AB`. For **each arm** start from the same empty cache state on both nodes, using fresh services or a verified drain and prefix reset. Restart D and the proxy on checkout changes. Recreate the P process if a reset cannot guarantee an empty cache. Record readiness and the activation order. Automate this lifecycle with the local manager, stopping only services started for this run.

After health checks, run the following on D once per arm with the matching `phase`, `arm`, `round` and current log paths. Use the same `OUT` for all 20 runs.

```bash
python "$TOOLS/run.py" --phase "$phase" --arm "$arm" --round "$round" \
    --decode-log "$D_LOG" --proxy-log "$PROXY_LOG" --out "$OUT"
```

- The driver warms both lengths, then runs every combination of 4,096 and 32,768 input tokens, concurrency 1, 8, 16 and 32, and cold, half-prefix and full-prefix prompts. Each wave starts all clients together. Greedy generation returns 128 tokens per request. Each primer generates eight tokens outside the measured wave. Check that token IDs 1000 through 7999 are ordinary vocabulary IDs for this model.
- Seeds differ by round, phase, scenario and request. Both arms receive identical prompts and request IDs within each pair. Avoid stale prefixes across arms. A full prompt may need a final page read. Check observed P and D cached lengths, retries, recomputes, memory pressure, token parity and failed transfers in the saved logs.
- Inspect the first cold probe immediately. If the worker sees no shared token-fused mappings, check the model layout and loaded paths. Flat or split MLA, Push and single-node inference do not exercise this optimization. If the intended deployment genuinely has no reuse, report `NO PATH` with the layout and pair counts. Do not substitute a different deployment silently.
- Each file is exclusive and flushed per cell. Keep partial artifacts outside the results directory, correct the cause, then repeat the affected pair with fresh caches. Never fill in missing measurements.

## Read the results

```bash
python "$TOOLS/report.py" "$OUT" >"$OUT/summary.txt"
python "$TOOLS/report.py" "$OUT" --short
```

`details.json` contains all 240 paired cells, including per-round distributions, warnings and regressions. All times are milliseconds. Each latency pair is A/B, with the median across five round statistics. P95 within a round uses the nearest rank. At concurrency one, use the five raw observations to interpret noise.

- `diff` counts unequal output token sequences. `warn` flags cache, geometry or reuse problems. `reg` counts clean cells and metrics with more than 5% deterioration in at least four rounds. Inspect these entries even when aggregate timing improves.
- `PRE` reports bucket preparation P50 A/B, median paired percentage saved and P95 wins out of five. Timing covers descriptor preparation through concatenation and setup before READ. The existing transfer timer starts afterwards. Probe records also track READ duration, ranges, bytes and shared list pairs per bucket. Check matched shapes and page volumes before attributing gains. Physical pointers can differ.
- `PD` measures P response parsing completion to first D response bytes at the proxy. `RX` measures D enqueue through receive completion, taking the slowest rank per request. Both are P95 percentage changes in short mode. Probe logging can perturb them.
- `TTFT` gives clean P50 A/B and P95 A/B from client send to the first generated token ID. This proxy forwards the D stream. `GAP` is the first-to-second token interval. `TPOT` uses the first and last token timestamps divided by 127 intervals. `RPS` is requests per second over the full wave. In short mode GAP and TPOT use P95. Percentage changes use B relative to A, so negative latency and positive RPS changes are favorable.
- `CHECK` calls for investigation. `REVIEW` means the automated screens passed. Require equal outputs, verified cache states, comparable transfers, at least 30% median preparation savings, four P95 wins, and a repeatable handoff or CPU benefit beyond baseline variation with no reproducible service regression. Treat faster preparation alone as a local optimization. Keep TTFT and other service claims tied to the clean measurements.

If blocked, return the phase, round, arm, scenario and first actionable error. Retain logs and both summaries locally. Do not send model data or full traces.
