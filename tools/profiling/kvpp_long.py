# SPDX-License-Identifier: Apache-2.0
"""Compare Full with native scatter and ID reuse on independent 128K + 1K requests at concurrency 32."""

import os
from copy import copy
from hashlib import sha256
from time import perf_counter

import numpy as np

from tools.profiling.kvpp_d1 import run_modes, schedule
from tools.profiling.kvpp_mirror import arrow, run_experiment
from tools.profiling.run_kvpp_trial import prompts, report, require

INPUT = 128 * 1024
OUTPUT = 1024
CONCURRENCY = 32
BLOCK_SIZE = 128
CAPACITIES = (36864, 40960, 49152)
SR = "native_reuse"


def stream_batch(engine, batch, params):
    """Time a single simultaneous burst, including queueing. Track actual full-batch decode steps separately."""
    tokens = [[] for _ in batch]
    times = [[] for _ in batch]
    finished = set()
    intervals = []
    active = []
    start = perf_counter()
    for i, prompt in enumerate(batch):
        engine.add_request(str(i), prompt, params)
    previous = start
    while engine.has_unfinished_requests():
        events = engine.step()
        now = perf_counter()
        decoded = 0
        blocks = 0
        for event in events:
            i = int(event.request_id)
            require(0 <= i < len(batch) and i not in finished, "Unexpected request in long burst")
            require(getattr(event, "num_cached_tokens", None) in (0, None), "Unexpected prefix hit")
            for out in event.outputs:
                if not out.token_ids:
                    continue
                require(len(out.token_ids) == 1 and (not times[i] or times[i][-1] < now), "Coalesced output")
                if tokens[i]:
                    # The preceding sampled token is the current query and has no KV yet.
                    history = len(batch[i]["prompt_token_ids"]) + len(tokens[i]) - 1
                    blocks += (history + BLOCK_SIZE - 1) // BLOCK_SIZE
                    decoded += 1
                times[i].append(now)
                tokens[i].extend(out.token_ids)
            if event.finished:
                finished.add(i)
        if decoded == len(batch):
            intervals.append(now - previous)
            active.append(blocks)
        previous = now
    elapsed = perf_counter() - start
    require(len(finished) == len(batch) and all(len(r) == params.max_tokens for r in tokens), "Incomplete long burst")
    require(active, "No simultaneous decode step at target concurrency")
    ttft = (np.asarray([row[0] for row in times]) - start) * 1000
    itl = np.diff(np.asarray(times), axis=1) * 1000
    metrics = dict(
        duration_s=elapsed,
        qps=len(batch) / elapsed,
        output_tps=len(batch) * params.max_tokens / elapsed,
        ttft_ms=np.percentile(ttft, [50, 95]).tolist(),
        tpot_ms=np.percentile(itl.mean(axis=1), [50, 95]).tolist(),
        itl_p95_ms=float(np.percentile(itl, 95)),
        c32_steps=len(active),
        c32_tps=len(batch) * len(active) / sum(intervals),
        c32_p95_ms=float(np.percentile(intervals, 95) * 1000),
    )
    return tokens, active, metrics


def measure(llm, args, sampling, delta_kind):
    """Run a checked warmup, then time one burst with no per-step device readbacks or rank collectives for auditing."""
    rpc = llm.collective_rpc
    layout = rpc("kvpp_trial_mode", args=(args.mode, True, True))
    require(len(layout) == 2 and layout[0] == layout[1] and layout[0][0] == args.blocks, "Long layout mismatch")
    warmup = llm.generate(
        prompts(CONCURRENCY, 256), sampling(temperature=0, ignore_eos=True, max_tokens=4), use_tqdm=False
    )
    require(len(warmup) == CONCURRENCY and all(len(x.outputs[0].token_ids) == 4 for x in warmup), "Warmup failed")
    report(rpc("kvpp_trial_report"), "active" if args.mode == SR else "full", layout[0])
    rpc("kvpp_trial_mode", args=(args.mode, False, True))
    batch = prompts(CONCURRENCY, INPUT)
    params = sampling(temperature=0, ignore_eos=True, max_tokens=OUTPUT, output_kind=delta_kind, detokenize=False)
    tokens, active, metrics = stream_batch(llm.llm_engine, batch, params)
    peers = rpc("kvpp_long_report")
    require(len(peers) == 2 and peers[0] == peers[1], "Rank disagreement in long burst")
    worker = peers[0]
    require(worker["active"] == active, "Engine and worker disagree on full-batch history")
    require(max(active) <= args.blocks - 1, "Unexpected block pressure")
    require(worker["prefill"], "No chunked prefill with history")
    metrics["prefill_pct"] = float(np.mean(worker["prefill"])) * 100 / args.blocks
    metrics["prefill_steps"] = len(worker["prefill"])
    if args.mode == SR:
        require(0 <= worker["hits"] <= worker["steps"] and worker["steps"] >= len(active), "Invalid reuse counts")
        metrics["reuse"] = [worker["hits"], worker["steps"]]
    metrics["active_pct"] = [100 * float(x) / args.blocks for x in (min(active), np.mean(active), max(active))]
    metrics["payload_mib"] = (np.mean(active) if args.mode == SR else args.blocks) * layout[0][2] / 2**20
    metrics["output_digest"] = sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()
    trace = [layout[0], worker["schedule"], [list(x.outputs[0].token_ids) for x in warmup]]
    return {"long": dict(outputs=tokens, trace=trace, metrics=metrics)}


def paired_burst(args, job, pair, stop, probe):
    stage, blocks = job
    labels = ("full", SR) if stage == "R1" else (SR, "full")
    run = copy(args)
    run.out = args.out / f"{stage}-{blocks}"
    run.out.mkdir(exist_ok=True)
    rows = run_modes(run, "long", blocks, labels, pair, stop, probe)
    if not rows:
        return None
    full, sr = (rows[name]["long"]["metrics"] for name in ("full", SR))
    require(full["active_pct"] == sr["active_pct"] and full["c32_steps"] == sr["c32_steps"], "Unpaired C32 load")
    return dict(devices=pair, order=labels, full=full, sr=sr)


def brief(summary):
    lines = []
    for blocks in CAPACITIES:
        rounds = [summary[f"{stage}-{blocks}"] for stage in ("R1", "R2")]
        same = rounds[0]["full"]["output_digest"] == rounds[1]["full"]["output_digest"]
        for i, row in enumerate(rounds, 1):
            pair = [row["full"], row["sr"]]
            full, sr = pair
            qps = ">".join(f"{m['qps']:.5f}" for m in pair)
            rates = 100 * (sr["qps"] / full["qps"] - 1)
            steady = 100 * (sr["c32_tps"] / full["c32_tps"] - 1)
            ttft = arrow(m["ttft_ms"][1] / 1000 for m in pair)
            tpot = arrow(m["tpot_ms"][0] for m in pair)
            tail = arrow(m["itl_p95_ms"] for m in pair)
            lines.append(
                f"{blocks} R{i} n{sr['c32_steps']} P/D {sr['prefill_pct']:.1f}/{sr['active_pct'][1]:.1f}% "
                f"QPS {qps} {rates:+.2f}% C32 {steady:+.2f}% TTFT95s {ttft} TPOT50ms {tpot} ITL95ms {tail}"
                + ("" if same else " FULL_DRIFT")
            )
    return "\n".join(lines)


def bench(args, summary):
    require(
        os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "").lower() not in ("1", "true"),
        "Use the model's supported context without overriding length checks",
    )
    required = CONCURRENCY * ((INPUT + OUTPUT + BLOCK_SIZE - 1) // BLOCK_SIZE)
    require(min(CAPACITIES) > required, "Reserve the null block and the entire burst")
    groups = [(stage, size) for stage in ("R1", "R2") for size in CAPACITIES]
    schedule(args, summary, groups=groups, worker=paired_burst)
    result = brief(summary)
    (args.out / "brief.txt").write_text(result + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    run_experiment(bench, "long-c32", __doc__)
