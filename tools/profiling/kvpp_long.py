# SPDX-License-Identifier: Apache-2.0
"""Run paired AISBench bursts and separate KVPP captures at 128K + 1K, concurrency 32."""

import json
import os
import random
import shutil
import subprocess
from copy import copy
from hashlib import sha256

import numpy as np

from tools.profiling.kvpp_d1 import run_modes, schedule
from tools.profiling.kvpp_mirror import analyse_rank, arrow, run_experiment
from tools.profiling.run_kvpp_trial import require

INPUT = 128 * 1024
OUTPUT = 1024
CONCURRENCY = 32
BLOCK_SIZE = 128
CAPACITIES = (36864, 40960, 49152)
SR = "native_reuse"


def digest(ids):
    return sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def dataset(args):
    """Create one shared deterministic text workload and verify the exact tokenizer round trip."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    words = ["north", "east", "west", "south", "lake", "shore", "green", "rain", "wind", "forest", "hill", "river"]
    rng = random.Random(42)
    keys = []
    tmp = args.out / "requests.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for _ in range(CONCURRENCY):
            text = " ".join(rng.choices(words, k=INPUT + 128))
            ids = tokenizer.encode(text, add_special_tokens=False)[:INPUT]
            text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
            require(len(ids) == INPUT and tokenizer.encode(text, add_special_tokens=False) == ids, "Bad token length")
            keys.append(digest(ids))
            print(json.dumps(dict(question=text, answer="")), file=f)
    require(len(set(keys)) == CONCURRENCY, "Duplicate prompt")
    manifest = args.out / "inputs.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == keys, "Input IDs changed on resume")
    tmp.replace(args.out / "requests.jsonl")
    manifest.write_text(json.dumps(keys))


def worker_stats(peers, blocks, selected, capture):
    """Check the two TP ranks in each run. Only rank zero contributes host intervals."""
    require(len(peers) == 2, "Expected two ranks")
    intervals, _ = (peer.pop("intervals_ns") for peer in peers)
    worker = peers[0]
    require(worker == peers[1], "Rank disagreement in long burst")
    require(worker["windows"] == ({"prefill": 8, "decode": 8} if capture else {}), "Incomplete trace windows")
    active = worker["active"]
    require(active and intervals and min(intervals) > 0, "No simultaneous decode interval at target concurrency")
    low = CONCURRENCY * (INPUT // BLOCK_SIZE)
    high = CONCURRENCY * ((INPUT + OUTPUT) // BLOCK_SIZE)
    require(low <= min(active) <= max(active) <= high < blocks, "Unexpected full-batch history")
    require(worker["prefill"], "No chunked prefill with history")
    metrics = dict(
        schedule=worker["schedule"],
        prefill_pct=float(np.mean(worker["prefill"])) * 100 / blocks,
        prefill_steps=len(worker["prefill"]),
        active_pct=[100 * float(x) / blocks for x in (min(active), np.mean(active), max(active))],
        c32_steps=len(active),
        c32_tps=CONCURRENCY * len(intervals) * 1e9 / sum(intervals),
        c32_p95_ms=float(np.percentile(intervals, 95)) / 1e6,
        windows=worker["windows"],
    )
    if selected:
        require(0 <= worker["hits"] <= worker["steps"] and worker["steps"] >= len(active), "Invalid reuse counts")
        metrics["reuse"] = [worker["hits"], worker["steps"]]
    return metrics


def paired_burst(args, job, pair, stop, probe):
    stage, blocks = job
    labels = (SR, "full") if stage == "R2" else ("full", SR)
    run = copy(args)
    run.out = args.out / f"{stage}-{blocks}"
    run.out.mkdir(exist_ok=True)
    rows = run_modes(run, "long_trace" if stage == "trace" else "long", blocks, labels, pair, stop, probe)
    if not rows:
        return None
    full, sr = (rows[name]["long"]["metrics"] for name in ("full", SR))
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
                f"{blocks} R{i} n{full['c32_steps']}>{sr['c32_steps']} "
                f"P/D {sr['prefill_pct']:.1f}/{sr['active_pct'][1]:.1f}% "
                f"QPS {qps} {rates:+.2f}% C32 {steady:+.2f}% TTFT95s {ttft} TPOT50ms {tpot} ITL95ms {tail}"
                + ("" if full["schedule"] == sr["schedule"] else " SCHED_DIFF")
                + ("" if same else " FULL_DRIFT")
            )
    return "\n".join(lines)


def analyse(root, summary):
    for blocks in CAPACITIES:
        name = f"trace-{blocks}"
        for mode in ("full", "sr"):
            directory = root / name / summary[name][mode]["directory"]
            for phase in ("prefill", "decode"):
                for rank in (0, 1):
                    analyse_rank(directory / phase / f"rank{rank}")
    print("Exported all 24 rank windows", flush=True)


def bench(args, summary):
    require(
        os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "").lower() not in ("1", "true"),
        "Use the model's supported context without overriding length checks",
    )
    required = CONCURRENCY * ((INPUT + OUTPUT + BLOCK_SIZE - 1) // BLOCK_SIZE)
    require(min(CAPACITIES) > required, "Reserve the null block and the entire burst")
    groups = [(stage, size) for stage in ("R1", "R2") for size in CAPACITIES]
    traces = [("trace", size) for size in CAPACITIES]
    if any(f"{stage}-{size}" not in summary for stage, size in groups + traces):
        require(shutil.which("ais_bench"), "Install AISBench in the benchmark environment")
        help_text = subprocess.check_output(["ais_bench", "--help"], text=True)
        require("--num-warmups" in help_text, "AISBench must support disabling client warmup")
        dataset(args)
    schedule(args, summary, groups=groups, worker=paired_burst)
    result = brief(summary)
    (args.out / "brief.txt").write_text(result + "\n")
    print(result, flush=True)
    schedule(args, summary, groups=traces, worker=paired_burst)
    analyse(args.out, summary)


if __name__ == "__main__":
    run_experiment(bench, "aisbench-c32", __doc__, phases=("plan", "bench", "analyse"), analyser=analyse)
