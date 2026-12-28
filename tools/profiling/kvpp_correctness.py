# SPDX-License-Identifier: Apache-2.0
"""Diagnose long KVPP output drift on fixed inputs, independently of HTTP and profiling."""

import json
import os
from copy import copy

import numpy as np

from tools.profiling.kvpp_d1 import launch_on_pair, schedule
from tools.profiling.kvpp_long import CAPACITIES, CONCURRENCY, INPUT, OUTPUT, SR, dataset, digest, worker_stats
from tools.profiling.kvpp_mirror import run_experiment
from tools.profiling.run_kvpp_trial import prompts, report, require

MODES = ("full", "native", SR)
PREFIXES = (1, 16, 128, 512, 1024)


def prepare_inputs(args):
    from transformers import AutoTokenizer

    source = args.previous
    if source is None:
        dataset(args)
        source = args.out
    keys = json.loads((source / "inputs.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with (source / "requests.jsonl").open(encoding="utf-8") as f:
        ids = [tokenizer.encode(json.loads(line)["question"], add_special_tokens=False) for line in f]
    require(len(ids) == len(set(keys)) == CONCURRENCY, "Expected 32 distinct inputs")
    require(all(len(row) == INPUT for row in ids) and list(map(digest, ids)) == keys, "Input token IDs changed")
    manifest = args.out / "replay_inputs.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == keys, "Different inputs on resume")
    manifest.write_text(json.dumps(keys))
    np.save(args.out / "prompts.npy", np.asarray(ids, dtype="<i4"), allow_pickle=False)


def replay(llm, args, sampling):
    """One fresh process per observation. No request arrival jitter or performance measurement."""
    shadow = args.stage == "shadow"
    rpc = llm.collective_rpc
    layout = rpc("kvpp_trial_mode", args=(args.mode, True, True))
    require(len(layout) == 2 and layout[0] == layout[1] and layout[0][0] == args.blocks, "Layout mismatch")
    warm = llm.generate(
        prompts(CONCURRENCY, 256), sampling(temperature=0, max_tokens=4, ignore_eos=True), use_tqdm=False
    )
    require(len(warm) == CONCURRENCY and all(len(x.outputs[0].token_ids) == 4 for x in warm), "Warmup failed")
    report(rpc("kvpp_trial_report"), "full" if args.mode == "full" else "active", layout[0])
    inputs = np.load(args.out.parent / "prompts.npy", allow_pickle=False)
    batch = [{"prompt_token_ids": row.tolist()} for row in inputs]
    rpc("kvpp_trial_mode", args=("shadow" if shadow else args.mode, False, True))
    params = sampling(temperature=0, max_tokens=OUTPUT, ignore_eos=True, logprobs=2, detokenize=False)
    outputs = llm.generate(batch, params, use_tqdm=False)
    require(len(outputs) == CONCURRENCY, "Missing requests")
    tokens, margins = [], []
    for row, answer in zip(inputs, outputs, strict=True):
        require(np.array_equal(row, answer.prompt_token_ids), "Changed replay input or request order")
        require(getattr(answer, "num_cached_tokens", 0) in (0, None), "Unexpected cached prompt")
        choice = answer.outputs[0]
        require(len(choice.token_ids) == OUTPUT and len(choice.logprobs) == OUTPUT, "Incomplete generation")
        tokens.append(list(choice.token_ids))
        gaps = []
        for candidates in choice.logprobs:
            top = sorted((float(entry.logprob) for entry in candidates.values()), reverse=True)
            gaps.append(round(top[0] - top[1], 7) if len(top) >= 2 else None)
        margins.append(gaps)
    peers = rpc("kvpp_long_report")
    stats = worker_stats(peers, args.blocks, args.mode == SR, False)
    audit = peers[0]
    if shadow:
        checks = audit["verification"]
        require(checks and min(checks.values()) > 0 and audit["hits"] > 0, "Missing validation coverage")
    return dict(
        tokens=tokens,
        margins=margins,
        layout=layout[0],
        schedule=audit["schedule"],
        shape=audit["shape"],
        ids=audit["ids"],
        verification=audit["verification"],
        c32=stats["c32_steps"],
        reuse=[audit["hits"], audit["steps"]],
    )


def compare(left, right):
    """Retain the first divergence of every request, before autoregressive drift accumulates."""
    a, b = np.asarray(left["tokens"]), np.asarray(right["tokens"])
    require(a.shape == b.shape == (CONCURRENCY, OUTPUT), "Incomplete comparison")
    require(left["layout"] == right["layout"], "Different layouts")
    different = a != b
    first = np.where(different.any(axis=1), different.argmax(axis=1), OUTPUT)
    changes = [
        dict(row=i, step=k, gaps=[left["margins"][i][k], right["margins"][i][k]])
        for i, k in enumerate(first.tolist())
        if k < OUTPUT
    ]
    return dict(
        changed=len(changes),
        prefix_matches=[int((first >= n).sum()) for n in PREFIXES],
        first=sorted(changes, key=lambda x: x["step"]),
        shape_same=left["shape"] == right["shape"],
        schedule_same=left["schedule"] == right["schedule"],
        ids_same=left["ids"] == right["ids"],
    )


def one(args, pair, stop, probe, stage, blocks, mode):
    """Checkpoint even a divergent observation. Only reuse it on the same device pair."""
    path = args.out / f"{stage}-{mode}-{pair[0]}-{pair[1]}.json"
    if path.exists():
        return json.loads(path.read_text())
    row = launch_on_pair(args, stage, blocks, mode, pair, stop, probe)
    if row is not None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
    return row


def group(args, job, pair, stop, probe):
    stage, blocks = job
    run = copy(args)
    run.out = args.out / f"{stage}-{blocks}"
    run.out.mkdir(exist_ok=True)
    if stage == "C":
        row = one(run, pair, stop, probe, "shadow", blocks, SR)
        if row is None:
            return None
        return dict(devices=pair, checks=row["verification"], reuse=row["reuse"], c32=row["c32"])
    data = {}
    for number, order in enumerate((MODES, MODES[::-1]), 1):
        for mode in order:
            row = one(run, pair, stop, probe, f"replay{number}", blocks, mode)
            if row is None:
                return None
            data[mode, number] = row
    pairs = {mode: compare(data[mode, 1], data[mode, 2]) for mode in MODES}
    for number in (1, 2):
        for name, left, right in (("FN", "full", "native"), ("FS", "full", SR), ("NS", "native", SR)):
            pairs[f"{name}{number}"] = compare(data[left, number], data[right, number])
    return dict(devices=pair, comparisons=pairs)


def brief(summary):
    lines = []
    for blocks in CAPACITIES:
        b = summary.get(f"B-{blocks}")
        c = summary.get(f"C-{blocks}")
        if b:
            pairs = b["comparisons"]
            changes = "/".join(str(v["changed"]) for v in pairs.values())
            shapes = sum(not v["shape_same"] for v in pairs.values())
            schedules = sum(not v["schedule_same"] for v in pairs.values())
            ids = sum(not pairs[k]["ids_same"] for k in ("NS1", "NS2"))
            first = [step for v in pairs.values() for step in v["first"]]
            gap = min(first, key=lambda x: x["step"]) if first else None
            lines.append(f"B{blocks} diff {changes} shape/schedule/NSids {shapes}/{schedules}/{ids} first {gap}")
        if c:
            check = c["checks"]
            counts = "/".join(str(check[key]) for key in ("prefill", "mixed", "decode", "boundary"))
            lines.append(f"C{blocks} verified {check['verified']} P/M/D/boundary {counts} hits {c['reuse']}")
    return "\n".join(lines)


def bench(args, summary):
    require(os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "").lower() not in ("1", "true"), "Unsafe context override")
    jobs = [(stage, size) for size in CAPACITIES for stage in ("B", "C")]
    if any(f"{stage}-{size}" not in summary for stage, size in jobs):
        prepare_inputs(args)
    failures = {}
    try:
        schedule(args, summary, groups=jobs, worker=group, failures=failures)
    finally:
        (args.out / "failures.json").write_text(json.dumps(failures))
        text = brief(summary)
        (args.out / "brief.txt").write_text(text + "\n")
        print(text, flush=True)
    require(not failures, f"Incomplete groups {list(failures)}. See failures.json and resume after diagnosis")
    review = any(
        v["changed"] or not v["schedule_same"] or (key.startswith("NS") and not v["ids_same"])
        for size in CAPACITIES
        for key, v in summary[f"B-{size}"]["comparisons"].items()
    )
    print("REVIEW REQUIRED: divergence detected" if review else "All paired checks matched", flush=True)


if __name__ == "__main__":
    run_experiment(bench, "long-correctness", __doc__)
