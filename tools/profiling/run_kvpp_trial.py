# SPDX-License-Identifier: Apache-2.0
"""Run the KVPP TP2 experiment in fresh processes per cache size, without a server."""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

MODES = ("full", "active", "auto")
DIAGNOSTICS = ("profile", "plain", "sync", "zero", "off", "margin", "replay")


def prompts(count, length, shared=False):
    rng = random.Random(42)
    prefix = rng.choices(range(1000, 9000), k=256) if shared else []
    return [{"prompt_token_ids": prefix + rng.choices(range(1000, 9000), k=length - len(prefix))} for _ in range(count)]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_tokens(expected, tokens, *, mode, blocks, profile):
    """Identify the first divergence without writing prompts or generated IDs to the log."""
    if expected is None or tokens == expected:
        return
    differences = [
        (step, request)
        for request, (reference, result) in enumerate(zip(expected, tokens, strict=True))
        for step, (a, b) in enumerate(zip(reference, result, strict=True))
        if a != b
    ]
    step, request = min(differences)
    raise RuntimeError(
        f"Token mismatch: mode={mode} blocks={blocks} C={len(tokens)} profile={profile} "
        f"request_0based={request} output_step_0based={step} differing_positions={len(differences)}"
    )


def report(peers, mode, layout):
    capacity, layers, width = layout
    a, b = peers
    require(a and len(a) == len(b), "Missing rank samples")
    for left, right in zip(a, b, strict=True):
        for key in ("active", "calls", "payload", "selected", "decode", "refs"):
            require(left[key] == right[key], f"Ranks disagree on {key}")
        active = left["active"]
        selected = active > 0 and (mode in ("active", "validate") or (mode == "auto" and active / capacity < 0.30))
        require(left["selected"] == selected, "Wrong branch")
        require(left["calls"] == (layers if active else 0), "Unexpected broadcast count")
        expected = (active if selected else capacity) * width if active else 0
        require(left["payload"] == expected, "Wrong payload")
        if mode == "validate":
            require(left["verified"] == right["verified"] == left["calls"], "Unverified bytes")
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x["decode"] and x["active"]]
    require(pairs, "No decode samples")
    return dict(
        n=len(pairs),
        ratio=mean(x["active"] / capacity for x, y in pairs),
        mib=mean(x["payload"] for x, y in pairs) / 2**20,
        bcast=mean(x["broadcast_us"] for x, y in pairs),
        wait=mean(x["host_wait_us"] for x, y in pairs),
        prep=mean(x["prepare_us"] for x, y in pairs),
        gather=mean(x["gather_us"] + y["gather_us"] for x, y in pairs),
        scatter=mean(x["scatter_us"] + y["scatter_us"] for x, y in pairs),
        selected=sum(x["selected"] for x, y in pairs),
        shared=any(x["refs"] > x["active"] for x in a),
        cold=any(not x["active"] for x in a),
    )


def compare_runs(first, other):
    """Report only first differences per request, without token values or physical IDs."""
    tokens, trace, margins = first
    current, steps, scores = other
    changes = []
    for row, (left, right) in enumerate(zip(tokens, current, strict=True)):
        for pos, (a, b) in enumerate(zip(left, right, strict=True)):
            if a != b:
                changes.append((pos, row))
                break
    result = {"requests": len(changes)}
    if trace:
        result["schedule_shape_same"] = [step[:2] for step in trace] == [step[:2] for step in steps]
        result["block_sets_same"] = [step[2] for step in trace] == [step[2] for step in steps]
    if changes:
        pos, row = min(changes)
        result.update(request=row, step=pos)
        if margins:
            result["gaps"] = [margins[row][pos], scores[row][pos]]
    return result


def diagnose(llm, case, sampling_params):
    """Compare fresh C12 full baselines, or replay the original preceding C1/C4 workload."""
    runs = []
    profile = case not in ("plain", "off")
    for _ in range(3):
        if case != "off":
            layouts = llm.collective_rpc("kvpp_trial_mode", args=("full", profile))
            if profile:
                llm.collective_rpc("kvpp_trial_diagnose", args=(case,))
        params = sampling_params(
            temperature=0, max_tokens=32, ignore_eos=True, logprobs=2 if case == "margin" else None
        )
        outputs = llm.generate(prompts(12, 384), params, use_tqdm=False)
        tokens = [list(answer.outputs[0].token_ids) for answer in outputs]
        require(len(tokens) == 12 and all(len(row) == 32 for row in tokens), "Incomplete C12 diagnostic")
        trace = []
        if profile:
            report(llm.collective_rpc("kvpp_trial_report"), "full", layouts[0])
            traces = llm.collective_rpc("kvpp_trial_trace")
            require(len(traces) == 2 and traces[0] and traces[0] == traces[1], "Inconsistent rank traces")
            trace = traces[0]
        margins = []
        if case == "margin":
            for answer in outputs:
                gaps = []
                for candidates in answer.outputs[0].logprobs:
                    top = sorted((v.logprob for v in candidates.values()), reverse=True)
                    gaps.append(round(top[0] - top[1], 7) if len(top) > 1 else None)
                margins.append(gaps)
        runs.append((tokens, trace, margins))
    return [compare_runs(runs[0], run) for run in runs[1:]]


def run_child(args):
    # Keep vLLM and device initialization out of the parent and spawned imports.
    from vllm import LLM, SamplingParams

    prefix = args.stage == "prefix"
    size = args.blocks
    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        quantization="ascend",
        distributed_executor_backend="mp",
        enforce_eager=True,
        async_scheduling=False,
        max_model_len=512,
        max_num_seqs=16 if size == 64 else 4,
        max_num_batched_tokens=128,
        block_size=128,
        num_gpu_blocks_override=size,
        enable_prefix_caching=prefix,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.8,
        seed=42,
        additional_config={"enable_kvpp": args.stage != "off"},
        worker_extension_cls="tools.profiling.kvpp_trial.TrialWorker",
    )

    if args.stage in DIAGNOSTICS and args.stage != "replay":
        return diagnose(llm, args.stage, SamplingParams)

    def execute(mode, inputs, output, profile, expected=None):
        layouts = llm.collective_rpc("kvpp_trial_mode", args=(mode, profile))
        require(
            len(layouts) == 2 and layouts[0] == layouts[1] and tuple(layouts[0][:2]) == (size, 3), "Unexpected layout"
        )
        params = SamplingParams(temperature=0, max_tokens=output, ignore_eos=True)
        start = perf_counter()
        answers = llm.generate(inputs, params, use_tqdm=False)
        seconds = perf_counter() - start
        tokens = [list(answer.outputs[0].token_ids) for answer in answers]
        require(len(tokens) == len(inputs) and all(len(t) == output for t in tokens), "Incomplete output")
        summary = report(llm.collective_rpc("kvpp_trial_report"), mode, layouts[0]) if profile else {}
        check_tokens(expected, tokens, mode=mode, blocks=size, profile=profile)
        return tokens, len(tokens) * output / seconds, summary

    if prefix:
        inputs = prompts(2, 384, True)
        shared = False
        baseline = None
        for mode in ("full", "validate", "active", "auto"):
            require(llm.reset_prefix_cache(), "Could not reset prefix cache")
            # Seed reusable full blocks, then submit both users of the prefix together.
            execute(mode, [inputs[0]], 8, True)
            tokens, _, stats = execute(mode, inputs, 16, True, baseline)
            if mode == "full":
                baseline = tokens
            if mode == "validate":
                shared = stats["shared"]
        require(shared, "No shared physical prefix observed")
        print("PASS shared prefix", flush=True)
        return []

    if size == 64:
        for length, c in [(256, 1), (384, 4), (384, 12)]:
            if args.stage == "replay" and c == 12:
                return diagnose(llm, "replay", SamplingParams)
            inputs = prompts(c, length)
            baseline, _, stats = execute("full", inputs, 32, True)
            require(stats["cold"], "No zero-history case")
            # A repeated full run checks deterministic replay before testing either transport.
            for mode in ("full", "validate", "active", "auto"):
                execute(mode, inputs, 32, True, baseline)
                print(f"PASS blocks=64 C={c} mode={mode}", flush=True)
        print("PASS rank IDs / byte comparison / greedy tokens", flush=True)
    results = []
    workloads = [(1, 16)]
    if size == 64:
        workloads.extend((c, 96) for c in (1, 2, 4, 8, 12, 15))
    for c, output in workloads:
        inputs = prompts(c, 384)
        baseline, _, _ = execute("full", inputs, output, False)
        # Warm all paths before collecting throughput. Extra event timing is separate.
        for mode in MODES:
            execute(mode, inputs, output, False, baseline)
        rates = {mode: [] for mode in MODES}
        for r in range(3):
            for mode in MODES[r:] + MODES[:r]:
                _, rate, _ = execute(mode, inputs, output, False, baseline)
                rates[mode].append(rate)
        record = {"blocks": size, "concurrency": c, "output": output}
        for mode in MODES:
            _, _, stats = execute(mode, inputs, output, True, baseline)
            record[mode] = dict(stats, tps=median(rates[mode]), rounds=rates[mode])
        results.append(record)
        print(f"PASS blocks={size} C={c}", flush=True)
    return results


def summarize(records):
    large = next(row for row in records if row["blocks"] == 4096)
    base, active, auto = (large[m] for m in MODES)

    def change(test, ref):
        return f"{100 * (test / ref - 1):+.1f}%" if ref else "n/a"

    print("PASS IDs / bytes / tokens / prefix")
    print(
        f"4096 C1 MiB {base['mib']:.3f}->{active['mib']:.3f} | bcast us {base['bcast']:.0f}->{active['bcast']:.0f}"
        f" | host us {base['wait']:.0f}->{active['wait']:.0f}"
    )
    print(
        f"prep/gather/scatter us {active['prep']:.0f}/{active['gather']:.0f}/{active['scatter']:.0f}"
        f" | tps full {base['tps']:.1f} active {change(active['tps'], base['tps'])}"
        f" auto {change(auto['tps'], base['tps'])}"
    )
    for field, value, label in [("output", 16, "blocks"), ("output", 96, "concurrency")]:
        rows = sorted((r for r in records if r[field] == value), key=lambda r: r[label])
        points = [
            f"{r[label]}/{r['active']['ratio'] * 100:.2f}%/{change(r['active']['tps'], r['full']['tps'])}" for r in rows
        ]
        print(f"{label}/ratio/active_tps_delta", *points)
    high = max(records, key=lambda r: r["active"]["ratio"])
    print(
        "peak auto selected",
        high["auto"]["selected"],
        "/",
        high["auto"]["n"],
        "auto_tps_delta",
        change(high["auto"]["tps"], high["full"]["tps"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true", help="Isolate C12 full replay differences, no timing runs")
    parser.add_argument("--stage", choices=["prefix", "run", *DIAGNOSTICS], help=argparse.SUPPRESS)
    parser.add_argument("--blocks", type=int, default=64, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        records = run_child(args)
        args.out.write_text(json.dumps(records, indent=2))
        return
    require((Path(args.model) / "config.json").is_file(), "Need a local weight directory")
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    stages = (
        [(case, 64) for case in DIAGNOSTICS]
        if args.diagnose
        else [("prefix", 64), ("run", 64), ("run", 256), ("run", 1024), ("run", 4096)]
    )
    for stage, blocks in stages:
        path = args.out / f"{stage}-{blocks}.json"
        print("Starting", path.stem, flush=True)
        with path.with_suffix(".log").open("w") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.profiling.run_kvpp_trial",
                    "--model",
                    args.model,
                    "--stage",
                    stage,
                    "--blocks",
                    str(blocks),
                    "--out",
                    str(path),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=3600,
            )
        require(proc.returncode == 0, f"STOP {path.stem}, inspect local log before retrying")
        rows = json.loads(path.read_text())
        if args.diagnose:
            diff = next((r for r in rows if r["requests"]), None)
            counts = "/".join(str(r["requests"]) for r in rows)
            flags = ""
            if "schedule_shape_same" in rows[0]:
                flags = " same_shape/ids=" + "/".join(
                    str(int(all(r[key] for r in rows))) for key in ("schedule_shape_same", "block_sets_same")
                )
            first = f" first={diff['request']},{diff['step']}" if diff else ""
            gaps = f" gaps={diff['gaps']}" if diff and "gaps" in diff else ""
            print(f"DIAG {stage} changed={counts}{flags}{first}{gaps}", flush=True)
        else:
            records.extend(rows)
    if not args.diagnose:
        summarize(records)


if __name__ == "__main__":
    main()
