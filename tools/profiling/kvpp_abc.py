# SPDX-License-Identifier: Apache-2.0
"""Phase 4A/B/C only. Run paired offline trials, write local summaries, then exit."""

import argparse
import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from tools.profiling.run_kvpp_trial import check_tokens, prompts, report, require

ABLATIONS = ("full", "read", "index", "rank", "upload", "copy", "active")
REPEATS = 5
D1_MODES = ("cold", "local", "mirror", "fast")
D23_MODES = ("native", "adapter", "reuse", "native_reuse", "adapter_reuse")
MIRROR_MODES = ("mirror", *D23_MODES)


def stream(engine, request_id, prompt, params):
    """Measure engine-visible delta outputs. Never split an aggregated output into fictitious timestamps."""
    tokens, times = [], []
    cached = None
    start = perf_counter()
    engine.add_request(request_id, prompt, params)
    finished = False
    while engine.has_unfinished_requests():
        events = engine.step()
        now = perf_counter()
        for event in events:
            require(event.request_id == request_id, "Unexpected concurrent request")
            finished = event.finished
            if getattr(event, "num_cached_tokens", None) is not None:
                cached = event.num_cached_tokens
            for output in event.outputs:
                if not output.token_ids:
                    continue
                require(len(output.token_ids) == 1 and (not times or now > times[-1]), "Coalesced token output")
                times.append(now)
                tokens.extend(output.token_ids)
    end = perf_counter()
    require(finished and len(tokens) == params.max_tokens and len(tokens) > 1, "Incomplete delta stream")
    return tokens, dict(
        ttft_ms=(times[0] - start) * 1000,
        tpot_ms=(times[-1] - times[0]) * 1000 / (len(tokens) - 1),
        itl_ms=(np.diff(times) * 1000).tolist(),
        e2e_ms=(end - start) * 1000,
        tps=len(tokens) / (end - start),
        cached_tokens=cached,
    )


def aggregate(runs):
    """Keep raw measurements for local review and pool the five sets of token intervals."""
    require(len(runs) == REPEATS, "Missing measured rounds")
    stats = {name: median(r[name] for r in runs) for name in runs[0] if name not in ("itl_ms", "cached_tokens")}
    if "itl_ms" in runs[0]:
        intervals = np.concatenate([r["itl_ms"] for r in runs])
        stats["itl_p50_p95_p99_ms"] = np.percentile(intervals, [50, 95, 99]).tolist()
    return dict(stats, rounds=runs)


def diagnostic(llm, mode, prompt, params, cached):
    """Extra instrumented replay after timing. The readback and peer checks here are not timed."""
    rpc = llm.collective_rpc
    layout = rpc("kvpp_trial_mode", args=(mode, True))
    require(len(layout) == 2 and layout[0] == layout[1], "Rank layout mismatch")
    rpc("kvpp_trial_start_trace")
    answer = llm.generate([prompt], params, use_tqdm=False)[0]
    rows = rpc("kvpp_trial_report")
    traces = rpc("kvpp_trial_trace")
    require(len(traces) == 2 and traces[0] and traces[0] == traces[1], "Rank trace mismatch")
    require(traces[0][0][0] == [cached], "Unexpected initial history length")
    stats = report(rows, "active" if mode in (*D1_MODES, *D23_MODES) else mode, layout[0])
    return list(answer.outputs[0].token_ids), traces[0], stats


def check_audit(rpc):
    audit = rpc("kvpp_trial_audit")
    require(len(audit) == 2 and audit[0] and audit[0] == audit[1], "Timed rank history mismatch")


def timed_case(llm, stage, mode, length, output, sampling, delta_kind, *, clock=False):
    """A uses generate throughput. B uses separate incremental engine runs, with exact APC seeding."""
    shared = stage == "B3"
    batch = prompts(2 if shared else 1, length, shared)
    prompt = batch[-1]

    def params(size, delta=False):
        kwargs = {"output_kind": delta_kind} if delta else {}
        return sampling(temperature=0, ignore_eos=True, max_tokens=size, **kwargs)

    def seed():
        if shared:
            require(llm.reset_prefix_cache(), "Could not reset prefix cache")
            llm.generate(batch[:1], params(1), use_tqdm=False)

    # In 4D, guard the warmup before allowing any timed local-only ID generation.
    guarded = mode in (*D1_MODES, *D23_MODES)
    llm.collective_rpc("kvpp_trial_mode", args=(mode, guarded))
    outputs, runs = [], []
    for i in range(REPEATS + 1):
        if guarded and i == 1:
            llm.collective_rpc("kvpp_trial_mode", args=(mode, False))
        seed()
        if stage == "A":
            options = params(output)
            start = perf_counter()
            answer = llm.generate([prompt], options, use_tqdm=False)[0]
            duration = perf_counter() - start
            tokens = list(answer.outputs[0].token_ids)
            metrics = dict(e2e_ms=duration * 1000, tps=output / duration)
        else:
            tokens, metrics = stream(llm.llm_engine, f"trial-{length}-{i}", prompt, params(output, True))
            if metrics["cached_tokens"] is not None:
                require(metrics["cached_tokens"] == (256 if shared else 0), "Unexpected timed prefix hit")
        require(len(tokens) == output, "Wrong output length")
        outputs.append(tokens)
        if i:
            runs.append(metrics)
    if mode in ("local", "fast", *MIRROR_MODES):
        check_audit(llm.collective_rpc)
    reuse = None
    if mode.endswith("reuse"):
        peers = llm.collective_rpc("kvpp_trial_hits")
        require(len(peers) == 2 and peers[0] == peers[1], "Rank reuse counts disagree")
        hits, steps = reuse = peers[0]
        require(steps > 0 and 0 <= hits <= steps, "Invalid decode reuse counts")
    seed()
    final, trace, diag = diagnostic(llm, mode, prompt, params(output), 256 if shared else 0)
    if reuse is not None:
        diag["reuse"] = reuse
    require(len(final) == output, "Incomplete diagnostic output")
    outputs.append(final)
    if clock:
        # Both modes consume the same extra request to preserve allocation order.
        rpc = llm.collective_rpc
        rpc("kvpp_trial_mode", args=(mode, False))
        if mode in MIRROR_MODES:
            rpc("kvpp_trial_prepare_clock", args=(True,))
        answer = llm.generate([prompt], params(output), use_tqdm=False)[0]
        require(len(answer.outputs[0].token_ids) == output, "Incomplete clock replay")
        outputs.append(list(answer.outputs[0].token_ids))
        if mode in MIRROR_MODES:
            rows = rpc("kvpp_trial_prepare_clock", args=(False,))
            check_audit(rpc)
            require(len(rows) == 2 and all(len(rank) == len(trace) for rank in rows), "Incomplete prepare samples")
            diag["prepare_ns_by_rank"] = rows
    return dict(outputs=outputs, trace=trace, metrics=aggregate(runs), diagnostic=diag)


def capture(llm, mode, path, sampling, *, offline=False):
    path.mkdir(parents=True, exist_ok=True)
    rpc = llm.collective_rpc
    rpc("kvpp_trial_mode", args=(mode, mode in MIRROR_MODES))
    prompt = prompts(1, 384)

    def run():
        result = llm.generate(prompt, sampling(temperature=0, max_tokens=16, ignore_eos=True), use_tqdm=False)
        tokens = list(result[0].outputs[0].token_ids)
        require(len(tokens) == 16, "Profiler request failed")
        return tokens

    warm = run()
    if mode in MIRROR_MODES:
        rpc("kvpp_trial_mode", args=(mode, False))
    rpc("kvpp_trial_profiler", args=(str(path.resolve()), offline))
    try:
        tokens = run()
    finally:
        rpc("kvpp_trial_profiler", args=(None,))
    if mode in MIRROR_MODES:
        check_audit(rpc)
    return {"trace": dict(outputs=[warm, tokens], trace=None)}


def quick_trial(llm, args, sampling, delta):
    """One engine per capacity. Allocation advances between runs, so compare logical histories and tokens."""
    rpc = llm.collective_rpc
    rpc("kvpp_trial_mode", args=("mirror", False))
    timings = rpc("kvpp_scatter_probe")
    require(len(timings) == 2, "Missing rank timing")
    results = {}
    reference = None
    for label in ("full", "mirror", "reuse", "native", "native_reuse", "adapter", "adapter_reuse", "repeat"):
        mode = "full" if label == "repeat" else label
        case = timed_case(llm, "B12", mode, 384, 128, sampling, delta)
        for tokens in case["outputs"]:
            check_tokens(
                [reference] if reference is not None else None, [tokens], mode=label, blocks=args.blocks, profile=False
            )
            reference = tokens
        trace = [(h, q, len(ids)) for h, q, ids, _ in case["trace"]]
        if not results:
            baseline = trace
        require(trace == baseline, "Quick replay history or active count mismatch")
        results[label] = dict(metrics=case["metrics"], diagnostic=case["diagnostic"])
        (args.out / f"quick-{args.blocks}-{label}.json").write_text(json.dumps(results[label]))
    return {"quick": dict(outputs=[], trace=None, timings=timings, results=results)}


def child(args):
    # Import only in the isolated model process.
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        quantization="ascend",
        distributed_executor_backend="mp",
        enforce_eager=True,
        async_scheduling=False,
        max_model_len=4224 if args.stage == "B4" else 512,
        max_num_seqs=16 if args.blocks == 64 else 4,
        max_num_batched_tokens=128,
        block_size=128,
        num_gpu_blocks_override=args.blocks,
        enable_prefix_caching=args.stage == "B3",
        disable_log_stats=not args.stage.startswith("B"),
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.8,
        seed=42,
        additional_config={"enable_kvpp": True},
        worker_extension_cls="tools.profiling.kvpp_trial.TrialWorker",
    )
    if args.mode == "quick":
        return quick_trial(llm, args, SamplingParams, RequestOutputKind.DELTA)
    if args.mode == "probe":
        require(args.blocks == 64 and args.stage == "A", "Probe requires a 64-block scratch layout")
        llm.collective_rpc("kvpp_trial_mode", args=("mirror", False))
        return {"probe": dict(outputs=[], trace=None, timings=llm.collective_rpc("kvpp_scatter_probe"))}
    if args.stage in ("C", "raw"):
        return capture(
            llm, args.mode, args.out / f"trace-{args.blocks}-{args.mode}", SamplingParams, offline=args.stage == "raw"
        )
    stage = "A" if args.stage == "clock" else args.stage
    cases = {"A": [(384, 128), (384, 16)], "B12": [(128, 128), (384, 128)], "B3": [(384, 128)], "B4": [(4096, 128)]}
    return {
        f"{length}x{output}": timed_case(
            llm,
            stage,
            args.mode,
            length,
            output,
            SamplingParams,
            RequestOutputKind.DELTA,
            clock=args.stage == "clock" and output == 128,
        )
        for length, output in cases[stage]
    }


def check(reference, rows, label, blocks):
    require(rows.keys() == reference.keys(), "Mismatched workload set")
    for key, case in rows.items():
        expected = reference[key]
        require(expected["trace"] == case["trace"], f"Forward or physical table mismatch {label} {key}")
        for i, (left, right) in enumerate(zip(expected["outputs"], case["outputs"], strict=True)):
            check_tokens([left], [right], mode=f"{label} {key} round={i}", blocks=blocks, profile=key == "trace")


def compare(modes, key):
    baseline = modes["full"][key]["metrics"]
    metric = "ttft_ms" if "ttft_ms" in baseline else "e2e_ms"
    times = {label: cases[key]["metrics"][metric] for label, cases in modes.items()}
    result = dict(
        full_ms=times["full"],
        repeat_delta_ms=times["repeat"] - times["full"],
        active_delta_ms=times["active"] - times["full"],
        active_tps_pct=100 * (modes["active"][key]["metrics"]["tps"] / baseline["tps"] - 1),
    )
    if metric == "e2e_ms":
        result["adjacent_request_delta_ms"] = {b: times[b] - times[a] for a, b in pairwise(ABLATIONS)}
    else:
        result["active_tpot_delta_ms"] = modes["active"][key]["metrics"]["tpot_ms"] - baseline["tpot_ms"]
    return result


def launch(args, stage, blocks, label, *, env=None):
    mode = "full" if label == "repeat" else label
    name = f"{stage}-{blocks}-{label}"
    print("Starting", name, flush=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        result = Path(tmp) / "paired.json"
        command = [
            sys.executable,
            "-m",
            "tools.profiling.kvpp_abc",
            "--model",
            args.model,
            "--out",
            str(args.out),
            "--stage",
            stage,
            "--blocks",
            str(blocks),
            "--mode",
            mode,
            "--result",
            str(result),
        ]
        with (args.out / f"{name}.log").open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=3600, env=env)
        require(completed.returncode == 0, f"STOP {name}, inspect local log")
        return json.loads(result.read_text())


def group(args, stage, blocks):
    labels = {"A": ("full", "repeat", *ABLATIONS[1:]), "C": ("full", "active")}.get(stage, ("full", "repeat", "active"))
    modes = {}
    for label in labels:
        rows = launch(args, stage, blocks, label)
        if label != "full":
            check(modes["full"], rows, label, blocks)
        modes[label] = rows
    if stage == "C":
        counts = {}
        for mode in labels:
            path = args.out / f"trace-{blocks}-{mode}"
            counts[mode] = sum(1 for p in path.rglob("trace_view.json*") if p.is_file() and p.stat().st_size)
            require(counts[mode] >= 2, f"Check both rank trace exports in {path}")
        return {"traces": counts}
    summary = {key: compare(modes, key) for key in modes["full"]}
    for rows in modes.values():
        for row in rows.values():
            del row["outputs"], row["trace"]
    (args.out / f"{stage}-{blocks}.json").write_text(json.dumps(modes, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Skip completed groups in the same experiment directory")
    parser.add_argument("--stage", choices=("A", "B12", "B3", "B4", "C", "clock", "raw"), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=(*ABLATIONS, *D1_MODES, *D23_MODES, "probe", "quick"), help=argparse.SUPPRESS)
    parser.add_argument("--blocks", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        args.result.write_text(json.dumps(child(args)))
        return
    require((Path(args.model) / "config.json").is_file(), "Need a local model directory")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    checkpoint = args.out / "summary.json"
    manifest = args.out / "run.json"
    identity = dict(
        model=str(Path(args.model).resolve()),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    if args.resume:
        require(json.loads(manifest.read_text()) == identity, "Different model or revision")
    else:
        manifest.write_text(json.dumps(identity))
    summary = json.loads(checkpoint.read_text()) if args.resume and checkpoint.exists() else {}
    for stage in ("A", "B12", "B3", "B4", "C"):
        for blocks in (64, 4096, 256, 1024) if stage == "A" else (64, 4096):
            name = f"{stage}-{blocks}"
            if name in summary:
                continue
            summary[name] = group(args, stage, blocks)
            pending = checkpoint.with_suffix(".tmp")
            pending.write_text(json.dumps(summary, indent=2))
            pending.replace(checkpoint)
            print("PASS", name, json.dumps(summary[name]), flush=True)
    print("ABC complete. Stop here for review.", flush=True)


if __name__ == "__main__":
    main()
