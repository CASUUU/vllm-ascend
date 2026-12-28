# SPDX-License-Identifier: Apache-2.0
"""Offline KVPP Mirror comparisons. Add --combined for the joint 4D-2/3 experiment."""

import argparse
import json
import math
import os
import subprocess
import sys
from copy import copy
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

if sys.platform == "linux":
    import fcntl

from tools.profiling.kvpp_d1 import GROUPS, allowed_ids, run_modes, scan, schedule
from tools.profiling.run_kvpp_trial import require

SIZES = (64, 256, 1024, 4096)
CLOCK_FIELDS = ("history", "table", "build_ids", "upload_call", "total")


def order(size, round_index):
    # Counterbalance the extra Full-first round across the four sizes.
    return ("full", "mirror") if (SIZES.index(size) + round_index) % 2 == 0 else ("mirror", "full")


def clock_summary(ranks):
    """Median host microseconds by rank and phase. The raw ns samples stay in the local details."""
    result = []
    for rank in ranks:
        phases = {}
        for phase in ("cold", "prefill", "decode"):
            rows = [row[1:] for row in rank if row[0] == phase]
            require(rows and all(len(row) == len(CLOCK_FIELDS) for row in rows), "Missing clock phase")
            phases[phase] = {
                key: round(median(values) / 1000, 3) for key, values in zip(CLOCK_FIELDS, zip(*rows), strict=True)
            }
        result.append(phases)
    return result


def comparison(modes):
    result = {}
    for case, data in modes["mirror"].items():
        full, mirror = modes["full"][case]["metrics"], data["metrics"]
        delta = 100 * (mirror["tps"] / full["tps"] - 1)
        row = dict(tps_pct=round(delta, 3), e2e_ms=[full["e2e_ms"], mirror["e2e_ms"]])
        if "ttft_ms" in full:
            row["ttft_ms"] = [full["ttft_ms"], mirror["ttft_ms"]]
            row["tpot_ms"] = [full["tpot_ms"], mirror["tpot_ms"]]
            row["itl_p95_ms"] = [m["itl_p50_p95_p99_ms"][1] for m in (full, mirror)]
        elif case == "384x128":
            row["prepare_us"] = clock_summary(data["diagnostic"]["prepare_ns_by_rank"])
        result[case] = row
    return result


def paired_group(args, job, pair, stop, probe):
    stage, size = job
    rounds = []
    for index in range(3 if stage == "A" else 1):
        run = copy(args)
        run.out = args.out / f"{stage}-{size}-r{index + 1}"
        run.out.mkdir(exist_ok=True)
        if stage == "raw":
            run.out = Path(mkdtemp(dir=run.out))
        labels = order(size, index)
        workload = "clock" if stage in ("A", "serial") else stage
        modes = run_modes(run, workload, size, labels, pair, stop, probe)
        if not modes:
            return None
        if stage == "raw":
            return dict(devices=pair, path=str(run.out.relative_to(args.out)))
        rounds.append(dict(order=labels, cases=comparison(modes)))
    return dict(devices=pair, rounds=rounds)


def arrow(pair):
    return ">".join(f"{x:.2f}" for x in pair)


def brief(summary):
    lines = []
    for size in SIZES:
        rounds = summary[f"A-{size}"]["rounds"]
        cases = [r["cases"]["384x128"] for r in rounds]
        pct = [case["tps_pct"] for case in cases]
        short = median(r["cases"]["384x16"]["tps_pct"] for r in rounds)
        samples = [rank["decode"] for case in cases for rank in case["prepare_us"]]
        costs = "/".join(f"{median(row[key] for row in samples):.1f}" for key in CLOCK_FIELDS)
        values = "/".join(f"{v:+.2f}" for v in pct)
        lines.append(f"A{size} {values}% median {median(pct):+.2f}% short {short:+.2f}% prep_us {costs}")
    for size in (64, 4096):
        rows = [
            summary[f"{group}-{size}"]["rounds"][0]["cases"][case]
            for group, case in (("B12", "128x128"), ("B12", "384x128"), ("B3", "384x128"), ("B4", "4096x128"))
        ]
        ttft = " ".join(arrow(row["ttft_ms"]) for row in rows)
        lines.append(f"B{size} TTFT {ttft} TPOT {arrow(rows[1]['tpot_ms'])} P95 {arrow(rows[1]['itl_p95_ms'])}")
    if "serial-64" in summary:
        row = summary["serial-64"]["rounds"][0]["cases"]["384x128"]
        lines.append(f"Serial64 {row['tps_pct']:+.2f}% E2E {arrow(row['e2e_ms'])}")
    return "\n".join(lines)


def select_scatter(ranks):
    """Pick a single experimental operator before running any paired comparisons."""
    require(len(ranks) == 2, "Missing rank timings")
    costs = {}
    for name in ("mirror", "native", "adapter"):
        values = [rank[name] for rank in ranks]
        require(all(math.isfinite(x) and x > 0 for x in values), "Invalid scatter measurement")
        costs[name] = median(values)
    return min(("native", "adapter"), key=costs.__getitem__), costs


def combined_group(args, job, pair, stop, probe):
    stage, size = job
    run = copy(args)
    run.out = args.out / f"{stage}-{size}"
    run.out.mkdir(exist_ok=True)
    if stage == "probe":
        rows = run_modes(run, "A", size, ("probe",), pair, stop, probe)
        if not rows:
            return None
        backend, costs = select_scatter(rows["probe"]["probe"]["timings"])
        return dict(devices=pair, backend=backend, scatter_us=costs)

    both = args.backend + "_reuse"
    labels = ("full", "mirror", both)
    workload = stage
    if stage in ("A1", "A2"):
        workload = "clock"
        labels = ("full", "mirror", args.backend, "reuse", both)
        if stage == "A2":
            labels = labels[::-1]
    elif stage == "raw":
        run.out = Path(mkdtemp(dir=run.out))
    rows = run_modes(run, workload, size, labels, pair, stop, probe)
    if not rows:
        return None
    if stage == "raw":
        return dict(devices=pair, path=str(run.out.relative_to(args.out)), modes=labels)
    cases = {}
    for label in labels:
        if label == "full":
            continue
        cases[label] = comparison({"full": rows["full"], "mirror": rows[label]})
        if workload == "clock":
            case = cases[label]["384x128"]
            diag = rows[label]["384x128"]["diagnostic"]
            case["prepare_us"] = median(rank["decode"]["total"] for rank in case["prepare_us"])
            case["scatter_us"] = diag["scatter"]
            if label.endswith("reuse"):
                case["hits"] = diag["reuse"]
    return dict(devices=pair, order=labels, cases=cases)


def combined_brief(summary):
    probe = summary["probe-64"]
    backend = probe["backend"]
    both = backend + "_reuse"
    costs = "/".join(f"{probe['scatter_us'][key]:.1f}" for key in ("mirror", "native", "adapter"))
    lines = [f"Probe us M/native/adapter {costs} S={backend}"]
    for size in SIZES:
        runs = [summary[f"A{n}-{size}"]["cases"] for n in (1, 2)]
        rows = [{k: v["384x128"] for k, v in run.items()} for run in runs]
        pct = "/".join(f"{median(row[k]['tps_pct'] for row in rows):+.2f}" for k in ("mirror", backend, "reuse", both))
        repeats = "/".join(f"{row[both]['tps_pct']:+.2f}" for row in rows)
        short = median(run[both]["384x16"]["tps_pct"] for run in runs)
        hits, steps = (sum(values) for values in zip(*(row[both]["hits"] for row in rows), strict=True))
        prep = arrow(median(row[k]["prepare_us"] for row in rows) for k in ("mirror", both))
        scatter = arrow(median(row[k]["scatter_us"] for row in rows) for k in ("mirror", both))
        lines.append(
            f"A{size} M/S/R/SR {pct}% SR {repeats} short {short:+.2f}% "
            f"hits {hits}/{steps} prep {prep} scatter {scatter}"
        )
    for size in (64, 4096):
        rows = [
            summary[f"{group}-{size}"]["cases"][both][case]
            for group, case in (("B12", "128x128"), ("B12", "384x128"), ("B3", "384x128"), ("B4", "4096x128"))
        ]
        ttft = " ".join(arrow(row["ttft_ms"]) for row in rows)
        lines.append(f"B{size} TTFT {ttft} TPOT {arrow(rows[1]['tpot_ms'])} P95 {arrow(rows[1]['itl_p95_ms'])}")
    return "\n".join(lines)


def quick_group(args, job, pair, stop, probe):
    _, size = job
    modes = run_modes(args, "B12", size, ("quick",), pair, stop, probe)
    if not modes:
        return None
    data = modes["quick"]["quick"]
    rows = data["results"]
    _, costs = select_scatter(data["timings"])
    base = rows["full"]["metrics"]
    changes = "/".join(
        f"{100 * (row['metrics']['tps'] / base['tps'] - 1):+.2f}" for k, row in rows.items() if k != "full"
    )
    hit, steps = rows["reuse"]["diagnostic"]["reuse"]
    latency = " ".join(
        arrow(rows[k]["metrics"][key] for k in ("full", "native_reuse", "adapter_reuse"))
        for key in ("ttft_ms", "tpot_ms")
    )
    probe_us = "/".join(f"{costs[k]:.1f}" for k in ("mirror", "native", "adapter"))
    line = f"Q{size} M/R/N/NR/D/DR/F2 {changes}% TTFT TPOT {latency} hits {hit}/{steps} probe {probe_us}"
    return dict(devices=pair, line=line)


def run_combined(args, summary):
    schedule(args, summary, groups=[("probe", 64)], worker=combined_group)
    args.backend = summary["probe-64"]["backend"]
    groups = [(stage, size) for stage in ("A1", "A2") for size in SIZES]
    groups.extend((stage, size) for stage, size in GROUPS if stage != "A")
    schedule(args, summary, groups=groups, worker=combined_group)
    message = combined_brief(summary)
    (args.out / "brief.txt").write_text(message + "\n")
    print(message, flush=True)
    schedule(args, summary, groups=[("raw", 64)], worker=combined_group)
    record = summary["raw-64"]
    analyse(args.out / record["path"], record["modes"])


def analyse(root, modes=("full", "mirror")):
    # Standalone main process: worker daemons cannot spawn the analyser's child processes.
    from torch_npu.profiler.profiler import analyse as export

    def traces(path):
        return [p for p in path.rglob("trace_view.json*") if p.is_file() and p.stat().st_size]

    for mode in modes:
        for rank in (0, 1):
            path = root / f"trace-64-{mode}" / f"rank{rank}"
            require(path.is_dir(), f"Missing raw trace for {mode} rank {rank}")

            if not traces(path):
                export(str(path.resolve()), max_process_number=1)
            files = traces(path)
            require(files, f"Could not export {mode} rank {rank}; retain raw data and rerun analyse only")
            print(mode, rank, *files, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("plan", "bench", "serial", "capture", "analyse"), default="bench")
    parser.add_argument("--devices", help="Optional subset of 0..15, comma-separated")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--combined", action="store_true", help="Probe, run 4D-2/3, capture and analyse in one job")
    parser.add_argument("--quick", action="store_true", help="Single-engine screening with streaming 384x128 requests")
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=[64, 4096])
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted bench")
    args = parser.parse_args()
    if args.quick:
        require(not args.combined and args.phase in ("plan", "bench"), "Use --quick separately")
        require(len(set(args.sizes)) == len(args.sizes), "Duplicate sizes")
    if args.phase == "analyse":
        record = json.loads((args.out / "summary.json").read_text())["raw-64"]
        analyse(args.out / record["path"], record.get("modes", ("full", "mirror")))
        return
    require(not args.combined or args.phase in ("plan", "bench"), "--combined includes capture after bench")
    args.allowed = allowed_ids(args.devices, os.environ)
    if args.phase == "plan":
        print("Currently idle candidates:", scan(args.allowed))
        return
    require(
        sys.platform == "linux" and args.model and (Path(args.model) / "config.json").is_file(),
        "Requires Linux and a local model",
    )
    identity = dict(
        experiment="quick" if args.quick else ("scatter-reuse" if args.combined else "mirror-1.5"),
        model=str(Path(args.model).resolve()),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    fresh = args.phase == "bench" and not args.resume
    if fresh:
        args.out.mkdir(parents=True)
    manifest = args.out / "run.json"
    checkpoint = args.out / "summary.json"
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if fresh:
            manifest.write_text(json.dumps(identity))
        else:
            require(json.loads(manifest.read_text()) == identity, "Different experiment, model or revision")
        summary = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        if args.quick:
            schedule(args, summary, groups=[("Q", size) for size in args.sizes], worker=quick_group)
            message = "\n".join(summary[f"Q-{size}"]["line"] for size in args.sizes)
            (args.out / "brief.txt").write_text(message + "\n")
            print(message)
            return
        if args.combined:
            run_combined(args, summary)
            return
        groups = GROUPS
        if args.phase != "bench":
            require(all(f"{s}-{b}" in summary for s, b in GROUPS), "Complete bench first")
            args.jobs = 1
            if args.phase == "serial":
                args.allowed.intersection_update(summary["A-64"]["devices"])
                require(len(args.allowed) == 2, "Original 64 pair outside allowed mask")
                groups = [("serial", 64)]
            else:
                groups = [("raw", 64)]
        schedule(args, summary, groups=groups, worker=paired_group)
        message = brief(summary)
        (args.out / "brief.txt").write_text(message + "\n")
        print(message)


if __name__ == "__main__":
    main()
