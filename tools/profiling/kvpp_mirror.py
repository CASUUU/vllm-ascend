# SPDX-License-Identifier: Apache-2.0
"""Joint KVPP scatter and decode ID reuse trials with offline trace analysis."""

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


def arrow(pair):
    return ">".join(f"{x:.2f}" for x in pair)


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


def analyse_rank(path):
    # Standalone main process: worker daemons cannot spawn the analyser's child processes.
    from torch_npu.profiler.profiler import analyse as export

    def traces(path):
        return [p for p in path.rglob("trace_view.json*") if p.is_file() and p.stat().st_size]

    require(path.is_dir(), f"Missing raw trace at {path}")
    if not traces(path):
        export(str(path.resolve()), max_process_number=1)
    files = traces(path)
    require(files, f"Could not export {path}. Retain raw data and rerun analyse only")
    print(*files, flush=True)


def analyse(root, modes=("full", "mirror")):
    for mode in modes:
        for rank in (0, 1):
            analyse_rank(root / f"trace-64-{mode}" / f"rank{rank}")


def run_experiment(bench, experiment, description, *, phases=("plan", "bench"), analyser=None):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--model")
    if experiment == "long-correctness":
        parser.add_argument("--previous", type=Path, help="Local AISBench run directory for the original inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=phases, default="bench")
    parser.add_argument("--devices", help="Optional subset of 0..15, comma-separated")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted bench")
    args = parser.parse_args()
    if args.phase == "analyse":
        summary = json.loads((args.out / "summary.json").read_text())
        if analyser is not None:
            return analyser(args.out, summary)
        record = summary["raw-64"]
        analyse(args.out / record["path"], record.get("modes", ("full", "mirror")))
        return
    args.allowed = allowed_ids(args.devices, os.environ)
    if args.phase == "plan":
        print("Currently idle candidates:", scan(args.allowed))
        return
    require(
        sys.platform == "linux" and args.model and (Path(args.model) / "config.json").is_file(),
        "Requires Linux and a local model",
    )
    identity = dict(
        experiment=experiment,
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
        bench(args, summary)


def main():
    run_experiment(run_combined, "scatter-reuse", __doc__, phases=("plan", "bench", "analyse"))


if __name__ == "__main__":
    main()
