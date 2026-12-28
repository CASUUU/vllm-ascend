# SPDX-License-Identifier: Apache-2.0
"""Phase 4D-1. One independent TP2 engine at a time per idle A3 pair."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic, sleep

import regex as re

from tools.profiling.kvpp_abc import D1_MODES, check, launch, require

if sys.platform == "linux":
    import fcntl


GROUPS = [
    (stage, size)
    for stage in ("A", "B12", "B4", "B3")
    for size in ((64, 1024, 4096, 256) if stage == "A" else (64, 4096))
]
# An idle A3 chip can already have ~3 GiB of driver reservations.
IDLE_HBM_MB = 4096


def allowed_ids(mask, environ):
    allowed = set(range(16))
    for value in (mask, environ.get("ASCEND_VISIBLE_DEVICES"), environ.get("ASCEND_RT_VISIBLE_DEVICES")):
        if value is None or value == "all":
            continue
        require(re.fullmatch(r"\d+(,\d+)*", value) is not None, "Expected comma-separated visible device IDs")
        allowed.intersection_update(map(int, value.split(",")))
    require(len(allowed) >= 2, "No permitted TP2 pair")
    return allowed


def idle_pairs(mapping, status, allowed):
    """Require positive idle evidence for both chips. Reject ambiguous container renumbering."""
    header = next((s for s in mapping.splitlines() if "Chip Logic ID" in s), "")
    require("NPU ID" in header and "Chip ID" in header, "Unknown npu-smi info -m format")
    has_phy = "Chip Phy-ID" in header
    ids = {}
    for line in mapping.splitlines():
        fields = line.split()
        if len(fields) < 4 or not all(s.isdecimal() for s in fields[:3]):
            continue
        card, chip, logic = map(int, fields[:3])
        if has_phy:
            require(fields[3] == str(logic), "Remapped devices: require a verified host-ID mapping")
        require((card, chip) not in ids and logic not in ids.values(), "Duplicate NPU mapping")
        ids[card, chip] = logic
    require(ids and "HBM-Usage" in status and "Process id" in status, "Missing device or process inventory")
    require(has_phy or "Phy-ID" in status, "Cannot verify host physical IDs")
    idle, busy, healthy = set(), set(), set()
    current = None
    process_table = False
    for line in status.splitlines():
        cols = [s.strip() for s in line.strip().strip("|").split("|")]
        if "Process id" in line:
            process_table = True
        elif process_table:
            empty = re.fullmatch(r"No running processes found in NPU\s+(\d+)\.?", cols[0])
            if empty:
                idle.add(int(empty[1]))
            elif cols[0].split() and cols[0].split()[0].isdecimal():
                busy.add(int(cols[0].split()[0]))
        elif len(cols) >= 3 and cols[0] and cols[0][0].isdigit():
            first = cols[0].split()
            if ":" not in cols[1]:
                current = int(first[0]) if cols[1] == "OK" else None
                continue
            key = current, int(first[0])
            current = None
            if key not in ids:
                continue
            if (not has_phy and len(first) < 2) or (len(first) > 1 and first[1] != str(ids[key])):
                raise RuntimeError("Bus row disagrees with chip mapping")
            usage = re.fullmatch(r"0\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", cols[2])
            if usage and int(usage[1]) <= IDLE_HBM_MB and int(usage[2]) >= 60000:
                healthy.add(key)
    require(idle or busy, "Cannot verify per-card processes")
    pairs = []
    for card in sorted(idle - busy):
        keys = [(card, 0), (card, 1)]
        if all(key in healthy and ids[key] in allowed for key in keys):
            pairs.append(tuple(ids[key] for key in keys))
    return pairs


def scan(allowed):
    def smi(*options):
        return subprocess.check_output(["npu-smi", "info", *options], text=True, timeout=15)

    return idle_pairs(smi("-m"), smi(), allowed)


def reserve(pair, stack):
    """Cooperate with other launchers sharing this host lock directory."""
    for device in sorted(pair):
        fd = os.open(f"/tmp/kvpp-d1-{device}.lock", os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        stack.callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def summarize(modes):
    summary = {}
    for case in modes["full"]:
        metrics = {label: rows[case]["metrics"] for label, rows in modes.items()}
        base = metrics["full"]
        delta = {label: round(100 * (data["tps"] / base["tps"] - 1), 2) for label, data in metrics.items()}
        values = {"tps_pct_vs_full": delta}
        if "ttft_ms" in base:
            for key in ("ttft_ms", "tpot_ms"):
                values[key] = [round(data[key], 3) for data in metrics.values()]
            values["itl_p95_ms"] = [round(data["itl_p50_p95_p99_ms"][1], 3) for data in metrics.values()]
        else:
            values["step_ms_per_request"] = {
                after: round(metrics[after]["e2e_ms"] - metrics[before]["e2e_ms"], 3)
                for before, after in pairwise(("active", *D1_MODES))
            }
        summary[case] = values
    return summary


def brief(summary):
    """Short local handoff. B arrays follow full, active, fast, repeat."""
    lines = []
    for size in (64, 256, 1024, 4096):
        cases = summary[f"A-{size}"]["summary"]
        row = cases["384x128"]
        pct = row["tps_pct_vs_full"]
        steps = "/".join(f"{row['step_ms_per_request'][mode]:+.1f}" for mode in D1_MODES)
        short = cases["384x16"]["tps_pct_vs_full"]["fast"]
        lines.append(
            f"A{size} active/fast/repeat {pct['active']:+.2f}/{pct['fast']:+.2f}/{pct['repeat']:+.2f}% "
            f"steps {steps} ms short {short:+.2f}%"
        )
    for size in (64, 4096):
        cases = summary[f"B12-{size}"]["summary"]
        t2 = cases["384x128"]
        rows = [
            cases["128x128"],
            t2,
            summary[f"B3-{size}"]["summary"]["384x128"],
            summary[f"B4-{size}"]["summary"]["4096x128"],
        ]

        def compare(values):
            return f"{values[0]:.2f}>{values[2]:.2f}"

        ttft = " ".join(compare(row["ttft_ms"]) for row in rows)
        lines.append(f"B{size} TTFT {ttft} TPOT {compare(t2['tpot_ms'])} P95 {compare(t2['itl_p95_ms'])}")
    return "\n".join(lines)


def launch_on_pair(args, stage, blocks, label, pair, stop, probe):
    # Allow the previous process to release memory. Never migrate part of a comparison.
    for _ in range(6):
        if stop.wait(2):
            return None
        if pair in probe():
            break
    else:
        print("DEFER", stage, blocks, pair, flush=True)
        return None
    if stop.is_set():
        return None
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, pair))
    env.setdefault("HCCL_IF_BASE_PORT", str(51000 + min(pair) * 100))
    with TemporaryDirectory(prefix="kvpp-") as rpc:
        env["VLLM_RPC_BASE_PATH"] = rpc
        return launch(args, stage, blocks, label, env=env)


def run_modes(args, stage, blocks, labels, pair, stop, probe):
    name = f"{stage}-{blocks}"
    modes = {}
    for label in labels:
        rows = launch_on_pair(args, stage, blocks, label, pair, stop, probe)
        if rows is None:
            return None
        modes[label] = rows
        if "full" in modes:
            for other in modes if label == "full" else [label]:
                if other != "full":
                    check(modes["full"], modes[other], other, blocks)
    for rows in modes.values():
        for case in rows.values():
            del case["outputs"], case["trace"]
    (args.out / f"{name}.json").write_text(json.dumps(modes, indent=2))
    return modes


def run_group(args, job, pair, stop, probe):
    stage, blocks = job
    labels = ("full", "active", *D1_MODES, "repeat") if stage == "A" else ("full", "active", "fast", "repeat")
    modes = run_modes(args, stage, blocks, labels, pair, stop, probe)
    return dict(devices=pair, summary=summarize(modes)) if modes else None


def schedule(args, summary, *, groups=GROUPS, worker=run_group, failures=None):
    pending = [job for job in groups if f"{job[0]}-{job[1]}" not in summary]
    running = {}
    stop, probe_lock = Event(), Lock()

    def probe():
        with probe_lock:
            return scan(args.allowed)

    since = monotonic()
    deferred = {}
    with ExitStack() as leases, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        try:
            while pending or running:
                if pending and len(running) < args.jobs:
                    for pair in probe():
                        if not pending or len(running) >= args.jobs:
                            break
                        with ExitStack() as stack:
                            if not reserve(pair, stack):
                                continue
                            job = pending.pop(0)
                            print("LEASE", job, pair, flush=True)
                            lease = leases.enter_context(stack.pop_all())
                            running[pool.submit(worker, args, job, pair, stop, probe)] = (job, lease)
                if not running:
                    require(monotonic() - since < args.wait_seconds, "No verified idle pair; resume later")
                    sleep(10)
                    continue
                done, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
                for completed in done:
                    job, lease = running.pop(completed)
                    lease.close()
                    if failures is not None and completed.exception() is not None:
                        name = f"{job[0]}-{job[1]}"
                        failures[name] = str(completed.exception())
                        print("FAILED", name, failures[name], flush=True)
                        since = monotonic()
                        continue
                    result = completed.result()
                    if result is None:
                        deferred[job] = deferred.get(job, 0) + 1
                        require(deferred[job] <= 3, f"Repeatedly lost idle devices for {job}; resume later")
                        pending.append(job)
                        continue
                    name = f"{job[0]}-{job[1]}"
                    summary[name] = result
                    temp = args.out / "summary.tmp"
                    temp.write_text(json.dumps(summary, indent=2))
                    temp.replace(args.out / "summary.json")
                    if failures is not None:
                        print("COLLECTED", name, flush=True)
                    else:
                        print("PASS", name, json.dumps(result), flush=True)
                    since = monotonic()
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", help="Optional subset of 0..15, comma-separated")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--plan", action="store_true", help="Only inspect availability, do not reserve or launch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.allowed = allowed_ids(args.devices, os.environ)
    if args.plan:
        print("Currently idle candidates:", scan(args.allowed))
        return
    require(sys.platform == "linux" and (Path(args.model) / "config.json").is_file(), "Requires Linux and local model")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    identity = dict(
        model=str(Path(args.model).resolve()),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    manifest = args.out / "run.json"
    checkpoint = args.out / "summary.json"
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            require(json.loads(manifest.read_text()) == identity, "Different model or revision")
        else:
            manifest.write_text(json.dumps(identity))
        summary = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        schedule(args, summary)
        message = brief(summary)
        (args.out / "brief.txt").write_text(message + "\n")
        print(message)
    print("4D-1 complete. Stop here for review.")


if __name__ == "__main__":
    main()
