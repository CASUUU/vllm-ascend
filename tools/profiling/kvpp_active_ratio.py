# SPDX-License-Identifier: Apache-2.0
"""Summarize one KVPP workload from a rank-zero debug log on stdin."""

import argparse
import sys
from collections import defaultdict

import numpy as np


def read_comm(payload: str, active: int, total: int) -> tuple[int, int, float, float, float]:
    fields = dict(token.split("=", 1) for token in payload.split() if "=" in token)
    calls, expected, size = (int(fields[k]) for k in ("calls", "expected", "bytes"))
    estimate, broadcast, wait = (float(fields[k]) for k in ("active_bytes", "broadcast_us", "host_wait_us"))
    if calls != expected or calls < 0 or size < 0 or bool(calls) != bool(active) or bool(size) != bool(active):
        raise ValueError("inconsistent broadcast count or size")
    if not np.isfinite([estimate, broadcast, wait]).all() or min(broadcast, wait) < 0:
        raise ValueError("invalid timing")
    if abs(estimate - size * active / total) > 0.001:
        raise ValueError("inconsistent payload estimate")
    return calls, size, estimate, broadcast, wait


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comm", action="store_true", help="Require matching KVPP_COMM records")
    args = parser.parse_args()
    samples: dict[str, list[int]] = defaultdict(list)
    comm: dict[str, list[tuple[int, int, float, float, float]]] = defaultdict(list)
    pending: tuple[str, int, int] | None = None
    layouts = set()
    skipped = invalid = 0
    for line in sys.stdin:
        if args.comm and "KVPP_COMM " in line:
            if pending is None:
                sys.exit("Unmatched KVPP_COMM. Check the log boundaries.")
            phase, active, total = pending
            pending = None
            try:
                row = read_comm(line.partition("KVPP_COMM ")[2], active, total)
            except (ValueError, KeyError) as error:
                sys.exit(f"Invalid KVPP_COMM: {error}")
            if active:
                comm["all"].append(row)
                comm[phase].append(row)
            continue
        _, marker, payload = line.partition("KVPP_ACTIVE ")
        if not marker:
            continue
        try:
            fields = dict(token.split("=", 1) for token in payload.split() if "=" in token)
            phase = fields["phase"]
            size, total, active, refs = (int(fields[key]) for key in ("block_size", "total", "active", "refs"))
            if phase not in ("prefill", "mixed", "decode") or not (0 <= active < total and active <= refs):
                raise ValueError
        except (KeyError, ValueError):
            invalid += 1
            continue
        layouts.add((size, total))
        if args.comm:
            if pending is not None:
                sys.exit("Missing KVPP_COMM before next forward.")
            pending = phase, active, total
        if not active:
            skipped += 1
            continue
        samples["all"].append(active)
        samples[phase].append(active)

    print(f"no_history={skipped} invalid={invalid}")
    if pending is not None:
        sys.exit("Missing final KVPP_COMM. Check log flushing and revision.")
    if invalid or len(layouts) != 1 or not samples:
        sys.exit("Need one cache layout, valid samples and at least one history forward. Check the log.")
    size, total = layouts.pop()
    print(f"block_size={size} total={total}")
    print("phase N mean% p50% p95% max% below30%")
    for phase, counts in samples.items():
        ratios = np.asarray(counts, dtype=float) * 100 / total
        values = [ratios.mean(), *np.percentile(ratios, [50, 95]), ratios.max(), 100 * np.mean(ratios < 30)]
        print(phase, len(counts), *(f"{value:.3f}" for value in values))
    if args.comm:
        print("phase N calls full_MiB active_MiB bcast_mean_us bcast_p95_us host_wait_mean_us host_wait_p95_us")
        for phase, rows in comm.items():
            calls, full, estimate, broadcast, wait = np.asarray(rows).T
            if np.ptp(calls) or np.ptp(full):
                sys.exit("Broadcast count or payload changed within the workload.")
            values = [
                full.mean() / 2**20,
                estimate.mean() / 2**20,
                broadcast.mean(),
                np.percentile(broadcast, 95),
                wait.mean(),
                np.percentile(wait, 95),
            ]
            print(phase, len(rows), int(calls[0]), *(f"{value:.3f}" for value in values))


if __name__ == "__main__":
    main()
