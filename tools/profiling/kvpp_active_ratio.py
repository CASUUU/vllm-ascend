# SPDX-License-Identifier: Apache-2.0
"""Summarize one KVPP workload from a rank-zero debug log on stdin."""

import sys
from collections import defaultdict

import numpy as np


def main() -> None:
    samples: dict[str, list[int]] = defaultdict(list)
    layouts = set()
    skipped = invalid = 0
    for line in sys.stdin:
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
        if not active:
            skipped += 1
            continue
        samples["all"].append(active)
        samples[phase].append(active)

    print(f"no_history={skipped} invalid={invalid}")
    if invalid or len(layouts) != 1 or not samples:
        sys.exit("Need one cache layout, valid samples and at least one history forward. Check the log.")
    size, total = layouts.pop()
    print(f"block_size={size} total={total}")
    print("phase N mean% p50% p95% max% below30%")
    for phase, counts in samples.items():
        ratios = np.asarray(counts, dtype=float) * 100 / total
        values = [ratios.mean(), *np.percentile(ratios, [50, 95]), ratios.max(), 100 * np.mean(ratios < 30)]
        print(phase, len(counts), *(f"{value:.3f}" for value in values))


if __name__ == "__main__":
    main()
