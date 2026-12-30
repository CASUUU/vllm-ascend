# SPDX-License-Identifier: Apache-2.0
"""Compare paired deployments and print only the figures to transcribe."""

import argparse
import json
from collections import defaultdict
from itertools import product
from math import ceil
from pathlib import Path
from statistics import median

from run import GRID, OUTPUT

PRIMARY = (32768, 32, "cold")
ROUNDS = range(1, 6)


def stats(values):
    x = sorted(values)
    return [median(x), x[ceil(0.95 * len(x)) - 1]] if x else [None, None]


def summarize(cell):
    rows = cell["rows"]
    length, count, cache = cell["key"]
    if len(rows) != count or any(r.get("error") or len(r["tokens"]) != OUTPUT for r in rows):
        raise ValueError(f"Incomplete requests in {cell['key']}")
    metrics = {name: stats(r[name] for r in rows) for name in ("ttft", "gap", "tpot")}
    duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    metrics["rps"] = count / duration
    if cell["phase"] == "clean":
        if cell["trace"]:
            raise ValueError("Unexpected probes on clean arm")
        return metrics

    prep, recv, pd = [], defaultdict(list), []
    for name, *fields in cell["trace"]:
        if name == "HSPREP" and int(fields[2]):
            prep.append(fields)
        elif name == "HSRX":
            rank, rid, cached, failed, elapsed = fields
            if int(failed):
                raise ValueError("D receive failed")
            recv[rid].append((int(rank), int(cached), float(elapsed)))
        elif name == "HSPD":
            pd.append((int(fields[0]), float(fields[1])))
    if len(pd) != count or (cache != "full" and (len(recv) != count or not prep)):
        raise ValueError(f"Missing proxy, D or bucket records in {cell['key']}")
    if any(sorted(rank for rank, _, _ in group) != list(range(16)) for group in recv.values()):
        raise ValueError("Expected one receive per TP rank. Check D logging and retries.")
    metrics.update(
        pd=stats(t for _, t in pd),
        wait=stats(max(t for _, _, t in group) for group in recv.values()),
        prep=stats(float(b[6]) for b in prep),
        io=stats(float(b[7]) for b in prep),
        pairs=sum(int(b[2]) for b in prep),
        unique=sum(int(b[3]) for b in prep),
        ranges=sum(int(b[4]) for b in prep),
        bytes=sum(int(b[5]) for b in prep),
        shape=sorted(tuple(map(int, b[:4] + [b[5]])) for b in prep),
        p_cached=sorted(n for n, _ in pd),
        d_cached=sorted(n for group in recv.values() for _, n, _ in group),
    )
    return metrics


def load(path, phase, num, arm):
    file = path / f"{phase}-{num}-{arm}.jsonl"
    cells = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    if [tuple(c["key"]) for c in cells] != list(GRID):
        raise ValueError(f"Unexpected grid in {file.name}")
    if any((c["phase"], c["round"], c["arm"]) != (phase, num, arm) for c in cells):
        raise ValueError(f"Mislabeled file {file.name}")
    return cells


def compare(path):
    data = defaultdict(list)
    differences = 0
    warnings = []
    for phase, num in product(("probe", "clean"), ROUNDS):
        left, right = (load(path, phase, num, arm) for arm in "AB")
        for key, a, b in zip(GRID, left, right, strict=True):
            for x, y in zip(a["rows"], b["rows"], strict=True):
                if (x["id"], x["input_hash"]) != (y["id"], y["input_hash"]):
                    raise ValueError("Input mismatch")
                differences += x["tokens"] != y["tokens"]
            ma, mb = summarize(a), summarize(b)
            data[phase, key].append((ma, mb))
            if phase == "probe":
                if any(ma[k] != mb[k] for k in ("shape", "p_cached", "d_cached", "ranges")):
                    warnings.append((num, key, "layout or cache mismatch"))
                length, _, cache = key
                target = {"cold": 0, "half": length // 2, "full": length}[cache]
                for m in (ma, mb):
                    if any(n < 0 or abs(n - target) > 128 for n in m["p_cached"] + m["d_cached"]):
                        warnings.append((num, key, "cache state missing or off target"))
                    if cache != "full" and m["pairs"] <= m["unique"]:
                        warnings.append((num, key, "no reuse"))
    return data, differences, warnings


def report(path, short=False):
    data, differences, warnings = compare(path)
    regressions = []
    for key in GRID:
        for field in ("ttft", "gap", "tpot", "rps"):
            deltas = []
            for a, b in data["clean", key]:
                if field == "rps":
                    delta = 1 - b[field] / a[field]
                else:
                    if a[field][1] <= 0:
                        raise ValueError("Coalesced token frames. Check streaming settings.")
                    delta = b[field][1] / a[field][1] - 1
                deltas.append(delta)
            if sum(d > 0.05 for d in deltas) >= 4:
                regressions.append((key, field, median(deltas)))
    details = dict(
        token_mismatches=differences,
        warnings=warnings,
        regressions=regressions,
        cells={str(k): v for k, v in data.items()},
    )
    (path / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    def pair(phase, field, index=0):
        def value(m):
            return m[field] if field == "rps" else m[field][index]

        return "/".join(f"{median(value(r[i]) for r in data[phase, PRIMARY]):.3g}" for i in (0, 1))

    probe = data["probe", PRIMARY]
    gain = median(100 * (1 - b["prep"][0] / a["prep"][0]) for a, b in probe)
    wins = sum(b["prep"][1] < a["prep"][1] for a, b in probe)
    status = "CHECK" if differences or warnings or regressions or gain < 30 or wins < 4 else "REVIEW"
    print(f"{status} diff{differences} warn{len(warnings)} reg{len(regressions)}")
    if short:

        def change(phase, field, idx=1):
            def get(m):
                return m[field] if field == "rps" else m[field][idx]

            return round(median(100 * (get(b) / get(a) - 1) for a, b in data[phase, PRIMARY]))

        print(
            f"PRE {pair('probe', 'prep')} {gain:.0f}% {wins}/5 PD {change('probe', 'pd')} RX {change('probe', 'wait')}"
        )
        print(f"TTFT {pair('clean', 'ttft')} {pair('clean', 'ttft', 1)}")
        print(f"GAP {change('clean', 'gap')} TPOT {change('clean', 'tpot')} RPS {change('clean', 'rps')}")
        return
    print(f"PRE {pair('probe', 'prep')} {pair('probe', 'prep', 1)} {gain:.0f}% {wins}/5")
    print(f"PD {pair('probe', 'pd', 1)} RX {pair('probe', 'wait', 1)}")
    print(f"TTFT {pair('clean', 'ttft')} {pair('clean', 'ttft', 1)}")
    print(f"GAP {pair('clean', 'gap', 1)} TPOT {pair('clean', 'tpot', 1)} RPS {pair('clean', 'rps')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    report(args.out, args.short)
