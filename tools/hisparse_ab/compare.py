# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Rebuild the paired report after each case, even for interrupted jobs."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from workload import matrix, read_rows


def matching_replay(files, selected, inputs):
    if not selected:
        return False
    for file in files:
        source = file.parent.parent / selected / "requests.jsonl"
        if not source.exists() or {r["id"]: r["prompt_hash"] for r in read_rows(source)} != inputs:
            return False
    return True


def compare(root):
    """Pair only identical inputs and flag missing evidence or unexpected regressions."""
    root = Path(root)
    plan = json.loads((root / "plan.json").read_text())
    table, gates, coverage = [], [], Counter()
    selected = None
    for key, cases in plan.items():
        pressure = key.endswith("pressure")
        choice = root / key / "replay.json"
        if pressure and choice.exists():
            selected = json.loads(choice.read_text())["case"]
        for case in cases:
            files = [root / key / side / case / "summary.json" for side in ("base", "fixed")]
            if not all(f.exists() for f in files):
                continue
            a, b = [json.loads(f.read_text()) for f in files]
            requests = [{r["id"]: r for r in read_rows(f.with_name("requests.jsonl"))} for f in files]
            left, right = requests
            hashes = {k: row["prompt_hash"] for k, row in left.items()}
            if case == "replay" and (
                a.get("replay_of") != selected
                or b.get("replay_of") != selected
                or not matching_replay(files, selected, hashes)
            ):
                gates.append(f"{key} replay differs from selected inputs")
                continue
            expected = matrix(pressure, a["capacity"])[selected if case == "replay" else case]
            if (
                left.keys() != right.keys()
                or len(left) != len(expected)
                or any(sorted(r["input"] for r in batch.values()) != sorted(expected) for batch in requests)
                or any(r["target"] != 1024 for batch in requests for r in batch.values())
                or len(left) != a["requests"]
                or len(right) != b["requests"]
                or a["capacity"] != b["capacity"]
                or any(left[k]["prompt_hash"] != right[k]["prompt_hash"] for k in left)
            ):
                gates.append(f"{key}/{case} unmatched inputs or capacity")
                continue
            valid = [k for k in left if left[k]["ok"] and right[k]["ok"]]
            changed = sum(
                (left[k]["ids_hash"] or left[k]["text_hash"]) != (right[k]["ids_hash"] or right[k]["text_hash"])
                for k in valid
            )
            row = dict(profile=key, case=case, changed=changed, paired_ok=len(valid))
            for metric in a:
                row[f"base_{metric}"] = a[metric]
                row[f"fixed_{metric}"] = b[metric]
            row["goodput_delta_pct"] = round(100 * (b["goodput"] / a["goodput"] - 1), 2) if a["goodput"] else None
            table.append(row)
            if b["bad"] or b["host_denied"] or b["recompute"] or b["retries"] or b["preempt"]:
                gates.append(f"{key}/{case} fixed failure or preemption")
            if changed:
                gates.append(f"{key}/{case} {changed} output differences require review")
            if not a["imports"] or not b["imports"]:
                gates.append(f"{key}/{case} missing async import coverage")
            if a["errors"] or a["bad"] > a["short"]:
                gates.append(f"{key}/{case} baseline transport errors require attribution")
            if key.endswith("normal") and (a["bad"] or a["recompute"] or a["host_denied"]):
                gates.append(f"{key}/{case} unhealthy normal control")
            if key.endswith("normal") and case.startswith("main-") and b["goodput"] < a["goodput"] * 0.95:
                gates.append(f"{key}/{case} normal goodput loss exceeds 5%, review variance")
            if pressure:
                if a["host_denied"] and a["recompute"] and a["retries"] and b["defers"]:
                    coverage["paired_events"] += 1
                    if a["short"] and not b["bad"]:
                        coverage["paired_short"] += 1
    total = sum(map(len, plan.values()))
    measured = sum(row["base_requests"] + row["fixed_requests"] for row in table)
    if not (root / "tests.ok").exists():
        gates.append("Missing mandatory regression results")
    if len(table) != total:
        gates.append(f"Incomplete pairs {len(table)}/{total}")
    if not coverage["paired_events"]:
        gates.append("No paired Host denial, recomputation, proxy retry and fixed deferral in a pressure cell")
    if not coverage["paired_short"]:
        gates.append("Short-output symptom remains unconfirmed")
    status = "REVIEW" if gates else "CANDIDATE"
    lines = [
        f"# HiSparse P16 + D16 · {status}",
        "",
        f"Completed {len(table)}/{total} pairs with {measured} matched requests across both sides, excluding warmup.",
        f"Pressure replay at concurrency 32 — {selected or 'pending'}.",
        f"Pressure pairs with events {coverage['paired_events']}, with short outputs {coverage['paired_short']}.",
        "Review request IDs and timestamps in the raw logs before attributing a causal chain.",
        "P99 queue measures Decode enqueue to successful import allocation. Goodput counts full valid output tokens/s.",
        "Times are milliseconds. Each cell shows baseline → candidate.",
        "",
        "| Mode | Case | Bad | Short | Host denies | Defer | Preempt | Offload | Recompute | Retry | "
        "Queue P99 | TTFT P95 | TPOT P95 | Goodput | Δ % | Changed / paired |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table:
        cells = [row["profile"], row["case"]]
        for m in (
            "bad",
            "short",
            "host_denied",
            "defers",
            "preempt",
            "offload",
            "recompute",
            "retries",
            "queue_p99_ms",
            "ttft_p95_ms",
            "tpot_p95_ms",
            "goodput",
        ):
            cells.append(f"{row['base_' + m]} → {row['fixed_' + m]}")
        cells.extend([str(row["goodput_delta_pct"]), f"{row['changed']}/{row['paired_ok']}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Review items", ""] + [f"- {g}" for g in gates]
    for item in ("report.md", "pairs.csv"):
        temp = root / (item + ".tmp")
        if item.endswith(".md"):
            temp.write_text("\n".join(lines) + "\n")
        else:
            with temp.open("w", newline="") as file:
                if table:
                    writer = csv.DictWriter(file, fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
        temp.replace(root / item)
    print(status, len(table), "of", total, "pairs", flush=True)
    return 2 if gates else 0


if __name__ == "__main__":
    sys.exit(compare(sys.argv[1]))
