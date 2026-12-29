# SPDX-License-Identifier: Apache-2.0
"""Rebuild the evidence for a run from per-thread JSONL and request outputs."""

import json
import sys
from collections import Counter
from pathlib import Path

BLOCKS = 5
PREFIX = 640


def read_events(folder, *, live=False):
    events = []
    for path in folder.glob("trace-*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if live and not line.endswith("\n"):
                    break
                events.append(json.loads(line))
    return sorted(events, key=lambda event: event["time_ns"])


def records(events, phase, op):
    for event in events:
        if event["phase"] == phase and event["op"] == op:
            for item in event.get("items", []):
                yield {**item, "rank": event["rank"], "role": event["role"]}


def successful_puts(events):
    return {row["key"] for row in records(events, "write", "put") if row["status"] == 1}


def key_rank(key):
    return int(key.split("@head_or_tp_rank:")[1].split("@")[0])


def histogram(keys):
    return dict(sorted(Counter(map(key_rank, set(keys))).items()))


def first_delta(ref, observed):
    for i, (a, b) in enumerate(zip(ref, observed, strict=False), start=1):
        if a != b:
            return i
    return None if len(ref) == len(observed) else min(len(ref), len(observed)) + 1


def slices(items, tp):
    """Project observed NHD offsets onto global head IDs, without interpreting the tensor values."""
    mapping = {}
    for item in items:
        size = item["head_bytes"]
        if not item["uniform"] or item["offset_bytes"] % size or item["slice_bytes"] % size:
            raise ValueError("Cannot interpret a non-uniform or misaligned NHD slice")
        start = item["rank"] * (12 // tp) + item["offset_bytes"] // size
        heads = list(range(start, start + item["slice_bytes"] // size))
        rank = key_rank(item["key"])
        if mapping.setdefault(rank, heads) != heads:
            raise ValueError("Inconsistent head offsets for one key rank")
    return mapping


def read_json(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def analyze_case(folder):
    spec = read_json(folder, "case")
    p, d = spec["p"], spec["d"]
    events = read_events(folder)
    puts = list(records(events, "write", "put"))
    written = successful_puts(events)
    send = slices([item for item in puts if item["status"] == 1], p)
    cold = read_json(folder, "cold1")
    cold2 = read_json(folder, "cold2")
    local = read_json(folder, "local")
    issues = []
    if any(e["op"] == "trace_error" or "exception" in e for e in events):
        issues.append("observer or backend exception")
    if any(e["role"] == "kv_consumer" and e["op"] == "put" for e in events):
        issues.append("consumer wrote to the pool")
    for role, size in (("kv_producer", p), ("kv_consumer", d)):
        ranks = {e["rank"] for e in events if e["op"] == "layout" and e["role"] == role and e["enabled"]}
        if ranks != set(range(size)):
            issues.append(f"missing {role} layout evidence")
    for phase, result in [("cold1", cold), ("cold2", cold2), ("local", local)]:
        if result["num_cached_tokens"] != (PREFIX if phase == "local" else 0):
            issues.append(f"{phase}: unexpected cache count")
        if len(result["token_ids"]) != 8 or result["token_ids"] != cold["token_ids"]:
            issues.append(f"{phase}: baseline incomplete or unstable")
    if any(item["status"] != 1 for item in puts):
        issues.append("backend put failure")
    if list(records(events, "cold1", "get")) or list(records(events, "cold2", "get")):
        issues.append("unexpected cold GET")
    result = {
        "producer_tp": p,
        "consumer_tp": d,
        "published_keys_per_rank": histogram(written),
        "write_heads_by_key_rank": send,
        "unpublished_heads": sorted(set(range(12)).difference(*send.values())),
        "issues": issues,
    }
    for phase in ("reuse1", "reuse2"):
        replay = read_json(folder, phase)
        matches = [e for e in events if e["phase"] == phase and e["op"] == "match"]
        lookups = list(records(events, phase, "exists"))
        missing = {row["key"] for row in lookups if row["status"] == 0}
        found = {row["key"] for row in lookups if row["status"] == 1}
        gets = list(records(events, phase, "get"))
        loaded = {row["key"] for row in gets if row["status"] == 0}
        receive = slices([row for row in gets if row["status"] == 0], d)
        misrouted = {k: [send.get(k), heads] for k, heads in receive.items() if heads != send.get(k)}
        if not matches or any(e["local"] != 0 for e in matches) or not lookups:
            issues.append(f"{phase}: missing external lookup or local hit")
        if any(row["status"] not in (0, 1) for row in lookups) or found - written or written & missing:
            issues.append(f"{phase}: lookup disagrees with published keys")
        if len(replay["token_ids"]) != 8 or replay["prompt_token_ids"] != cold["prompt_token_ids"]:
            issues.append(f"{phase}: incomplete generation or prompt mismatch")
        if any(row["status"] != 0 for row in gets):
            issues.append(f"{phase}: backend GET failure")
        if max(p, d) % min(p, d) == 0 and (
            replay["num_cached_tokens"] != PREFIX
            or loaded != written
            or misrouted
            or len(written) != max(p, d) * BLOCKS
            or result["unpublished_heads"]
        ):
            issues.append(f"{phase}: divisible transport control failed")
        if replay["num_cached_tokens"] == 0 and not gets and missing and found:
            observation = "partial key availability, no external reuse"
        elif replay["num_cached_tokens"] and loaded and misrouted:
            observation = "cache hit with mismatched head ranges"
        elif loaded and loaded == written and replay["num_cached_tokens"] == PREFIX:
            observation = "full prefix hit and matching key sets"
        else:
            observation = "inspect raw trace"
        result[phase] = {
            "observation": observation,
            "cached": replay["num_cached_tokens"],
            "scheduler_external": [m["external"] for m in matches],
            "found_per_rank": histogram(found),
            "missing_per_rank": histogram(missing),
            "get_per_rank": histogram(loaded),
            "get_keys_absent_from_put": sorted(loaded - written),
            "read_heads_by_key_rank": receive,
            "unfilled_heads": sorted(set(range(12)).difference(*receive.values())) if loaded else None,
            "mismatched_heads_source_destination": misrouted,
            "first_changed_token_1based": first_delta(cold["token_ids"], replay["token_ids"]),
        }
    result["repeated_output"] = read_json(folder, "reuse1")["token_ids"] == read_json(folder, "reuse2")["token_ids"]
    return result


def summarize(root):
    results = {}
    for spec in sorted(root.glob("*/case.json")):
        folder = spec.parent
        try:
            results[folder.name] = analyze_case(folder)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            results[folder.name] = {"issues": [str(exc)]}
        if (folder / "error.txt").exists():
            results[folder.name]["issues"].append((folder / "error.txt").read_text().strip())
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for case, row in results.items():
        print(case, row.get("issues"), flush=True)
        for label in ("reuse1", "reuse2"):
            if label in row:
                replay = row[label]
                print(
                    label,
                    replay["observation"],
                    "cached",
                    replay["cached"],
                    "first delta",
                    replay["first_changed_token_1based"],
                    flush=True,
                )
    return bool(results) and all(not row["issues"] for row in results.values())


if __name__ == "__main__":
    sys.exit(0 if summarize(Path(sys.argv[1])) else 1)
