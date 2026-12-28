# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Deterministic text inputs and SSE measurements through the stock PD proxy."""

import asyncio
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import aiohttp


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matrix(pressure, capacity):
    """All main cells use four prefix groups. Pressure adds edge and recovery probes."""
    cases = {}
    for length in (8192, 16384, 32768):
        for concurrency in (4, 8, 16, 32):
            cases[f"main-{length}-{concurrency}"] = [length] * concurrency
    if pressure:
        for length in (16382, 16383, 16384, 16385, 16511, 16512):
            cases[f"edge-{length}"] = [length] * 16
        # Fill exactly the observed usable Host pages with distinct prompts.
        # Vary by a page on either side. First arrivals have to grow while
        # later arrivals are still being imported.
        for delta in (-1, 0, 1):
            pages, extra = divmod(capacity + delta, 32)
            lengths = [(pages + (i < extra)) * 128 for i in range(32)]
            if min(lengths) < 512 or max(lengths) > 32768:
                raise ValueError("Pressure pool must have 129..8191 usable pages for calibration")
            cases[f"pack-{delta:+}"] = lengths
        cases["cancel"] = [16384] * 16
        cases["recovery"] = [16384] * 16
        for length in (16384, 32768):
            for concurrency in (16, 32):
                cases[f"repeat-{length}-{concurrency}"] = [length] * concurrency
    return cases


def prompts(tokenizer, name, lengths):
    """Use text so that the proxy can append generated text on recompute."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    output = []
    for i, length in enumerate(lengths):
        group = i if name.startswith("pack-") else i % 4
        key = name.replace("repeat-", "main-")
        header = f"Run {key} group {group}. Read the following notes.\n"
        tail = f"\nTask {i}. List the observations in order.\n"
        for unit in (" data", " test", " word", " a"):
            prefix = header + unit * (length * 3 // 4 - 32) + tail
            count = length - len(encode(prefix))
            for n in (count, count - 1, count + 1):
                text = prefix + unit * n
                if n > 0 and len(encode(text)) == length:
                    output.append(text)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Could not tokenize {name}/{i} exactly")
    return output


async def request(session, url, name, index, text, length, output, path, salt):
    rid = f"{name}-{index}"
    cancel = name == "cancel" and index == 0
    payload = dict(
        model="glm-ab",
        prompt=text,
        max_tokens=output,
        temperature=0,
        seed=1234,
        ignore_eos=True,
        stream=True,
        add_special_tokens=False,
        return_token_ids=True,
        cache_salt=salt,
        stream_options={"include_usage": True, "continuous_usage_stats": True},
    )
    row = dict(
        id=rid,
        input=length,
        prompt_hash=digest(text.encode()),
        target=output,
        cancel=cancel,
        backend=[],
        reason=None,
        usage=[],
        done=False,
    )
    if name.startswith(("pack-", "edge-")) and index >= (24 if name.startswith("pack-") else 12):
        await asyncio.sleep(0.25)
    start = time.monotonic()
    tokens, parts = [], []
    first = None
    try:
        async with session.post(url + "/v1/completions", json=payload, headers={"X-Request-Id": rid}) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} {(await response.text())[:300]}")
            async for raw in response.content:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    row["done"] = True
                    break
                message = json.loads(data)
                if message.get("error"):
                    raise RuntimeError(str(message["error"])[:300])
                backend = message.get("id")
                if backend and backend not in row["backend"]:
                    row["backend"].append(backend)
                if usage := message.get("usage"):
                    if row["usage"] and row["usage"][-1][0] == backend:
                        row["usage"].pop()
                    row["usage"].append([backend, usage.get("prompt_tokens"), usage.get("completion_tokens")])
                if not message.get("choices"):
                    continue
                choice = message["choices"][0]
                ids = choice.get("token_ids") or []
                chunk = choice.get("text") or ""
                if ids or chunk:
                    first = first or time.monotonic()
                    tokens.extend(ids)
                    parts.append(chunk)
                    if cancel:
                        row["cancelled"] = True
                        break
                if choice.get("finish_reason"):
                    row["reason"] = choice["finish_reason"]
                    row["stop"] = choice.get("stop_reason")
    except Exception as exc:
        row["error"] = repr(exc)
    end = time.monotonic()
    count = len(tokens)
    usage = row["usage"]
    # Do not count SSE frames as tokens. A speculative frame can contain
    # multiple tokens. A retry can reset the backend usage counter.
    if not count and len(usage) == 1 and len(row["backend"]) == 1:
        count = usage[0][2] or 0
    row.update(
        tokens=count,
        ids_hash=digest(json.dumps(tokens).encode()) if tokens else None,
        text_hash=digest("".join(parts).encode()),
        elapsed=end - start,
        ttft_ms=(first - start) * 1000 if first else None,
        tpot_ms=(end - first) * 1000 / (count - 1) if first and count > 1 else None,
    )
    row["input_ok"] = bool(usage and usage[0][1] == length)
    row["ok"] = bool(
        row.get("cancelled")
        if cancel
        else row["done"]
        and not row.get("error")
        and row["input_ok"]
        and count == output
        and row["reason"] == "length"
        and first
        and (len(row["backend"]) > 1 or usage[-1][2] == count)
    )
    with path.open("a") as file:
        file.write(json.dumps(row) + "\n")
    return row


async def send(url, name, lengths, texts, output, path, timeout):
    # Each batch starts cold. A salt shared by the whole batch retains the
    # four-way prefix reuse within it, including through proxy retries.
    salt = digest(f"{path}-{time.time_ns()}".encode())
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as client:
        return await asyncio.gather(
            *(
                request(client, url, name, i, text, length, output, path, salt)
                for i, (text, length) in enumerate(zip(texts, lengths, strict=True))
            )
        )


def percentile(values, p):
    ordered = sorted(x for x in values if x is not None)
    return round(ordered[math.ceil(len(ordered) * p) - 1], 2) if ordered else None


def summarize(rows, events, seconds, proxy):
    counts = Counter(event["event"] for event in events)
    successful = [r for r in rows if r["ok"] and not r["cancel"]]
    return dict(
        requests=len(rows),
        bad=sum(not r["ok"] for r in rows),
        errors=sum("error" in r for r in rows),
        short=sum(
            not r["cancel"]
            and r["done"]
            and r["input_ok"]
            and r["reason"] is not None
            and 0 < r["tokens"] < r["target"]
            for r in rows
        ),
        finish=dict(Counter(str(r["reason"]) for r in rows)),
        imports=counts["import"],
        defers=counts["defer"],
        blocked=counts["blocked"],
        host_denied=sum(e["event"] == "write_denied" and e["host"] and e["status"] == "RUNNING" for e in events),
        preempt=counts["preempt"],
        offload=sum(bool(e.get("offloaded")) for e in events),
        recompute=counts["recompute"],
        retries=proxy.count("[PD-RECOMPUTE] request goes back to P"),
        min_free=min((e["free"] for e in events), default=None),
        peak_reserved=max((e["reserved"] for e in events), default=None),
        queue_p99_ms=percentile((e.get("queue_ms") for e in events), 0.99),
        ttft_p95_ms=percentile((r["ttft_ms"] for r in successful), 0.95),
        tpot_p95_ms=percentile((r["tpot_ms"] for r in successful), 0.95),
        goodput=round(sum(r["tokens"] for r in successful) / seconds, 3),
    )


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]
