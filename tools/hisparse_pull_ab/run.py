# SPDX-License-Identifier: Apache-2.0
"""Run one A3 deployment through the P/D proxy. Save complete cells as JSON lines."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

GRID = tuple(product((4096, 32768), (1, 8, 16, 32), ("cold", "half", "full")))
OUTPUT = 128


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload(model, tag, length, maximum):
    # Prefix primers and their targets draw the same initial sequence of token IDs.
    rng = random.Random(tag)
    prompt = rng.choices(range(1000, 8000), k=length)
    return json.dumps(
        dict(
            model=model,
            prompt=prompt,
            temperature=0,
            seed=1234,
            max_tokens=maximum,
            ignore_eos=True,
            add_special_tokens=False,
            return_token_ids=True,
            stream=True,
            stream_options=dict(include_usage=True, continuous_usage_stats=True),
        )
    ).encode()


def request(url, body, rid, barrier, length, maximum):
    req = Request(url, body, {"Content-Type": "application/json", "X-Request-Id": rid})
    result = dict(id=rid, input_hash=digest(body))
    ids, arrivals, backends = [], [], set()
    done = False
    usage, finish = {}, None
    try:
        barrier.wait(timeout=60)
        start = time.perf_counter()
        with urlopen(req, timeout=1800) as stream:
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                now = time.perf_counter()
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                frame = json.loads(data)
                if frame.get("error"):
                    raise ValueError(frame["error"])
                if frame.get("id"):
                    backends.add(frame["id"])
                usage = frame.get("usage") or usage
                for choice in frame.get("choices", []):
                    chunk = choice.get("token_ids") or []
                    if choice.get("text") and not chunk:
                        raise ValueError("Token IDs missing from a text frame")
                    ids.extend(chunk)
                    arrivals.extend([now] * len(chunk))
                    finish = choice.get("finish_reason") or finish
        result.update(tokens=ids, usage=usage, finish=finish, backends=sorted(backends))
        if not done or len(backends) != 1 or finish != "length" or len(ids) != maximum:
            raise ValueError(f"Incomplete or retried stream ({len(ids)} tokens, finish={finish})")
        if (usage.get("prompt_tokens"), usage.get("completion_tokens")) != (length, maximum):
            raise ValueError(f"Unexpected usage {usage}")
        result.update(
            ttft=(arrivals[0] - start) * 1000,
            gap=(arrivals[1] - arrivals[0]) * 1000,
            tpot=(arrivals[-1] - arrivals[0]) * 1000 / (maximum - 1),
            start=start,
            end=now,
        )
    except Exception as exc:
        result.update(error=repr(exc))
    return result


def wave(args, tag, length, count, maximum, label):
    barrier = Barrier(count)
    bodies = [payload(args.model, f"{tag}-{i}", length, maximum) for i in range(count)]
    with ThreadPoolExecutor(count) as pool:
        jobs = [
            pool.submit(request, args.url, body, f"{tag}-{label}-{i}", barrier, length, maximum)
            for i, body in enumerate(bodies)
        ]
        return [job.result() for job in jobs]


def events(log, start, markers):
    if log.stat().st_size < start:
        raise RuntimeError(f"Log rotated during measurement: {log}")
    with log.open("rb") as stream:
        stream.seek(start)
        for line in stream:
            for key, size in markers.items():
                if key.encode() + b" " in line:
                    fields = line.decode(errors="replace").split(key + " ", 1)[1].split()
                    if len(fields) < size:
                        raise ValueError(f"Truncated {key} line")
                    yield [key, *fields[:size]]


def check(rows):
    if errors := [r["error"] for r in rows if "error" in r]:
        raise RuntimeError(f"{len(errors)} failures, first: {errors[0]}")


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.phase}-{args.round}"
    target = args.out / f"{prefix}-{args.arm}.jsonl"
    with target.open("x", encoding="utf-8") as stream:
        for n in (4096, 32768):
            check(wave(args, f"{prefix}-warm-{n}", n, 1, OUTPUT, "warm"))
        for length, count, cache in GRID:
            tag = f"{prefix}-{length}-{count}-{cache}"
            if cache != "cold":
                prime = length // 2 if cache == "half" else length
                check(wave(args, tag, prime, count, 8, "prime"))
            time.sleep(1)
            d, p = args.decode_log.stat().st_size, args.proxy_log.stat().st_size
            rows = wave(args, tag, length, count, OUTPUT, "main")
            time.sleep(1)
            trace = list(events(args.decode_log, d, {"HSPREP": 8, "HSRX": 5}))
            trace.extend(events(args.proxy_log, p, {"HSPD": 2}))
            cell = dict(
                phase=args.phase, arm=args.arm, round=args.round, key=[length, count, cache], rows=rows, trace=trace
            )
            print(json.dumps(cell), file=stream, flush=True)
            check(rows)
            buckets = [e for e in trace if e[0] == "HSPREP" and int(e[3]) > int(e[4]) > 0]
            if args.phase == "probe" and cache == "cold" and not buckets:
                raise RuntimeError("No shared token-fused pages. Check D logs, layout and checkout.")
            if args.phase == "probe":
                if sum(e[0] == "HSPD" for e in trace) != count:
                    raise RuntimeError("Check the proxy probe, INFO logging and traffic isolation.")
                if cache != "full" and sum(e[0] == "HSRX" for e in trace) != count * 16:
                    raise RuntimeError("Check D reception, TP ranks and log collection.")
            if args.phase == "clean" and trace:
                raise RuntimeError("Instrumentation still active")
            print(tag, args.arm, "ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["probe", "clean"], required=True)
    parser.add_argument("--arm", choices=["A", "B"], required=True)
    parser.add_argument("--round", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decode-log", type=Path, required=True)
    parser.add_argument("--proxy-log", type=Path, required=True)
    parser.add_argument("--model", default="glm-ab")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    run(parser.parse_args())
