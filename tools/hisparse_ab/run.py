# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Run this controller on D inside the serving environment, with passwordless SSH to P."""

import argparse
import asyncio
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path

from compare import compare
from services import HERE, ROOT, check_nodes, proxy, serve, service
from transformers import AutoTokenizer
from workload import digest, matrix, prompts, read_rows, select_replay, send, summarize

BASE = "21be5ae443174aca9667ed84dd1abeb535c5b9e7"
SCHEDULER = "vllm_ascend/core/recompute_scheduler.py"
TEST = "tests/ut/core/test_hisparse_admission.py"


def build_plan(cfg):
    mode = cfg.get("decode_mode", "plain")
    if mode not in ("plain", "mtp"):
        raise ValueError("Set decode_mode to plain or mtp for the entire run")
    # Only names are needed here. Actual lengths depend on measured capacity.
    return {
        f"{mode}-normal": list(matrix(False, 0)),
        f"{mode}-pressure": [*matrix(True, 2048), "replay"],
    }


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp.replace(path)


def stage(folder, side):
    # Only the scheduler differs. Keep native extensions from the same
    # installation, including editable builds, and never edit site-packages.
    folder.mkdir()
    for name in ("vllm_ascend", "tests"):
        shutil.copytree(
            ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", "*.so")
        )
    for name in ("pyproject.toml", "pytest.ini", "setup.cfg", "conftest.py"):
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, folder / name)
    package = Path(importlib.util.find_spec("vllm_ascend").origin).parent
    for source in package.rglob("*"):
        if source.is_file() and (".so" in source.suffixes or "_cann_ops_custom" in source.parts):
            target = folder / "vllm_ascend" / source.relative_to(package)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source)
    if side == "base":
        (folder / SCHEDULER).write_bytes(git("show", BASE + ":" + SCHEDULER))
    return digest((folder / SCHEDULER).read_bytes())


def tests(root, trees):
    # Require the expected *failure reason* on the clean scheduler. Broken
    # imports, skips and collection failures cannot qualify as a reproduction.
    (root / "tests.ok").unlink(missing_ok=True)
    for side, tree in trees.items():
        xml = root / f"{side}.xml"
        xml.unlink(missing_ok=True)
        args = [sys.executable, "-m", "pytest", "-q", "-s", "-ra", f"--junitxml={xml}", TEST]
        if side == "base":
            args += ["-k", "test_hisparse_host_tail_admission"]
        else:
            args += ["tests/ut/core/test_recompute_scheduler.py"]
        with (root / f"{side}.pytest.log").open("w") as log:
            proc = subprocess.run(
                args,
                cwd=tree,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=900,
                env=dict(os.environ, PYTHONPATH=str(tree) + os.pathsep + os.getenv("PYTHONPATH", "")),
            )
        if not xml.exists():
            raise RuntimeError(f"Missing {side} pytest results")
        cases = ET.parse(xml).findall(".//testcase")
        replay = [c for c in cases if c.get("name", "").startswith("test_hisparse_host_tail_admission[")]
        failed = {c.get("name"): c.find("failure").get("message", "") for c in cases if c.find("failure") is not None}
        if len(replay) != 7 or any(c.find("error") is not None or c.find("skipped") is not None for c in replay):
            raise RuntimeError(f"{side} did not run all seven scheduler probes")
        if side == "base":
            expected = {f"test_hisparse_host_tail_admission[seven-{first}-first]" for first in "AB"}
            if (
                proc.returncode != 1
                or failed.keys() != expected
                or any("subsequent Host tail allocation denied" not in msg for msg in failed.values())
            ):
                raise RuntimeError("Expected only two seven-page denials on baseline. Inspect base.pytest.log")
        elif (
            proc.returncode
            or failed
            or sum(
                c.get("name", "").startswith("test_hisparse_import_budget[") and c.find("skipped") is None
                for c in cases
            )
            != 7
        ):
            raise RuntimeError("Candidate regression suite failed. Inspect fixed.pytest.log")
    (root / "tests.ok").touch()


def instrument(tree, trace, source):
    module = tree / SCHEDULER
    shutil.copyfile(HERE / "observe.py", module.with_name("_ab_observe.py"))
    text = module.read_text().replace("import time\n", "import time\nfrom ._ab_observe import observe\n", 1)
    text += f"\nobserve(RecomputeScheduler, {str(trace)!r}, {source!r})\n"
    module.write_text(text)


def tail(path, start):
    with path.open("rb") as stream:
        stream.seek(start)
        return stream.read().decode(errors="replace")


def fetch(url, method="GET"):
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=30) as response:
        return response.read()


def execute_case(cfg, directory, name, lengths, tokenizer, urls, trace, capacity, output=1024, replay_of=None):
    path = directory / name
    if path.exists():
        path.rename(path.with_name(name + ".attempt-" + str(time.time_ns())))
    path.mkdir()
    workload = replay_of or name
    texts = prompts(tokenizer, workload, lengths)
    gateway, decoder = urls
    (path / "before.metrics").write_bytes(fetch(decoder + "/metrics"))
    start_trace = trace.stat().st_size
    log = directory / "proxy.log"
    start_log = log.stat().st_size
    start = time.monotonic()
    rows = asyncio.run(send(gateway, workload, lengths, texts, output, path / "requests.jsonl", cfg["request_s"]))
    seconds = time.monotonic() - start
    (path / "after.metrics").write_bytes(fetch(decoder + "/metrics"))
    (path / "events.jsonl").write_text(tail(trace, start_trace))
    events = read_rows(path / "events.jsonl")
    raw = tail(log, start_log)
    (path / "proxy.log").write_text(raw)
    info = summarize(rows, events, seconds, raw)
    info.update(capacity=capacity, seconds=round(seconds, 3), replay_of=replay_of)
    if name == "warmup" and (info["bad"] or not info["imports"]):
        raise RuntimeError(f"Warmup did not prove exact lengths and async transfer, inspect {path}")
    if all("error" in row for row in rows):
        save(path / "transport-failure.json", info)
        # Leave this cell pending. Continue independent cases on a healthy
        # service and retry the missing cells on the next clean deployment.
        fetch(decoder + "/health")
        return
    save(path / "summary.json", info)
    print(directory.parent.name, directory.name, name, info, flush=True)


def replay_choice(directory, cases, capacity):
    """Freeze the baseline choice before replay and reuse it after a restart."""
    choice = directory.parent / "replay.json"
    if not choice.exists():
        if directory.name != "base":
            return None
        paths = {name: directory / name / "summary.json" for name in cases}
        if not all(p.exists() for p in paths.values()):
            return None
        summaries = {name: json.loads(path.read_text()) for name, path in paths.items()}
        if any(data["capacity"] != capacity for data in summaries.values()):
            raise RuntimeError("Baseline Host capacity changed across attempts")
        selected = select_replay(summaries)
        save(choice, dict(case=selected, capacity=capacity, baseline=summaries[selected]))
    saved = json.loads(choice.read_text())
    if saved["capacity"] != capacity or len(cases[saved["case"]]) != 32:
        raise RuntimeError("Cannot reproduce the selected baseline batch at this capacity")
    return saved["case"]


def phase(cfg, root, key, side, tree, source, tokenizer):
    directory = root / key / side
    directory.mkdir(exist_ok=True, parents=True)
    mtp, pressure = key.startswith("mtp"), key.endswith("pressure")
    trace = directory / "trace.jsonl"
    offset = trace.stat().st_size if trace.exists() else 0
    args = serve(cfg, "decode", cfg["pressure_gib" if pressure else "normal_gib"], mtp)
    with service(cfg, "decode", args, directory / "decode.log", tree) as decoder:
        records = [json.loads(line) for line in tail(trace, offset).splitlines()]
        ready = next(r for r in records if r["event"] == "ready")
        capacity = ready["capacity"]
        if (
            ready["source"] != source
            or ready["block"] != 128
            or ready["spec"] != (3 if mtp else 0)
            or capacity < 272
            or (not pressure and capacity < 32 * (32768 + 1024) // 128)
            or ready["scheduler"] not in ("RecomputeScheduler", "AsyncRecomputeScheduler")
        ):
            raise RuntimeError(f"Unexpected scheduler, dimensions or insufficient Host capacity {ready}")
        cases = matrix(pressure, capacity)
        with service(cfg, "proxy", proxy(cfg), directory / "proxy.log", ROOT) as gateway:
            urls = gateway, decoder
            execute_case(cfg, directory, "warmup", [1024] * 4, tokenizer, urls, trace, capacity, 16)
            for name, lengths in cases.items():
                if not (directory / name / "summary.json").exists():
                    execute_case(cfg, directory, name, lengths, tokenizer, urls, trace, capacity)
                    compare(root)
            if pressure and not (directory / "replay" / "summary.json").exists():
                selected = replay_choice(directory, cases, capacity)
                if selected:
                    print("Replaying", selected, "on", side, flush=True)
                    execute_case(
                        cfg, directory, "replay", cases[selected], tokenizer, urls, trace, capacity, replay_of=selected
                    )
                    compare(root)


def finished(root, key, side, plan):
    return all((root / key / side / name / "summary.json").exists() for name in plan[key])


def run(cfg, root, tmp, action):
    plan = build_plan(cfg)
    if git(
        "status", "--porcelain", "--untracked-files=no", "--", "vllm_ascend", "tests", "tools/hisparse_ab", "examples"
    ):
        raise RuntimeError("Use a clean checkout")
    head = git("rev-parse", "HEAD").decode().strip()
    if git("diff", "--name-only", BASE, head, "--", "vllm_ascend").decode().splitlines() != [SCHEDULER]:
        raise RuntimeError("Expected just the scheduler change vs baseline")
    trees = {side: tmp / side for side in ("base", "fixed")}
    sources = {side: stage(tree, side) for side, tree in trees.items()}
    old = root / "manifest.json"
    if old.exists():
        previous = json.loads(old.read_text())
        if previous["head"] != head or previous["config"] != cfg or previous["sources"] != sources:
            raise RuntimeError("Revision or configuration changed. Choose a fresh results directory")
    tests(root, trees)
    if action == "test":
        return 0
    nodes = check_nodes(cfg, root)
    manifest = dict(base=BASE, head=head, config=cfg, nodes=nodes, sources=sources)
    if old.exists() and json.loads(old.read_text()) != manifest:
        raise RuntimeError("Run identity changed. Choose a fresh results directory")
    save(old, manifest)
    save(root / "plan.json", plan)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"], local_files_only=True, trust_remote_code="--trust-remote-code" in cfg["common_extra"]
    )
    prompts(tokenizer, "check", [1024, 16384, 32768])
    if action == "check":
        print("Preflight passed. No model was launched.")
        return 0
    with ExitStack() as producer:
        return run_matrix(cfg, root, trees, sources, plan, tokenizer, producer)


def run_matrix(cfg, root, trees, sources, plan, tokenizer, producer):
    # Leave P loaded across Decode restarts. Re-create the pair after an
    # infrastructure failure to clear any stale transfer and proxy state.
    p_url = None
    for key in plan:
        # Run the pressure baseline first to select both sides' replay
        # without a fifth Decode startup. Reverse the normal pair's order.
        order = ("base", "fixed") if key.endswith("pressure") else ("fixed", "base")
        for side in order:
            for attempt in range(2):
                if finished(root, key, side, plan):
                    break
                directory = root / key / side
                if (
                    side == "fixed"
                    and key.endswith("pressure")
                    and not (directory.parent / "replay.json").exists()
                    and all((directory / case / "summary.json").exists() for case in plan[key] if case != "replay")
                ):
                    break
                directory.mkdir(exist_ok=True, parents=True)
                tree = trees[side]
                module = tree / SCHEDULER
                pristine = module.read_bytes()
                try:
                    instrument(tree, directory / "trace.jsonl", sources[side])
                    if not p_url:
                        p_url = producer.enter_context(
                            service(cfg, "prefill", serve(cfg, "prefill"), root / "prefill.log", ROOT)
                        )
                    fetch(p_url + "/health")
                    phase(cfg, root, key, side, tree, sources[side], tokenizer)
                except Exception:
                    producer.close()
                    p_url = None
                    with (root / "failures.log").open("a") as log:
                        print(key, side, attempt, time.time(), file=log)
                        traceback.print_exc(file=log)
                    traceback.print_exc()
                    compare(root)
                    time.sleep(15)
                finally:
                    module.write_bytes(pristine)
                    # Do not let timestamp-based bytecode reuse a previous trace path.
                    for cache in module.parent.glob("__pycache__/recompute_scheduler.*.pyc"):
                        cache.unlink()
    return compare(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["test", "check", "run"])
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(ROOT):
        raise ValueError("Keep results outside the source checkout")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    with (root / "run.lock").open("w") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(json.loads(args.config.read_text()), root, Path(tmp), args.action)


if __name__ == "__main__":
    sys.exit(main())
