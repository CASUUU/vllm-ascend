# SPDX-License-Identifier: Apache-2.0
"""A3 experiment controller. Each case gets its own Mooncake master and two processes."""

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from analyze import BLOCKS, read_events, successful_puts, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = ("2-6", "6-2", "2-4", "4-2", "4-6", "6-4")


def plan(name, devices, port):
    p, d = map(int, name.split("-"))
    if not 0 < len(devices) <= 16 or len(set(devices)) != len(devices) or min(devices) < 0 or p + d > len(devices):
        raise ValueError(f"{name} requires {p + d} distinct allocated device IDs. Supply at most 16.")
    return dict(p=p, d=d, producer=devices[:p], consumer=devices[-d:], port=port)


def wait_for(label, ready, processes, timeout):
    print("Waiting for", label, flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name, process in processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited ({process.returncode}) during {label}. See {name}.log")
        if ready():
            return
        time.sleep(0.5)
    raise TimeoutError(f"{label} after {timeout}s")


def change_phase(folder, phase):
    tmp = folder / "phase.tmp"
    tmp.write_text(phase)
    tmp.replace(folder / "phase")
    with (folder / "timeline.log").open("a") as log:
        print(time.monotonic_ns(), phase, file=log)


def launch(processes, folder, name, cmd, env):
    with (folder / f"{name}.log").open("w") as log:
        processes[name] = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env, start_new_session=True
        )


def cleanup(folder, processes):
    (folder / "stop").touch()
    for name, process in reversed(processes.items()):
        if name != "master":
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=12)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def execute(folder, spec, timeout, env, processes):
    port = spec["port"]
    for number in range(port, port + 4):
        if listening(number):
            raise RuntimeError(f"Port {number} is already in use")
    address = f"127.0.0.1:{port}"
    config = folder / "mooncake.json"
    config.write_text(
        json.dumps(
            dict(
                master_server_address=address,
                metadata_server="P2PHANDSHAKE",
                protocol="ascend",
                device_name="",
                global_segment_size=1 << 30,
                enable_ssd_offload=False,
            ),
            indent=2,
        )
    )
    env = dict(env, MOONCAKE_CONFIG_PATH=str(config), MOONCAKE_MASTER=address, MOONCAKE_GLOBAL_SEGMENT_SIZE="1GB")
    change_phase(folder, "master")
    launch(
        processes,
        folder,
        "master",
        ["mooncake_master", "--port", str(port), "--metrics_port", str(port + 1), "--default_kv_lease_ttl", "11000"],
        env,
    )
    wait_for("private master", lambda: listening(port), processes, 60)

    def start(role):
        change_phase(folder, role)
        cards = ",".join(map(str, spec[role]))
        launch(
            processes,
            folder,
            role,
            [sys.executable, "-u", str(HERE / "engine.py"), role],
            dict(env, ASCEND_RT_VISIBLE_DEVICES=cards),
        )
        wait_for(f"{role} initialization", (folder / f"kv_{role}.ready").exists, processes, timeout)

    def request(phase):
        change_phase(folder, phase)
        wait_for(phase, (folder / f"{phase}.json").exists, processes, timeout)

    start("consumer")
    for phase in ("cold1", "local", "cold2"):
        request(phase)
    start("producer")
    request("write")
    # Wait for the actual TP-rank writers, including the truncated four-rank layout.
    events = read_events(folder, live=True)
    writers = {e["rank"]: e["sub_keys"] for e in events if e["op"] == "layout" and e["role"] == "kv_producer"}
    if set(writers) != set(range(spec["p"])):
        raise RuntimeError("Missing producer traces. Check the external connector module path.")
    expected = BLOCKS * sum(writers.values())
    wait_for(
        f"{expected} committed producer keys",
        lambda: len(successful_puts(read_events(folder, live=True))) >= expected,
        processes,
        min(120, timeout),
    )
    for phase in ("reuse1", "reuse2"):
        request(phase)
    change_phase(folder, "done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", help="Comma-separated allocated A3 IDs in the current environment")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--port", type=int, default=50088)
    parser.add_argument("--timeout", type=int, default=900, help="Per startup or request, in seconds")
    parser.add_argument("--out", type=Path, help="New output directory. Defaults to a unique temporary directory.")
    parser.add_argument("--plan", action="store_true", help="Print assignments without importing any NPU dependencies")
    args = parser.parse_args()
    if not args.devices and not args.plan:
        parser.error("explicit --devices required for a hardware run")
    if len(set(args.cases)) != len(args.cases) or args.timeout <= 0 or not 1024 <= args.port <= 65512:
        parser.error("use unique cases, a positive timeout and a base port from 1024 to 65512")
    devices = list(map(int, args.devices.split(","))) if args.devices else list(range(10))
    specs = {name: plan(name, devices, args.port + 4 * i) for i, name in enumerate(args.cases)}
    print(json.dumps(specs, indent=2), flush=True)
    if args.plan:
        return 0
    if sys.platform != "linux" or not shutil.which("mooncake_master"):
        parser.error("run on Linux with the A3 environment and mooncake_master on PATH")
    inherited = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if inherited and not set(devices).issubset(set(map(int, inherited.split(",")))):
        parser.error("requested devices exceed inherited ASCEND_RT_VISIBLE_DEVICES")
    if args.out:
        root = args.out.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="a3-tp-")).resolve()
    print("Results:", root, flush=True)
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_KV_CACHE_LAYOUT="NHD",
        ASCEND_ENABLE_USE_FABRIC_MEM="1",
        ACL_OP_INIT_MODE="1",
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join([str(HERE), str(ROOT), os.environ.get("PYTHONPATH", "")]),
    )
    with (root / "environment.log").open("w") as log:
        for cmd in (
            ["git", "rev-parse", "HEAD"],
            ["git", "status", "--short"],
            ["npu-smi", "info"],
            [sys.executable, "-m", "pip", "list", "--disable-pip-version-check"],
        ):
            print(cmd, file=log, flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    subprocess.run(
        [sys.executable, str(HERE / "build_model.py"), str(root / "model")], env=env, check=True, timeout=args.timeout
    )
    for name, spec in specs.items():
        folder = root / name
        folder.mkdir()
        (folder / "case.json").write_text(json.dumps(spec, indent=2))
        print("Starting", name, flush=True)
        processes = {}
        try:
            execute(folder, spec, args.timeout, env, processes)
        except Exception:
            (folder / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        finally:
            cleanup(folder, processes)
            summarize(root)
    return 0 if summarize(root) else 1


if __name__ == "__main__":
    sys.exit(main())
