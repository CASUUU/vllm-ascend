# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Node checks and bounded process ownership. The controller streams this to P over SSH."""

import contextlib
import hashlib
import importlib.metadata
import json
import os
import select
import signal
import socket
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def check(model, host, ports):
    if torch.npu.device_count() != 16:
        raise RuntimeError("Expose exactly the 16 allocated A3 devices on each node")
    for port in ports:
        with socket.socket() as sock:
            sock.bind((host, port))
    versions = {p: importlib.metadata.version(p) for p in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    data = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(model).glob("*.json")
        if p.name
        in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "quant_model_description.json",
        )
    }
    if "config.json" not in data or not any(Path(model).glob("*.safetensors")):
        raise ValueError("Missing local model configuration or weights")
    devices = [torch.npu.get_device_name(i) for i in range(16)]
    for i in range(16):
        free, total = torch.npu.mem_get_info(i)
        if free < 0.9 * total:
            raise RuntimeError(f"Device {i} already has more than 10% of memory in use")
    if not all("910" in d for d in devices):
        raise RuntimeError(f"Expected A3 devices, found {devices}")
    print(json.dumps(dict(versions=versions, model=data, devices=devices, hostname=socket.gethostname())), flush=True)


def supervise(args):
    # The SSH channel is the ownership lease. EOF, a controller crash, or a
    # missing heartbeat terminates only this service's process group.
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: sys.exit(1))
    child = subprocess.Popen(args, start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        while child.poll() is None:
            ready, _, _ = select.select([sys.stdin], [], [], 120)
            if not ready or not os.read(0, 1024):
                break
    finally:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=45)
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=10)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3], [int(p) for p in sys.argv[4:]])
    else:
        supervise(sys.argv[2:])
