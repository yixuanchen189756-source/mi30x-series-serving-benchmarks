"""Check that four ready TP2 replicas map one physical FP8 PLE backing file."""

import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


MODEL = "Qwen3.8-Flash-Next-FP8"
MAPPING = re.compile(
    r"Mapped shared Qwen PLE dev=(\d+) inode=(\d+), "
    r"rows \[(\d+), (\d+)\), bytes=(\d+)"
)
HTTP = build_opener(ProxyHandler({}))


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.STDOUT)


def mappings(log, identity, rows, columns):
    rank_rows = rows // 2
    rank_bytes = rank_rows * columns
    expected = {
        (*identity, 0, rank_rows, rank_bytes),
        (*identity, rank_rows, rows, rank_bytes),
    }
    recorded = [tuple(map(int, match)) for match in MAPPING.findall(log)]
    if len(recorded) != 2 or set(recorded) != expected:
        raise ValueError(f"Expected both TP2 mappings: {expected}. Observed: {recorded}.")
    return [
        {"device": device, "inode": inode, "rows": [start, end], "bytes": size}
        for device, inode, start, end, size in sorted(recorded)
    ]


def verify_ready(pending):
    deadline = time.monotonic() + int(os.getenv("QWEN_READY_TIMEOUT", "3600"))
    while pending and time.monotonic() < deadline:
        for name, port in tuple(pending.items()):
            phase = docker("inspect", "-f", "{{.State.Status}}", name).strip()
            if phase != "running":
                raise RuntimeError(f"{name} is {phase}. Check 'docker logs {name}'.")
            try:
                with HTTP.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                    models = json.load(response)["data"]
            except OSError:
                continue
            if MODEL not in {model["id"] for model in models}:
                raise RuntimeError(f"Unexpected served model on port {port}: {models}")
            del pending[name]
        if pending:
            time.sleep(3)
    if pending:
        raise TimeoutError(f"Replicas did not become ready: {pending}")


def main():
    cache, prefix, *ports = sys.argv[1:]
    if len(ports) != 4:
        raise SystemExit("Expected cache directory, container prefix and four local ports.")
    cache = Path(cache)
    manifest = json.loads((cache / "manifest.json").read_text())
    info = (cache / "table.fp8").stat()
    identity = info.st_dev, info.st_ino
    rows, columns = manifest["rows"], manifest["columns"]
    if manifest["table"] != dict(device=info.st_dev, inode=info.st_ino, size_bytes=info.st_size):
        raise RuntimeError("The host table differs from its manifest.")
    replicas = {f"{prefix}-{i}": int(port) for i, port in enumerate(ports)}
    verify_ready(replicas.copy())
    receipts = []
    for name, port in replicas.items():
        actual = docker("exec", name, "stat", "-Lc", "%d:%i", "/bench/shared-ple/table.fp8").strip()
        if actual != f"{info.st_dev}:{info.st_ino}":
            raise RuntimeError(f"{name} mounted a different device/inode: {actual}")
        log = docker("logs", name)
        if "Prefill cadence: applying prefill_schedule_interval=16 locally" not in log:
            raise RuntimeError(f"{name} did not report local prefill cadence 16.")
        receipts.append(
            {"container": name, "port": port, "ranks": mappings(log, identity, rows, columns)}
        )
    receipt = {
        "status": "passed",
        "table": {"device": info.st_dev, "inode": info.st_ino, "bytes": info.st_size,
                  "sha256": manifest["table_sha256"]},
        "replicas": receipts,
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
