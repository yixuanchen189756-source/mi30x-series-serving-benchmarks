#!/usr/bin/env python3
"""Launch either measured single-host DeepSeek-V4.1-Flash-1017 service profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
IMAGE = "lmsysorg/sglang@sha256:84615bde43049c4380587b267b0163455c4916173535cb1c3574fc3e9f35abcf"
MODEL = "DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
SOURCE = "b07c70112c175eb7ca3c157c7bbc7847cc398d7d"
URL = "http://127.0.0.1:"
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def profiles(mode, image, devices, overlay):
    raw = json.loads((HERE / "serving-profiles.json").read_text())
    roles = {}
    for role, config in raw["profiles"][mode].items():
        if role == "router":
            env = OFFLINE.copy()
        else:
            env = dict(raw["worker_env"], **config.get("env_override", {}))
            env["ROCR_VISIBLE_DEVICES"] = devices
            if not overlay:
                env["PYTHONPATH"] = "/blog/python"
        roles[role] = {"args": config["argv"], "flags": env, "image": image}
    return roles


def manifest(roles):
    if "colocate" in roles:
        s = roles["colocate"]
        return {"argv": s["args"], "env": s["flags"], "image": s["image"]}
    return roles


def path_env(key):
    if not os.environ.get(key):
        raise ValueError(f"Set {key} to a local directory")
    return Path(os.environ[key]).expanduser().resolve()


def validate_inputs(mode, model, code, overlay):
    shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
    if not shards:
        raise ValueError("Empty model weight map")
    for name in {"config.json", "tokenizer.json", *shards}:
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    subprocess.run(["sha256sum", "--quiet", "--check", HERE.parent / "patches/sglang-patched.sha256"],
                   cwd=code, check=True)
    if overlay:
        so = overlay / "mooncake/engine.cpython-312-x86_64-linux-gnu.so"
        if not so.is_file() or not (so.parent / "__init__.py").is_file():
            raise ValueError(f"Incomplete CPython 3.12 Mooncake overlay at {overlay}")
    elif mode == "pd_fp8":
        raise ValueError("Set MOONCAKE_OVERLAY to the patched HIP engine package")


def cmd(role, settings, name, model, code, cache, overlay):
    argv = ["docker", "run", "-d", "--pull=never", "--name", name, "--network", "host",
            "--ipc", "host", "--ulimit", "core=0", "-v", f"{model}:/model:ro"]
    if role != "router":
        argv += ["--pid", "host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                 "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video",
                 "--security-opt", "seccomp=unconfined", "-v", f"{code}:/blog:ro",
                 "-v", f"{cache}/sglang:/root/.cache", "-v", f"{cache}/aiter:/root/.cache/aiter-jit"]
        if overlay:
            argv += ["-v", f"{overlay}:/mc:ro"]
    for key, value in settings["flags"].items():
        argv += ["-e", f"{key}={value}"]
    return [*argv, "--entrypoint", "python3", settings["image"], *settings["args"]]


def fetch(port, endpoint):
    with DIRECT.open(f"{URL}{port}/{endpoint}", timeout=5) as response:
        return json.load(response)


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def snapshots(mode, ids, timeout, directory):
    until = time.monotonic() + timeout
    pending = "model registration"
    while time.monotonic() < until:
        states = subprocess.check_output(["docker", "inspect", "--format", "{{.State.Status}}",
                                          *ids.values()], text=True).splitlines()
        if any(s != "running" for s in states):
            raise RuntimeError(f"Container states {dict(zip(ids, states))}")
        try:
            models = fetch(30000, "v1/models")
            if not any(m.get("id") == MODEL for m in models["data"]):
                raise ValueError("Waiting for served model name")
            info = {"models.json": models, "server-info.json": fetch(30000, "server_info")}
            if mode == "pd_fp8":
                workers = fetch(30000, "workers")["workers"]
                observed = {(w["worker_type"], w["url"]) for w in workers
                            if w.get("is_healthy") and w.get("model_id") == MODEL}
                if observed != {("prefill", URL + "30001"), ("decode", URL + "30002")}:
                    raise ValueError("Waiting for healthy registered prefill and decode workers")
                info["registered-workers.json"] = workers
                for role, port in [("prefill", 30001), ("decode", 30002)]:
                    info[f"{role}-server-info.json"] = fetch(port, "server_info")
            break
        except (OSError, ValueError, KeyError) as exc:
            pending = str(exc)
            time.sleep(4)
    else:
        raise RuntimeError(f"Readiness timed out after {timeout}s: {pending}")
    for file, data in info.items():
        save(directory / file, data)
    for role in ids:
        if role == "router":
            continue
        state = info["server-info.json" if role == "colocate" else f"{role}-server-info.json"]
        required = {"tp_size": 8 if role == "colocate" else 4, "ep_size": 1,
                    "attn_cp_size": 4 if role == "prefill" else 1,
                    "attn_dp_size": 4 if role == "decode" else 1,
                    "moe_runner_backend": "triton", "speculative_moe_runner_backend": "triton",
                    "speculative_algorithm": "DSPARK", "speculative_dspark_block_size": 5,
                    "max_running_requests": 64, "cuda_graph_max_bs_decode": 64}
        if role != "colocate":
            required.update(disaggregation_mode=role, disaggregation_transfer_backend="mooncake")
        for key, expected in required.items():
            if state.get(key) != expected:
                raise ValueError(f"{role}: expected {key}={expected!r}, got {state.get(key)!r}")
        print(f'{role} full KV capacity: {state.get("max_total_num_tokens")} tokens', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("tp8_fp8", "pd_fp8"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the requested profile without Docker or GPUs")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    image = os.environ.get("SERVING_IMAGE", IMAGE)
    devices = os.environ.get("GPU_IDS", "0,1,2,3,4,5,6,7")
    ids_list = devices.split(",")
    if not all(i.isdecimal() for i in ids_list) or len(ids_list) != 8 or len(set(ids_list)) != 8:
        parser.error("GPU_IDS must contain eight distinct comma-separated GPU ordinals")
    overlay = path_env("MOONCAKE_OVERLAY") if os.environ.get("MOONCAKE_OVERLAY") else None
    roles = profiles(args.mode, image, devices, overlay or args.mode == "pd_fp8")
    requested = manifest(roles)
    if args.dry_run:
        print(json.dumps(requested, indent=2))
        return
    model, code, cache = (path_env(key) for key in ("MODEL_DIR", "SGLANG_SRC", "CACHE_DIR"))
    validate_inputs(args.mode, model, code, overlay)
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True).strip()
    # Test the measured endpoints before creating a container on shared host networking.
    ports = (30000, 30100) if args.mode == "tp8_fp8" else (30000, 30001, 30002, 30004, 30101, 30102)
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    for subdir in ("sglang", "aiter"):
        (cache / subdir).mkdir(parents=True, exist_ok=True)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    save(directory / "requested-config.json", requested)
    provenance = {"image_id": image_id, "model": MODEL, "declared_model_revision": os.environ.get("MODEL_REVISION", REVISION),
                  "sglang_base_commit": SOURCE}
    if overlay:
        so = overlay / "mooncake/engine.cpython-312-x86_64-linux-gnu.so"
        with so.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        provenance["mooncake_engine_sha256"] = digest.hexdigest()
    save(directory / "serving-provenance.json", provenance)
    ids = {}
    try:
        for role, settings in roles.items():
            name = "ds41-" + args.mode.replace("_", "-") + "-" + role
            ids[role] = subprocess.check_output(cmd(role, settings, name, model, code, cache, overlay), text=True).strip()
            print(f"{role}: {name} {ids[role]}", flush=True)
        save(directory / "containers.json", ids)
        snapshots(args.mode, ids, args.timeout, directory)
    except BaseException:
        for role, ident in ids.items():
            with (directory / f"{role}-startup.log").open("w") as log:
                subprocess.run(["docker", "logs", "--tail", "400", ident], stdout=log, stderr=subprocess.STDOUT)
        if ids:
            subprocess.run(["docker", "stop", *ids.values()])
        raise
    print(f"Ready at {URL}30000, model {MODEL}. Snapshots in {directory}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
