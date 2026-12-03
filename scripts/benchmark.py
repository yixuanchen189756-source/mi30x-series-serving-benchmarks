#!/usr/bin/env python3
"""Run the fixed 200-request DeepSeek-1017 native benchmark at concurrency 64."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
RESULT = "bench_result_50k_5k_c64.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tp8_fp8", "pd_fp8"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=os.environ.get("MODEL_PATH"),
                        help="Local model/tokenizer directory visible to the client; defaults to MODEL_PATH.")
    parser.add_argument("--served-model-name", default="DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--base-url", default=os.environ.get("BENCH_BASE_URL", "http://127.0.0.1:30000"))
    parser.add_argument("--worker-host", default="127.0.0.1", help="Host of the scheduler telemetry endpoints.")
    parser.add_argument("--ports", type=int, nargs="+", help="Colocated port or the prefill and decode ports.")
    parser.add_argument("--external-sampler", action="store_true", help="Run collect_runtime.py separately.")
    args = parser.parse_args()
    if not args.model_path or not args.model_path.is_dir():
        parser.error("Supply an existing local model/tokenizer directory with --model-path or MODEL_PATH.")
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("--base-url must be an HTTP(S) endpoint without credentials, query or fragment.")
    ports = args.ports or ([30000] if args.mode == "tp8_fp8" else [30001, 30002])
    if len(ports) != (1 if args.mode == "tp8_fp8" else 2) or len(set(ports)) != len(ports) or any(not 0 < p < 65536 for p in ports):
        parser.error("Supply one valid colocated port, or distinct prefill and decode ports.")
    directory = args.run_dir.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    occupied = [RESULT, "receipts"]
    if not args.external_sampler:
        occupied.append("gpu-runtime.jsonl")
    if any((directory/name).exists() for name in occupied):
        parser.error("This run directory already contains benchmark output; select a fresh run directory.")

    def official_args(endpoint, model, output, model_name):
        return ["--backend", "sglang", "--base-url", endpoint, "--model", model,
                "--served-model-name", model_name, "--tokenizer", model, "--dataset-name", "random-ids",
                "--random-input-len", "50000", "--random-output-len", "5000", "--random-range-ratio", "1",
                "--tokenize-prompt", "--num-prompts", "200", "--max-concurrency", "64", "--seed", "42",
                "--temperature", "0", "--request-rate", "inf", "--warmup-requests", "1",
                "--cache-report", "--output-details", "--output-file", output]

    # Do not copy user paths, hostname, environment values or request headers into the saved invocation.
    public_args = official_args("<endpoint>", "<model-directory>", RESULT, "<served-model-name>")
    with (directory/"benchmark-argv.json").open("x") as f:
        json.dump({"mode": args.mode, "native_cli_args": public_args}, f, indent=2)
        f.write("\n")
    env = {**os.environ, "RAW_AUDIT_DIR": str(directory/"receipts"), "PYTHONUNBUFFERED": "1"}
    direct = [x for x in (env.get("NO_PROXY"), env.get("no_proxy"), url.hostname, args.worker_host, "localhost", "127.0.0.1") if x]
    env["NO_PROXY"] = env["no_proxy"] = ",".join(direct)
    sampler = None
    try:
        if not args.external_sampler:
            sampler = subprocess.Popen([sys.executable, str(HERE/"collect_runtime.py"), "--run-dir", str(directory),
                                        "--mode", args.mode, "--host", args.worker_host, "--ports", *map(str, ports)], env=env)
        argv = official_args(args.base_url, str(args.model_path.resolve()), str(directory/RESULT), args.served_model_name)
        subprocess.run([sys.executable, str(HERE/"native_receipts.py"), *argv], check=True, env=env)
        if sampler and sampler.poll() is not None:
            raise RuntimeError("The telemetry sampler exited during the benchmark. Inspect its console output.")
    finally:
        if sampler and sampler.poll() is None:
            sampler.terminate()
            sampler.wait(timeout=15)
    print(f"Verified result: {directory/RESULT}")


if __name__ == "__main__":
    main()
