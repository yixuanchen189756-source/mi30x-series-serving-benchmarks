"""Replay the 200 verified SGLang prompts through vLLM's streaming NIXL proxy."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import secrets
import statistics
import sys
import time
from types import SimpleNamespace
from urllib.error import HTTPError

HERE = Path(__file__).resolve().parent
REF = HERE / "inputs" / "manifest.json"
CLIENT_SPEC = importlib.util.spec_from_file_location("check_pd", HERE / "check-pd.py")
pd = importlib.util.module_from_spec(CLIENT_SPEC)
CLIENT_SPEC.loader.exec_module(pd)
N, ISL, OSL, C = 200, 50000, 5000, 64


def load_prompts(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (manifest["seed"], manifest["tokenizer_vocab_size"], len(manifest["requests"])) != (42, 128000, N):
        raise ValueError("Unexpected source manifest")
    vocab = list(range(128000)) * 2
    result, hashes = [], []
    for i, item in enumerate(manifest["requests"]):
        start = item["first_token"]
        prompt = vocab[start:start + ISL]
        sha = pd.digest(prompt)
        if (i, ISL, prompt[-1], sha) != (item["index"], item["input_tokens"], item["last_token"], item["prompt_sha256"]):
            raise ValueError(f"Prompt {i} did not reproduce the archived fingerprint")
        result.append(prompt)
        hashes.append(sha)
    if len(set(hashes)) != N:
        raise ValueError("Manifest has duplicate input IDs")
    return result, hashes, hashlib.sha256(raw).hexdigest()


def request(args, model, prompt, salt, idx, sha, warm=False):
    row = {"phase": "warmup" if warm else "measurement", "index": idx, "prompt_sha256": sha,
           "start_unix_s": time.time(), "start_monotonic": time.monotonic(), "verified": False}
    opts = SimpleNamespace(router_port=args.router_port, output_tokens=32 if warm else OSL,
                           timeout=args.warmup_timeout if warm else args.timeout)
    try:
        checks = pd.complete(opts, model, prompt, salt, row)
        row["checks"] = checks
        row["verified"] = all(checks.values())
        if not row["verified"]:
            row["error"] = "Exact streaming receipt failed: " + ", ".join(k for k, v in checks.items() if not v)
        if "first_token_after_headers_s" in row:
            row["ttft_s"] = row["headers_s"] + row["first_token_after_headers_s"]
            row["tpot_s"] = (row["request_wall_s"] - row["ttft_s"]) / (opts.output_tokens - 1)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, HTTPError):
            row["http_status"] = exc.code
            row["error"] += " " + exc.read(512).decode(errors="replace")
    row.update(end_unix_s=time.time(), end_monotonic=time.monotonic())
    return row


def snapshot(ports):
    return {role: pd.counters(port) for role, port in ports.items()}


def settle(ports, before, count, seconds=20):
    end = time.monotonic() + seconds
    while True:
        after = snapshot(ports)
        changes = {k: pd.delta(before[k], after[k]) for k in ports}
        if all(role["request_success_total"] >= count for role in changes.values()) or time.monotonic() >= end:
            return after, changes
        time.sleep(0.5)


def distribution(values, multiplier=1):
    if not values:
        return None
    data = sorted(x * multiplier for x in values)
    def percentile(q):
        loc = (len(data) - 1) * q
        lo = math.floor(loc)
        return data[lo] + (data[math.ceil(loc)] - data[lo]) * (loc - lo)
    return {"mean": statistics.mean(data), "p50": percentile(.5), "p95": percentile(.95),
            "p99": percentile(.99), "min": data[0], "max": data[-1]}


def summarize(rows, wall):
    good = [r for r in rows if r["verified"]]
    exact = len(good) == N and len({r["index"] for r in good}) == N
    correct_tokens = sum(r["usage"]["completion_tokens"] for r in good)
    events = [(r[key], change) for r in rows for key, change in (("start_monotonic", 1), ("end_monotonic", -1))]
    active = peak = 0
    for _, step in sorted(events):
        active += step
        peak = max(peak, active)
    cached = [(r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") for r in good]
    return {"whole_batch_verified": exact, "requests_dispatched": len(rows), "requests_verified": len(good),
            "failed_indices": sorted(r["index"] for r in rows if not r["verified"]),
            "undispatched_indices": sorted(set(range(N)) - {r["index"] for r in rows}),
            "wall_s": wall, "client_active_peak": peak, "verified_output_tokens": correct_tokens,
            "verified_input_tokens": sum(r["usage"]["prompt_tokens"] for r in good),
            "output_tokens_per_s": correct_tokens / wall if exact else None,
            "ttft_ms": distribution([r["ttft_s"] for r in good], 1000),
            "tpot_ms": distribution([r["tpot_s"] for r in good], 1000),
            "request_wall_s": distribution([r["request_wall_s"] for r in good]),
            "decode_usage_cached_tokens_reported_requests": sum(n is not None for n in cached),
            "decode_usage_cached_tokens_sum": sum(n for n in cached if n is not None) if any(n is not None for n in cached) else None}


def run(args):
    prompts, hashes, manifest_sha = load_prompts(args.manifest)
    print("Verified all 200 archived prompt hashes", file=sys.stderr, flush=True)
    if args.validate_only:
        print(json.dumps({"verified": N, "manifest_sha256": manifest_sha, "first_sha256": hashes[0]}))
        return True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    receipt_path = args.out_dir / "receipts.jsonl"
    if summary_path.exists() or receipt_path.exists():
        raise ValueError("Choose a fresh output directory to preserve prior receipts")
    ports = {"prefill": args.prefill_port, "decode": args.decode_port}
    salt = secrets.token_hex(32)
    report = {"status": "starting", "manifest": str(args.manifest), "manifest_sha256": manifest_sha,
              "all_200_hashes_match": True, "count": N, "input_tokens": ISL, "output_tokens": OSL,
              "concurrency": C, "request_rate": "unlimited", "ports": {**ports, "router": args.router_port},
              "warmup_policy": "first measured input, 32 tokens, no flush; one fresh cache salt shared by all requests",
              "cache_accounting": "P local_cache_hit is P-side input reuse. D usage.cached_tokens can include P-to-D KV."}
    pd.save(report, summary_path)
    try:
        report["versions"] = {k: json.loads(pd.get(v, "/version"))["version"] for k, v in ports.items()}
        models = {k: [s["id"] for s in json.loads(pd.get(v, "/v1/models"))["data"]] for k, v in ports.items()}
        model = args.model or next((m for m in models["prefill"] if m in models["decode"]), None)
        if not model or any(model not in values for values in models.values()):
            raise ValueError(f"No common requested served model: {models}")
        report["model"] = model
        before = snapshot(ports)
        report.update(status="warmup_running", warmup_start_unix_s=time.time(), counters_before_warmup=before)
        pd.save(report, summary_path)
        print(f"Warmup 50000/32 via port {args.router_port}, idle timeout {args.warmup_timeout}s", file=sys.stderr, flush=True)
        with receipt_path.open("x", buffering=1) as sink:
            warm = request(args, model, prompts[0], salt, 0, hashes[0], warm=True)
            sink.write(json.dumps(warm) + "\n")
            report["warmup"] = warm
            pd.save(report, summary_path)
            if not warm["verified"]:
                raise ValueError("Warmup failed: " + warm.get("error", "receipt mismatch"))
            pre, warm_changes = settle(ports, before, 1)
            report["warmup_counter_delta"] = warm_changes
            checks = report["warmup_transfer_checks"] = pd.transfer_checks(warm_changes, ISL)
            if not all(checks.values()):
                raise ValueError(f"Warmup transfer or isolation checks failed: {checks}")
            if args.warmup_only:
                report["status"] = "warmup_passed"
                pd.save(report, summary_path)
                return True
            rows = []
            report.update(status="measurement_running", counters_before_measurement=pre,
                          measurement_start_unix_s=time.time())
            pd.save(report, summary_path)
            print("Starting 200 requests at C64", file=sys.stderr, flush=True)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=C) as pool:
                def submit(i):
                    return pool.submit(request, args, model, prompts[i], salt, i, hashes[i])
                next_index = C
                pending = {submit(i) for i in range(C)}
                failed = False
                while pending:
                    ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        row = future.result()
                        rows.append(row)
                        sink.write(json.dumps(row) + "\n")
                        failed |= not row["verified"]
                        print(f"{len(rows)}/{N} index={row['index']} ok={row['verified']} {row.get('error','')}", file=sys.stderr, flush=True)
                    while not failed and next_index < N and len(pending) < C:
                        pending.add(submit(next_index))
                        next_index += 1
            wall = time.monotonic() - started
            report["measurement_end_unix_s"] = time.time()
            report["measurement"] = summarize(rows, wall)
            pd.save(report, summary_path)
            post, changes = settle(ports, pre, report["measurement"]["requests_verified"])
            report.update(counters_after_measurement=post, measurement_counter_delta=changes)
            report["status"] = "passed" if report["measurement"]["whole_batch_verified"] else "failed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    pd.save(report, summary_path)
    print(json.dumps({"status": report["status"], "error": report.get("error"), "summary": str(summary_path)}), flush=True)
    return report["status"] == "passed"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=REF)
    ap.add_argument("--out-dir", type=Path, default=Path("match200"))
    ap.add_argument("--router-port", type=int, default=32053)
    ap.add_argument("--prefill-port", type=int, default=32051)
    ap.add_argument("--decode-port", type=int, default=32052)
    ap.add_argument("--model")
    ap.add_argument("--warmup-timeout", type=float, default=300)
    ap.add_argument("--timeout", type=float, default=1800, help="Measured request socket idle timeout, seconds")
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--validate-only", action="store_true", help="Check fingerprints without HTTP or output files")
    args = ap.parse_args()
    if min(args.timeout, args.warmup_timeout) <= 0:
        ap.error("Timeouts must be positive")
    return 0 if run(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
