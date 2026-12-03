"""Prove vLLM 0.34.0 NIXL pull and verify streamed token counts, one request at a time."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import struct
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


CLIENT = build_opener(ProxyHandler({}))
ERRORS = ("nixl_num_failed_transfers_total", "nixl_num_failed_notifications_total",
          "nixl_num_kv_expired_reqs_total", "nixl_num_notifications_after_expiry_total")
NAMES = {"nixl_bytes_transferred_count", "nixl_bytes_transferred_sum", "nixl_num_descriptors_sum",
         "nixl_xfer_time_seconds_sum", "prompt_tokens_total", "prompt_tokens_by_source_total",
         "request_success_total", "generation_tokens_total", "external_prefix_cache_hits_total",
         "external_prefix_cache_queries_total", "num_preemptions_total", *ERRORS}
SAMPLE = re.compile(r'^vllm:(\w+)(?:\{(.*)\})?\s+(\S+)')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
SOURCES = {s: "prompt_tokens_by_source_total/" + s
           for s in ("local_compute", "local_cache_hit", "external_kv_transfer")}


def get(port, path, timeout=15):
    with CLIENT.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
        return resp.read()


def counters(port):
    result = {}
    for line in get(port, "/metrics").decode().splitlines():
        m = SAMPLE.match(line)
        if not m or m[1] not in NAMES:
            continue
        labels = dict(LABEL.findall(m[2] or ""))
        name = m[1] if m[1] != "prompt_tokens_by_source_total" else m[1] + "/" + labels["source"]
        # Preserve engine/model/reason labels to detect resets before summing.
        series = json.dumps(labels, sort_keys=True, separators=(",", ":"))
        result.setdefault(name, {})[series] = float(m[3])
    for required in ("prompt_tokens_total", "request_success_total", *SOURCES.values()):
        if required not in result:
            raise ValueError(f"Port {port}: missing vLLM counter {required}")
    return result


def delta(before, after):
    result = {}
    for name in before.keys() | after.keys():
        left, right = before.get(name, {}), after.get(name, {})
        if left.keys() - right.keys():
            raise ValueError(f"Metric series disappeared: {name}")
        increments = [value - left.get(series, 0) for series, value in right.items()]
        if any(v < 0 for v in increments):
            raise ValueError(f"Metric counter reset: {name}")
        result[name] = sum(increments)
    return result


def prompt_for(length):
    rng = random.Random((42 << 32) + length)
    return [rng.randrange(1024, 30000) for _ in range(length)]


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def read_stream(response, prompt, row):
    if response.headers.get_content_type() != "text/event-stream":
        raise ValueError("Router did not return an SSE completion")
    ids = []
    started = time.monotonic()
    for line in response:
        if not line.startswith(b"data:"):
            continue
        body = line[5:].strip()
        if body == b"[DONE]":
            row["done"] = True
            break
        frame = json.loads(body)
        if frame.get("error"):
            raise ValueError(str(frame["error"])[:500])
        if frame.get("usage") is not None:
            row["usage"] = frame["usage"]
        for choice in frame.get("choices", []):
            if choice.get("index") != 0:
                raise ValueError("Unexpected completion index")
            echo = choice.get("prompt_token_ids")
            if echo is not None:
                if echo != prompt:
                    raise ValueError("Returned prompt IDs do not match the submitted IDs")
                row["prompt_echo_matches"] = True
            tokens = choice.get("token_ids") or []
            if tokens and not ids:
                row["first_token_after_headers_s"] = time.monotonic() - started
            ids.extend(tokens)
            if choice.get("finish_reason") is not None:
                row["finish_reason"] = choice["finish_reason"]
    row["returned_token_ids"] = len(ids)
    row["output_ids_sha256"] = digest(ids)


def complete(args, model, prompt, salt, row):
    payload = {"model": model, "prompt": prompt, "temperature": 0, "max_tokens": args.output_tokens,
               "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
               "return_token_ids": True, "cache_salt": salt}
    req = Request(f"http://127.0.0.1:{args.router_port}/v1/completions",
                  json.dumps(payload).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with CLIENT.open(req, timeout=args.timeout) as resp:
            row["http_status"] = resp.status
            row["headers_s"] = time.monotonic() - start
            read_stream(resp, prompt, row)
    finally:
        row["request_wall_s"] = time.monotonic() - start
    usage = row.get("usage", {})
    return {"http_200": row["http_status"] == 200, "sse_done": row.get("done", False),
            "finish_length": row.get("finish_reason") == "length",
            "prompt_echo": row.get("prompt_echo_matches", False),
            "prompt_usage": usage.get("prompt_tokens") == len(prompt),
            "output_usage": usage.get("completion_tokens") == args.output_tokens,
            "output_ids": row["returned_token_ids"] == args.output_tokens}


def transfer_checks(diff, n):
    p, d = diff["prefill"], diff["decode"]
    source = {key: d[name] for key, name in SOURCES.items()}
    return {
        "one_success_each": p["request_success_total"] == d["request_success_total"] == 1,
        "cold_prefill_and_decode": p[SOURCES["local_cache_hit"]] == source["local_cache_hit"] == 0,
        "prefill_computed": p[SOURCES["local_compute"]] > 0,
        "decode_prompt_accounted": d["prompt_tokens_total"] == sum(source.values()) == n,
        "decode_nixl_completed": d.get("nixl_bytes_transferred_count", 0) > 0,
        "decode_nixl_bytes": d.get("nixl_bytes_transferred_sum", 0) > 0,
        "decode_external_tokens": source["external_kv_transfer"] > 0,
        "no_observed_connector_errors": all(role.get(k, 0) == 0 for role in (p, d) for k in ERRORS),
    }


def save(report, path):
    if path:
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role, port in (("router", 32053), ("prefill", 32051), ("decode", 32052)):
        parser.add_argument(f"--{role}-port", type=int, default=port)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--model", help="By default use the first P-side model ID also served by D")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP socket timeout per request, seconds")
    parser.add_argument("--settle-seconds", type=float, default=20, help="Time allowed for delayed metrics")
    parser.add_argument("--output", type=Path, help="Atomically update this JSON after each stage")
    args = parser.parse_args()
    if min([*args.lengths, args.output_tokens, args.timeout]) <= 0 or args.settle_seconds < 0:
        parser.error("Lengths, output tokens and timeout must be positive; settling time may be zero.")
    ports = {key: getattr(args, key + "_port") for key in ("prefill", "decode", "router")}
    workers = {key: ports[key] for key in ("prefill", "decode")}
    report = {"status": "running", "ports": ports, "cases": []}
    case = None
    try:
        versions = {key: json.loads(get(port, "/version"))["version"] for key, port in workers.items()}
        report["versions"] = versions
        if any(v.split("+")[0] != "0.34.0" for v in versions.values()):
            raise ValueError(f"Expected v0.34.0 on both roles; received {versions}")
        get(ports["router"], "/health")
        listed = {k: [m["id"] for m in json.loads(get(v, "/v1/models"))["data"]] for k,v in workers.items()}
        model = args.model or next((m for m in listed["prefill"] if all(m in v for v in listed.values())), None)
        if not model or any(model not in names for names in listed.values()):
            raise ValueError(f"No common requested model on all endpoints: {listed}")
        report.update(model=model, output_tokens=args.output_tokens, seed=42)
        for length in args.lengths:
            prompt = prompt_for(length)
            case = {"input_tokens": length, "input_sha256": digest(prompt), "status": "running",
                    "start_unix_s": time.time()}
            report["cases"].append(case)
            save(report, args.output)
            print(f"Checking {length} input / {args.output_tokens} output tokens", file=sys.stderr, flush=True)
            before = {k: counters(v) for k, v in workers.items()}
            case["before"] = before
            save(report, args.output)
            try:
                case["response_checks"] = complete(args, model, prompt, secrets.token_hex(32), case)
            except Exception as exc:
                case["request_error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                deadline = time.monotonic() + args.settle_seconds
                while True:
                    after = {k: counters(v) for k, v in workers.items()}
                    case["after"] = after
                    diff = {k: delta(before[k], after[k]) for k in workers}
                    case["delta"] = diff
                    case["missing_failure_counters"] = {k: [name for name in ERRORS if name not in role]
                                                        for k, role in diff.items()}
                    checks = case["transfer_checks"] = transfer_checks(diff, length)
                    if all(checks.values()) or "response_checks" not in case or time.monotonic() >= deadline:
                        break
                    time.sleep(0.5)
            if not all(case["response_checks"].values()) or not all(checks.values()):
                raise ValueError("Per-request response or transfer checks failed; see check booleans")
            case.update(status="passed", end_unix_s=time.time())
            save(report, args.output)
        report["status"] = "passed"
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, HTTPError):
            message += " " + exc.read(500).decode(errors="replace")
        report.update(status="failed", error=message)
        if case is not None:
            case.update(status="failed", end_unix_s=time.time())
    save(report, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
