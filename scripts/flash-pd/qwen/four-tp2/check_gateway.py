#!/usr/bin/env python3
"""Verify four loopback replicas and consistent X-PD-Session-ID routing."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "Qwen3.8-Flash-Next-FP8"
PROXY = 33350
REPLICAS = (33351, 33352, 33353, 33354)
CLIENT = build_opener(ProxyHandler({}))


def request(port, path, session=None, payload=None, timeout=10):
    headers = {}
    data = None
    if session is not None:
        headers["X-PD-Session-ID"] = session
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", headers=headers, data=data)
    return CLIENT.open(req, timeout=timeout)


def upstream_port(response):
    value = response.headers.get("X-Qwen-Replica", "")
    prefix, _, port = value.rpartition(":")
    if prefix != "127.0.0.1" or not port.isdigit():
        raise ValueError(f"Missing, retried, or invalid replica route {value!r}")
    return int(port)


def inspect_route(port, model, session=None, *, routed=True):
    with request(port, "/v1/models", session, timeout=3) as response:
        data = json.load(response)["data"]
        if not any(row["id"] == model for row in data):
            raise ValueError(f"{port}: served model {model!r} unavailable")
        return upstream_port(response) if routed else port


def check_direct(port, model):
    with request(port, "/health", timeout=3) as response:
        if response.status != 200:
            raise ValueError(f"{port}: not healthy")
    return inspect_route(port, model, routed=False)


def write_json(path, data):
    staging = path.with_name(f".{path.name}.tmp")
    staging.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway-port", type=int, default=PROXY)
    parser.add_argument("--replica-ports", type=int, nargs=4, default=REPLICAS)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set((*args.replica_ports, args.gateway_port))) != 5:
        parser.error("the gateway and four replicas need distinct ports")

    deadline = time.monotonic() + args.timeout_s
    with ThreadPoolExecutor(max_workers=16) as pool:
        while True:
            try:
                list(pool.map(lambda port: check_direct(port, args.model), args.replica_ports))
                with request(args.gateway_port, "/health", "gateway-ready", timeout=3) as response:
                    if response.status != 200 or upstream_port(response) not in args.replica_ports:
                        raise ValueError("Gateway health probe did not reach a healthy configured replica")
                inspect_route(args.gateway_port, args.model, "gateway-ready")
                break
            except (URLError, TimeoutError, ValueError, KeyError) as error:
                if time.monotonic() >= deadline:
                    raise SystemExit(f"Gateway readiness failed: {error}") from error
                time.sleep(1)
        sessions = [f"session-{n:02d}" for n in range(1, 65)]
        passes = [
            list(pool.map(lambda session: inspect_route(args.gateway_port, args.model, session), sessions))
            for _ in range(3)
        ]
        no_header = list(pool.map(lambda _: inspect_route(args.gateway_port, args.model), sessions))

    results = passes[0]
    unstable = [session for index, session in enumerate(sessions) if len({this_pass[index] for this_pass in passes}) != 1]
    assigned = set(args.replica_ports)
    otherwise = (set().union(*passes, no_header)) - assigned
    counts = {
        str(num): {port: Counter(results[:num])[port] for port in args.replica_ports}
        for num in (32, 64)
    }
    spread = all(all(value > 0 for value in group.values()) for group in counts.values())
    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "gateway_port": args.gateway_port,
        "replica_ports": args.replica_ports,
        "model": args.model,
        "session_header": "X-PD-Session-ID",
        "requests_per_session": len(passes),
        "assigned_sessions_by_port": counts,
        "unstable_sessions": unstable,
        "unexpected_replicas": sorted(otherwise),
        "no_header_requests_by_port": Counter(no_header),
        "sessions": dict(zip(sessions, results, strict=True)),
        "passed": not unstable and not otherwise and spread,
    }
    write_json(args.output, summary)
    print(json.dumps({key: summary[key] for key in ("assigned_sessions_by_port", "unstable_sessions", "passed")}))
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
