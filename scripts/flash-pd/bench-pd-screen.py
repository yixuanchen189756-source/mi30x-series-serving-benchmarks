#!/usr/bin/env python3
"""Replay verified 50K inputs against PD or an ordinary co-located backend."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import secrets
import statistics
import time


SOURCE = Path(__file__).resolve().parents[1] / "vllm-gfx942"
spec = importlib.util.spec_from_file_location("verified_benchmark", SOURCE / "bench-match-200.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
pd = reference.pd


def stage_counts(changes, groups):
    return {
        group: sum(changes[worker]["request_success_total"] for worker in workers)
        for group, workers in groups.items()
    }


def settle(ports, before, groups, expected, seconds=20):
    deadline = time.monotonic() + seconds
    while True:
        after = reference.snapshot(ports)
        changes = {role: pd.delta(before[role], after[role]) for role in ports}
        counts = stage_counts(changes, groups)
        if (all(counts[stage] >= count for stage, count in expected.items())
                or time.monotonic() >= deadline):
            return after, changes
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--router-port", type=int)
    parser.add_argument("--prefill-port", type=int)
    parser.add_argument("--prefill-ports", nargs="+", type=int, help="Distinct producer ports behind one PD router")
    parser.add_argument("--decode-port", type=int)
    parser.add_argument("--colocated-port", type=int)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if (not 1 <= args.concurrency <= args.count <= reference.N
            or args.output_tokens < 2 or args.timeout <= 0):
        parser.error("Require 1 <= concurrency <= count <= 200, at least two output tokens and a positive timeout")
    if args.prefill_port is not None and args.prefill_ports:
        parser.error("Use --prefill-port or --prefill-ports")
    prefill = args.prefill_ports or ([args.prefill_port] if args.prefill_port is not None else [])
    pd_ports = [args.router_port, *prefill, args.decode_port]
    if args.colocated_port is not None:
        if any(port is not None for port in pd_ports):
            parser.error("Co-located mode does not use PD ports")
        checked_ports = [args.colocated_port]
        deployment = "colocated_tp8"
        ports = {"colocated": args.colocated_port}
        groups = {"colocated": ("colocated",)}
        args.router_port = args.colocated_port
    else:
        if not 0 < len(prefill) <= args.count:
            parser.error("PD requires at least one producer and at least one request per producer")
        checked_ports = pd_ports
        deployment = "pd_4p4d" if len(prefill) == 1 else "pd_multi_prefill"
        ports = ({"prefill": prefill[0]} if len(prefill) == 1 else
                 {f"prefill{i}": port for i, port in enumerate(prefill)})
        groups = {"prefill": tuple(ports), "decode": ("decode",)}
        ports["decode"] = args.decode_port
    if (any(port is None or not 1 <= port <= 65535 for port in checked_ports)
            or len(set(checked_ports)) != len(checked_ports)):
        parser.error("The selected deployment requires distinct valid TCP ports")
    args.warmup_timeout = args.timeout
    reference.OSL = args.output_tokens
    prompts, hashes, manifest_sha = reference.load_prompts(reference.REF)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    summary = args.out_dir / "summary.json"
    expected_counts = dict.fromkeys(groups, args.count)
    report = {
        "status": "warming", "model": args.model, "verified_source_manifest_sha256": manifest_sha,
        "deployment": deployment, "ports": ports | (
            {"router": args.router_port} if args.colocated_port is None else {}
        ),
        "input_tokens": reference.ISL, "output_tokens_per_request": args.output_tokens,
        "requests": args.count, "concurrency": args.concurrency,
        "warmup": "first measured prompt, 32 tokens, excluded from timing",
        "cache": "fresh salt, shared by warmup and the measured round",
        "versions": {
            role: json.loads(pd.get(port, "/version"))["version"] for role, port in ports.items()
        },
    }
    pd.save(report, summary)
    salt = secrets.token_hex(32)
    rows = []
    with (args.out_dir / "receipts.jsonl").open("x", buffering=1) as sink:
        before_warmup = reference.snapshot(ports)
        warm = reference.request(args, args.model, prompts[0], salt, 0, hashes[0], warm=True)
        sink.write(json.dumps(warm) + "\n")
        if not warm["verified"]:
            report.update(status="failed_warmup", warmup_result=warm)
            pd.save(report, summary)
            return 1
        expected_warmup = dict.fromkeys(groups, 1)
        before, warmup_changes = settle(ports, before_warmup, groups, expected_warmup)
        report["warmup_metric_deltas"] = warmup_changes
        if stage_counts(warmup_changes, groups) != expected_warmup:
            report.update(status="failed_warmup_accounting")
            pd.save(report, summary)
            return 1
        report.update(status="measuring", started_unix_s=time.time())
        pd.save(report, summary)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            jobs = [
                pool.submit(reference.request, args, args.model, prompts[i], salt, i, hashes[i])
                for i in range(args.count)
            ]
            for job in as_completed(jobs):
                row = job.result()
                rows.append(row)
                sink.write(json.dumps(row) + "\n")
                print(f"{len(rows)}/{args.count} index={row['index']} ok={row['verified']} "
                      f"{row.get('error', '')}", flush=True)
        wall = time.monotonic() - started
        _, changes = settle(ports, before, groups, expected_counts)
    good = [row for row in rows if row["verified"]]
    total = sum(row["usage"]["completion_tokens"] for row in good)
    ttft = [row["ttft_s"] for row in good]
    tpot = [row["tpot_s"] for row in good]
    counts = stage_counts(changes, groups)
    counts_match = counts == expected_counts and all(
        changes[worker]["request_success_total"] > 0 for worker in ports
    )
    if args.colocated_port is None:
        decode = changes["decode"]
        transport = {
            "declared_external_kv": decode.get(pd.SOURCES["external_kv_transfer"], 0) > 0,
            "received_kv_handles": decode.get("nixl_bytes_transferred_count", 0) > 0,
            "received_kv_bytes": decode.get("nixl_bytes_transferred_sum", 0) > 0,
            "no_nixl_failures": all(worker.get(key) == 0 for worker in changes.values() for key in pd.ERRORS),
        }
    else:
        colocated = changes["colocated"]
        transport = {
            "no_external_kv": colocated.get(pd.SOURCES["external_kv_transfer"], 0) == 0,
            "no_nixl_bytes": colocated.get("nixl_bytes_transferred_sum", 0) == 0,
        }
    passed = len(good) == args.count and counts_match and all(transport.values())
    report.update(
        status="passed" if passed else "failed_measurement",
        wall_s=wall, verified_requests=len(good), verified_output_tokens=total,
        expected_stage_requests=expected_counts, stage_requests=counts, engine_request_counts_match=counts_match,
        colocated_has_no_kv_transfer=all(transport.values()) if args.colocated_port is not None else None,
        transport_checks=transport,
        output_tokens_per_s=total / wall if passed else None,
        ttft_ms=reference.distribution(ttft, 1000),
        tpot_ms=reference.distribution(tpot, 1000),
        median_request_elapsed_s=statistics.median([row["request_wall_s"] for row in good]) if good else None,
        metric_deltas=changes,
    )
    pd.save(report, summary)
    print(json.dumps({k: report[k] for k in (
        "status", "verified_requests", "output_tokens_per_s", "wall_s",
    )}), flush=True)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
