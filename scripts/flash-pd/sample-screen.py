"""Sample per-role vLLM Prometheus counters while a local benchmark command runs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import runpy
from statistics import mean
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


read = build_opener(ProxyHandler({})).open
metric = re.compile(r"^vllm:(\w+)(?:\{[^}]*\})? ([0-9.e+\-]+)$")
spec_keys = ("spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
             "spec_decode_num_accepted_tokens_total")
spec_pos = "spec_decode_num_accepted_tokens_per_pos_total"
position = re.compile(r'(?:\{|,)position="(\d+)"(?:,|\})')
keys = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "generation_tokens_total",
        "prompt_tokens_total", "iteration_tokens_total_count", "iteration_tokens_total_sum", "num_preemptions_total",
        "request_success_total", "nixl_bytes_transferred_count", "nixl_bytes_transferred_sum", *spec_keys}


def sample(port):
    try:
        with read(f"http://127.0.0.1:{port}/metrics", timeout=2) as r:
            lines = r.read().decode().splitlines()
        values = {}
        for line in lines:
            match = metric.match(line)
            if match and match[1] in keys:
                values[match[1]] = values.get(match[1], 0.) + float(match[2])
            elif match and match[1] == spec_pos and (pos := position.search(line)):
                key = f"{spec_pos}/{pos[1]}"
                values[key] = values.get(key, 0.) + float(match[2])
        return values
    except OSError as e:
        return {"error": str(e)}


def gpu_assignment(gpu):
    # The launcher assigns pairs in PCI/SMI order; DeviceSampler tags samples with HIP ordinals.
    devices = sorted(gpu.devices, key=lambda device: device[1])
    ordinals = [d[2] for d in devices]
    if len(ordinals) != 8 or set(ordinals) != set(range(8)):
        raise ValueError("P6D2 GPU sampling requires all eight distinct HIP ordinals")
    return dict(zip(("prefill0","prefill1","prefill2","decode"), (ordinals[i:i+2] for i in range(0,8,2))))


def speculative_stats(active, role):
    snapshots = [(s["unix_s"], s[role]) for s in active if all(k in s.get(role, {}) for k in spec_keys)]
    if len(snapshots) < 2:
        return None
    start, first = snapshots[0]
    end, last = snapshots[-1]
    pos_keys = {k for k in first if k.startswith(spec_pos + "/")}
    monitored = set(spec_keys) | pos_keys
    if any(not monitored <= row.keys() for _, row in snapshots):
        return {"valid": False, "reason": "speculative counter series disappeared"}
    if any(b[k] < a[k] for (_, a), (_, b) in zip(snapshots, snapshots[1:]) for k in monitored):
        return {"valid": False, "reason": "speculative counter decreased"}
    drafts, proposed, accepted = (last[k] - first[k] for k in spec_keys)
    return {"valid": True, "first_scrape_unix_s": start, "last_scrape_unix_s": end, "scrapes": len(snapshots),
            "drafts": drafts, "draft_tokens": proposed, "accepted_tokens": accepted,
            "observed_drafting": drafts > 0 and proposed > 0,
            "accepted_fraction_of_draft_tokens": accepted / proposed if proposed else None,
            "mean_acceptance_length_including_bonus": 1 + accepted / drafts if drafts else None,
            "accepted_tokens_by_position_zero_based": {k.rsplit("/",1)[1]: last[k] - first[k] for k in sorted(pos_keys)}}


def summarize(rows, start, end):
    active = [s for s in rows if start <= s["unix_s"] <= end]
    report = {}
    multi = any("prefill0" in s for s in rows)
    if multi:
        card_groups = dict.fromkeys(("prefill0", "prefill1", "prefill2", "decode"), ())
        card_groups.update(next((s["role_hip_indices"] for s in rows if "role_hip_indices" in s), {}))
    else:
        card_groups = {"colocated": range(8)} if any("colocated" in s for s in rows) else {
            "prefill": range(4), "decode": range(4, 8)}
    for role, cards in card_groups.items():
        samples = [s[role] for s in active if "iteration_tokens_total_count" in s.get(role, {})]
        stats = {}
        for key in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"):
            values = [s[key] for s in samples if key in s]
            if values:
                stats[key] = {"mean_sampled": mean(values), "max_sampled": max(values)}
        if multi:
            stats["hip_indices"] = list(cards)
            stats["missing_scrapes"] = len(active) - len(samples)
            counters = [(s["unix_s"], s[role]["request_success_total"]) for s in active
                        if "request_success_total" in s.get(role, {})]
            if len(counters) >= 2 and all(a[1] <= b[1] for a,b in zip(counters,counters[1:])):
                span = counters[-1][0] - counters[0][0]
                if span > 0:
                    delta = counters[-1][1] - counters[0][1]
                    stats["sampled_success"] = {"delta": delta, "span_s": span, "requests_per_s": delta / span}
        if role in ("decode", "colocated"):
            spec = speculative_stats(active, role)
            if spec is not None:
                stats["spec_decode_between_scrapes"] = spec
        single_iteration = Counter()
        n_steps, tokens = 0, 0
        for a,b in zip(samples, samples[1:]):
            n = int(b["iteration_tokens_total_count"] - a["iteration_tokens_total_count"])
            tok = int(b["iteration_tokens_total_sum"] - a["iteration_tokens_total_sum"])
            if n > 0 and tok >= 0:
                n_steps += n
                tokens += tok
                if n == 1:
                    single_iteration[tok] += 1
        stats.update(samples=len(samples), frontend_reports=n_steps, tokens_in_frontend_reports=tokens,
                     mean_tokens_per_frontend_report=tokens / n_steps if n_steps else None,
                     isolated_frontend_reports=sum(single_iteration.values()),
                     observed_tokens_per_frontend_report=single_iteration.most_common(30))
        gpu = [card for s in active for card in s.get("gpus", []) if card.get("hip_index") in cards]
        for key in ("gfx_busy_pct", "memory_busy_pct", "socket_power_w"):
            values = [card[key] for card in gpu if card.get(key) is not None]
            if values:
                stats[key] = {"mean_card_samples": mean(values), "max_card_sample": max(values)}
        report[role] = stats
    if multi:
        roles = ("prefill0", "prefill1", "prefill2")
        pool = {}
        for key in ("num_requests_running", "num_requests_waiting"):
            values = [sum(s[p][key] for p in roles) for s in active if all(key in s.get(p,{}) for p in roles)]
            if values:
                pool[key] = {"mean_sampled": mean(values), "max_sampled": max(values), "complete_scrapes": len(values)}
        report["prefill_pool"] = pool
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bench-summary", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    producers = parser.add_mutually_exclusive_group()
    producers.add_argument("--prefill-port", type=int)
    producers.add_argument("--prefill-ports", type=int, nargs=3, help="Three producer ports in physical GPU-pair order for P6D2")
    parser.add_argument("--decode-port", type=int, default=32252)
    parser.add_argument("--colocated-port", type=int, help="Sample one ordinary TP8 worker across all eight GPUs")
    parser.add_argument("--gpu-collector", type=Path, help="Local AMD SMI collector module exposing DeviceSampler")
    parser.add_argument("--summarize-existing", action="store_true", help="Read the archived JSONL without collecting")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.summarize_existing:
        bench = json.loads(args.bench_summary.read_text())
        start = bench["started_unix_s"]
        end = start + bench["wall_s"]
        rows = [json.loads(line) for line in args.out.read_text().splitlines() if line.strip()]
        result = {"measurement_start": start, "measurement_end": end, **summarize(rows, start, end)}
        args.out.with_suffix(".summary.json").write_text(json.dumps(result, indent=2) + "\n")
        return 0
    if not command or args.interval < 0.1:
        parser.error("Supply a command after -- and an interval >= 0.1")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.colocated_port is not None:
        if args.prefill_ports or args.prefill_port is not None:
            parser.error("Choose colocated or prefill ports")
        ports = {"colocated": args.colocated_port}
    elif args.prefill_ports:
        ports = {f"prefill{i}": port for i, port in enumerate(args.prefill_ports)}
        ports["decode"] = args.decode_port
    else:
        ports = {"prefill": args.prefill_port if args.prefill_port is not None else 32251, "decode": args.decode_port}
    if len(set(ports.values())) != len(ports) or any(not 1 <= p <= 65535 for p in ports.values()):
        parser.error("Role ports must be distinct and in 1..65535")
    gpu = runpy.run_path(str(args.gpu_collector))["DeviceSampler"]() if args.gpu_collector else None
    assignment = gpu_assignment(gpu) if gpu and args.prefill_ports else None
    last_gpu = float("-inf")
    with args.out.open("x", buffering=1) as f, ThreadPoolExecutor(max_workers=len(ports)) as pool:
        task = subprocess.Popen(command)
        try:
            while True:
                start = time.monotonic()
                snapshots = dict(zip(ports, pool.map(sample, ports.values())))
                row = {"unix_s": time.time(), **snapshots}
                if assignment and not rows:
                    row["role_hip_indices"] = assignment
                if gpu and start - last_gpu >= 2:
                    row["gpus"] = gpu.read()
                    last_gpu = start
                f.write(json.dumps(row) + "\n")
                rows.append(row)
                if task.poll() is not None:
                    break
                time.sleep(max(0, args.interval - (time.monotonic() - start)))
        finally:
            if task.poll() is None:
                task.terminate()
            task.wait()
            if gpu:
                gpu.api.amdsmi_shut_down()
    if args.bench_summary.is_file():
        bench = json.loads(args.bench_summary.read_text())
        if "started_unix_s" in bench and "wall_s" in bench:
            start = bench["started_unix_s"]
            end = start + bench["wall_s"]
            report = {"measurement_start": start, "measurement_end": end, **summarize(rows, start, end)}
            args.out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return task.returncode


if __name__ == "__main__":
    sys.exit(main())
