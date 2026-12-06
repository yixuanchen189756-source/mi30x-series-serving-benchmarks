#!/usr/bin/env python3
"""Recompute the local four-replica Qwen KCoder results from the published evidence."""

from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def equal(actual, saved, explanation):
    if isinstance(actual, (int, float)) and isinstance(saved, (int, float)):
        require(isclose(actual, saved, rel_tol=1e-10, abs_tol=1e-10), explanation)
    else:
        require(actual == saved, explanation)


def hashed_rows(name, sha256):
    path = ROOT / name
    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == sha256, f"Evidence hash mismatch: {name}")
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def complete(row):
    return (row["upstream_status"] == 200 and row["streaming"] and row["done"] and row["usage_received"]
            and not row["error"] and not row["client_disconnected"]
            and all(type(row["usage"].get(key)) is int for key in ("prompt_tokens", "completion_tokens")))


def semantic_pair(row):
    """CLI-observed semantic TTFT and decode time, with stricter buffering checks."""
    ttft, latency, event = row["ttft_s"], row["latency_s"], row["first_event_s"]
    n = row["usage"]["completion_tokens"]
    if (type(ttft) not in (int, float) or type(latency) not in (int, float)
            or not isfinite(ttft) or not isfinite(latency) or not 0 <= ttft <= latency):
        return None, None
    if (type(event) not in (int, float) or not isfinite(event) or not 0 <= ttft - event <= .1
            or n < 64 or latency - ttft < 1):
        return ttft, None
    return ttft, (n - 1) / (latency - ttft)


def per_user_strict(rows, saved):
    gathered = defaultdict(lambda: ([], []))
    for row in rows:
        for bucket, value in zip(gathered[row["task"]], semantic_pair(row)):
            if value is not None:
                bucket.append(value)
    output = {}
    for index, metric in enumerate(("ttft_s", "decode_tok_s")):
        user_medians = [median(values[index]) for values in gathered.values() if values[index]]
        actual = {"requests": sum(len(values[index]) for values in gathered.values()),
                  "users": len(user_medians), "p50_user_balanced": median(user_medians) if user_medians else None}
        for key, value in actual.items():
            equal(value, saved["metrics"][metric][key], f"Strict {metric} {key} mismatch")
        output[metric] = actual
    return output


def tail_metrics(rows, cutoff, saved):
    window = [row for row in rows if cutoff - 60 <= row["end_unix_s"] <= cutoff]
    trailing = {}
    for row in window:
        if row["task"] not in trailing or row["end_unix_s"] > trailing[row["task"]]["end_unix_s"]:
            trailing[row["task"]] = row
    equal(len(window), saved["terminal_receipts_in_window"], "Final-window request coverage")
    equal(len(trailing), saved["distinct_users"], "Final-window user coverage")
    legacy_rows = {row["user"]: row for row in saved["mi308x_latest_per_user"]["rows"]}
    require(set(legacy_rows) == set(trailing), "Final-window latest users mismatch")
    samples = {"prompt_tokens": [], "ttft_s": [], "decode_tok_s": []}
    for task, row in trailing.items():
        source = legacy_rows[task]
        usage, duration, ttft = row["usage"], row["latency_s"], row["ttft_s"]
        has_ttft = isinstance(ttft, (int, float)) and isfinite(ttft) and ttft >= 0
        n = usage["completion_tokens"]
        valid_decode = has_ttft and isinstance(duration, (int, float)) and isfinite(duration) and duration > ttft and n > 1
        observed = {"prompt_tokens": usage["prompt_tokens"], "ttft_s": ttft if has_ttft else None,
                    "decode_tok_s": (n - 1) / (duration - ttft) if valid_decode else None}
        for key, value in observed.items():
            equal(value, source[key], f"Latest receipt {task} {key} mismatch")
            if value is not None:
                samples[key].append(value)
        for key in ("request_id", "replica", "end_unix_s"):
            equal(row[key], source[key], f"Latest receipt {task} identity mismatch")
    reference = {key: {"p50": median(values) if values else None, "users": len(values)} for key, values in samples.items()}
    for key, value in reference.items():
        for field in ("p50", "users"):
            equal(value[field], saved["mi308x_latest_per_user"][key][field], f"Final-window {key} {field}")
    strict = per_user_strict(trailing.values(), saved["strict_sustained_latest_per_user"])
    per_user_strict(window, saved["strict_sustained_all_receipts"])
    return len(trailing), reference, strict


def engine_metrics(records, start, end, summary):
    snapshots = {record["kind"]: record for record in records if record["kind"] != "sample" and record["kind"] != "unavailable"}
    series = [
        (record["unix_s"], sum(rank["generation_tokens_total"] for rank in record["ranks"].values()))
        for record in records if record["kind"] == "sample"
    ]
    times, counts = zip(*series)
    require(all(a < b for a, b in zip(times, times[1:])), "Engine samples not ordered")
    require(all(a <= b for a, b in zip(counts, counts[1:])), "Engine generation counters reset")

    def linear(at):
        i = bisect_right(times, at) - 1
        return counts[i] if at == times[i] else counts[i] + (counts[i + 1] - counts[i]) * (at - times[i]) / (times[i + 1] - times[i])

    low, high = max(times[0], start), min(times[-1], end)
    candidates = {low + 60, high, *times, *(time + 60 for time in times)}
    peak = max((linear(at) - linear(at - 60)) / 60 for at in candidates if low + 60 <= at <= high)
    latest = (linear(high) - linear(high - 60)) / 60
    cumulative = (linear(high) - linear(low)) / (high - low)
    recorded = summary["engine_output_rates"]
    equal(peak, recorded["peak_60s"]["output_tok_s"], "Peak engine rate mismatch")
    equal(latest, recorded["latest_60s"]["output_tok_s"], "Latest engine rate mismatch")
    equal(cumulative, recorded["output_cumulative"]["output_tok_s"], "Overall engine rate mismatch")
    equal(end - high, recorded["sample_age_at_cutoff_s"], "Terminal engine sample gap mismatch")
    for replica, fields in summary["replicas"].items():
        before, after = (snapshots[kind]["ranks"][replica] for kind in ("before", "stop"))
        for key, value in fields["counter_deltas"].items():
            observed = after.get(key, 0) - before.get(key, 0)
            require(observed >= 0, f"Replica {replica} counter reset: {key}")
            equal(observed, value, f"Replica {replica} raw delta: {key}")
        f = fields["counter_deltas"]
        equal(after["num_requests_running"], fields["running_requests"], "Replica running requests")
        equal(after["num_requests_waiting"], fields["waiting_requests"], "Replica queued requests")
        equal(after["kv_cache_usage_perc"], fields["active_kv_fraction"], "Replica KV fraction")
        equal(round(after["kv_cache_usage_perc"] * fields["gpu_kv_capacity_tokens"]), fields["active_kv_token_equivalent"], "Replica KV token equivalent")
        equal(f["prefix_cache_hits_total"] / f["prefix_cache_queries_total"], fields["prefix_hit_fraction"], "Replica prefix hit fraction")
        equal(f["spec_decode_num_accepted_tokens_total"] / f["spec_decode_num_draft_tokens_total"], fields["draft_acceptance_fraction"], "Replica draft acceptance")
        equal(1 + f["spec_decode_num_accepted_tokens_total"] / f["spec_decode_num_drafts_total"],
              fields["emitted_tokens_per_draft_step_with_bonus"], "Replica emitted tokens per draft step")
    active = snapshots["active_semantic_streams_at_cutoff"]
    equal(active["unix_s"], end, "Active stream timestamp")
    streams = active["streams"]
    require(len({row["request_id"] for row in streams}) == len(streams), "Duplicate active requests")
    require(all(row["started_unix_s"] <= end and row["replica"] == summary["known_replica_assignment"][row["task"]]
                for row in streams), "Invalid active stream timing or routing")
    archived = summary["active_semantic_streams_at_cutoff"]
    equal(len(streams), archived["requests"], "Active stream count")
    equal(len({row["task"] for row in streams}), archived["users"], "Active stream user count")
    equal(dict(Counter(str(row["replica"]) for row in streams)), archived["requests_by_replica"], "Active streams by replica")
    return peak, latest, cumulative


def verify(users):
    summary = json.loads((ROOT / f"qwen-c{users}.json").read_text())
    evidence = summary["evidence"]
    receipts = hashed_rows(evidence["request_receipts"], evidence["request_receipts_sha256"])
    engines = hashed_rows(evidence["engine_samples"], evidence["engine_samples_sha256"])
    start, end = summary["measurement_start_unix_s"], summary["cutoff_unix_s"]
    completed = [row for row in receipts if complete(row)]
    rows = [row for row in completed if start <= row["end_unix_s"] <= end]
    require(len({row["request_id"] for row in receipts}) == len(receipts), "Duplicate request receipts")
    routes = summary["known_replica_assignment"]
    require(all(routes.get(row["task"]) == row["replica"] for row in completed), "Observed replica differs from sticky assignment")
    crossing = min((row for row in completed if row["usage"]["prompt_tokens"] >= summary["target_prompt_tokens"]),
                   key=lambda row: row["end_unix_s"])
    equal(crossing["end_unix_s"], end, "First successful threshold crossing is not the cutoff")
    equal(crossing["request_id"], summary["first_crossing"]["request_id"], "Threshold receipt identity")
    equal(crossing["usage"]["prompt_tokens"], summary["first_crossing"]["prompt_tokens"], "Threshold receipt input")
    output = sum(row["usage"]["completion_tokens"] for row in rows)
    rate = output / (end - start)
    equal(len(rows), summary["successful_requests"], "Successful request count")
    equal(len({row["task"] for row in rows}), users, "Observed user coverage")
    equal(dict(Counter(str(row["replica"]) for row in rows)), summary["complete_requests_by_replica"], "Requests by replica")
    equal(output, summary["completion_tokens"], "Successful receipt generation count")
    equal(end - start, summary["elapsed_s"], "Elapsed seconds")
    equal(rate, summary["complete_request_output_tok_s"], "Delivered-output rate")
    equal(len(receipts), summary["receipt_archive"]["total_rows"], "Archived receipt count")
    equal(sum(row["end_unix_s"] > end for row in receipts), summary["receipt_archive"]["after_cutoff"], "After-cutoff receipt count")
    users_tail, tail_reference, tail_strict = tail_metrics(rows, end, summary["last_60s_user_experience"])
    per_user_strict(rows, summary["all_successful_user_experience"])
    peak, latest, cumulative = engine_metrics(engines, start, end, summary)
    return {"target_prompt_tokens": summary["target_prompt_tokens"], "cutoff_prompt_tokens": crossing["usage"]["prompt_tokens"],
            "cutoff_user": crossing["task"], "cutoff_replica": crossing["replica"], "elapsed_s": end - start,
            "successful_requests": len(rows), "output_tokens": output, "complete_request_output_tok_s": rate,
            "engine_peak_60s_tok_s": peak, "engine_final_60s_tok_s": latest, "overall_engine_output_tok_s": cumulative,
            "tail_latest_user_coverage": users_tail, "tail_reference": tail_reference, "tail_strict": tail_strict,
            "active_semantic_streams_at_cutoff": summary["active_semantic_streams_at_cutoff"]}


if __name__ == "__main__":
    print(json.dumps({f"qwen-c{users}": verify(users) for users in (64, 32)}, indent=2))
