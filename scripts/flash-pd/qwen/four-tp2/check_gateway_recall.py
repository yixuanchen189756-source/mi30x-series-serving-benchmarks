#!/usr/bin/env python3
"""Check exact cold/warm Qwen recall and same-replica prefix reuse through the gateway."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import runpy
import secrets
import time
from urllib.error import URLError

from check_gateway import MODEL, PROXY, REPLICAS, inspect_route, request, upstream_port, write_json

PROMPT_BUILDER = Path(__file__).resolve().parents[1] / "check-qwen-pd.py"


def tokenize(port, model, session, payload):
    with request(port, "/tokenize", session, {"model": model, **payload}, timeout=60) as response:
        result = json.load(response)
    tokens = result["tokens"]
    if result["count"] != len(tokens) or not all(type(token) is int and token >= 0 for token in tokens):
        raise ValueError("Malformed /tokenize response")
    return tokens


def generate(port, model, session, salt, ids, expected, timeout, *, routed=True):
    payload = {
        "model": model,
        "prompt": ids,
        "cache_salt": salt,
        "temperature": 0,
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    parts, usage, finish, response_id, done, first_token = [], {}, None, None, False, None
    start = time.monotonic()
    with request(port, "/v1/completions", session, payload, timeout=timeout) as response:
        replica = upstream_port(response) if routed else port
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise ValueError(f"Completion stream error: {event['error']}")
            event_id = event.get("id")
            if not event_id or (response_id is not None and response_id != event_id):
                raise ValueError("Missing or changing completion ID")
            response_id = event_id
            for choice in event.get("choices", []):
                if text := choice.get("text"):
                    if first_token is None:
                        first_token = time.monotonic()
                    parts.append(text)
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
            if event.get("usage") is not None:
                usage = event["usage"]
    wall = time.monotonic() - start
    answer = "".join(parts).strip()
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    generated = usage.get("completion_tokens")
    return {
        "answer_exact": answer == expected,
        "answer": answer[:64],
        "expected": expected,
        "finish_reason": finish,
        "done": done,
        "cache_hit_tokens": cached,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": generated,
        "wall_s": wall,
        "ttft_s": None if first_token is None else first_token - start,
        "response_id": response_id,
        "replica_port": replica,
        "semantic_pass": (
            done
            and answer == expected
            and finish == "stop"
            and usage.get("prompt_tokens") == len(ids)
            and type(generated) is int
            and 0 < generated <= payload["max_tokens"]
            and usage.get("total_tokens") == len(ids) + generated
        ),
    }


def target_sessions(port, model, route_all):
    if not route_all:
        session = f"qwen-recall-{secrets.token_hex(12)}"
        replica = inspect_route(port, model, session)
        if replica not in REPLICAS:
            raise ValueError(f"Unknown upstream port {replica}")
        return {replica: session}
    result = {}
    prefix = f"qwen-recall-{secrets.token_hex(8)}"
    for nonce in range(64):
        session = f"{prefix}-{nonce}"
        replica = inspect_route(port, model, session)
        if replica not in REPLICAS:
            raise ValueError(f"Unknown upstream port {replica}")
        result.setdefault(replica, session)
        if set(result) == set(REPLICAS):
            return result
    raise ValueError(f"Could not select all configured replicas, found {sorted(result)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway-port", type=int, default=PROXY)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--input-tokens", type=int, default=50000)
    ap.add_argument("--timeout-s", type=float, default=900)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all-replicas", action="store_true", help="Check all four replicas through the gateway")
    mode.add_argument("--direct-replicas", action="store_true", help="Check all four independent replicas directly in parallel")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not 2000 <= args.input_tokens <= 262144 - 32:
        ap.error("--input-tokens must leave a 32-token output allowance within model context")
    make_pair = runpy.run_path(str(PROMPT_BUILDER))["make_pair"]
    routed = not args.direct_replicas
    if routed:
        sessions = target_sessions(args.gateway_port, args.model, args.all_replicas)
    else:
        sessions = {port: f"qwen-recall-{secrets.token_hex(12)}" for port in REPLICAS}
    report = {
        "gateway_port": args.gateway_port if routed else None,
        "input_tokens": args.input_tokens,
        "model": args.model,
        "expected_replicas": sorted(sessions),
        "replicas": [],
    }
    def evaluate(replica, session):
        port = args.gateway_port if routed else replica

        def encode(payload):
            return tokenize(port, args.model, session, payload)

        try:
            prompts, answers, layout = make_pair(encode, args.input_tokens)
            salt = secrets.token_hex(16)
            cold, warm = (
                generate(port, args.model, session, salt, ids, answer, args.timeout_s, routed=routed)
                for ids, answer in zip(prompts, answers, strict=True)
            )
        except (URLError, ValueError, KeyError, TimeoutError) as error:
            failed = {"replica_port": replica, "passed": False, "error": str(error)[:500]}
            return failed, failed
        same_replica = cold["replica_port"] == warm["replica_port"] == replica
        cache_verified = (
            cold["cache_hit_tokens"] == 0
            and type(warm["cache_hit_tokens"]) is int
            and warm["cache_hit_tokens"] >= 0.90 * layout["exact_common_tokens"]
        )
        result = {
            "replica_port": replica,
            "session_header": session,
            "layout": layout,
            "cold": cold,
            "warm": warm,
            "same_replica": same_replica,
            "cache_hit_verified": cache_verified,
            "passed": same_replica and cold["semantic_pass"] and warm["semantic_pass"] and cache_verified,
        }
        return result, {
            "replica": replica,
            "semantic_pass": cold["semantic_pass"] and warm["semantic_pass"],
            "cache_verified": cache_verified,
            "cache_tokens_cold_warm": [cold["cache_hit_tokens"], warm["cache_hit_tokens"]],
        }

    with ThreadPoolExecutor(max_workers=1 if routed else len(sessions)) as pool:
        for future in as_completed([pool.submit(evaluate, replica, session) for replica, session in sessions.items()]):
            result, headline = future.result()
            report["replicas"].append(result)
            report["replicas"].sort(key=lambda arm: arm["replica_port"])
            report["passed"] = len(report["replicas"]) == len(sessions) and all(
                arm["passed"] for arm in report["replicas"]
            )
            write_json(args.output, report)
            print(json.dumps(headline), flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
