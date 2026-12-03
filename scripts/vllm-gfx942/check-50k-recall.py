"""Check long-context answer correctness, cold NIXL handoff, and warm P-side prefix reuse."""
import argparse
from itertools import cycle, islice
import json
from pathlib import Path
import runpy
import secrets
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request

pd = runpy.run_path(str(Path(__file__).with_name("check-pd.py")))
SOURCE = pd["SOURCES"]
CLIENT = pd["CLIENT"]
LENGTH = 50_000


def common_prefix(a, b):
    return next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), min(len(a), len(b)))


def post(port, path, body, timeout):
    req = Request(f"http://127.0.0.1:{port}/{path}", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=timeout)


def build_prompts(tokenize, answers):
    def chat(content):
        return tokenize({"messages": [{"role": "user", "content": content}],
                         "add_generation_prompt": True, "chat_template_kwargs": {"thinking": False}})

    def plain(content):
        return tokenize({"prompt": content, "add_special_tokens": False})

    heads = [chat("Alpha"), chat("Beta")]
    header = heads[0][:common_prefix(*heads)]
    tails = [chat(f"Question: What is the six-digit authorization code for vault {key}? "
                  "Reply with exactly the six digits and nothing else.") for key in ("A", "B")]
    if not header or any(seq[:len(header)] != header for seq in tails):
        raise ValueError("Cannot locate a shared chat-role header before user content")
    archive_length = LENGTH - max(map(len, tails))
    intro = plain("Read this maintenance archive. The two signed vault records inside it are authoritative.\n")
    filler = plain("".join(f"Inspection {i:04d}. The inventory team checked shelf {i % 27 + 1} "
                           f"in section {i % 13 + 1}. The seal was intact and the ledger was filed.\n"
                           for i in range(1, 257)))
    separator = plain("\n\n")
    if not filler or not separator:
        raise ValueError("Tokenizer returned empty filler")
    archive = list(intro)
    offsets = {}
    for key, value, target in zip(("A", "B"), answers, (8000, 31000)):
        archive.extend(islice(cycle(filler), target - len(archive) - len(header)))
        offsets[key] = len(header) + len(archive)
        archive.extend(plain(f"\n\nSIGNED VAULT RECORD. The six-digit authorization code for vault {key} "
                             f"is {value}. End of the signed record.\n\n"))
    archive.extend(islice(cycle(filler), archive_length - len(separator) - len(archive)))
    archive.extend(separator)
    prompts = [header + archive + list(islice(cycle(separator), LENGTH - len(tail) - len(archive)))
               + tail[len(header):] for tail in tails]
    shared = common_prefix(*prompts)
    if not (all(len(ids) == LENGTH for ids in prompts) and 49_000 <= shared < LENGTH):
        raise ValueError("Input length or shared-prefix invariant failed")
    return prompts, {"signed_record_token_offsets_zero_based": offsets,
                     "chat_role_header_tokens": len(header), "shared_prefix_tokens": shared,
                     "shared_prefix_sha256_le_uint32": pd["digest"](prompts[0][:shared])}


class TextTap:
    """Retain decoded text while the existing byte-level SSE verifier checks IDs, usage and DONE."""
    def __init__(self, resp):
        self.resp = resp
        self.headers = resp.headers
        self.parts = []

    def __iter__(self):
        for line in self.resp:
            if line.startswith(b"data:") and (payload := line[5:].strip()) != b"[DONE]":
                self.parts.extend(choice.get("text", "") for choice in json.loads(payload).get("choices", []))
            yield line


def complete(args, model, ids, expected, salt, row):
    body = {"model": model, "prompt": ids, "cache_salt": salt, "temperature": 0,
            "max_tokens": args.output_cap, "stream": True, "stream_options": {"include_usage": True},
            "return_token_ids": True}
    start = time.monotonic()
    with post(args.router_port, "v1/completions", body, args.timeout) as response:
        row["http_status"] = response.status
        row["headers_s"] = time.monotonic() - start
        tap = TextTap(response)
        pd["read_stream"](tap, ids, row)
        row["answer_text"] = "".join(tap.parts)
    row["wall_s"] = time.monotonic() - start
    n = row["returned_token_ids"]
    usage = row.get("usage") or {}
    return {"http_200": row["http_status"] == 200, "sse_done": bool(row.get("done")),
            "prompt_ids_echo_match": row.get("prompt_echo_matches") is True,
            "exact_50k_prompt_usage": usage.get("prompt_tokens") == LENGTH,
            "output_ids_and_usage_match": 0 < n <= args.output_cap and usage.get("completion_tokens") == n,
            "finish_reason_stop": row.get("finish_reason") == "stop",
            "answer_exact_after_trimming_whitespace": row["answer_text"].strip() == expected}


def role_checks(name, diff, shared, prefill_backoff=0):
    p, d = diff["prefill"], diff["decode"]
    accounting = {
        "prefill_and_decode_accounted": (
            p["prompt_tokens_total"] == LENGTH - prefill_backoff == sum(p[k] for k in SOURCE.values())
            and d["prompt_tokens_total"] == LENGTH == sum(d[k] for k in SOURCE.values())
        ),
    }
    if prefill_backoff:
        accounting["decode_recomputed_backoff"] = d[SOURCE["local_compute"]] == prefill_backoff
    if name == "cold":
        return {**pd["transfer_checks"](diff, LENGTH), **accounting}
    return {"one_success_each": p["request_success_total"] == d["request_success_total"] == 1,
            **accounting,
            "warm_prefill_reused_90pct_shared_prefix": p[SOURCE["local_cache_hit"]] >= 0.9 * shared,
            "no_observed_connector_errors": all(role.get(k, 0) == 0 for role in (p, d) for k in pd["ERRORS"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name, port in (("router", 32053), ("prefill", 32051), ("decode", 32052)):
        ap.add_argument(f"--{name}-port", type=int, default=port)
    ap.add_argument("--model")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--output-cap", type=int, default=32)
    ap.add_argument("--prefill-backoff", type=int, choices=(0, 1), default=0,
                    help="Prompt tokens deliberately left for the NIXL decoder with SWA replay")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--settle-seconds", type=float, default=20)
    args = ap.parse_args()
    if min(args.output_cap, args.timeout) <= 0 or args.settle_seconds < 0:
        ap.error("Need positive output cap/timeout and nonnegative settle time")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    workers = {"prefill": args.prefill_port, "decode": args.decode_port}
    report = {"status": "running", "start_unix_s": time.time(), "ports": dict(router=args.router_port, **workers),
              "request_input_tokens": LENGTH, "output_cap": args.output_cap, "cases": [],
              "expected_prefill_backoff_tokens": args.prefill_backoff,
              "warm_requirement": "P local_cache_hit tokens >= 90% of exact common input token prefix",
              "measurement_scope": "exclusive endpoints; tokenize via prefill before counter snapshots"}
    save = lambda: pd["save"](report, args.output)
    snapshot = lambda: {role: pd["counters"](port) for role, port in workers.items()}
    case = None
    try:
        save()
        pd["get"](args.router_port, "/health")
        models = {role: [m["id"] for m in json.loads(pd["get"](port, "/v1/models"))["data"]]
                  for role, port in workers.items()}
        model = args.model or next(m for m in models["prefill"] if m in models["decode"])
        if not all(model in names for names in models.values()):
            raise ValueError(f"Model not listed by both workers: {models}")
        report["model"] = model
        report["versions"] = {k: json.loads(pd["get"](port, "/version"))["version"] for k, port in workers.items()}
        if not all(v.split("+")[0] == "0.34.0" for v in report["versions"].values()):
            raise ValueError(f"Unexpected worker versions: {report['versions']}")

        def tokenize(fields):
            with post(args.prefill_port, "tokenize", {"model": model, **fields}, args.timeout) as response:
                result = json.load(response)
            ids = result["tokens"]
            if result["count"] != len(ids) or not all(type(i) is int and i >= 0 for i in ids):
                raise ValueError("Invalid tokenizer receipt")
            return ids

        salt = secrets.token_hex(32)
        first, offset = secrets.randbelow(900_000), 1 + secrets.randbelow(899_999)
        codes = [str(100_000 + first), str(100_000 + (first + offset) % 900_000)]
        prompts, layout = build_prompts(tokenize, codes)
        report.update(layout=layout, cache_salt=salt)
        for name, key, ids, answer in zip(("cold", "warm"), ("A", "B"), prompts, codes):
            case = {"phase": name, "queried_vault": key, "expected_answer": answer,
                    "input_sha256_le_uint32": pd["digest"](ids), "start_unix_s": time.time(), "status": "running"}
            report["cases"].append(case)
            save()
            print(f"{name}: submitting {LENGTH} tokens, vault {key}", file=sys.stderr, flush=True)
            before = snapshot()
            case["counters_before"] = before
            try:
                case["response_checks"] = complete(args, model, ids, answer, salt, case)
            finally:
                deadline = time.monotonic() + args.settle_seconds
                while True:
                    after = snapshot()
                    diff = {role: pd["delta"](before[role], after[role]) for role in workers}
                    checks = role_checks(name, diff, layout["shared_prefix_tokens"], args.prefill_backoff)
                    case.update(counters_after=after, counter_delta=diff, transfer_cache_checks=checks)
                    if (all(checks.values()) or "response_checks" not in case or time.monotonic() >= deadline
                            or any(v["request_success_total"] > 1 for v in diff.values())):
                        break
                    time.sleep(0.5)
                case["observations"] = {
                    "p_local_cache_tokens": diff["prefill"][SOURCE["local_cache_hit"]],
                    "d_local_cache_tokens": diff["decode"][SOURCE["local_cache_hit"]],
                    "d_external_kv_tokens": diff["decode"][SOURCE["external_kv_transfer"]],
                    "d_nixl_completed_handles": diff["decode"].get("nixl_bytes_transferred_count"),
                    "d_nixl_bytes": diff["decode"].get("nixl_bytes_transferred_sum"),
                    "missing_error_counters": {k: [m for m in pd["ERRORS"] if m not in v] for k,v in diff.items()}}
            if not all(case["response_checks"].values()) or not all(checks.values()):
                failed = [k for m in (case["response_checks"], checks) for k,v in m.items() if not v]
                raise ValueError(f"{name} assertions failed: {', '.join(failed)}")
            case.update(status="passed", end_unix_s=time.time())
            save()
        report["status"] = "passed"
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, HTTPError):
            msg += " " + exc.read(500).decode(errors="replace")
        report.update(status="failed", error=msg)
        if case is not None:
            case.update(status="failed", end_unix_s=time.time())
        print(msg, file=sys.stderr)
    report["end_unix_s"] = time.time()
    save()
    print(f"{report['status']}: {args.output}", file=sys.stderr)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
