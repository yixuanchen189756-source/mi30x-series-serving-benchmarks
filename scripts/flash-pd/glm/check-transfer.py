"""Verify cold GLM chat recall and NIXL transfer on exclusive local endpoints."""
import argparse
import json
from pathlib import Path
import runpy
import secrets
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request


pd = runpy.run_path(str(Path(__file__).resolve().parents[2] / "vllm-gfx942/check-pd.py"))
VERSION = "0.3.1.dev190+g3df4ae153"  # /version uses vllm.__version__; wheel tag adds .rocm723.
MODEL = "GLM-5.3-Flash"


def post(port, path, body, timeout):
    data = json.dumps(body).encode()
    request = Request(f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"})
    return pd["CLIENT"].open(request, timeout=timeout)


def prompt_at_length(length, code, decoy, tokenize):
    """Assemble ordinary chat text and use the serving tokenizer to hit the exact target."""
    records = [
        f"Inspection {i:05d}: the maintenance team checked shelf {i % 37 + 1} in section {i % 13 + 1}. "
        "The metal seal was intact and the ledger was filed.\n"
        for i in range(max(1, length // 32))
    ]
    def render(lines, padding):
        first, middle = lines // 5, 3 * lines // 5
        return ("Read the ledger and answer the final question.\n" + "".join(records[:first])
                + f"Signed record: the six-digit code for vault B is {decoy}.\n"
                + "".join(records[first:middle]) + f"Signed record: the six-digit code for vault A is {code}.\n"
                + "".join(records[middle:lines]) + "\n" + padding
                + "\nWhat is the six-digit code for vault A? Reply with only the six digits.")
    lo, hi = 0, len(records)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenize(render(mid, ""))) <= length:
            lo = mid
        else:
            hi = mid - 1
    text = render(lo, "")
    n = len(tokenize(text))
    if n > length:
        raise ValueError("Target length is shorter than ledger header and question")
    for unit in (" X", " 7", " x"):
        count = length - n
        for _ in range(4):
            text = render(lo, unit * count)
            ids = tokenize(text)
            if len(ids) == length:
                return text, pd["digest"](ids)
            count += length - len(ids)
            if count < 0:
                break
    raise ValueError(f"Failed to obtain exactly {length} GLM chat tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "recall50k"), default="smoke")
    ap.add_argument("--version", choices=(VERSION, "0.34.0"), default="0.34.0")
    ap.add_argument("--lengths", nargs="+", type=int, help="Override smoke lengths; v0.34 defaults to 2305 2306 2307 2308 for all tail positions")
    ap.add_argument("--router-port", type=int, default=32250)
    ap.add_argument("--prefill-port", type=int, default=32251)
    ap.add_argument("--decode-port", type=int, default=32252)
    ap.add_argument("--colocated-port", type=int, help="Use one ordinary engine for tokenization and chat, and verify local-only computation")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--settle-seconds", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "recall50k" and args.lengths:
        ap.error("recall50k fixes a single request at 50000 tokens")
    default_lengths = [2305, 2306, 2307, 2308] if args.version == "0.34.0" else [2306]
    lengths = [50000] if args.mode == "recall50k" else args.lengths or default_lengths
    workers = dict(prefill=args.prefill_port, decode=args.decode_port)
    if args.colocated_port is not None:
        workers = {"colocated": args.colocated_port}
    chat_port = args.colocated_port or args.router_port
    tokenizer_port = args.colocated_port or args.prefill_port
    report = dict(status="running", model=MODEL, mode=args.mode, ports=dict(chat=chat_port, **workers), cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: pd["save"](report, args.output)
    snap = lambda: {role: pd["counters"](port) for role, port in workers.items()}
    source = pd["SOURCES"]
    row = None
    try:
        save()
        pd["get"](chat_port, "/health")
        for role, port in workers.items():
            version = json.loads(pd["get"](port, "/version"))["version"]
            if version != args.version or MODEL not in {m["id"] for m in json.loads(pd["get"](port, "/v1/models"))["data"]}:
                raise ValueError(f"Unexpected GLM worker on {role}, version={version!r}")
        for length in lengths:
            answer, decoy = secrets.SystemRandom().sample(range(100000, 1000000), 2)
            row = dict(status="running", expected=str(answer), prompt_tokens=length)
            report["cases"].append(row)
            save()
            def chat(text):
                return {"model": MODEL, "messages": [{"role": "user", "content": text}],
                        "chat_template_kwargs": {"reasoning_effort": "low"}}
            def tokenize(text):
                with post(tokenizer_port, "tokenize", {**chat(text), "add_generation_prompt": True}, args.timeout) as resp:
                    receipt = json.load(resp)
                if receipt["count"] != len(receipt["tokens"]):
                    raise ValueError("Inconsistent tokenizer receipt")
                return receipt["tokens"]
            text, row["input_sha256_le_uint32"] = prompt_at_length(length, answer, decoy, tokenize)
            body = {**chat(text), "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                    "max_tokens": 512, "cache_salt": secrets.token_hex(32)}
            before = row["before"] = snap()
            save()
            done, parts, reasoning_chars, finish, usage = False, [], 0, None, {}
            response_id, final_usage = None, False
            row["request_start_unix_s"] = time.time()
            try:
                with post(chat_port, "v1/chat/completions", body, args.timeout) as resp:
                    row["http_status"] = resp.status
                    for line in resp:
                        if not line.startswith(b"data:"):
                            continue
                        value = line[5:].strip()
                        if value == b"[DONE]":
                            done = True
                            break
                        frame = json.loads(value)
                        if frame.get("error"):
                            raise ValueError(str(frame["error"])[:500])
                        if final_usage:
                            raise ValueError("SSE event received after final usage-only frame")
                        frame_id = frame.get("id")
                        if not frame_id or (response_id is not None and frame_id != response_id):
                            raise ValueError("Missing or changing response ID")
                        response_id = frame_id
                        if frame.get("usage") is not None:
                            usage = frame["usage"]
                            final_usage = not frame.get("choices") and finish is not None
                        for choice in frame.get("choices", []):
                            delta = choice.get("delta") or {}
                            parts.append(delta.get("content") or "")
                            reasoning_chars += len(delta.get("reasoning") or delta.get("reasoning_content") or "")
                            finish = choice.get("finish_reason") or finish
            finally:
                row.update(request_end_unix_s=time.time(), done=done, answer="".join(parts).strip(),
                           reasoning_chars=reasoning_chars, finish_reason=finish, usage=usage,
                           response_id=response_id, final_usage_only=final_usage)
                deadline = time.monotonic() + args.settle_seconds
                while True:
                    after = row["after"] = snap()
                    diff = row["counter_delta"] = {role: pd["delta"](before[role], after[role]) for role in workers}
                    if "colocated" in diff:
                        worker=diff["colocated"]
                        checks = {"one_success":worker["request_success_total"]==1,
                                  "computed_all_prompt_tokens":worker[source["local_compute"]]==length,
                                  "cold":worker[source["local_cache_hit"]]==0,
                                  "no_external_kv":worker[source["external_kv_transfer"]]==0,
                                  "no_nixl_bytes":worker.get("nixl_bytes_transferred_sum",0)==0}
                    else:
                        checks = pd["transfer_checks"](diff, length)
                        p, d = diff["prefill"], diff["decode"]
                        checks["prefill_computed_n_minus_1"] = p[source["local_compute"]] == length - 1
                        checks["decode_external_n_minus_1"] = d[source["external_kv_transfer"]] == length - 1
                        checks["decode_recomputed_one"] = d[source["local_compute"]] == 1
                    row["transfer_checks"] = checks
                    if all(checks.values()) or time.monotonic() >= deadline:
                        break
                    time.sleep(0.5)
            checks = row["response_checks"] = dict(http_200=row["http_status"] == 200, done=done,
                finished=finish == "stop", exact_visible_answer=row["answer"] == str(answer),
                exact_prompt_usage=usage.get("prompt_tokens") == length, output_usage=0 < usage.get("completion_tokens", 0) <= 512,
                final_usage_only=final_usage, total_usage=usage.get("total_tokens") == length + usage.get("completion_tokens", 0))
            if not all([*checks.values(), *row["transfer_checks"].values()]):
                raise ValueError("Failed checks: " + ", ".join(k for m in (checks, row["transfer_checks"]) for k,v in m.items() if not v))
            row["status"] = "passed"
            save()
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, HTTPError):
            report["error_body"] = exc.read(768).decode(errors="replace")
        if row is not None:
            row["status"] = "failed"
    save()
    print(report["status"], report.get("error", ""), args.output)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
