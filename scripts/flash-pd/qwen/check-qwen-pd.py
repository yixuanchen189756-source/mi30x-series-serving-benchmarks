#!/usr/bin/env python3
"""Verify Qwen4Exp token-ID streaming, answer correctness and NIXL transfer on the pinned ROCm build."""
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

# Shared stdlib-only Prometheus/SSE readers, atomic receipts and loopback-only opener.
ARCHIVE = Path(__file__).resolve().parents[2] / "vllm-gfx942" / "check-pd.py"
base = runpy.run_path(str(ARCHIVE))
EXPECTED_VERSION = "0.33.0rc1.dev806+ga2bcb5657"
SOURCE = base["SOURCES"]
ERRORS = base["ERRORS"]
METRICS = {
    "prompt_sources": "v1/metrics/{stats.py,loggers.py}: local_compute + local_cache_hit + external_kv_transfer = prompt_tokens_total.",
    "transfer": "distributed/kv_transfer/kv_connector/v1/nixl/stats.py: D histogram count/sum for completed_transfer handles/bytes; four failure/expiry counters.",
    "attribution": "exclusive P/D endpoints, before/after counter delta per label, one successful request on each role; backend counters alone do not trace ROCm IPC.",
    "pinned_api_version": EXPECTED_VERSION,
}


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def post(port, path, data, timeout):
    req = Request(f"http://127.0.0.1:{port}{path}", json.dumps(data, ensure_ascii=False).encode(),
                  {"Content-Type": "application/json"})
    return base["CLIENT"].open(req, timeout=timeout)


def remote_tokenizer(port, model, timeout):
    def tokenize(payload):
        with post(port, "/tokenize", {"model":model, **payload}, timeout) as response:
            result = json.load(response)
        ids = result["tokens"]
        if type(ids) is not list or result.get("count") != len(ids) or not all(type(x) is int and x >= 0 for x in ids):
            raise ValueError("Malformed /tokenize answer")
        return ids
    return tokenize


def make_pair(tokenize, n):
    answers = [str(x) for x in secrets.SystemRandom().sample(range(100000, 1000000), 2)]

    def chat(text):
        return tokenize({"messages":[{"role":"user","content":text}],"add_generation_prompt":True,
                         "chat_template_kwargs":{"enable_thinking":False}})

    def plain(text):
        return tokenize({"prompt":text, "add_special_tokens":False})

    a, b = chat("Alpha"), chat("Beta")
    header = a[:common(a,b)]
    templates = [chat(f"Question: What is the six-digit authorization code for vault {k}? "
                      "Reply with exactly those six digits and nothing else.") for k in "AB"]
    if not header or any(t[:len(header)] != header for t in templates):
        raise ValueError("Qwen chat header discovery failed")
    body = plain("Read both signed vault records in this maintenance archive.\n")
    filler = plain("".join(f"Routine inspection {i:03d}: item {i%17} was recorded; the seal was intact.\n"
                           for i in range(1,129)))
    sep = plain("\n\n")
    if not filler or not sep:
        raise ValueError("Empty tokenizer output")
    budget = n - max(map(len,templates))
    offsets = []
    for key, answer, position in zip("AB", answers, (n*16//100, n*62//100)):
        gap = position - len(header) - len(body)
        if gap < 0:
            raise ValueError("Too little prompt space for a vault record")
        body.extend(islice(cycle(filler),gap))
        offsets.append(len(header) + len(body))
        body.extend(plain(f"\nSIGNED VAULT RECORD: vault {key} has authorization code {answer}. End of record.\n"))
    body.extend(islice(cycle(filler),budget - len(sep) - len(body)))
    body.extend(sep)
    prompts = [header + body + list(islice(cycle(sep),n-len(t)-len(body))) + t[len(header):] for t in templates]
    shared = common(*prompts)
    if not all(len(x)==n for x in prompts) or not n-256 <= shared < n:
        raise ValueError("Prompt length/sharing invariant failed")
    return prompts, answers, {"input_tokens":n,"exact_common_tokens":shared,"planted_record_offsets":offsets,
                               "common_sha256_le_uint32":base["digest"](prompts[0][:shared])}


class TextFrames:
    def __init__(self, response, row):
        self.response = response
        self.headers = response.headers
        self.row = row
        self.parts = []
        self.received_final_usage = False

    def __iter__(self):
        for line in self.response:
            parsed = line.decode("utf-8", "strict")
            if parsed.startswith("data:") and (data := parsed[5:].strip()) != "[DONE]":
                obj = json.loads(data)
                if obj.get("error"):
                    raise ValueError(repr(obj["error"])[:500])
                if self.received_final_usage:
                    raise ValueError("Received a completion event after final usage")
                response_id = obj.get("id")
                if not response_id or self.row.setdefault("response_id", response_id) != response_id:
                    raise ValueError("Missing or changing completion ID")
                self.parts.extend(c.get("text") or "" for c in obj.get("choices",[]))
                if obj.get("usage") is not None:
                    if obj.get("choices") or self.row.get("finish_reason") is None:
                        raise ValueError("Expected a final usage-only frame after finish")
                    self.received_final_usage = True
            yield line


def generate(args, model, ids, salt, expected, row):
    data = {"model":model,"prompt":ids,"cache_salt":salt,"temperature":0,"max_tokens":args.max_tokens,
            "return_token_ids":True,"stream":True,"stream_options":{"include_usage":True}}
    start = time.monotonic()
    with post(args.router_port,"/v1/completions",data,args.timeout) as response:
        row["http_status"] = response.status
        row["headers_s"] = time.monotonic() - start
        tap = TextFrames(response,row)
        try:
            base["read_stream"](tap,ids,row)
        finally:
            row["answer"] = "".join(tap.parts)
    row["wall_s"] = time.monotonic()-start
    usage = row.get("usage") or {}
    count = row["returned_token_ids"]
    return {"http_200":row["http_status"]==200,"done":bool(row.get("done")),"finish_stop":row.get("finish_reason")=="stop",
            "answer_exact":row["answer"].strip()==expected,"exact_prompt_echo":row.get("prompt_echo_matches") is True,
            "prompt_usage":usage.get("prompt_tokens")==len(ids),"final_usage":tap.received_final_usage,
            "output_usage":0<count<=args.max_tokens and count==usage.get("completion_tokens"),
            "total_usage":usage.get("total_tokens")==len(ids)+count}


def completed_decoder(diff):
    selected = [name for name, worker in diff.items()
                if name.startswith("decode") and worker["request_success_total"] == 1]
    return selected[0] if len(selected) == 1 else None


def metric_checks(diff, n, shared, warm):
    total = "prompt_tokens_total"
    hit, compute, external = [SOURCE[k] for k in ("local_cache_hit","local_compute","external_kv_transfer")]
    if "colocated" in diff:
        worker = diff["colocated"]
        return {
            "exclusive_one_success": worker["request_success_total"] == 1,
            "prompt_sources_accounted": worker[total] == worker[compute] + worker[hit] == n,
            "no_external_kv": worker[external] == 0,
            "no_nixl_bytes": worker.get("nixl_bytes_transferred_sum", 0) == 0,
            "cache_hit": worker[hit] >= .9 * shared if warm else worker[hit] == 0,
            "no_preemptions": worker.get("num_preemptions_total", 0) == 0,
        }
    producers = [worker for name, worker in diff.items() if name.startswith("prefill")]
    decoders = {name: worker for name, worker in diff.items() if name.startswith("decode")}
    selected = completed_decoder(diff)
    d = decoders.get(selected, {})
    p = {
        key: sum(worker[key] for worker in producers)
        for key in (total, "request_success_total", *SOURCE.values())
    }
    checks = {
        "exclusive_one_success_each":p["request_success_total"] == sum(
            worker["request_success_total"] for worker in decoders.values()) == 1 and selected is not None,
        "prefill_sources_accounted":0 < p[total] <= n and sum(p[v] for v in SOURCE.values())==p[total],
        "decode_all_prompt_tokens_accounted":sum(d.get(v, 0) for v in SOURCE.values())==d.get(total)==n,
        "decode_nixl_error_counters_present":all(k in d for k in ERRORS),
        "no_connector_errors":all(r.get(k,0)==0 for r in diff.values() for k in ERRORS),
        "no_preemptions":all(r.get("num_preemptions_total",0)==0 for r in diff.values()),
    }
    if len(decoders) > 1:
        checks["inactive_decoders_idle"] = all(
            worker[total] == 0 and worker.get("nixl_bytes_transferred_sum", 0) == 0
            for name, worker in decoders.items() if name != selected
        )
    if warm:
        checks["warm_p_reuses_at_least_90pct_shared_prefix"] = p[hit] >= .9 * shared
    else:
        checks.update(cold_no_local_hits=p[hit]==d.get(hit)==0, cold_prefill_computed=p[compute]>0,
                      cold_decode_external_kv=d.get(external,0)>0,
                      cold_decode_nixl_completed=d.get("nixl_bytes_transferred_count",0)>0,
                      cold_decode_nixl_received_bytes=d.get("nixl_bytes_transferred_sum",0)>0)
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--layout", choices=("p2d6",), help="One TP2 producer and three TP2 consumers")
    ap.add_argument("--prefill-port",type=int)
    ap.add_argument("--prefill-ports", nargs="+", type=int, help="Producer ports in a round-robin PD pool")
    ap.add_argument("--decode-port",type=int)
    ap.add_argument("--decode-ports", nargs=3, type=int, metavar=("D0", "D1", "D2"),
                    help="Consumer ports for the p2d6 round-robin pool")
    ap.add_argument("--router-port",type=int)
    ap.add_argument("--colocated-port",type=int,help="Verify one ordinary engine without a KV handoff")
    ap.add_argument("--model",default="Qwen3.8-Flash-Next-FP8")
    ap.add_argument("--smoke-tokens",type=int,default=4096)
    ap.add_argument("--input-tokens",type=int,default=50000,help="Exact prompt length of each cold/warm recall request")
    phase = ap.add_mutually_exclusive_group()
    phase.add_argument("--smoke-only",action="store_true")
    phase.add_argument("--long-only",action="store_true")
    ap.add_argument("--max-tokens",type=int,default=32)
    ap.add_argument("--timeout",type=float,default=300)
    ap.add_argument("--settle-seconds",type=float,default=25)
    args = ap.parse_args()
    if min(args.smoke_tokens,args.input_tokens)<1024 or min(args.max_tokens,args.timeout)<=0 or args.settle_seconds<0:
        ap.error("Each prompt must contain at least 1024 tokens. Timeouts and output caps must be positive.")
    if args.layout == "p2d6" and (args.colocated_port is not None or args.decode_port is not None
                                 or (args.prefill_ports and len(args.prefill_ports) != 1)):
        ap.error("The p2d6 layout uses one producer, three consumers and a PD proxy")
    if args.decode_ports is not None and args.layout != "p2d6":
        ap.error("--decode-ports requires --layout p2d6")
    if args.colocated_port is None:
        p2d6 = args.layout == "p2d6"
        prefill_port = args.prefill_port if args.prefill_port is not None else (32851 if p2d6 else 32451)
        prefill_ports = args.prefill_ports or [prefill_port]
        roles = ({"prefill": prefill_ports[0]} if len(prefill_ports) == 1 else
                 {f"prefill{i}": port for i, port in enumerate(prefill_ports)})
        if p2d6:
            roles.update({f"decode{i}": port for i, port in enumerate(args.decode_ports or [32852, 32853, 32854])})
        else:
            roles["decode"] = args.decode_port if args.decode_port is not None else 32452
        if args.router_port is None:
            args.router_port = 32855 if p2d6 else 32453
        tokenizer_port = prefill_ports[0]
    else:
        if args.prefill_ports:
            ap.error("Co-located mode does not use producer ports")
        prefill_ports = [args.colocated_port]
        roles = {"colocated":args.colocated_port}
        tokenizer_port = args.router_port = args.colocated_port
    ports = [args.colocated_port] if args.colocated_port is not None else [args.router_port, *roles.values()]
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        ap.error("Use distinct valid TCP ports for the selected deployment")
    decoder_roles = {name for name in roles if name.startswith("decode")}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report = {"status":"running","start_unix_s":time.time(),"ports":dict(router=args.router_port,**roles),"model":args.model,
              "metrics_provenance":METRICS,"thinking_parameter":{"enable_thinking":False},
              "transport": "Qwen chat template rendered into exact input IDs, streamed via /v1/completions",
              "layouts":[],"cases":[]}
    def save():
        base["save"](report,args.output)
    def snapshot():
        return {role:base["counters"](port) for role,port in roles.items()}
    row = None
    try:
        save()
        base["get"](args.router_port,"/health")
        report["versions"] = {k:json.loads(base["get"](v,"/version"))["version"] for k,v in roles.items()}
        if set(report["versions"].values())!={EXPECTED_VERSION}:
            raise ValueError(f"Expected /version {EXPECTED_VERSION}, got {report['versions']}")
        for role,port in roles.items():
            models = json.loads(base["get"](port,"/v1/models"))["data"]
            if args.model not in [m["id"] for m in models]:
                raise ValueError(f"Model {args.model!r} missing on {role}")
        tokenizer = remote_tokenizer(tokenizer_port,args.model,args.timeout)
        if not args.long_only or len(prefill_ports) > 1:
            smoke, smoke_answers, smoke_layout = make_pair(tokenizer, args.smoke_tokens)
        plan = []
        if not args.long_only:
            report["layouts"].append(dict(phase="smoke", **smoke_layout))
            smoke_cases = max(len(prefill_ports), len(decoder_roles))
            for i in range(smoke_cases):
                name = "smoke-cold" if smoke_cases == 1 else f"smoke-cold-{i}"
                plan.append((name, smoke[0], smoke_answers[0], secrets.token_hex(32), 0))
        if not args.smoke_only:
            prompts, answers, layout = make_pair(tokenizer, args.input_tokens)
            salt = secrets.token_hex(32)
            report["layouts"].append(dict(phase="long", cache_salt=salt, **layout))
            plan.append(("long-cold", prompts[0], answers[0], salt, 0))
            # A full decoder rotation checks independent KV ingress and returns warm to its original decoder.
            for i in range(1, len(decoder_roles)):
                plan.append((f"long-cold-{i}", prompts[0], answers[0], secrets.token_hex(32), 0))
            # Complete one round-robin cycle before checking the same P's prefix reuse.
            for i in range(len(prefill_ports) - 1):
                plan.append((f"cycle-cold-{i}", smoke[0], smoke_answers[0], secrets.token_hex(32), 0))
            plan.append(("long-warm", prompts[1], answers[1], salt, layout["exact_common_tokens"]))
        for phase, ids, answer, salt, shared in plan:
            length = len(ids)
            row = {"phase":phase,"expected_answer":answer,"input_tokens":length,
                   "input_sha256_le_uint32":base["digest"](ids),"status":"running","start_unix_s":time.time()}
            report["cases"].append(row)
            before = snapshot()
            row["counters_before"] = before
            save()
            print(f"{phase}: testing {length} input tokens via port {args.router_port}",file=sys.stderr,flush=True)
            try:
                row["response_checks"] = generate(args,args.model,ids,salt,answer,row)
            finally:
                deadline = time.monotonic()+args.settle_seconds
                while True:
                    after = snapshot()
                    diff = {k:base["delta"](before[k],after[k]) for k in roles}
                    checks = metric_checks(diff,length,shared,bool(shared))
                    row.update(counters_after=after,counter_delta=diff,transfer_cache_checks=checks)
                    if (all(checks.values()) or time.monotonic()>=deadline or "response_checks" not in row
                            or any(v["request_success_total"]>1 for v in diff.values())):
                        break
                    time.sleep(0.5)
                row["sources"] = {role:{k:diff[role][v] for k,v in SOURCE.items()} for role in roles}
                if decoder_roles:
                    row["producers"] = [
                        k for k,v in diff.items() if k.startswith("prefill") and v["request_success_total"] == 1
                    ]
                    decoder = completed_decoder(diff)
                    if decoder is not None:
                        d = diff[decoder]
                        row["decoder"] = decoder
                        row["decode_transfer"] = {"handles":d.get("nixl_bytes_transferred_count"),
                                                  "bytes":d.get("nixl_bytes_transferred_sum"),
                                                  "external_fraction":d[SOURCE["external_kv_transfer"]]/length}
            failed = [k for checks in (row["response_checks"],row["transfer_cache_checks"]) for k,v in checks.items() if not v]
            if failed:
                raise ValueError(f"{phase}: {', '.join(failed)}")
            row.update(status="passed",end_unix_s=time.time())
            save()
        if args.prefill_ports and not args.long_only:
            seen = {p for row in report["cases"] if row["phase"].startswith("smoke-cold")
                    for p in row["producers"]}
            if seen != set(roles) - decoder_roles:
                raise ValueError(f"Not all producers handled a cold smoke request: {sorted(seen)}")
        if args.layout == "p2d6":
            phases = []
            if not args.long_only:
                phases.append("smoke-cold")
            if not args.smoke_only:
                phases.append("long-cold")
            for phase in phases:
                seen = {row["decoder"] for row in report["cases"] if row["phase"].startswith(phase)}
                if seen != decoder_roles:
                    raise ValueError(f"Not all decoders handled a {phase} request: {sorted(seen)}")
            if not args.smoke_only:
                cold, warm = (row for row in report["cases"] if row["phase"] in ("long-cold", "long-warm"))
                if cold["decoder"] != warm["decoder"]:
                    raise ValueError("The cold and warm recall requests reached different decoders")
        if len(prefill_ports) > 1 and not args.smoke_only:
            cold, warm = (row for row in report["cases"] if row["phase"] in ("long-cold", "long-warm"))
            if cold["producers"] != warm["producers"]:
                raise ValueError("The cold and warm recall requests reached different producers")
        report["status"] = "passed"
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc,HTTPError):
            msg += " "+exc.read(500).decode(errors="replace")
        report.update(status="failed",error=msg)
        if row is not None and row["status"]=="running":
            row.update(status="failed",end_unix_s=time.time())
        print(msg,file=sys.stderr)
    report["end_unix_s"] = time.time()
    save()
    print(f"{report['status']}: {args.output}",file=sys.stderr,flush=True)
    return 0 if report["status"]=="passed" else 1


if __name__ == "__main__":
    sys.exit(main())
