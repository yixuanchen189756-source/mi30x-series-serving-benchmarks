#!/usr/bin/env python3
"""Compare native DeepSeek TP8/FP8 and 4P4D/FP8, each at C64, from saved evidence."""
import argparse
import bisect
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
import tempfile

RUNS = Path(os.environ.get("BENCH_RUNS", Path(__file__).resolve().parent.parent/"runs"))
N = 200
LIMIT = 64
MODES = {
    "tp8_fp8": {"directory": "native200-c64-tp8-fp8", "roles": {"colocate": ("server-info.json", 30000)},
                "layout": "one colocated TP8/EP1 worker", "expert_weights": "load-time block FP8 routed experts (Triton)",
                "runner": "triton", "fp4_dequant": "1", "tp": 8},
    "pd_fp8": {"directory": "native200-c64-pd-fp8-triton", "roles": {
                "prefill": ("prefill-server-info.json", 30001), "decode": ("decode-server-info.json", 30002)},
                "layout": "TP4/EP1 interleave CP4 prefill + TP4/EP1 attention-DP4 decode",
                "expert_weights": "load-time block FP8 routed experts (Triton)", "runner": "triton", "fp4_dequant": "1", "tp": 4},
}


def check_moe_runners(info, settings, mode, role):
    definition=MODES[mode]
    for key in ("moe_runner_backend","speculative_moe_runner_backend"):
        require(info.get(key)==definition["runner"],f"{role} {key} in {mode} must be triton, observed {info.get(key)!r}")
    dequant=settings.get("SGLANG_DSV4_FP4_DEQUANT")
    require(str(dequant)==definition["fp4_dequant"],f"Missing or incorrect SGLANG_DSV4_FP4_DEQUANT for {role} in {mode}")
    return dequant


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        return [json.loads(line) for line in f if line.strip()]


def require(check, detail):
    if not check:
        raise ValueError(detail)


def stats(values):
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    return ({"n": len(v), "min": v[0], "mean": fmean(v), "p50": median(v),
             "p95": v[math.ceil(.95 * len(v))-1], "max": v[-1]} if v else None)


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds")


def concurrent(receipts, duration, after_first=False):
    events = []
    for r in receipts:
        a = r["started_unix_s"] + (r["ttft_s"] if after_first else 0)
        b = r["finished_unix_s"]
        require(b >= a, "Invalid request timestamps")
        if b > a:
            events.extend([(a, 1), (b, -1)])
    active = peak = 0
    occupancy = Counter()
    prior = min(t for t,_ in events)
    for t, delta in sorted(events):
        occupancy[active] += t-prior
        active += delta
        peak = max(peak, active)
        prior = t
    return {"peak": peak, "mean_over_official_batch": sum(k*s for k,s in occupancy.items())/duration,
            "seconds_at_peak": occupancy[peak]}


def acceptance(rows):
    valid = [r for r in rows if (r.get("spec_verify_ct") or 0) > 0 and r.get("spec_accept_length") is not None]
    return {"requests": len(rows), "reporting": len(valid),
            "per_request_accept_length": stats(r["spec_accept_length"] for r in valid),
            "output_tokens_per_verify_step": sum(r["actual_output"] for r in valid)/sum(r["spec_verify_ct"] for r in valid) if valid else None}


def role_snapshot(directory, role, filename):
    alternate = directory/"colocate-server-info.json"
    return alternate if role=="colocate" and alternate.is_file() else directory/filename


def telemetry(directory, first, last, mode):
    separate = mode == "pd_fp8"
    ports = {role:str(load(role_snapshot(directory,role,filename))["port"])
             for role,(filename,_) in MODES[mode]["roles"].items()}
    prefill_port, decode_port = (ports["prefill"],ports["decode"]) if separate else (ports["colocate"],ports["colocate"])
    nranks = 4 if separate else 1
    samples = []
    for row in lines(directory/"gpu-runtime.jsonl"):
        timestamp = row["time_unix"]
        if not first <= timestamp <= last:
            continue
        p = row.get("ports", {}).get(prefill_port, {}).get("loads") or []
        d = sorted(row.get("ports", {}).get(decode_port, {}).get("loads") or [], key=lambda x:x["dp_rank"])
        if len(p) != 1 or [r["dp_rank"] for r in d] != list(range(nranks)):
            continue
        gpu = {g["hip_index"]:g.get("gfx_busy_pct") for g in row.get("gpus", [])}
        def gpu_mean(indices):
            v = [gpu.get(i) for i in indices]
            return fmean(v) if all(x is not None for x in v) else None
        moments = [r.get("decode_moments") for r in d]
        samples.append({"t":timestamp, "mode":mode, "ranks":[r["num_running_reqs"] for r in d],
                        "running":sum(r["num_running_reqs"] for r in d),
                        "decode_waiting":sum(r["num_waiting_reqs"] for r in d),
                        "prefill_waiting":p[0]["num_waiting_reqs"], "prefill_counter":p[0].get("total_prefill_uncached_tokens"),
                        "prefill_gfx":gpu_mean(range(4)) if separate else None,
                        "decode_gfx":gpu_mean(range(4,8)) if separate else None,
                        "shared_gfx":None if separate else gpu_mean(range(8)),
                        "decode_counters":[m[-1] if m else None for m in moments],
                        "decode_caps":[r["max_running_requests"] for r in d]})
    require(len(samples) >= 2, f"Insufficient scheduler telemetry for {mode} in {directory}")
    return samples


def rate(part, which):
    if len(part) < 2:
        return None
    if which=="decode":
        counters=[r["decode_counters"] for r in part]
        if any(x is None for v in counters for x in v):
            return None
        if any(any(b<a for a,b in zip(old,new)) for old,new in zip(counters,counters[1:])):
            return None
        delta=sum(counters[-1])-sum(counters[0])
    else:
        values=[r["prefill_counter"] for r in part]
        if any(v is None for v in values) or any(b<a for a,b in zip(values,values[1:])):
            return None
        delta=values[-1]-values[0]
    return delta/(part[-1]["t"]-part[0]["t"])


def window(part):
    summary = {"from_utc":utc(part[0]["t"]), "to_utc":utc(part[-1]["t"]), "interval_s":part[-1]["t"]-part[0]["t"],
            "snapshots":len(part), "decode_scheduler_output_tok_s":rate(part,"decode"),
            "prefill_scheduler_uncached_tok_s":rate(part,"prefill"),
            "running_requests":stats(x["running"] for x in part),
            "running_by_rank":{i:stats(x["ranks"][i] for x in part) for i in range(len(part[0]["ranks"]))}}
    if part[0]["mode"] == "pd_fp8":
        summary.update(waiting_P=stats(x["prefill_waiting"] for x in part), waiting_D=stats(x["decode_waiting"] for x in part),
                       GFX_busy_P_pct=stats(x["prefill_gfx"] for x in part), GFX_busy_D_pct=stats(x["decode_gfx"] for x in part))
    else:
        summary.update(waiting_shared=stats(x["decode_waiting"] for x in part), GFX_busy_shared_pct=stats(x["shared_gfx"] for x in part))
    return summary


def peak_window(samples, period):
    times = [x["t"] for x in samples]
    cadence=median(b-a for a,b in zip(times,times[1:]))
    best, best_rate = None, -1
    for i,t in enumerate(times):
        j=bisect.bisect_left(times,t+period,i+1)
        options=[k for k in (j-1,j) if i<k<len(times)]
        if not options:
            continue
        end=min(options,key=lambda k:abs(times[k]-t-period))
        if abs(times[end]-t-period) > cadence*.55:
            continue
        part=samples[i:end+1]
        if any(b["t"]-a["t"]>cadence*1.6 for a,b in zip(part,part[1:])):
            continue
        output=rate(part,"decode")
        if output is not None and output>best_rate:
            best,best_rate=part,output
    return window(best) if best else None


def read_arm(directory, mode):
    definition = MODES[mode]
    limit = LIMIT
    result_path=directory/f"bench_result_50k_5k_c{limit}.jsonl"
    raw=lines(result_path)
    require(len(raw)==1, f"Expected one official result in {result_path}")
    result=raw[0]
    receipt_dir=directory/"receipts"
    audit=load(receipt_dir/"audit.json")
    manifest=load(receipt_dir/"manifest.json")
    receipt_rows=lines(receipt_dir/"receipts.jsonl")
    r=sorted((x for x in receipt_rows if x["phase"]=="measured"),key=lambda x:x["index"])
    dataset=sorted(manifest["requests"],key=lambda x:x["index"])
    hashes=[x["prompt_sha256"] for x in dataset]
    require(audit["passed"] and audit["exact_success"]==N and len(dataset)==len(r)==N and
            [x["index"] for x in dataset]==[x["index"] for x in r]==list(range(N)) and
            all(x["input_tokens"]==50000 for x in dataset) and len(set(hashes))==N and
            hashes==[x["prompt_sha256"] for x in r], f"Manifest or receipt count mismatch in {directory}")
    require(all(x["http_status"]==200 and x["done"] and x["official_success"] and not x["official_error"]
                and x["finish_reason"]["type"]=="length" and x["requested_input"]==x["actual_input"]==50000
                and x["actual_output"]==x["requested_output"]==x["official_output"]==5000 for x in r)
            and all(x["server_request_id"] for x in r) and len({x["server_request_id"] for x in r})==N,
            f"Incomplete terminal server evidence in {directory}")
    require(result["completed"]==N and result["backend"]=="sglang" and result["dataset_name"]=="random-ids"
            and result["max_concurrency"]==limit and manifest["seed"]==42 and result["random_range_ratio"]==1
            and result["total_input_tokens"]==10000000 and result["total_output_tokens"]==1000000
            and result["input_lens"]==[50000]*N and result["output_lens"]==[5000]*N,
            f"Unexpected official workload in {directory}")
    cache=[x.get("cached_tokens") for x in r]
    require(all(type(n) is int and 0<=n<=50000 for n in cache) and cache==result["cached_tokens"],"Cache evidence mismatch")
    wall=result["duration"]
    require(math.isclose(result["output_throughput"],1000000/wall,rel_tol=1e-9),"Invalid throughput denominator")
    order=sorted(r,key=lambda x:x["finished_unix_s"])
    last, previous=order[-1],order[-2]
    samples=telemetry(directory,min(x["started_unix_s"] for x in r),last["finished_unix_s"],mode)
    highest=max(samples,key=lambda x:x["running"])
    lo,hi=order[19]["finished_unix_s"],order[179]["finished_unix_s"]
    middle=[x for x in samples if lo<=x["t"]<=hi]
    require(len(middle)>=2, "Insufficient middle-window telemetry")
    sources=["requested-config.json","benchmark-argv.json",result_path.name,"gpu-runtime.jsonl",
             "receipts/manifest.json","receipts/receipts.jsonl","receipts/audit.json"]
    servers={}
    requested=load(directory/"requested-config.json")
    for role, (filename, _) in definition["roles"].items():
        snapshot=role_snapshot(directory,role,filename)
        info=load(snapshot)
        sources.append(snapshot.name)
        req_cfg = requested.get(role, requested)
        settings = req_cfg.get("flags") or req_cfg.get("env") or {}
        require(info["tp_size"]==definition["tp"] and info["ep_size"]==1,
                f"Unexpected live {role} topology in {directory}")
        dequant=check_moe_runners(info,settings,mode,role)
        expected_cp = 4 if role=="prefill" else 1
        expected_dp = 4 if role=="decode" else 1
        require(info["attn_cp_size"]==expected_cp and info["attn_dp_size"]==expected_dp,
                f"Unexpected live attention layout for {role}")
        keys=("moe_runner_backend","speculative_moe_runner_backend",
              "tp_size","ep_size","attn_dp_size","attn_cp_size",
              "max_running_requests","cuda_graph_max_bs_decode","max_total_num_tokens","mem_fraction_static",
              "context_length","chunked_prefill_size","kv_cache_dtype","speculative_algorithm","speculative_dspark_block_size",
              "base_gpu_id","port","schedule_policy","cp_strategy","enable_dp_lm_head","disaggregation_mode")
        servers[role]={k:info.get(k) for k in keys}
        servers[role]["requested_fp4_dequant_env"]=dequant
    want=("duration","max_concurrency","completed","output_throughput","input_throughput","total_throughput",
          "total_input_tokens","total_output_tokens","total_output_tokens_retokenized","concurrency","max_concurrent_requests",
          "max_output_tokens_per_s","mean_e2e_latency_ms","mean_ttft_ms","median_ttft_ms","p95_ttft_ms",
          "mean_tpot_ms","median_tpot_ms","p95_tpot_ms")
    rec={k:last.get(k) for k in ("index","prompt_sha256","started_unix_s","finished_unix_s","elapsed_s","ttft_s",
                                  "actual_output","spec_verify_ct","spec_accept_length")}
    rec["seconds_as_only_unfinished_request"]=last["finished_unix_s"]-max(last["started_unix_s"],previous["finished_unix_s"])
    rec["after_first_token_until_completion_s"]=last["finished_unix_s"]-last["started_unix_s"]-last["ttft_s"]
    warm=[x for x in receipt_rows if x["phase"]=="warmup"]
    require(len(warm)==1 and warm[0]["done"] and warm[0]["actual_input"]==50000 and warm[0]["actual_output"]==32,
            "Warmup differs from the fixed 200-request protocol")
    run={"mode":mode,"layout":definition["layout"],"routed_experts":definition["expert_weights"],
         "official":{k:result[k] for k in want}, "sources":sources,
         "server_configuration":servers,"terminal_audit":audit,
         "manifest_ordered_hash":hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
         "official_module_sha256":manifest["official_module_sha256"],
         "cache":{"measured_tokens":sum(cache),"prompt_weighted_hit_pct":100*sum(cache)/10000000,
                  "nonzero_by_request_index":{i:n for i,n in enumerate(cache) if n},
                  "warmup_prompt_sha256":warm[0]["prompt_sha256"],"warmup_cached_tokens":warm[0].get("cached_tokens")},
         "client_inflight":concurrent(r,wall),"client_after_first_ttft":concurrent(r,wall,True),
         "scheduler_running":{"scope":"decode ranks" if mode=="pd_fp8" else "shared colocated scheduler",
                           "simultaneous_peak":highest["running"],"at_peak_utc":utc(highest["t"]),
                           "at_peak_by_rank":highest["ranks"],"independent_peak_by_rank":[max(s["ranks"][i] for s in samples) for i in range(len(highest["ranks"]))],
                           "caps_observed_by_rank":[sorted({s["decode_caps"][i] for s in samples}) for i in range(len(highest["ranks"]))]},
         "scheduler_windows":{"full":window(samples), **{f"peak_{p}s":peak_window(samples,p) for p in (3,30,60)}},
         "sample_window_n":len(samples),
         "completion20_to_180":{"first_utc":utc(lo),"last_utc":utc(hi),"elapsed_s":hi-lo,
                                "output_tokens_booked_at_completion_per_s":160*5000/(hi-lo),"scheduler":window(middle)},
         "acceptance":{"all":acceptance(r),"last_20_finishers":acceptance(order[-20:]),
                       "last_10_finishers":acceptance(order[-10:]),"last_finisher":rec}}
    return run, hashes, cache


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp8",type=Path,default=RUNS/MODES["tp8_fp8"]["directory"])
    parser.add_argument("--pd",type=Path,default=RUNS/MODES["pd_fp8"]["directory"])
    parser.add_argument("--only",choices=list(MODES),help="Read one completed arm and print JSON to stdout.")
    parser.add_argument("--out",type=Path,help="Combined output path; defaults to the PD trial's comparison.json.")
    args=parser.parse_args()
    units={"duration_and_request_wall":"s","timestamps":"UTC/Unix seconds","latency_and_intertoken_metrics_with_suffix_ms":"ms",
           "throughputs_and_scheduler_rates":"tokens/s","concurrency_and_queue_depth":"requests",
           "acceptance":"output tokens per verification step","GFX_busy":"percent active","relative_change":"percent"}
    if args.only:
        if args.out:
            parser.error("--only writes to stdout; --out applies to the combined comparison")
        directory=args.tp8 if args.only=="tp8_fp8" else args.pd
        arm,_,_=read_arm(directory.resolve(),args.only)
        print(json.dumps({"units":units,"result":arm},indent=2,allow_nan=False))
        return
    a,ha,ca=read_arm(args.tp8.resolve(),"tp8_fp8")
    b,hb,cb=read_arm(args.pd.resolve(),"pd_fp8")
    require(ha==hb and a["official_module_sha256"]==b["official_module_sha256"],"The two C64 arms use different inputs or official client sources")
    delta={k:100*(b["official"][k]/a["official"][k]-1) for k in
           ("output_throughput","total_throughput","duration","mean_ttft_ms","p95_ttft_ms","mean_tpot_ms","p95_tpot_ms")}
    out={"units":units,"tp8_fp8":a,"pd_fp8":b,"comparison":{
         "baseline":"tp8_fp8","treatment":"pd_fp8","client_target_concurrency":64,
         "expert_execution":"Both arms use load-time block FP8 conversion and Triton MoE for target and DSPARK draft. Serving topology and role-specific configuration differ.",
         "same_200_ordered_inputs":True,"same_warmup_input":a["cache"]["warmup_prompt_sha256"]==b["cache"]["warmup_prompt_sha256"],
         "identical_per_request_cache":ca==cb,
         "cache_differences":[{"index":i,"tp8_fp8_tokens":ca[i],"pd_fp8_tokens":cb[i]} for i in range(N) if ca[i]!=cb[i]],
         "cache_delta_tokens_pd_minus_tp8":sum(cb)-sum(ca),"cache_hit_delta_percentage_points":100*(sum(cb)-sum(ca))/10000000,
         "source_hash_matches":True,"pd_fp8_relative_to_tp8_fp8_pct":delta,
         "output_tok_s_difference_pd_minus_tp8":b["official"]["output_throughput"]-a["official"]["output_throughput"]},
         "definitions":{"throughput":"Official 1,000,000 terminal output tokens / full benchmark wall, including prefill and tail.",
          "concurrency":"Measured receipts only; exact overlap of [start,end), ties end before start. Official max_concurrent_requests counts requests covering each 1-second bucket; it can exceed the client limit.",
          "telemetry":"One colocated scheduler rank covers eight GPUs and publishes both prefill and decode counters; here its running and waiting gauges are shared. PD sums four distinct decode ranks at the same sample and reads the independent prefill worker. Hardware GFX is an eight-GPU group mean for TP8 or the distinct four-GPU mean for each PD role.",
          "scheduler_windows":"For each requested period, maximum scheduler decode counter increase / elapsed seconds over nearest complete windows (within 0.55 median sampling intervals, with no gap above 1.6 intervals). Running min/mean/max refer to those same snapshots. Counters omit discontinuous decode steps. The official max_output_tokens_per_s uses separate one-second client buckets.",
          "middle":"Boundaries are completion #20 and #180; 160 completions are booked in (t20,t180]. Counter rates use first/last in-window snapshots.",
          "acceptance":"Each terminal reports completion_tokens/spec_verify_ct. The aggregate is weighted by verification steps. Solo tail begins when only the last request remains; its entire individual lifetime is reported separately."}}
    destination=args.out or args.pd/"comparison.json"
    with tempfile.NamedTemporaryFile("w",dir=destination.parent,delete=False) as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    os.replace(f.name,destination)
    print(destination)


if __name__=="__main__":
    main()
