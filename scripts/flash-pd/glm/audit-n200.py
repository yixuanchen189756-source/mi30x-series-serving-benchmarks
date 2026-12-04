"""Audit the paired long-wave fingerprints, full SSE receipts, and client concurrency."""
import argparse
import hashlib
import json
from pathlib import Path


def check_receipts(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    warm = [r for r in rows if r["phase"] == "warmup"]
    measured = sorted((r for r in rows if r["phase"] == "measurement"), key=lambda r: r["index"])
    assert len(rows) == 201 and len(warm) == 1 and len(measured) == 200, (len(rows), len(warm), len(measured))
    assert warm[0]["verified"] and warm[0]["prompt_sha256"] == expected[0] and warm[0]["usage"]["completion_tokens"] == 32
    assert [r["index"] for r in measured] == list(range(200))
    assert [r["prompt_sha256"] for r in measured] == expected
    for r in measured:
        assert r["verified"] and r["done"] and r["prompt_echo_matches"] and all(r["checks"].values()), r["index"]
        assert r["http_status"] == 200 and r["finish_reason"] == "length"
        assert r["usage"]["prompt_tokens"] == 50_000 and r["returned_token_ids"] == r["usage"]["completion_tokens"] == 5_000
        assert r["usage"]["total_tokens"] == 55_000
    events = [(r[k], change) for r in measured for k, change in (("start_monotonic",1),("end_monotonic",-1))]
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak,active)
    assert peak == 64 and active == 0, (peak,active)
    return {"measurement_requests": len(measured), "matches_all_200_deepseek_input_hashes": True,
            "peak_clients":peak, "output_ids":sum(r["returned_token_ids"] for r in measured),
            "stream_finish_done_exact_usage_all_verified":True}


def main():
    script = Path(__file__).resolve()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=script.parents[2] / "vllm-gfx942/inputs/manifest.json")
    ap.add_argument("--reference", type=Path, default=script.parents[3] / "reports/flash-pd-20261204/deepseek-reference/request-receipts.jsonl")
    ap.add_argument("--run-dir", type=Path, help="Measured GLM directory with screen/summary.json; omission audits the reference only")
    ap.add_argument("--topology", choices=("pd","tp8"), default="pd")
    args=ap.parse_args()
    if not __debug__:
        ap.error("Run without python -O so all receipt checks are active")
    raw=args.manifest.read_bytes()
    manifest=json.loads(raw)
    assert manifest["seed"]==42 and manifest["tokenizer_vocab_size"]==128000
    assert len(manifest["requests"])==200 and all(r["index"]==i and r["input_tokens"]==50000 for i,r in enumerate(manifest["requests"]))
    expected=[r["prompt_sha256"] for r in manifest["requests"]]
    assert len(set(expected))==200
    report={"manifest_sha256":hashlib.sha256(raw).hexdigest(),"deepseek_reference":check_receipts(args.reference,expected)}
    if args.run_dir:
        screen=args.run_dir / "screen"
        stats=json.loads((screen / "summary.json").read_text())
        assert stats["model"]=="GLM-5.3-Flash" and stats["status"]=="passed"
        assert (stats["requests"],stats["concurrency"],stats["input_tokens"],stats["output_tokens_per_request"])==(200,64,50000,5000)
        assert stats["verified_requests"]==200 and stats["verified_output_tokens"]==1_000_000
        assert stats["verified_source_manifest_sha256"]==report["manifest_sha256"]
        report["glm"]=check_receipts(screen / "receipts.jsonl",expected)
        changes=stats["metric_deltas"]
        assert len(changes)==(2 if args.topology=="pd" else 1)
        counts={role:values["request_success_total"] for role,values in changes.items()}
        external={role:values.get("prompt_tokens_by_source_total/external_kv_transfer",0) for role,values in changes.items()}
        nixl_bytes={role:values.get("nixl_bytes_transferred_sum",0) for role,values in changes.items()}
        generation={role:values["generation_tokens_total"] for role,values in changes.items()}
        if args.topology=="pd":
            assert counts=={"prefill":200,"decode":200} and generation["decode"]==1_000_000
            assert external["decode"]>0 and nixl_bytes["decode"]>0
        else:
            assert sum(counts.values())==200 and min(counts.values())>0 and sum(generation.values())==1_000_000
            assert sum(external.values())==sum(nixl_bytes.values())==0
        report.update(topology=args.topology,completed_per_engine=counts,generated_per_engine=generation,
                      external_prompt_tokens_per_engine=external,nixl_bytes_per_engine=nixl_bytes)
        report.update(wall_s=stats["wall_s"],output_tokens_per_s=stats["output_tokens_per_s"],
                      ttft_p50_ms=stats["ttft_ms"]["p50"],tpot_p50_ms=stats["tpot_ms"]["p50"])
        (args.run_dir / "receipt-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
