"""Measure the two block-FP8 expert GEMMs with vLLM 0.34.0's real ROCm launcher."""
import argparse
import json
from pathlib import Path
from statistics import median
import time


H, I, BLOCK = 5120, 576, [64, 64]


def candidates(default):
    # Both GEMMs share this exact configuration in the block64 modular runner.
    return [dict(default, **overrides) for overrides in (
        {}, {"GROUP_SIZE_M": 4},
        {"BLOCK_SIZE_M": 32, "GROUP_SIZE_M": 4},
        {"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 4},
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "GROUP_SIZE_M": 8, "num_warps": 8},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8},
    )]


def exact_sizes(winners, default):
    # vLLM selects the *nearest* JSON integer key. Keep every other M on the
    # ROCm baseline, including the 16/17 and 64/65 heuristic transitions.
    anchors = {1, 16, 17, 64, 65}
    for size in winners:
        anchors.update((size-1, size+1))
    configs = {m: default(m) for m in anchors if m > 0}
    configs.update(winners)
    return dict(sorted(configs.items()))


def run(args):
    import torch
    import triton
    import triton.language as tl
    import vllm
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment, get_config_file_name, get_default_config,
        invoke_fused_moe_triton_kernel, try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    assert vllm.__version__.split("+")[0] == "0.34.0", vllm.__version__
    prop = torch.cuda.get_device_properties(0)
    assert torch.version.hip and prop.gcnArchName.split(":")[0] == "gfx942", prop
    torch.manual_seed(args.seed)
    device = "cuda"
    fp8 = torch.float8_e4m3fnuz
    e, k = (128, 3) if args.draft else (384, 6)
    shapes = [(e, 2*I, H), (e, H, I)]
    filename = get_config_file_name(e, I, "fp8_w8a8", BLOCK)
    target = args.out / filename
    evidence = args.out / ("draft-timing.json" if args.draft else "main-timing.json")
    if evidence.exists() or target.exists():
        raise FileExistsError("Use a fresh results directory")
    args.out.mkdir(parents=True, exist_ok=True)

    def default(m):
        return get_default_config(m, e, I, H, k, "fp8_w8a8", BLOCK)

    # Random finite FNUZ values and positive FP32 power-of-two scales, with
    # the exact converted checkpoint layouts. Fill at most 8 experts at once.
    def make_weight(shape):
        raw = torch.empty(shape, dtype=torch.uint8, device=device)
        for chunk in raw.split(8):
            chunk.random_(0, 256)
            chunk.masked_fill_(chunk == 128, 0)
        scales = torch.randint(-10, -5, (e, shape[1]//64, shape[2]//64),
                               device=device, dtype=torch.int32).float().exp2_()
        return raw.view(fp8), scales

    (w13, s13), (w2, s2) = [make_weight(shape) for shape in shapes]
    winners = {}
    report = {"vllm": vllm.__version__, "triton": triton.__version__, "device": prop.name,
              "model_shape": [e, I, H, k], "block_shape": BLOCK, "seed": args.seed,
              "kernel_scope": "align plus gate/up and down GEMMs, synthetic prequantized inputs; excludes activation, quantization, routing, communications",
              "confirmation_min_speedup": args.min_speedup, "results": [], "config_file": None}
    for m in args.rows:
        base = default(m)
        assert try_get_optimal_moe_config(*shapes,k,"fp8_w8a8",m,BLOCK) == base, "Run without an existing tuned config"
        # Stratified random permutations: each full E-by-k region gives every
        # expert k routes, and every individual row has k distinct experts.
        periods = (m+e-1)//e
        ids = torch.arange(e, device=device)[:,None] + torch.arange(k, device=device)
        ids = torch.cat([torch.randperm(e, device=device)[ids % e][torch.randperm(e, device=device)]
                         for _ in range(periods)])[:m].to(torch.int32).contiguous()
        rw = torch.rand((m,k), device=device).softmax(-1)

        def quant(rows, cols):
            x = torch.randn((rows,cols), device=device, dtype=torch.bfloat16)
            return moe_kernel_quantize_input(x,None,fp8,False,BLOCK)

        a1,sa1 = quant(m,H)
        a2,sa2 = quant(m*k,I)
        c1 = torch.empty((m,k,2*I), dtype=torch.bfloat16, device=device)
        c2 = torch.empty((m,k,H), dtype=torch.bfloat16, device=device)
        sample_rows = torch.linspace(0, m*k-1, min(m*k,512), device=device).long()

        def sampled():
            return [out.reshape(m*k,-1)[sample_rows,::23].float() for out in (c1,c2)]

        def pair(cfg):
            align = _prepare_expert_assignment(ids,cfg,m,k,e,None,block_shape=BLOCK)
            flags = dict(compute_type=tl.bfloat16,use_fp8_w8a8=True,use_int8_w8a8=False,
                         use_int8_w8a16=False,use_int4_w4a16=False,per_channel_quant=False,block_shape=BLOCK)
            invoke_fused_moe_triton_kernel(a1,w13,c1,sa1,s13,None,*align,False,k,cfg,**flags)
            invoke_fused_moe_triton_kernel(a2,w2,c2,sa2,s2,rw,*align,True,1,cfg,**flags)

        def timed(cfg):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.repeats):
                pair(cfg)
            end.record()
            end.synchronize()
            return start.elapsed_time(end)/args.repeats

        configs = candidates(base)
        pair(base)
        ref = sampled()
        records = []
        for ci,cfg in enumerate(configs):
            try:
                pair(cfg)
                xs = sampled()
                for x,y in zip(xs,ref):
                    if not torch.isfinite(x).all():
                        raise ValueError("nonfinite candidate")
                    # Mixed absolute and relative tolerances for BF16 accumulation.
                    torch.testing.assert_close(x,y,atol=0.002*y.abs().max().item(),rtol=0.01)
                ms = timed(cfg)
                records.append({"id":ci,"config":cfg,"screen_ms":ms})
            except Exception as exc:
                if ci == 0: raise
                records.append({"id":ci,"config":cfg,"error":str(exc)[:600]})
        valid = [r for r in records if "screen_ms" in r and r["id"] != 0]
        result = {"M":m,"configs":records,"winner":None}
        if valid:
            challenger = min(valid,key=lambda r:r["screen_ms"])
            comparison = []
            for turn in range(3):
                order = [0,challenger["id"]] if turn % 2 == 0 else [challenger["id"],0]
                times = {ci:timed(configs[ci]) for ci in order}
                comparison.append({"default_ms":times[0],"challenger_ms":times[challenger["id"]],
                                   "speedup":times[0]/times[challenger["id"]]})
            ratio = median(r["speedup"] for r in comparison)
            result.update(confirmation=comparison,median_speedup=ratio)
            if ratio >= args.min_speedup and all(r["speedup"]>1 for r in comparison):
                winners[m] = challenger["config"]
                result["winner"] = challenger["id"]
        report["results"].append(result)
        evidence.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"M":m,"winner":result["winner"],"speedup":result.get("median_speedup")}),flush=True)
        del c1,c2,a1,a2,sa1,sa2,ref
    if winners:
        target.write_text(json.dumps(exact_sizes(winners,default),indent=2)+"\n")
        report["config_file"] = filename
    report["complete"] = True
    evidence.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows",type=int,nargs="+",default=[8192])
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--min-speedup",type=float,default=1.03)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--draft",action="store_true")
    ap.add_argument("--out",required=True,type=Path)
    args = ap.parse_args()
    if min(args.rows)<66 or args.repeats<1 or args.min_speedup<=1 or len(set(args.rows))!=len(args.rows):
        ap.error("Use distinct M >= 66, repeats >= 1, min-speedup > 1")
    run(args)
