"""Tune both routed-expert GEMMs for selected Qwen and GLM TP layouts on one MI300X."""
import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib import metadata
from itertools import product
import json
import math
from pathlib import Path
from statistics import median



@dataclass(frozen=True)
class Profile:
    experts: int
    shard_intermediate: int
    hidden: int
    topk: int
    block: int
    vllm: str
    launcher_sha256: str
    utils_sha256: str
    image_id: str
    runner_sources: tuple[tuple[str, str], ...] = ()
    tp: int = 4


QWEN_TP4 = Profile(
    512, 160, 2560, 10, 32, "0.33.0rc1.dev806+ga2bcb5657.rocm100",
    "2ee29fba19c3c63220dcf5f2c33f9df8605e8ed3cf8acce55d565cd6c054d198",
    "82a84c1cacfb413e822c070f2bb95299b9f23cd3ffc80bcac6b7e18d4d63fbcc",
    "sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49",
    (
        ("experts/triton_moe.py", "32f161b0581cbcb80a7f966b0d7a84f29c531c5a825426da322016246732b070"),
        ("oracle/fp8.py", "6d3bb4371aa224e69ee8668d680cb16bfe28e89bb39fb2e47c69c4a3796bdd76"),
        ("../quantization/fp8.py", "7fc5b708cb73b2eb8ee73436bf50aa8e507f985d249f776e6effce3f79c37d48"),
    ),
)

DEEPSEEK_TARGET = Profile(
    384, 576, 5120, 6, 64, "0.34.0+rocm100",
    "31b3d0b8eec45f1efc6555dfde354279187aefd45afbd509853a85f3ae2a5c8c",
    "3185cbf74a523de9f83671e5ac1850c8e13956791b266c35b859a767dbb031ff",
    "sha256:5c91536c235bcb7f4c1a5d2c15d32644ed95b94456af504f08f39a139ceafe72",
    (
        ("experts/triton_moe.py", "02098eef9bdc03834f87a568b699566b843facfd90b795920f4f7f0a481260d0"),
        ("oracle/fp8.py", "f3431a5564a49a25bcc1d7740368c6aff7f74f97feed312a3aa48a08b07e715d"),
    ),
)

PROFILES = {
    "deepseek-tp4-target": DEEPSEEK_TARGET,
    "deepseek-tp4-dspark": replace(DEEPSEEK_TARGET, experts=128, topk=3),
    "qwen": QWEN_TP4,
    "qwen-tp4": QWEN_TP4,
    "qwen-tp2": replace(QWEN_TP4, shard_intermediate=320, block=64, tp=2),
    "glm": Profile(288,512,4096,8,128,"0.3.1.dev190+g3df4ae153.rocm723",
                  "21860340e4b409b01666e2ba0f0edae66b0f97b859756b174b573bab895cfaf7",
                  "c37394a9ed3f588bce75719c67a814a5da69afe62415d68399e1cfb6f7e96232",
                  "sha256:4ff00ef90fcc7a5810ebe1f6f001c6ee8b86c6666b6dfe9b7d79880b03582abf"),
    "glm-v034": Profile(
        288, 512, 4096, 8, 128, "0.34.0+rocm100",
        "31b3d0b8eec45f1efc6555dfde354279187aefd45afbd509853a85f3ae2a5c8c",
        "3185cbf74a523de9f83671e5ac1850c8e13956791b266c35b859a767dbb031ff",
        "sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7",
        (
            ("experts/triton_moe.py", "02098eef9bdc03834f87a568b699566b843facfd90b795920f4f7f0a481260d0"),
            ("oracle/fp8.py", "f3431a5564a49a25bcc1d7740368c6aff7f74f97feed312a3aa48a08b07e715d"),
        ),
    ),
}
PROFILES["glm-v034-tp2"] = replace(PROFILES["glm-v034"], shard_intermediate=1024, tp=2)

DSV41_DECODE_ROWS = (42, 48, 64, 96, 144, 186, 192, 240, 288, 336, 384)
QWEN_TP4_PREFILL_ROWS = (8000, 16000, 24000)

DECODE_ROWS = {
    "deepseek-tp4-target": DSV41_DECODE_ROWS,
    "deepseek-tp4-dspark": DSV41_DECODE_ROWS,
    "glm-v034": (16, 24, 32, 40, 48, 56, 64, 96, 112, 128),
    # GLM MTP5 uses up to six target/first-draft rows per request.
    "glm-v034-tp2": (1, 8, 16, 20, 24, 28, 32, 48, 64, 96, 108, 120, 132, 144, 168, 192),
    # C64 MTP3: up to 256 target/first-draft rows and 64 later-draft rows.
    "qwen-tp2": (16, 24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 216, 224, 232, 240, 248, 256),
    "qwen-tp4": (1, 4, 8, 12, 16, 17, 24, 32, 40, 48, 56, 64, 65, 80, 96, 112,
                 128, 144, 160, 176, 192, 208, 224, 240, 248, 256),
}


def check_image(profile):
    package = metadata.distribution("vllm")
    if package.version != profile.vllm:
        raise ValueError(f"Expected vLLM {profile.vllm}, found {package.version}")
    directory = Path(package.locate_file("vllm/model_executor/layers/fused_moe"))
    sources = (("fused_moe.py", profile.launcher_sha256), ("utils.py", profile.utils_sha256))
    for name, digest in sources + profile.runner_sources:
        if sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected vLLM source for {name}")


def describe(profile):
    return {**asdict(profile), "weight_shapes":[
        [profile.experts,2*profile.shard_intermediate,profile.hidden],
        [profile.experts,profile.hidden,profile.shard_intermediate]],
        "filename":f"E={profile.experts},N={profile.shard_intermediate},device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[{profile.block},{profile.block}].json"}


def candidates(default, decode=False):
    # The pinned ROCm Triton runners use one tile configuration for both GEMMs.
    if decode:
        overrides = (
            {"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": block_n, "GROUP_SIZE_M": group_m}
            for block_m, block_n, group_m in product((16, 32), (64, 128), (1, 4, 8))
        )
    else:
        overrides = (
            {"GROUP_SIZE_M": 4},
            {"BLOCK_SIZE_M": 32, "GROUP_SIZE_M": 4},
            {"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 4},
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "GROUP_SIZE_M": 8, "num_warps": 8},
            {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8},
        )
    configs = [default]
    configs.extend(dict(default, **override) for override in overrides)
    return [cfg for i,cfg in enumerate(configs) if cfg not in configs[:i]]


def exact_sizes(winners, default):
    # vLLM selects the *nearest* JSON integer key. Keep every other M on the
    # ROCm baseline, including the 16/17 and 64/65 heuristic transitions.
    anchors = {1, 16, 17, 64, 65}
    for size in winners:
        anchors.update((size-1, size+1))
    configs = {m: default(m) for m in anchors if m > 0}
    configs.update(winners)
    return dict(sorted(configs.items()))


def run(args, profile):
    check_image(profile)
    import torch
    import triton
    import triton.language as tl
    import vllm
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment, get_config_file_name, get_default_config,
        get_moe_configs, invoke_fused_moe_triton_kernel, try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    prop = torch.cuda.get_device_properties(0)
    assert torch.version.hip and prop.gcnArchName.split(":")[0] == "gfx942", prop
    torch.manual_seed(args.seed)
    device = "cuda"
    fp8 = torch.float8_e4m3fnuz
    e, k = profile.experts, profile.topk
    H, I, tile = profile.hidden, profile.shard_intermediate, profile.block
    BLOCK = [tile,tile]
    shapes = [(e, 2*I, H), (e, H, I)]
    filename = get_config_file_name(e, I, "fp8_w8a8", BLOCK)
    if filename != describe(profile)["filename"]:
        raise ValueError(f"Unexpected vLLM filename: {filename}")
    if get_moe_configs(e,I,"fp8_w8a8",tile,tile) is not None:
        raise ValueError("A prior tuning file is active. Measure against the stock heuristic.")
    target = args.out / filename
    evidence = args.out / f"{args.model}-timing.json"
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
        scales = torch.randint(-10, -5, (e, shape[1]//tile, shape[2]//tile),
                               device=device, dtype=torch.int32).float().exp2_()
        return raw.view(fp8), scales

    (w13, s13), (w2, s2) = [make_weight(shape) for shape in shapes]
    winners = {}
    report = {"profile": args.model, "pinned_image_id": profile.image_id, "vllm": vllm.__version__, "triton": triton.__version__, "device": prop.name,
              "model_shape": [e, I, H, k], "block_shape": BLOCK, "seed": args.seed,
              "kernel_scope": "align plus gate/up and down GEMMs, synthetic prequantized inputs; excludes activation, quantization, routing, communications",
              "confirmation_min_speedup": args.min_speedup, "results": [], "config_file": None}
    if args.decode:
        report["timing_method"] = "GPU event timing of one warm graph replay per alignment and two-GEMM sequence"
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

        configs = candidates(base, args.decode)
        graphs = {}

        def timed(candidate):
            graph = graphs.get(candidate)
            cfg = configs[candidate]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            if graph is None:
                for _ in range(args.repeats):
                    pair(cfg)
            else:
                for _ in range(args.repeats):
                    graph.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end)/args.repeats

        c1.fill_(float("nan"))
        c2.fill_(float("nan"))
        pair(base)
        ref = sampled()
        # Independently dequantize sampled vectors and form FP32 dot products.
        # This verifies expert assignment, block axes and the down router weight.
        for weights,scale,activation,act_scale,output,down in (
            (w13,s13,a1,sa1,c1,False),(w2,s2,a2,sa2,c2,True)
        ):
            row = sample_rows[::31]
            batch_id, slot = row//k, row%k
            expert = ids[batch_id,slot].long()
            source = row if down else batch_id
            # Cast the selected FNUZ values after gathering their raw bytes to
            # avoid CPU/HIP combinations without FP8 advanced indexing.
            x = activation.view(torch.uint8)[source].view(fp8).float()
            x *= act_scale[source].repeat_interleave(tile,dim=-1)
            features = (torch.arange(len(row),device=device)*37+tile-1) % weights.size(1)
            w = weights.view(torch.uint8)[expert,features].view(fp8).float()
            w *= scale[expert,features//tile].repeat_interleave(tile,dim=-1)
            expect = (x*w).sum(-1)
            if down:
                expect *= rw[batch_id,slot]
            actual = output[batch_id,slot,features].float()
            tolerance = max(1e-5,0.002*expect.abs().max().item())
            torch.testing.assert_close(actual,expect,atol=tolerance,rtol=0.012)
        reference_dots = 2*len(row)
        del activation, act_scale, output
        records = []
        for ci,cfg in enumerate(configs):
            try:
                c1.fill_(float("nan"))
                c2.fill_(float("nan"))
                pair(cfg)
                if args.decode:
                    # Compile once before capture, then check the replay output.
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        pair(cfg)
                    c1.fill_(float("nan"))
                    c2.fill_(float("nan"))
                    graph.replay()
                    graphs[ci] = graph
                xs = sampled()
                for x,y in zip(xs,ref):
                    if not torch.isfinite(x).all():
                        raise ValueError("nonfinite candidate")
                    # Mixed absolute and relative tolerances for BF16 accumulation.
                    torch.testing.assert_close(x,y,atol=0.002*y.abs().max().item(),rtol=0.01)
                ms = timed(ci)
                records.append({"id":ci,"config":cfg,"screen_ms":ms})
            except Exception as exc:
                if ci == 0: raise
                records.append({"id":ci,"config":cfg,"error":str(exc)[:600]})
        valid = [r for r in records if "screen_ms" in r and r["id"] != 0]
        result = {"M":m,"independent_reference_dots":reference_dots,"configs":records,"winner":None}
        if valid:
            challenger = min(valid,key=lambda r:r["screen_ms"])
            comparison = []
            for turn in range(3):
                order = [0,challenger["id"]] if turn % 2 == 0 else [challenger["id"],0]
                times = {ci:timed(ci) for ci in order}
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
        graphs.clear()
        del c1,c2,a1,a2,sa1,sa2,ref
    if winners:
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(exact_sizes(winners,default),indent=2)+"\n")
        temporary.replace(target)
        report["config_file"] = filename
    report["complete"] = True
    evidence.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows",type=int,nargs="+",help="Override the default batch sizes for the selected mode")
    ap.add_argument("--decode",action="store_true",help="Tune decode and MTP verification shapes with graph replay")
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--min-speedup",type=float,default=1.03)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--model",required=True,choices=PROFILES,help="Qwen3.8-Flash-Next-FP8 or GLM-5.3-Flash")
    ap.add_argument("--describe",action="store_true",help="Print shapes and expected image/filename on CPU")
    ap.add_argument("--check-image",action="store_true",help="Check the pinned package version and source hashes on CPU")
    ap.add_argument("--out",type=Path,help="Fresh output directory for per-candidate timings and a winning vLLM JSON")
    args = ap.parse_args()
    if args.decode and args.model not in DECODE_ROWS:
        ap.error("Select a profile with a decode tuning grid")
    if args.rows is None:
        if args.decode:
            args.rows = DECODE_ROWS[args.model]
        elif args.model == "qwen-tp4":
            args.rows = QWEN_TP4_PREFILL_ROWS
        else:
            args.rows = [8192]
    min_rows = 1 if args.decode else 66
    if min(args.rows)<min_rows or args.repeats<1 or args.min_speedup<=1 or len(set(args.rows))!=len(args.rows):
        ap.error(f"Use distinct M >= {min_rows}, repeats >= 1, min-speedup > 1")
    model = PROFILES[args.model]
    if args.describe or args.check_image:
        if args.check_image:
            check_image(model)
        print(json.dumps(describe(model),indent=2))
    elif args.out is None or not math.isfinite(args.min_speedup):
        ap.error("GPU measurement requires --out and a finite --min-speedup")
    else:
        run(args,model)
