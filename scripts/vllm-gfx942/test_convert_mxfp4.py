"""Run on CPU; compare FP4 reconstruction and E4M3FN bytes to SGLang's implementation."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from convert_mxfp4 import convert_mxfp4_to_block_fp8


def reference(function_file):
    names = {"cast_e2m1fn_to_e4m3fn", "DSV4_DEQUANT_FP4_TABLE"}
    tree = ast.parse(function_file.read_text())
    nodes = [n for n in tree.body if
             (isinstance(n, ast.FunctionDef) and n.name in names) or
             (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    ns = {"torch": torch}
    exec(compile(ast.Module(nodes, []), "<SGLang reference>", "exec"), ns)
    return ns["cast_e2m1fn_to_e4m3fn"], ns["DSV4_DEQUANT_FP4_TABLE"]


def reference64(packed, exps, sglang):
    # Embed each independent 64x64 tile in its own 128x128 reference tile.
    block = 64
    m, k = packed.shape[0], packed.shape[1] * 2
    mb, kb = (m+63)//64, (k+63)//64
    pad_exp = F.pad(exps.view(torch.uint8),(0,kb*2-exps.shape[1],0,mb*64-m))
    pad_data = F.pad(packed.view(torch.uint8),(0,kb*32-packed.shape[1],0,mb*64-m))
    def embed(x):
        x = x.view(mb,block,kb,-1).permute(0,2,1,3)
        return F.pad(x,(0,x.shape[-1],0,block)).permute(0,2,1,3).reshape(128*mb,-1)
    q,s=sglang(embed(pad_data).view(torch.int8),embed(pad_exp).view(torch.float8_e8m0fnu))
    q=q.view(torch.uint8).view(mb,128,kb,128)[:,:64,:,:64].reshape(64*mb,64*kb)[:m,:k]
    return q, s.float()


def validate(w, exp, block, sglang, codes, counts):
    got, scales = convert_mxfp4_to_block_fp8(w, exp, block_size=block)
    assert got.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    if block == 128:
        rm, ck = w.shape
        pad_w = F.pad(w.view(torch.uint8),(0,(-ck)%64,0,(-rm)%128)).view(torch.int8)
        pad_s = F.pad(exp.view(torch.uint8),(0,(-exp.shape[1])%4,0,(-rm)%128)).view(torch.float8_e8m0fnu)
        q_ref, sr = sglang(pad_w,pad_s)
        q_ref = q_ref.view(torch.uint8)[:rm,:2*ck]
        sr = sr.float()
    else:
        q_ref, sr = reference64(w,exp,sglang)
    assert torch.equal(got.view(torch.uint8),q_ref) and torch.equal(scales,sr)
    src = w.view(torch.uint8)
    decoded = torch.stack((codes[(src&15).long()],codes[(src>>4).long()]),dim=-1).flatten(1)
    true = decoded*exp.view(torch.float8_e8m0fnu).float().repeat_interleave(32,dim=1)
    scale_full = scales.repeat_interleave(block,dim=0).repeat_interleave(block,dim=1)[:got.shape[0],:got.shape[1]]
    weight = got.view(torch.uint8).clone()
    weight[weight==128]=0  # FN negative zero has NaN meaning in FNUZ.
    fnuz = weight.view(torch.float8_e4m3fnuz)
    assert torch.equal(fnuz.float()*(scale_full*2),got.float()*scale_full)
    counts["weight_values_checked"]+=true.numel()
    counts["unequal_to_original_fp4"]+=int(torch.count_nonzero(got.float()*scale_full!=true))
    counts["bitwise_equal_reference_projections"]+=1
    return got.view(torch.uint8), scales


def inputs(model, index, name, row, col, rows, cols):
    k1,k2 = name+".weight",name+".scale"
    with safe_open(model/index[k1],framework="pt",device="cpu") as f:
        w=f.get_slice(k1)[row:row+rows,col//2:(col+cols)//2]
    with safe_open(model/index[k2],framework="pt",device="cpu") as f:
        exp=f.get_slice(k2)[row:row+rows,col//32:(col+cols)//32]
    return w,exp


def run(model,reference_source):
    torch.set_num_threads(2)
    sglang,codes=reference(reference_source)
    index=json.loads((model/"model.safetensors.index.json").read_bytes())["weight_map"]
    counts=Counter()
    for layer in ("layers.0","layers.39","mtp.0","mtp.2"):
        for expert in (0,127):
            for rank in range(4):
                local = rank*576
                prefix=f"{layer}.ffn.experts.{expert}."
                # Include the local 64-wide TP4 tail and the first rows/columns at each TP boundary.
                for proj,row,col,rows,cols in (("w1",local+448,0,128,128),("w3",local+512,128,64,128),
                                              ("w2",0,local+448,128,128),("w2",128,local+512,128,64)):
                    w,exp=inputs(model,index,prefix+proj,row,col,rows,cols)
                    for block in (64,128):
                        validate(w,exp,block,sglang,codes,counts)
    # Check complete 576/576 gate/up halves against a fused local 64x64 reblock.
    gate=inputs(model,index,"layers.39.ffn.experts.0.w1",576,0,576,256)
    up=inputs(model,index,"layers.39.ffn.experts.0.w3",576,0,576,256)
    a,sa=validate(*gate,64,sglang,codes,counts)
    b,sb=validate(*up,64,sglang,codes,counts)
    fused,sf=convert_mxfp4_to_block_fp8(torch.cat((gate[0],up[0])),torch.cat((gate[1],up[1])),block_size=64)
    assert torch.equal(fused.view(torch.uint8),torch.cat((a,b))) and torch.equal(sf,torch.cat((sa,sb)))
    assert counts["unequal_to_original_fp4"] == 0
    # All sixteen codes, signed zero and exponent gaps straddling FP8 subnormal rounding.
    raw = torch.arange(256,dtype=torch.uint8).view(4,64).repeat(32,1)
    exp = (120 + torch.arange(512,dtype=torch.int32).view(128,4)%25).byte()
    q,s=convert_mxfp4_to_block_fp8(raw,exp,block_size=128)
    qr,sr=sglang(raw.view(torch.int8), exp.view(torch.float8_e8m0fnu))
    assert torch.equal(q.view(torch.uint8),qr.view(torch.uint8)) and torch.equal(s,sr.float())
    poison = exp.clone(); poison[0,0]=255
    _,s=convert_mxfp4_to_block_fp8(raw,poison)
    assert torch.isnan(s).all()
    for w,e in ((raw.reshape(-1),exp),(raw,exp[:1]),(raw,exp.float())):
        try:
            convert_mxfp4_to_block_fp8(w,e)
        except ValueError:
            continue
        raise AssertionError("invalid representation unexpectedly accepted")
    return {"passed":True,"device":"cpu","blocks":[64,128],"real_checkpoint":dict(counts),
            "separate_gate_up_equals_fused_64":True,"fn_to_fnuz_scale_compensation_verified":True,
            "all_nibbles_negative_zero_and_subnormal_rounding_match_reference":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("sglang_fp8_source",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.model,args.sglang_fp8_source),indent=2))
