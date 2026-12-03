"""Compile the pinned Triton paged and grouped indexer for gfx942 without a GPU."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

assert not Path('/dev/kfd').exists() and not torch.cuda.is_available()
target = GPUTarget('hip','gfx942',64)
triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target))
torch.cuda.get_device_properties = lambda *_a, **_kw: SimpleNamespace(
    gcnArchName='gfx942',major=9,minor=4,name='AMD Instinct MI300X',multi_processor_count=304)
from sglang.kernels.ops.attention.dsv4 import fp4_indexer as indexer


def compile_scorer(kind, use_fp8, ratio, group=1, masked=False, repair=False):
    block = 128 if use_fp8 or repair else 64
    cfg = dict(RATIO=ratio,CANDIDATE_BLOCK_SIZE=8,WRITE_BLOCK_SCORES=False,BLOCK_L=block,USE_FP8=use_fp8)
    if kind=='paged':
        kernel = indexer._fp4_index_logits_paged_kernel
        cfg.update(H=32,HALF_D=64,HAS_MASK=masked,USE_CANDIDATES=False,
                   REPAIR_FP8=repair,COMPACT_PACKED_K=False)
        ptrs=['*bf16','*bf16','*i64','*i32','*i32','*u8','*i1','*fp32','*i32','*fp32','*u8']
    else:
        kernel=indexer._fp4_index_logits_grouped_kernel
        cfg.update(GROUP_SIZE=group,GROUP_LANES=triton.next_power_of_2(group))
        ptrs=['*bf16','*bf16','*i64','*i32','*i32','*u8','*fp32','*fp32','*u8']
    signature={k:'constexpr' if k in cfg else 'i32' for k in kernel.arg_names}
    signature.update(dict(zip(kernel.arg_names,ptrs)))
    binary=triton.compile(ASTSource(kernel,signature,cfg),target=target,options={'num_warps':4})
    asm=binary.asm['amdgcn']
    inst=Counter(re.findall(r'^\s*(v_mfma_\w+)',asm,flags=re.M))
    assert inst, kernel.__name__
    return dict(kernel=kernel.__name__,fp8=use_fp8,ratio=ratio,group=group,masked=masked,
                bf16_repair=repair,block_l=block,num_warps=4,amdgcn_mfma_static_instruction_counts=inst,
                hsaco_sha256=hashlib.sha256(binary.asm['hsaco']).hexdigest(),hsaco_bytes=len(binary.asm['hsaco']))


source=Path(indexer.__file__)
configs=[('paged',True,1),('paged',False,1),('grouped',True,1,6),('grouped',False,1,6),
         ('paged',True,2,1,True),('grouped',True,2,2),('paged',False,2,1,False,True)]
results=[compile_scorer(*cfg) for cfg in configs]
print(json.dumps(dict(image=os.environ['AUDIT_IMAGE'],triton_version=triton.__version__,torch_version=torch.__version__,
                      target=str(target),source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      gpu_visible=torch.cuda.is_available(),method='Offline codegen; static ISA only',results=results),indent=2))
