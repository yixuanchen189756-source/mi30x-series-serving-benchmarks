"""Use the existing AITER Triton FP8 scorer on the pinned gfx942 prefill path."""

from pathlib import Path
import sysconfig


path = Path(sysconfig.get_path("purelib")) / "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"
old = """    if _ON_GFX942 and rocm_aiter_ops.is_enabled():
        from aiter.ops.flydsl import flydsl_fp8_mqa_logits

        return flydsl_fp8_mqa_logits(
            q, k_fp8, scale, weights, cu_seqlen_ks, cu_seqlen_ke
        )
"""
new = "    # gfx942: use the AITER Triton FP8 kernel for unpaged prefill scoring.\n"
source = path.read_text()
if source.count(old) != 1:
    raise RuntimeError(f"Unexpected prefill scorer in {path}")
patched = source.replace(old, new)
compile(patched, str(path), "exec")
path.write_text(patched)
