"""Convert a single routed-expert projection to E4M3FN with block FP32 scales.

Input weight bytes pack the low-column E2M1 nibble first. Input E8M0 bytes
scale each row's consecutive groups of 32 columns. For each output block use
max(input scales)/64, as in DeepSeek's FP4-to-FP8 converter. Call separately
for gate, up, and down. The returned grid is relative to this matrix's origin.
Use full logical projections before a global-checkpoint vLLM loader does TP
sharding. FN -> FNUZ normalization is the responsibility of that loader.
"""
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)
def _fn_lookup(device):
    # All E8M0 ratios are exact powers of two; index by exponent difference.
    # This also gives the canonical FP8 ties-to-even rounding for underflow.
    magnitude = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cpu")
    codes = torch.cat((magnitude, -magnitude))
    powers = 6 - torch.arange(256, dtype=torch.int32, device="cpu")
    lut = torch.ldexp(codes.expand(256, 16), powers[:, None].expand(256, 16)).to(torch.float8_e4m3fn)
    return lut.view(torch.uint8).flatten().to(device)


@torch.no_grad()
def convert_mxfp4_to_block_fp8(packed_weight, e8m0_scale, *, block_size=128):
    """Return (weight_e4m3fn [M,K], scale_fp32 [ceil(M/B),ceil(K/B)]).

    The temporary work is bounded to 256 rows (or one full block). Tail blocks
    use only real scale lanes. An E8M0 NaN marks its entire output block NaN.
    """
    if packed_weight.ndim != 2 or packed_weight.dtype not in (torch.int8, torch.uint8):
        raise ValueError("packed_weight must be a 2-D int8/uint8 matrix")
    if e8m0_scale.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError("e8m0_scale must contain E8M0 values or their uint8 bytes")
    if not isinstance(block_size, int) or block_size < 32 or block_size % 32:
        raise ValueError("block_size must be a positive multiple of 32")
    rows, packed_cols = packed_weight.shape
    cols = packed_cols * 2
    if min(rows, cols) <= 0 or cols % 32 or e8m0_scale.shape != (rows, cols // 32):
        raise ValueError("expected positive dimensions and one E8M0 scale per row per 32 columns")
    if packed_weight.device != e8m0_scale.device:
        raise ValueError("weight and scales must be on the same device")

    device = packed_weight.device
    block_rows = (rows + block_size - 1) // block_size
    block_cols = (cols + block_size - 1) // block_size
    scale_groups = block_size // 32
    output = torch.empty((rows, cols), device=device, dtype=torch.uint8)
    scales = torch.empty((block_rows, block_cols), device=device, dtype=torch.float32)
    lut = _fn_lookup(device)
    raw_exp = e8m0_scale.view(torch.uint8)
    stripe_rows = max(1, 256 // block_size) * block_size

    for start in range(0, rows, stripe_rows):
        stop = min(start + stripe_rows, rows)
        height = stop - start
        stripe_blocks = (height + block_size - 1) // block_size
        exponents = raw_exp[start:stop]
        # Byte zero is the smallest E8M0 exponent, and cannot change the max.
        padded = F.pad(exponents, (0, block_cols * scale_groups - exponents.shape[1],
                                   0, stripe_blocks * block_size - height))
        peak = padded.reshape(stripe_blocks, block_size, block_cols, scale_groups).amax(dim=(1, 3))
        scale = torch.ldexp(torch.ones_like(peak, dtype=torch.float32), peak.int() - 133)
        scales[start // block_size:start // block_size + stripe_blocks] = scale.masked_fill(peak == 255, float("nan"))

        maxima = peak.repeat_interleave(block_size, dim=0).repeat_interleave(scale_groups, dim=1)
        offset = (maxima[:height, :exponents.shape[1]].to(torch.int16) - exponents) * 16
        data = packed_weight[start:stop].view(torch.uint8).reshape(height, -1, 16)
        out = output[start:stop].view(height, -1, 16, 2)
        out[..., 0] = lut[(offset[:, :, None] + (data & 15)).long()]
        out[..., 1] = lut[(offset[:, :, None] + (data >> 4)).long()]
    return output.view(torch.float8_e4m3fn), scales
