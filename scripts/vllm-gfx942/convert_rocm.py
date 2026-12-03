"""Convert rank-local MXFP4 experts directly to ROCm block FP8."""

import torch
import triton
import triton.language as tl

from .convert_mxfp4 import _fn_lookup


@triton.jit
def _convert_blocks(Packed, Scale, Lookup, Out, OutScale,
                    Rows: tl.constexpr, Cols: tl.constexpr, Block: tl.constexpr):
    expert = tl.program_id(0).to(tl.int64)
    block_row = tl.program_id(1)
    block_col = tl.program_id(2)
    row = block_row * Block + tl.arange(0, Block)
    n_scale_columns: tl.constexpr = Cols // 32
    scale_col = block_col * (Block // 32) + tl.arange(0, Block // 32)
    exponent = tl.load(Scale + (expert * Rows + row[:, None]) * n_scale_columns + scale_col[None, :])
    peak = tl.max(tl.max(exponent.to(tl.int32), 0), 0)

    # FN bytes are valid FNUZ bytes at half the value, except for negative zero.
    # The FNUZ scale is therefore 2**(peak - 132). Encode subnormals explicitly.
    normal = ((tl.maximum(peak, 6) - 5) << 23).to(tl.uint32)
    subnormal = (1 << tl.minimum(peak + 17, 22)).to(tl.uint32)
    scale_bits = tl.where(peak >= 6, normal, subnormal)
    scale_bits = tl.where(peak == 255, 0x7FC00000, scale_bits).to(tl.uint32)
    tl.store(OutScale + (expert * (Rows // Block) + block_row) * (Cols // Block) + block_col,
             scale_bits.to(tl.float32, bitcast=True))

    col = block_col * Block + tl.arange(0, Block // 2) * 2
    exponent = tl.load(Scale + (expert * Rows + row[:, None]) * n_scale_columns + col[None, :] // 32)
    data = tl.load(Packed + (expert * Rows + row[:, None]) * (Cols // 2) + col[None, :] // 2)
    lookup_offset = (peak - exponent.to(tl.int32)) * 16
    low = tl.load(Lookup + lookup_offset + (data & 15).to(tl.int32))
    high = tl.load(Lookup + lookup_offset + (data >> 4).to(tl.int32))
    output = Out + (expert * Rows + row[:, None]) * Cols + col[None, :]
    tl.store(output, tl.where(low == 128, 0, low).to(tl.uint8))
    tl.store(output + 1, tl.where(high == 128, 0, high).to(tl.uint8))


@torch.no_grad()
def convert_mxfp4_to_block_fp8_rocm(packed, scales, *, block_size=64):
    """Return contiguous FNUZ weights and dequantization scales on the input GPU."""
    if packed.ndim != 3 or packed.dtype not in (torch.uint8, torch.int8):
        raise ValueError("Expected packed expert weights [expert, row, column / 2]")
    experts, rows, packed_columns = packed.shape
    columns = packed_columns * 2
    if (
        block_size not in (32, 64, 128)
        or rows % block_size
        or columns % block_size
        or min(experts, rows, columns) <= 0
        or scales.shape != (experts, rows, columns // 32)
        or scales.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or not packed.is_cuda
        or packed.device != scales.device
        or not packed.is_contiguous()
        or not scales.is_contiguous()
    ):
        raise ValueError("Expected block-aligned contiguous GPU weights and E8M0 scales")

    output = torch.empty((experts, rows, columns), dtype=torch.uint8, device=packed.device)
    output_scales = torch.empty((experts, rows // block_size, columns // block_size),
                                dtype=torch.float32, device=packed.device)
    _convert_blocks[output_scales.shape](
        packed.view(torch.uint8), scales.view(torch.uint8), _fn_lookup(packed.device),
        output, output_scales, rows, columns, block_size,
    )
    return output.view(torch.float8_e4m3fnuz), output_scales
