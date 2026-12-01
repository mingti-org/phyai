"""FP32 QKV preparation for the LingBot V2 Action expert."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_ROW_STRIDE = (2**31 - 1) // 50  # Keep all 50 rows within signed 32-bit offsets.


@triton.jit
def _promote_qkv_rope(
    packed,
    cos,
    sin,
    q,
    k,
    v,
    ROW_STRIDE: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    block = tl.program_id(1)
    offset = block * BLOCK + tl.arange(0, BLOCK)
    row = packed + token * ROW_STRIDE
    value = tl.load(row + offset).to(tl.float32)
    if block < 40 * 128 // BLOCK:
        channel = offset % 128
        partner = tl.load(row + (offset ^ 64)).to(tl.float32)
        rotated = tl.where(channel < 64, -partner, partner)
        c = tl.load(cos + token * COS_STRIDE + channel)
        s = tl.load(sin + token * SIN_STRIDE + channel)
        result = value * c + rotated * s
        if block < 32 * 128 // BLOCK:
            tl.store(q + token * (32 * 128) + offset, result)
        else:
            tl.store(k + token * (8 * 128) + offset - 32 * 128, result)
    else:
        tl.store(v + token * (8 * 128) + offset - 40 * 128, value)


def try_fused_action_qkv_rope(
    packed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Promote a single 50-token Action chunk and apply full-width NeoX RoPE."""
    if (
        packed.shape != (1, 50, 48 * 128)
        or packed.dtype != torch.bfloat16
        or packed.layout != torch.strided
        or not packed.is_cuda
        or packed.stride(2) != 1
        or not 48 * 128 <= packed.stride(1) <= _MAX_ROW_STRIDE
        or any(
            t.shape != (1, 50, 128)
            or t.dtype != torch.float32
            or t.layout != torch.strided
            or t.device != packed.device
            or t.stride(2) != 1
            or not 128 <= t.stride(1) <= _MAX_ROW_STRIDE
            for t in (cos, sin)
        )
    ):
        return None

    q = torch.empty((50, 32, 128), dtype=torch.float32, device=packed.device)
    k = torch.empty((50, 8, 128), dtype=torch.float32, device=packed.device)
    v = torch.empty_like(k)
    # The reference rounds each FP32 product before adding.
    _promote_qkv_rope[(50, 12)](
        packed,
        cos,
        sin,
        q,
        k,
        v,
        packed.stride(1),
        cos.stride(1),
        sin.stride(1),
        512,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, k, v
