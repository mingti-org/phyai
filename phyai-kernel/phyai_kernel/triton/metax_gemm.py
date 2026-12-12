"""Short BF16 projections measured on the MetaX C550."""

from math import prod

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _short_input(
    x, weight, bias, out, m: tl.constexpr, n: tl.constexpr, has_bias: tl.constexpr
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 32)
    a = tl.load(x + rows[:, None] * 32 + k[None, :], rows[:, None] < m, other=0)
    b = tl.load(weight + cols[:, None] * 32 + k[None, :])
    result = tl.dot(a, tl.trans(b))
    if has_bias:
        result += tl.load(bias + cols).to(tl.float32)[None, :]
    tl.store(out + rows[:, None] * n + cols[None, :], result, rows[:, None] < m)


@triton.jit
def _short_output(x, weight, bias, out, has_bias: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 2 + tl.arange(0, 2)
    k = tl.arange(0, 1024)
    a = tl.load(x + row * 1024 + k).to(tl.float32)
    b = tl.load(weight + cols[:, None] * 1024 + k[None, :]).to(tl.float32)
    result = tl.sum(b * a[None, :], 1)
    if has_bias:
        result += tl.load(bias + cols).to(tl.float32)
    tl.store(out + row * 32 + cols, result)


def bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Select a C550 projection within the MetaX BF16 linear implementation."""
    n, k = weight.shape
    m = prod(x.shape[:-1])
    # ponytail: mcPyTorch was faster for other measured PI0.5 geometries.
    short_input = k == 32 and m in (10, 50, 100, 200) and n in (512, 1024, 2048)
    short_output = (m, n, k) == (50, 32, 1024)
    if (
        not (short_input or short_output)
        or x.shape[-1] != k
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or (bias is not None and (not bias.is_contiguous() or bias.dtype != x.dtype))
    ):
        return F.linear(x, weight, bias)
    out = x.new_empty((*x.shape[:-1], n))
    if short_input:
        _short_input[(triton.cdiv(m, 16), n // 32)](
            x,
            weight,
            bias,
            out,
            m,
            n,
            bias is not None,
            num_warps=2,
            num_stages=2,
        )
    else:
        _short_output[(m, n // 2)](
            x,
            weight,
            bias,
            out,
            bias is not None,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out
