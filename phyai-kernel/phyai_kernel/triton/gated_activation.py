"""Fused half-precision gated activations with the Torch rounding boundary."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gated_activation_kernel(
    x, out, count, hidden: tl.constexpr, ACT: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    first = (offset // hidden) * (2 * hidden) + offset % hidden
    gate = tl.load(x + first, mask=offset < count, other=0).to(tl.float32)
    value = tl.load(x + first + hidden, mask=offset < count, other=0).to(tl.float32)
    if ACT == "gelu":
        activated = (0.5 * gate) * (1.0 + libdevice.erf(gate * 0.7071067811865476))
    elif ACT == "gelu_tanh":
        argument = 0.7978845608028654 * (gate + 0.044715 * (gate * gate * gate))
        activated = (0.5 * gate) * (1.0 + libdevice.tanh(argument))
    else:
        activated = gate / (1.0 + libdevice.exp(-gate))
    # The reference rounds the activation before multiplying by the other half.
    result = activated.to(x.dtype.element_ty).to(tl.float32) * value
    tl.store(out + offset, result, mask=offset < count)


def gated_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    """Activate the first half of ``x`` and multiply by the second half."""
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Gated activation requires a BF16 or FP16 CUDA tensor")
    if x.ndim == 0 or x.shape[-1] % 2:
        raise ValueError("Gated activation requires an even last dimension")
    if activation not in ("gelu", "gelu_tanh", "silu"):
        raise ValueError(f"Unsupported gated activation: {activation}")
    hidden = x.shape[-1] // 2
    out = x.new_empty((*x.shape[:-1], hidden))
    if out.numel():
        block = 1024 if hidden >= 16384 else 256
        _gated_activation_kernel[(triton.cdiv(out.numel(), block),)](
            x.contiguous(),
            out,
            out.numel(),
            hidden,
            activation,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
