"""Fused Triton split-half RoPE matching apply_provider_rotary FP32 arithmetic."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _rotary_split_half_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    stride_xb,
    stride_xh,
    stride_xs,
    stride_xd,
    stride_cb,
    stride_cs,
    stride_cd,
    stride_sb,
    stride_ss,
    stride_sd,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    num_heads,
    seq_len,
    half_dim,
    INVERSE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % seq_len
    tmp = pid // seq_len
    h = tmp % num_heads
    b = tmp // num_heads

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_dim

    x_base = x_ptr + b * stride_xb + h * stride_xh + s * stride_xs
    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_sb + s * stride_ss
    o_base = out_ptr + b * stride_ob + h * stride_oh + s * stride_os

    x0 = tl.load(x_base + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + (offs + half_dim) * stride_xd, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(c_base + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(s_base + offs * stride_sd, mask=mask, other=0.0).to(tl.float32)

    if INVERSE:
        o0 = x0 * cos + x1 * sin
        o1 = x1 * cos - x0 * sin
    else:
        o0 = x0 * cos - x1 * sin
        o1 = x1 * cos + x0 * sin

    tl.store(o_base + offs * stride_od, o0, mask=mask)
    tl.store(o_base + (offs + half_dim) * stride_od, o1, mask=mask)


def _launch_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    b, h, s, d = x.shape
    half_dim = d // 2
    out = torch.empty_like(x)
    block_half = triton.next_power_of_2(half_dim)
    num_warps = 2 if block_half <= 64 else (4 if block_half <= 256 else 8)
    grid = (b * h * s,)
    with torch.cuda.device(x.device):
        _rotary_split_half_kernel[grid](
            x,
            cos,
            sin,
            out,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            cos.stride(0),
            cos.stride(1),
            cos.stride(2),
            sin.stride(0),
            sin.stride(1),
            sin.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            h,
            s,
            half_dim,
            INVERSE=inverse,
            BLOCK_HALF=block_half,
            num_warps=num_warps,
        )
    return out


class _FusedSplitHalfRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch_rotary(x, cos, sin, inverse=False)

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused rotary does not support create_graph=True")
        cos, sin = ctx.saved_tensors
        grad_x = _launch_rotary(grad_output.resolve_neg(), cos, sin, inverse=True)
        return grad_x, None, None


def _fallback_reason(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or not cos.is_cuda or not sin.is_cuda:
        return "requires_cuda"
    if hidden_states.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return "shape_mismatch"
    b, _h, s, d = hidden_states.shape
    if d <= 0 or d % 2 != 0 or d > 2048:
        return "head_dim_unsupported"
    if cos.shape != (b, s, d // 2) or sin.shape != (b, s, d // 2):
        return "freq_shape_mismatch"
    if hidden_states.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_dtype"
    if hidden_states.layout != torch.strided or cos.layout != torch.strided or sin.layout != torch.strided:
        return "input_layout"
    if hidden_states.is_neg() or cos.is_neg() or sin.is_neg():
        return "input_layout"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return "graph_transform"
    if torch.autograd.forward_ad.unpack_dual(hidden_states).tangent is not None:
        return "forward_ad"
    return None


def apply_fused_provider_rotary(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Apply split-half FP32 rotary embedding in one Triton pass (no chunk/cat)."""
    from enactive.modeling.ops.arithmetic import apply_provider_rotary

    reason = _fallback_reason(hidden_states, cos, sin)
    if reason is not None:
        return apply_provider_rotary(hidden_states, cos, sin, position_ids)
    return _FusedSplitHalfRotary.apply(hidden_states, cos, sin)
