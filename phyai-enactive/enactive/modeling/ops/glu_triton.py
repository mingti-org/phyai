"""Fused Triton GLU (activation(gate) * up) for Torch GELU and Flax tanh GELU."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TANH_COEFF = 0.044715


@triton.jit
def _bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _flax_glu_kernel(
    gate_ptr,
    up_ptr,
    grad_ptr,
    out_ptr,
    up_grad_ptr,
    values_ptr,
    gates_ptr,
    slopes_ptr,
    squares_ptr,
    size,
    AMP: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < size
    state = tl.load(gate_ptr + offsets, mask=live, other=0)
    index = state.to(tl.uint16, bitcast=True).to(tl.int32)
    state_fp = state.to(tl.float32)
    up_fp = tl.load(up_ptr + offsets, mask=live, other=0).to(tl.float32)
    activated = tl.load(values_ptr + index).to(tl.float32)
    if BACKWARD:
        delta = tl.load(grad_ptr + offsets, mask=live, other=0).to(tl.float32)
        delta_act = delta * up_fp
        if not AMP:
            delta_act = _bf16(delta_act)
        direct = _bf16(delta_act * tl.load(gates_ptr + index).to(tl.float32))
        slope = tl.load(slopes_ptr + index).to(tl.float32)
        square = tl.load(squares_ptr + index).to(tl.float32)
        if AMP:
            tanh_grad = (delta_act * state_fp) * 0.5
            linear = (tanh_grad * slope) * 0.796875
            cubic = _bf16((linear * 0.044715) * square)
        else:
            tanh_grad = _bf16(0.5 * _bf16(delta_act * state_fp))
            linear = _bf16(_bf16(tanh_grad * slope) * 0.796875)
            cubic = _bf16(_bf16(linear * 0.044715) * square)
        result = _bf16(direct + _bf16(linear)) + cubic
        tl.store(up_grad_ptr + offsets, delta * activated, mask=live)
    else:
        result = activated * up_fp
    tl.store(out_ptr + offsets, result, mask=live)


@triton.jit
def _torch_gelu_glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    size,
    TANH_APPROX: tl.constexpr,
    CAST_ACT_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < size
    g = tl.load(gate_ptr + offsets, mask=live, other=0).to(tl.float32)
    u = tl.load(up_ptr + offsets, mask=live, other=0).to(tl.float32)
    if TANH_APPROX:
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        # tanh(x) via exp for exactness across Triton versions
        t = tl.extra.cuda.libdevice.tanh(inner)
        act = 0.5 * g * (1.0 + t)
    else:
        act = 0.5 * g * (1.0 + tl.extra.cuda.libdevice.erf(g * 0.7071067811865476))
    if CAST_ACT_BF16:
        act = _bf16(act)
    tl.store(out_ptr + offsets, act * u, mask=live)


@triton.jit
def _torch_gelu_glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    grad_ptr,
    d_gate_ptr,
    d_up_ptr,
    size,
    TANH_APPROX: tl.constexpr,
    CAST_ACT_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < size
    g = tl.load(gate_ptr + offsets, mask=live, other=0).to(tl.float32)
    u = tl.load(up_ptr + offsets, mask=live, other=0).to(tl.float32)
    dy = tl.load(grad_ptr + offsets, mask=live, other=0).to(tl.float32)
    if TANH_APPROX:
        g2 = g * g
        inner = 0.7978845608028654 * (g + 0.044715 * g2 * g)
        t = tl.extra.cuda.libdevice.tanh(inner)
        cdf = 0.5 * (1.0 + t)
        act = g * cdf
        sech2 = 1.0 - t * t
        d_inner = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * g2)
        d_act = cdf + 0.5 * g * sech2 * d_inner
    else:
        cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(g * 0.7071067811865476))
        act = g * cdf
        pdf = 0.3989422804014327 * tl.exp(-0.5 * g * g)
        d_act = cdf + g * pdf
    if CAST_ACT_BF16:
        act = _bf16(act)
        dy_act = _bf16(dy * u)
    else:
        dy_act = dy * u
    tl.store(d_up_ptr + offsets, dy * act, mask=live)
    tl.store(d_gate_ptr + offsets, dy_act * d_act, mask=live)


class _FlaxLookupGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, amp, dispatch):
        from enactive.modeling.ops import flax_lookup_kernel

        ctx.amp = amp
        ctx.dispatch = dispatch
        ctx.save_for_backward(gate, up)
        constants = flax_lookup_kernel._tables(gate.device, amp)
        output = torch.empty_like(gate, dtype=constants[0].dtype)
        with torch.cuda.device(gate.device):
            _flax_glu_kernel[(triton.cdiv(gate.numel(), 512),)](
                gate,
                up,
                gate,
                output,
                up,
                *constants,
                gate.numel(),
                amp,
                False,
                512,
                enable_fp_fusion=False,
            )
        return output

    @staticmethod
    def backward(ctx, incoming):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused GLU does not support create_graph=True")
        from enactive.modeling.ops import flax_lookup_kernel

        gate, up = ctx.saved_tensors
        grad = incoming.resolve_neg().contiguous()
        d_gate = torch.empty_like(gate)
        d_up = torch.empty_like(up)
        constants = flax_lookup_kernel._tables(gate.device, ctx.amp)
        with torch.cuda.device(gate.device):
            _flax_glu_kernel[(triton.cdiv(gate.numel(), 512),)](
                gate,
                up,
                grad,
                d_gate,
                d_up,
                *constants,
                gate.numel(),
                ctx.amp,
                True,
                512,
                enable_fp_fusion=False,
            )
        ctx.dispatch["backward"] = "triton_flax_lookup_glu"
        return d_gate, d_up, None, None


class _TorchGELUGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, tanh_approx, cast_act_bf16, dispatch):
        ctx.tanh_approx = tanh_approx
        ctx.cast_act_bf16 = cast_act_bf16
        ctx.dispatch = dispatch
        ctx.save_for_backward(gate, up)
        output = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _torch_gelu_glu_fwd_kernel[(triton.cdiv(gate.numel(), 1024),)](
                gate,
                up,
                output,
                gate.numel(),
                tanh_approx,
                cast_act_bf16,
                1024,
            )
        return output

    @staticmethod
    def backward(ctx, incoming):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused GLU does not support create_graph=True")
        gate, up = ctx.saved_tensors
        grad = incoming.resolve_neg().contiguous()
        d_gate = torch.empty_like(gate)
        d_up = torch.empty_like(up)
        with torch.cuda.device(gate.device):
            _torch_gelu_glu_bwd_kernel[(triton.cdiv(gate.numel(), 1024),)](
                gate,
                up,
                grad,
                d_gate,
                d_up,
                gate.numel(),
                ctx.tanh_approx,
                ctx.cast_act_bf16,
                1024,
            )
        ctx.dispatch["backward"] = "triton_torch_gelu_glu"
        return d_gate, d_up, None, None, None
