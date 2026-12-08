"""Fused deterministic Triton gated residual (residual + gate * value)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _gated_residual_fwd_kernel(
    res_ptr,
    val_ptr,
    gate_ptr,
    out_ptr,
    stride_rb,
    stride_rs,
    stride_rd,
    stride_vb,
    stride_vs,
    stride_vd,
    stride_gb,
    stride_gs,
    stride_gd,
    stride_ob,
    stride_os,
    stride_od,
    seq_len,
    dim,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % seq_len
    b = pid // seq_len
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    r = tl.load(res_ptr + b * stride_rb + s * stride_rs + cols * stride_rd, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(val_ptr + b * stride_vb + s * stride_vs + cols * stride_vd, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + b * stride_gb + s * stride_gs + cols * stride_gd, mask=mask, other=0.0).to(tl.float32)
    out = r + g * v
    tl.store(out_ptr + b * stride_ob + s * stride_os + cols * stride_od, out, mask=mask)


@triton.jit
def _gated_residual_bwd_kernel(
    val_ptr,
    gate_ptr,
    dout_ptr,
    dval_ptr,
    dgate_ptr,
    stride_vb,
    stride_vs,
    stride_vd,
    stride_gb,
    stride_gs,
    stride_gd,
    stride_ob,
    stride_os,
    stride_od,
    stride_dvb,
    stride_dvs,
    stride_dvd,
    stride_dgb,
    stride_dgs,
    stride_dgd,
    seq_len,
    dim,
    BROADCAST_SEQ: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    if BROADCAST_SEQ:
        g = tl.load(gate_ptr + b * stride_gb + cols * stride_gd, mask=mask, other=0.0).to(tl.float32)
        dg_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s in range(0, seq_len):
            v = tl.load(val_ptr + b * stride_vb + s * stride_vs + cols * stride_vd, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + b * stride_ob + s * stride_os + cols * stride_od, mask=mask, other=0.0).to(tl.float32)
            tl.store(dval_ptr + b * stride_dvb + s * stride_dvs + cols * stride_dvd, dy * g, mask=mask)
            dg_acc += dy * v
        tl.store(dgate_ptr + b * stride_dgb + cols * stride_dgd, dg_acc, mask=mask)
    else:
        s = tl.program_id(1)
        v = tl.load(val_ptr + b * stride_vb + s * stride_vs + cols * stride_vd, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + b * stride_gb + s * stride_gs + cols * stride_gd, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + b * stride_ob + s * stride_os + cols * stride_od, mask=mask, other=0.0).to(tl.float32)
        tl.store(dval_ptr + b * stride_dvb + s * stride_dvs + cols * stride_dvd, dy * g, mask=mask)
        tl.store(dgate_ptr + b * stride_dgb + s * stride_dgs + cols * stride_dgd, dy * v, mask=mask)


class _FusedGatedResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, value, gate):
        b, s, d = residual.shape
        out = torch.empty_like(residual)
        broadcast_seq = gate.shape[1] == 1 and s > 1
        stride_gs = 0 if broadcast_seq else gate.stride(1)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 2048 else 8
        with torch.cuda.device(residual.device):
            _gated_residual_fwd_kernel[(b * s,)](
                residual,
                value,
                gate,
                out,
                residual.stride(0),
                residual.stride(1),
                residual.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                gate.stride(0),
                stride_gs,
                gate.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                s,
                d,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        ctx.save_for_backward(value, gate)
        ctx.broadcast_seq = broadcast_seq
        ctx.block_d = block_d
        ctx.num_warps = num_warps
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused gated_residual does not support create_graph=True")
        value, gate = ctx.saved_tensors
        b, s, d = value.shape
        dout = grad_output.resolve_neg().contiguous()
        dval = torch.empty_like(value)
        dgate = torch.empty_like(gate)
        stride_gs = 0 if ctx.broadcast_seq else gate.stride(1)
        stride_dgs = 0 if ctx.broadcast_seq else dgate.stride(1)
        grid = (b,) if ctx.broadcast_seq else (b, s)
        with torch.cuda.device(value.device):
            _gated_residual_bwd_kernel[grid](
                value,
                gate,
                dout,
                dval,
                dgate,
                value.stride(0),
                value.stride(1),
                value.stride(2),
                gate.stride(0),
                stride_gs,
                gate.stride(2),
                dout.stride(0),
                dout.stride(1),
                dout.stride(2),
                dval.stride(0),
                dval.stride(1),
                dval.stride(2),
                dgate.stride(0),
                stride_dgs,
                dgate.stride(2),
                s,
                d,
                BROADCAST_SEQ=ctx.broadcast_seq,
                BLOCK_D=ctx.block_d,
                num_warps=ctx.num_warps,
            )
        return dout, dval, dgate


def _fallback_reason(residual: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> str | None:
    if not residual.is_cuda or not value.is_cuda or not gate.is_cuda:
        return "requires_cuda"
    if residual.ndim != 3 or value.shape != residual.shape or gate.ndim != 3:
        return "shape_mismatch"
    b, s, d = residual.shape
    if gate.shape not in {(b, 1, d), (b, s, d)} or d > 8192 or d == 0:
        return "gate_shape_unsupported"
    if residual.dtype != value.dtype or residual.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_dtype"
    if gate.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_gate_dtype"
    if residual.layout != torch.strided or value.layout != torch.strided or gate.layout != torch.strided:
        return "input_layout"
    if residual.is_neg() or value.is_neg() or gate.is_neg():
        return "input_layout"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return "graph_transform"
    if any(torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in (residual, value, gate)):
        return "forward_ad"
    return None


def fused_gated_residual(residual: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply residual + gate * value in a single deterministic Triton pass."""
    reason = _fallback_reason(residual, value, gate)
    if reason is not None:
        return residual + gate * value
    return _FusedGatedResidual.apply(residual, value, gate)
