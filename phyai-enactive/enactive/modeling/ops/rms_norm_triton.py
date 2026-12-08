"""Fused deterministic Triton GemmaRMSNorm ((x_f32 * rsqrt(mean(x_f32^2) + eps)) * (1 + w_f32))."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gemma_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd) * (1.0 + w)
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _gemma_rms_norm_bwd_dx_partial_dw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    n_rows,
    n_cols,
    rows_per_prog,
    BLOCK_SIZE: tl.constexpr,
):
    prog_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_w = 1.0 + w
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row_start = prog_id * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    inv_n = 1.0 / n_cols

    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm = x * rstd
        dw_acc += dy * x_norm
        dy_scaled = dy * scale_w
        c = tl.sum(dy_scaled * x_norm, axis=0) * inv_n
        dx = (dy_scaled - x_norm * c) * rstd
        tl.store(dx_ptr + row * stride_dx_row + cols, dx, mask=mask)

    tl.store(partial_dw_ptr + prog_id * n_cols + cols, dw_acc, mask=mask)


@triton.jit
def _add_gemma_rms_norm_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    upd_ptr,
    y_ptr,
    rstd_ptr,
    stride_res_row,
    stride_delta_row,
    stride_upd_row,
    stride_y_row,
    n_cols,
    eps,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    r = tl.load(res_ptr + row * stride_res_row + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + row * stride_delta_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = r + d
    if IS_BF16:
        u = u.to(tl.bfloat16).to(tl.float32)
    elif IS_FP16:
        u = u.to(tl.float16).to(tl.float32)
    tl.store(upd_ptr + row * stride_upd_row + cols, u, mask=mask)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(u * u, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (u * rstd) * (1.0 + w)
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _add_gemma_rms_norm_bwd_kernel(
    u_ptr,
    w_ptr,
    dupd_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_u_row,
    stride_dupd_row,
    stride_dy_row,
    stride_dx_row,
    n_rows,
    n_cols,
    rows_per_prog,
    HAS_DUPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    prog_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_w = 1.0 + w
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row_start = prog_id * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    inv_n = 1.0 / n_cols

    for row in range(row_start, row_end):
        u = tl.load(u_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm = u * rstd
        dw_acc += dy * x_norm
        dy_scaled = dy * scale_w
        c = tl.sum(dy_scaled * x_norm, axis=0) * inv_n
        dx = (dy_scaled - x_norm * c) * rstd
        if HAS_DUPD:
            dupd = tl.load(dupd_ptr + row * stride_dupd_row + cols, mask=mask, other=0.0).to(tl.float32)
            dx = dx + dupd
        tl.store(dx_ptr + row * stride_dx_row + cols, dx, mask=mask)

    tl.store(partial_dw_ptr + prog_id * n_cols + cols, dw_acc, mask=mask)


class _FusedAddGemmaRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, delta, weight, eps, dispatch):
        orig_shape = residual.shape
        n_cols = orig_shape[-1]
        res_2d = residual.reshape(-1, n_cols)
        delta_2d = delta.reshape(-1, n_cols)
        n_rows = res_2d.shape[0]
        upd_2d = torch.empty_like(res_2d)
        y_2d = torch.empty_like(res_2d)
        rstd = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(n_cols)
        num_warps = 4 if block_size <= 2048 else (8 if block_size <= 8192 else 16)
        with torch.cuda.device(residual.device):
            _add_gemma_rms_norm_fwd_kernel[(n_rows,)](
                res_2d,
                delta_2d,
                weight,
                upd_2d,
                y_2d,
                rstd,
                res_2d.stride(0),
                delta_2d.stride(0),
                upd_2d.stride(0),
                y_2d.stride(0),
                n_cols,
                eps,
                IS_BF16=residual.dtype == torch.bfloat16,
                IS_FP16=residual.dtype == torch.float16,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        ctx.save_for_backward(upd_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        ctx.dispatch = dispatch
        return upd_2d.reshape(orig_shape), y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_updated, grad_normed):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused AddGemmaRMSNorm does not support create_graph=True")
        upd_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = upd_2d.shape
        has_dupd = grad_updated is not None
        dupd_2d = grad_updated.resolve_neg().contiguous().reshape(n_rows, n_cols) if has_dupd else upd_2d
        if grad_normed is None:
            if not has_dupd:
                return None, None, None, None, None
            dx = dupd_2d.reshape(ctx.orig_shape)
            return dx, dx, torch.zeros_like(weight), None, None
        dy_2d = grad_normed.resolve_neg().contiguous().reshape(n_rows, n_cols)
        dx_2d = torch.empty_like(upd_2d)
        num_groups = min(n_rows, 256)
        rows_per_prog = triton.cdiv(n_rows, num_groups)
        num_progs = triton.cdiv(n_rows, rows_per_prog)
        partial_dw = torch.empty((num_progs, n_cols), device=upd_2d.device, dtype=torch.float32)
        with torch.cuda.device(upd_2d.device):
            _add_gemma_rms_norm_bwd_kernel[(num_progs,)](
                upd_2d,
                weight,
                dupd_2d,
                dy_2d,
                rstd,
                dx_2d,
                partial_dw,
                upd_2d.stride(0),
                dupd_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                n_rows,
                n_cols,
                rows_per_prog,
                HAS_DUPD=has_dupd,
                BLOCK_SIZE=ctx.block_size,
                num_warps=ctx.num_warps,
            )
        dw = partial_dw.sum(dim=0).to(dtype=weight.dtype)
        dx = dx_2d.reshape(ctx.orig_shape)
        ctx.dispatch["backward"] = "triton_add_rms_fused"
        return dx, dx, dw, None, None


class _FusedGemmaRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, dispatch):
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.reshape(-1, n_cols)
        n_rows = x_2d.shape[0]
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(n_cols)
        num_warps = 4 if block_size <= 2048 else (8 if block_size <= 8192 else 16)
        with torch.cuda.device(x.device):
            _gemma_rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                weight,
                y_2d,
                rstd,
                x_2d.stride(0),
                y_2d.stride(0),
                n_cols,
                eps,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        ctx.dispatch = dispatch
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_fused GemmaRMSNorm does not support create_graph=True")
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dy_2d = grad_output.resolve_neg().contiguous().reshape(n_rows, n_cols)
        dx_2d = torch.empty_like(x_2d)
        # Fixed group count gives 100% deterministic dw reduction without atomics.
        num_groups = min(n_rows, 256)
        rows_per_prog = triton.cdiv(n_rows, num_groups)
        num_progs = triton.cdiv(n_rows, rows_per_prog)
        partial_dw = torch.empty((num_progs, n_cols), device=x_2d.device, dtype=torch.float32)
        with torch.cuda.device(x_2d.device):
            _gemma_rms_norm_bwd_dx_partial_dw_kernel[(num_progs,)](
                x_2d,
                weight,
                dy_2d,
                rstd,
                dx_2d,
                partial_dw,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                n_rows,
                n_cols,
                rows_per_prog,
                BLOCK_SIZE=ctx.block_size,
                num_warps=ctx.num_warps,
            )
        dw = partial_dw.sum(dim=0).to(dtype=weight.dtype)
        ctx.dispatch["backward"] = "triton_fused"
        return dx_2d.reshape(ctx.orig_shape), dw, None, None
