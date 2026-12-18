"""Iluvatar RMSNorm, LayerNorm, AdaRMSNorm, and fused norm variants.

All entry points dispatch to native 64-lane ivcore CUDA kernels compiled via
``phyai_kernel.iluvatar._library``.
"""

from __future__ import annotations

import ctypes

import torch

from phyai_kernel.iluvatar._library import load as _load

_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


def _match_dtype(tensor: torch.Tensor, dtype: torch.dtype, name: str) -> torch.Tensor:
    if tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    if tensor.dtype not in _DTYPE:
        raise TypeError(f"{name} must be fp16, bf16, or fp32, got {tensor.dtype}")
    return tensor.contiguous()


def _launch_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    cast_before_affine: bool = False,
    gemma: bool = False,
) -> torch.Tensor:
    original = x.shape
    flat = x.contiguous().view(-1, original[-1])
    if weight.shape[-1] != flat.shape[-1]:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {flat.shape[-1]}")
    dtype = _DTYPE.get(flat.dtype)
    if dtype is None:
        raise TypeError(f"rmsnorm supports fp16, bf16, and fp32, got {flat.dtype}")
    weight = _match_dtype(weight, flat.dtype, "weight")
    out = torch.empty_like(flat)
    rows, hidden = flat.shape
    if rows == 0 or hidden == 0:
        return out.view(original)
    lib = _load()
    if cast_before_affine:
        fn = lib.phyai_iluvatar_rmsnorm_cast_affine
    elif gemma:
        fn = lib.phyai_iluvatar_gemma_rmsnorm
    else:
        fn = lib.phyai_iluvatar_rmsnorm
    status = fn(
        flat.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        rows,
        hidden,
        flat.stride(0),
        float(eps),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar rmsnorm failed with status {status}")
    return out.view(original)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _launch_rmsnorm(x, weight, eps, cast_before_affine=False)


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma RMSNorm, ``x * rsqrt(ms) * (1 + weight)`` fused in FP32."""
    return _launch_rmsnorm(x, weight, eps, cast_before_affine=False, gemma=True)


def rmsnorm_cast_affine(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """HF-style RMSNorm: round normalized activation to ``x.dtype`` before ``* weight``."""
    return _launch_rmsnorm(x, weight, eps, cast_before_affine=True)


def _launch_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    gemma: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape != residual.shape:
        raise ValueError(
            f"x shape {tuple(x.shape)} != residual shape {tuple(residual.shape)}"
        )
    if x.dtype != residual.dtype:
        raise TypeError(
            f"fused_add_rmsnorm requires matching x and residual dtypes, "
            f"got {x.dtype} and {residual.dtype}"
        )
    dtype = _DTYPE.get(x.dtype)
    if dtype is None:
        raise TypeError(
            f"fused_add_rmsnorm supports fp16, bf16, and fp32, got {x.dtype}"
        )
    hidden = x.shape[-1]
    if weight.shape[-1] != hidden:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {hidden}")
    weight = _match_dtype(weight, x.dtype, "weight")
    rows = x.numel() // hidden if hidden > 0 else 0
    if rows == 0 or hidden == 0:
        return x, residual

    # In-place fast path when x and residual are contiguous and do not alias.
    if (
        x.is_contiguous()
        and residual.is_contiguous()
        and x.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr()
    ):
        status = _load().phyai_iluvatar_fused_add_rmsnorm(
            x.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            rows,
            hidden,
            hidden,
            hidden,
            float(eps),
            int(gemma),
            dtype,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status != 0:
            raise RuntimeError(
                f"iluvatar fused_add_rmsnorm failed with status {status}"
            )
        return x, residual

    # Fallback for strided views or aliased buffers: compute on contiguous copies
    # and write back in place so the OpSpec in-place contract still holds.
    x_buf = x.contiguous().clone()
    r_buf = residual.contiguous().clone()
    status = _load().phyai_iluvatar_fused_add_rmsnorm(
        x_buf.data_ptr(),
        r_buf.data_ptr(),
        weight.data_ptr(),
        rows,
        hidden,
        hidden,
        hidden,
        float(eps),
        int(gemma),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar fused_add_rmsnorm failed with status {status}")
    residual.copy_(r_buf)
    x.copy_(x_buf)
    return x, residual


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place ``residual += x; x = rmsnorm(residual, weight, eps)``."""
    return _launch_fused_add_rmsnorm(x, residual, weight, eps, gemma=False)


def gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place Gemma ``residual += x; x = gemma_rmsnorm(residual, weight, eps)``."""
    return _launch_fused_add_rmsnorm(x, residual, weight, eps, gemma=True)


def rmsnorm_silu_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute ``RMSNorm(x, weight, eps) * SiLU(gate)`` with Qwen3.5/MiniCPM rounding."""
    if x.shape != gate.shape:
        raise ValueError(f"x shape {tuple(x.shape)} != gate shape {tuple(gate.shape)}")
    if x.dtype != gate.dtype:
        raise TypeError(
            f"rmsnorm_silu_mul requires matching x and gate dtypes, "
            f"got {x.dtype} and {gate.dtype}"
        )
    dtype = _DTYPE.get(x.dtype)
    if dtype is None:
        raise TypeError(
            f"rmsnorm_silu_mul supports fp16, bf16, and fp32, got {x.dtype}"
        )
    original = x.shape
    hidden = original[-1]
    if weight.shape[-1] != hidden:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {hidden}")
    flat_x = x.contiguous().view(-1, hidden)
    flat_g = gate.contiguous().view(-1, hidden)
    weight = _match_dtype(weight, flat_x.dtype, "weight")
    out = torch.empty_like(flat_x)
    rows = flat_x.shape[0]
    if rows == 0 or hidden == 0:
        return out.view(original)
    status = _load().phyai_iluvatar_rmsnorm_silu_mul(
        flat_x.data_ptr(),
        flat_g.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        rows,
        hidden,
        flat_x.stride(0),
        flat_g.stride(0),
        float(eps),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar rmsnorm_silu_mul failed with status {status}")
    return out.view(original)


def layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """``(x - mean) * rsqrt(var + eps) * weight + bias``, reduced in fp32."""

    original = x.shape
    flat = x.contiguous().view(-1, original[-1])
    dtype = _DTYPE.get(flat.dtype)
    if dtype is None:
        raise TypeError(f"layernorm supports fp16, bf16, and fp32, got {flat.dtype}")
    if weight.shape[-1] != flat.shape[-1]:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {flat.shape[-1]}")
    weight = _match_dtype(weight, flat.dtype, "weight")
    bias_ptr = ctypes.c_void_p()
    if bias is not None:
        if bias.shape[-1] != flat.shape[-1]:
            raise ValueError(f"bias length {bias.shape[-1]} != hidden {flat.shape[-1]}")
        bias = _match_dtype(bias, flat.dtype, "bias")
        bias_ptr = ctypes.c_void_p(bias.data_ptr())
    out = torch.empty_like(flat)
    rows, hidden = flat.shape
    if rows == 0 or hidden == 0:
        return out.view(original)
    status = _load().phyai_iluvatar_layernorm(
        flat.data_ptr(),
        weight.data_ptr(),
        bias_ptr,
        out.data_ptr(),
        rows,
        hidden,
        flat.stride(0),
        float(eps),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar layernorm failed with status {status}")
    return out.view(original)


def _resolve_broadcast_group_size(
    rows: int,
    x_lead: tuple[int, ...],
    param_lead: tuple[int, ...],
    name: str,
) -> int:
    """Validate that ``param`` broadcasts over contiguous row groups of ``x``."""
    param_rows = 1
    for dim in param_lead:
        param_rows *= dim
    if param_rows == 0 or rows % param_rows != 0:
        raise ValueError(
            f"x rows {rows} must be a non-zero multiple of {name} rows {param_rows}"
        )
    if len(x_lead) >= 2 and len(param_lead) >= 2:
        if len(param_lead) > len(x_lead):
            if any(d != 1 for d in param_lead[: len(param_lead) - len(x_lead)]):
                raise ValueError(
                    f"{name} leading shape {param_lead} cannot broadcast across {x_lead}"
                )
            aligned = param_lead[len(param_lead) - len(x_lead) :]
        else:
            aligned = (1,) * (len(x_lead) - len(param_lead)) + param_lead
        saw_broadcast = False
        for x_dim, p_dim in zip(x_lead, aligned):
            if p_dim == x_dim:
                if saw_broadcast and p_dim > 1:
                    raise ValueError(
                        f"{name} leading shape {param_lead} is not a contiguous prefix "
                        f"broadcast of {x_lead}"
                    )
            elif p_dim == 1:
                if x_dim > 1:
                    saw_broadcast = True
            else:
                raise ValueError(
                    f"{name} leading shape {param_lead} cannot broadcast across {x_lead}"
                )
    return rows // param_rows


def adarmsnorm(
    x: torch.Tensor, modulation: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adaptive RMSNorm. ``modulation`` is ``(scale, shift, gate)`` along the last dim.

    A modulation with fewer leading rows is broadcast across consecutive rows of
    ``x``. The gate is stored once per modulation row.
    """

    hidden = x.shape[-1]
    if modulation.shape[-1] != hidden * 3:
        raise ValueError(
            f"modulation length {modulation.shape[-1]} != 3 * hidden {hidden}"
        )
    flat = x.contiguous().view(-1, hidden)
    dtype = _DTYPE.get(flat.dtype)
    if dtype is None:
        raise TypeError(f"adarmsnorm supports fp16, bf16, and fp32, got {flat.dtype}")
    mod = _match_dtype(modulation, flat.dtype, "modulation").view(-1, hidden * 3)
    rows = flat.shape[0]
    mod_rows = mod.shape[0]
    out = torch.empty_like(flat)
    gate = torch.empty(mod_rows, hidden, dtype=flat.dtype, device=flat.device)
    if rows == 0 or hidden == 0:
        gate.copy_(mod[:, 2 * hidden :])
        return out.view(x.shape), gate.view(modulation.shape[:-1] + (hidden,))
    group_size = _resolve_broadcast_group_size(
        rows, tuple(x.shape[:-1]), tuple(modulation.shape[:-1]), "modulation"
    )
    status = _load().phyai_iluvatar_adarmsnorm(
        flat.data_ptr(),
        mod.data_ptr(),
        out.data_ptr(),
        gate.data_ptr(),
        rows,
        hidden,
        flat.stride(0),
        mod.stride(0),
        group_size,
        float(eps),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar adarmsnorm failed with status {status}")
    return out.view(x.shape), gate.view(modulation.shape[:-1] + (hidden,))


def adarmsnorm_gated_residual(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``h = residual + branch * gate`` followed by Adaptive RMSNorm.

    Returns ``(normed, updated_residual, next_gate)``. Both ``gate`` and
    ``modulation`` may have fewer leading rows than ``residual`` as long as
    their leading shapes form a contiguous prefix broadcast of ``residual``.
    """
    if residual.shape != branch.shape:
        raise ValueError(
            f"residual shape {tuple(residual.shape)} != branch shape {tuple(branch.shape)}"
        )
    hidden = residual.shape[-1]
    if gate.shape[-1] != hidden:
        raise ValueError(f"gate length {gate.shape[-1]} != hidden {hidden}")
    if modulation.shape[-1] != hidden * 3:
        raise ValueError(
            f"modulation length {modulation.shape[-1]} != 3 * hidden {hidden}"
        )
    flat_r = residual.contiguous().view(-1, hidden)
    dtype = _DTYPE.get(flat_r.dtype)
    if dtype is None:
        raise TypeError(
            f"adarmsnorm_gated_residual supports fp16, bf16, and fp32, got {flat_r.dtype}"
        )
    flat_b = _match_dtype(branch, flat_r.dtype, "branch").view(-1, hidden)
    flat_g = _match_dtype(gate, flat_r.dtype, "gate").view(-1, hidden)
    mod = _match_dtype(modulation, flat_r.dtype, "modulation").view(-1, hidden * 3)
    rows = flat_r.shape[0]
    mod_rows = mod.shape[0]
    out = torch.empty_like(flat_r)
    res_out = torch.empty_like(flat_r)
    next_gate = torch.empty(mod_rows, hidden, dtype=flat_r.dtype, device=flat_r.device)
    if rows == 0 or hidden == 0:
        next_gate.copy_(mod[:, 2 * hidden :])
        return (
            out.view(residual.shape),
            res_out.view(residual.shape),
            next_gate.view(modulation.shape[:-1] + (hidden,)),
        )
    res_lead = tuple(residual.shape[:-1])
    gate_group_size = _resolve_broadcast_group_size(
        rows, res_lead, tuple(gate.shape[:-1]), "gate"
    )
    mod_group_size = _resolve_broadcast_group_size(
        rows, res_lead, tuple(modulation.shape[:-1]), "modulation"
    )
    status = _load().phyai_iluvatar_adarmsnorm_gated_residual(
        flat_r.data_ptr(),
        flat_b.data_ptr(),
        flat_g.data_ptr(),
        mod.data_ptr(),
        out.data_ptr(),
        res_out.data_ptr(),
        next_gate.data_ptr(),
        rows,
        hidden,
        flat_r.stride(0),
        flat_b.stride(0),
        flat_g.stride(0),
        mod.stride(0),
        gate_group_size,
        mod_group_size,
        float(eps),
        dtype,
        torch.cuda.current_stream(residual.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(
            f"iluvatar adarmsnorm_gated_residual failed with status {status}"
        )
    return (
        out.view(residual.shape),
        res_out.view(residual.shape),
        next_gate.view(modulation.shape[:-1] + (hidden,)),
    )


__all__ = [
    "adarmsnorm",
    "adarmsnorm_gated_residual",
    "fused_add_rmsnorm",
    "gemma_fused_add_rmsnorm",
    "gemma_rmsnorm",
    "layernorm",
    "rmsnorm",
    "rmsnorm_cast_affine",
    "rmsnorm_silu_mul",
]
