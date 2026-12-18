"""Iluvatar RMSNorm, LayerNorm, AdaRMSNorm, and fused norm variants.

All same-dtype entry points dispatch to native 64-lane ivcore CUDA kernels
compiled via ``phyai_kernel.iluvatar._library``. Mixed-dtype parameters (such
as FP32 affine weights with BF16/FP16 activations) and non-prefix broadcast
layouts fall back to FP32-accumulated PyTorch math so high-precision weights
or modulations are never narrowed before arithmetic.
"""

from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F

from phyai_kernel.iluvatar._library import launch_on_device, load as _load
from phyai_kernel.iluvatar.activation import _strided_view_overlaps_interval

_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


def _check_supported_dtype(tensor: torch.Tensor, name: str) -> int:
    code = _DTYPE.get(tensor.dtype)
    if code is None:
        raise TypeError(f"{name} must be fp16, bf16, or fp32, got {tensor.dtype}")
    return code


def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
    base = tensor.data_ptr()
    if tensor.numel() == 0:
        return base, base
    elem = tensor.element_size()
    max_off = sum(
        (s - 1) * st for s, st in zip(tensor.shape, tensor.stride()) if s > 1 and st > 0
    )
    min_off = sum(
        (s - 1) * st for s, st in zip(tensor.shape, tensor.stride()) if s > 1 and st < 0
    )
    return base + min_off * elem, base + (max_off + 1) * elem


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False
    a0, a1 = _storage_span(a)
    b0, b1 = _storage_span(b)
    return not (a1 <= b0 or b1 <= a0)


def _has_internal_overlap(t: torch.Tensor) -> bool:
    """Return True if multiple logical elements of ``t`` map to the same storage address."""
    if t.numel() <= 1:
        return False
    active: list[tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        if sz <= 1:
            continue
        if st == 0:
            return True
        active.append((abs(st), sz))
    active.sort()
    span = 0
    for i, (st, sz) in enumerate(active):
        if st <= span:
            # Overlapping spans may interleave without sharing elements. A
            # collision requires a positive step on this axis to cancel the
            # signed offset difference of two lower-stride indices.
            sizes = [2 * n - 1 for _, n in active[:i]] + [sz - 1]
            strides = [s for s, _ in active[:i]] + [st]
            target = span - st  # Shift each difference range to start at zero.
            if _strided_view_overlaps_interval(sizes, strides, 1, target, target + 1):
                return True
        span += (sz - 1) * st
    return False


def _launch_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    cast_before_affine: bool = False,
    gemma: bool = False,
) -> torch.Tensor:
    original = x.shape
    hidden = original[-1]
    if weight.shape[-1] != hidden:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {hidden}")
    dtype = _check_supported_dtype(x, "x")
    _check_supported_dtype(weight, "weight")
    if x.numel() == 0:
        return torch.empty_like(x)
    if weight.dtype != x.dtype:
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        if cast_before_affine:
            return (normalized.to(x.dtype).float() * weight.float()).to(x.dtype)
        mult = 1.0 + weight.float() if gemma else weight.float()
        return (normalized * mult).to(x.dtype)
    flat = x.contiguous().view(-1, hidden)
    weight = weight.contiguous()
    out = torch.empty_like(flat)
    rows = flat.shape[0]
    lib = _load()
    if cast_before_affine:
        fn = lib.phyai_iluvatar_rmsnorm_cast_affine
    elif gemma:
        fn = lib.phyai_iluvatar_gemma_rmsnorm
    else:
        fn = lib.phyai_iluvatar_rmsnorm
    status = launch_on_device(
        x.device,
        fn,
        flat.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        rows,
        hidden,
        flat.stride(0),
        float(eps),
        dtype,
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
    dtype = _check_supported_dtype(x, "x")
    _check_supported_dtype(weight, "weight")
    hidden = x.shape[-1]
    if weight.shape[-1] != hidden:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {hidden}")
    if x.numel() == 0:
        return x, residual
    if _has_internal_overlap(residual):
        raise ValueError("residual must not have internal overlap")

    overlaps = _tensors_overlap(x, residual)
    x_writable_inplace = not overlaps and not _has_internal_overlap(x)
    if weight.dtype != x.dtype:
        added = residual.float() + x.float()
        if gemma:
            added = added.to(x.dtype).float()
        r_out = added.to(x.dtype)
        normalized = added * torch.rsqrt(
            added.square().mean(dim=-1, keepdim=True) + eps
        )
        mult = 1.0 + weight.float() if gemma else weight.float()
        x_out = (normalized * mult).to(x.dtype)
        residual.copy_(r_out)
        if x_writable_inplace:
            x.copy_(x_out)
            return x, residual
        return x_out, residual

    weight = weight.contiguous()
    rows = x.numel() // hidden

    # In-place fast path when x and residual are contiguous and do not overlap.
    if x.is_contiguous() and residual.is_contiguous() and x_writable_inplace:
        status = launch_on_device(
            x.device,
            _load().phyai_iluvatar_fused_add_rmsnorm,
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
        )
        if status != 0:
            raise RuntimeError(
                f"iluvatar fused_add_rmsnorm failed with status {status}"
            )
        return x, residual

    # Fallback for strided views or aliased buffers: compute on contiguous copies.
    x_buf = x.contiguous().clone()
    r_buf = residual.contiguous().clone()
    status = launch_on_device(
        x.device,
        _load().phyai_iluvatar_fused_add_rmsnorm,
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
    )
    if status != 0:
        raise RuntimeError(f"iluvatar fused_add_rmsnorm failed with status {status}")
    residual.copy_(r_buf)
    if x_writable_inplace:
        x.copy_(x_buf)
        return x, residual
    return x_buf, residual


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
    dtype = _check_supported_dtype(x, "x")
    _check_supported_dtype(weight, "weight")
    original = x.shape
    hidden = original[-1]
    if weight.shape[-1] != hidden:
        raise ValueError(f"weight length {weight.shape[-1]} != hidden {hidden}")
    if x.numel() == 0:
        return torch.empty_like(x)
    if weight.dtype != x.dtype:
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        norm_rounded = normalized.to(x.dtype).float()
        return (norm_rounded * weight.float() * F.silu(gate.float())).to(x.dtype)
    flat_x = x.contiguous().view(-1, hidden)
    flat_g = gate.contiguous().view(-1, hidden)
    weight = weight.contiguous()
    out = torch.empty_like(flat_x)
    rows = flat_x.shape[0]
    status = launch_on_device(
        x.device,
        _load().phyai_iluvatar_rmsnorm_silu_mul,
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
    hidden = original[-1]
    dtype = _check_supported_dtype(x, "x")
    _check_supported_dtype(weight, "weight")
    if weight.shape != (hidden,):
        raise ValueError(f"weight must have shape ({hidden},)")
    if bias is not None:
        _check_supported_dtype(bias, "bias")
        if bias.shape != (hidden,):
            raise ValueError(f"bias must have shape ({hidden},)")
    if x.numel() == 0:
        return torch.empty_like(x)
    if weight.dtype != x.dtype or (bias is not None and bias.dtype != x.dtype):
        return F.layer_norm(
            x.float(),
            (hidden,),
            weight.float(),
            None if bias is None else bias.float(),
            eps,
        ).to(x.dtype)
    flat = x.contiguous().view(-1, hidden)
    weight = weight.contiguous()
    bias_ptr = ctypes.c_void_p()
    if bias is not None:
        bias = bias.contiguous()
        bias_ptr = ctypes.c_void_p(bias.data_ptr())
    out = torch.empty_like(flat)
    rows = flat.shape[0]
    status = launch_on_device(
        x.device,
        _load().phyai_iluvatar_layernorm,
        flat.data_ptr(),
        weight.data_ptr(),
        bias_ptr,
        out.data_ptr(),
        rows,
        hidden,
        flat.stride(0),
        float(eps),
        dtype,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar layernorm failed with status {status}")
    return out.view(original)


def _align_leading_shape(
    x_lead: tuple[int, ...], param_lead: tuple[int, ...], name: str
) -> tuple[int, ...]:
    """Align ``param_lead`` to ``x_lead`` using one rule for native and Torch paths."""
    if len(param_lead) > len(x_lead):
        if any(d != 1 for d in param_lead[: len(param_lead) - len(x_lead)]):
            raise ValueError(
                f"{name} leading shape {param_lead} cannot broadcast across {x_lead}"
            )
        return param_lead[len(param_lead) - len(x_lead) :]
    if len(param_lead) < len(x_lead):
        # Support both AdaRMSNorm prefix shorthand (e.g. (B,) for (B, S))
        # and standard right-aligned PyTorch broadcasting (e.g. (S,) for (B, S)).
        if param_lead == x_lead[: len(param_lead)]:
            return param_lead + (1,) * (len(x_lead) - len(param_lead))
        return (1,) * (len(x_lead) - len(param_lead)) + param_lead
    return param_lead


def _resolve_broadcast_group_size(
    rows: int,
    x_lead: tuple[int, ...],
    param_lead: tuple[int, ...],
    name: str,
) -> int | None:
    """Return group size for contiguous prefix broadcast, ``None`` for other valid broadcasts.

    Raises ``ValueError`` when ``param_lead`` cannot broadcast across ``x_lead``.
    """
    aligned = _align_leading_shape(x_lead, param_lead, name)

    saw_broadcast = False
    is_prefix_broadcast = True
    param_rows = 1
    for x_dim, p_dim in zip(x_lead, aligned):
        param_rows *= p_dim
        if p_dim == x_dim:
            if saw_broadcast and p_dim > 1:
                is_prefix_broadcast = False
        elif p_dim == 1:
            if x_dim > 1:
                saw_broadcast = True
        else:
            raise ValueError(
                f"{name} leading shape {param_lead} cannot broadcast across {x_lead}"
            )
    if not is_prefix_broadcast or rows == 0:
        return None
    if param_rows == 0 or rows % param_rows != 0:
        raise ValueError(
            f"x rows {rows} must be a non-zero multiple of {name} rows {param_rows}"
        )
    return rows // param_rows


def _align_param_for_broadcast(
    x: torch.Tensor, param: torch.Tensor, name: str
) -> torch.Tensor:
    aligned = _align_leading_shape(tuple(x.shape[:-1]), tuple(param.shape[:-1]), name)
    return param.reshape(aligned + (param.shape[-1],))


def _adarmsnorm_torch(
    x: torch.Tensor, modulation: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    mod_aligned = _align_param_for_broadcast(x, modulation, "modulation")
    scale, shift, _ = mod_aligned.chunk(3, dim=-1)
    _, _, gate = modulation.chunk(3, dim=-1)
    out = (normalized * (1.0 + scale.float()) + shift.float()).to(x.dtype)
    return out, gate.to(x.dtype).contiguous()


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
    dtype = _check_supported_dtype(x, "x")
    _check_supported_dtype(modulation, "modulation")
    rows = x.numel() // hidden if hidden else 0
    group_size = _resolve_broadcast_group_size(
        rows, tuple(x.shape[:-1]), tuple(modulation.shape[:-1]), "modulation"
    )
    if rows == 0:
        gate = modulation[..., 2 * hidden :].to(x.dtype).contiguous()
        return torch.empty_like(x), gate
    if group_size is None or modulation.dtype != x.dtype:
        return _adarmsnorm_torch(x, modulation, eps)
    flat = x.contiguous().view(-1, hidden)
    mod = modulation.contiguous().view(-1, hidden * 3)
    mod_rows = mod.shape[0]
    out = torch.empty_like(flat)
    gate = torch.empty(mod_rows, hidden, dtype=flat.dtype, device=flat.device)
    status = launch_on_device(
        x.device,
        _load().phyai_iluvatar_adarmsnorm,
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
    )
    if status != 0:
        raise RuntimeError(f"iluvatar adarmsnorm failed with status {status}")
    return out.view(x.shape), gate.view(modulation.shape[:-1] + (hidden,))


__all__ = [
    "adarmsnorm",
    "fused_add_rmsnorm",
    "gemma_fused_add_rmsnorm",
    "gemma_rmsnorm",
    "layernorm",
    "rmsnorm",
    "rmsnorm_cast_affine",
    "rmsnorm_silu_mul",
]
