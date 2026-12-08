"""Explicit numerical controls for unsharded, paired update diagnostics.

This is an opt-in CI oracle, not a replacement for the training runtime's
distributed clipping. Both comparison arms must select the same control.
"""

from __future__ import annotations

import math

import torch
from torch import nn


@torch.no_grad()
def clip_unsharded_grad_norm_fp64_(model: nn.Module, max_norm: float) -> torch.Tensor:
    """Accumulate the L2 norm in FP64, then apply one FP32 clipping factor.

    Parameter, gradient and optimizer storage dtypes are unchanged. FP64 norm
    accumulation avoids low-precision per-flat-parameter norm rounding in
    this one-rank oracle. Actual sharded training must use its runtime owner.
    None gradients remain absent, and shared parameters are visited once.
    Exact equality remains an observed test result, not a guarantee for every
    grouping: FP64 reductions also round. PyTorch may materialize one gradient
    at a time in FP64, so budget up to eight bytes per largest parameter element.
    """
    if not math.isfinite(max_norm) or max_norm < 0:
        raise ValueError("max_norm must be finite and nonnegative")
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise ValueError("The matched update oracle requires one unsharded rank")
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    for module in model.modules():
        if isinstance(module, FSDP):
            handle = module._handle
            if handle is not None and handle.uses_sharded_strategy:
                raise ValueError("Do not use the unsharded oracle on sharded gradients")
    parameters = list(model.parameters())
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        device = parameters[0].device if parameters else torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float32)
    if any(g.layout != torch.strided for g in gradients):
        raise ValueError("The matched update oracle requires dense gradients")
    if len({g.device for g in gradients}) != 1:
        raise ValueError("The matched update oracle requires one device")
    # Each per-gradient FP64 conversion is temporary; only scalar norms persist.
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g.detach(), dtype=torch.float64) for g in gradients]), dtype=torch.float64
    ).float()
    if not torch.isfinite(norm):
        raise ValueError("Non-finite gradient norm in matched update oracle")
    coefficient = torch.clamp(float(max_norm) / (norm + 1e-6), max=1.0)
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    for gradient in gradients:
        groups.setdefault(gradient.dtype, []).append(gradient)
    for group in groups.values():
        torch._foreach_mul_(group, coefficient)
    return norm
