from __future__ import annotations

import torch
from torch import nn


def resolve_runtime_compute_dtype(
    reference: torch.Tensor,
    *,
    module: nn.Module | None = None,
) -> torch.dtype:
    """Resolve compute dtype from active autocast, then module storage, then input."""

    device_type = reference.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    # FSDP use_orig_params=False exposes live weight views without registering
    # them as child Parameters. Linear's weight still defines its storage dtype.
    if type(module) is nn.Linear and isinstance(module.weight, torch.Tensor):
        if module.weight.is_floating_point():
            return module.weight.dtype
    if module is not None:
        for parameter in module.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
    return reference.dtype


__all__ = ["resolve_runtime_compute_dtype"]
