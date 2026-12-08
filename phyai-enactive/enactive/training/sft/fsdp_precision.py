from __future__ import annotations

import torch

from enactive.core.config.precision import normalize_precision, normalize_parameter_dtype, validate_fsdp_precision
from enactive.core.common.dtype import resolve_parameter_dtype


def configure_fsdp_precision(
    plugin,
    *,
    compute_precision: str,
    parameter_precision: str,
    optimizer_precision: str = "fp32",
    reduction_precision: str | None = None,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> None:
    """Configure FSDP forward/reduction casts from the runtime contract.

    The trainer materializes optimizer-facing parameters before FSDP wrapping.
    ``param_dtype`` controls the forward/backward all-gather dtype, while the
    original parameter dtype remains available to AdamW for its update state.
    """

    compute_name = normalize_precision(compute_precision)
    validate_fsdp_precision(
        compute_name, parameter_precision, optimizer_precision, parameter_precision_overrides,
    )
    compute = torch.bfloat16 if compute_name == "fp8" else {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[compute_name]
    authoritative = resolve_parameter_dtype(parameter_precision)
    reduction = resolve_parameter_dtype(normalize_parameter_dtype(
        optimizer_precision if reduction_precision is None else reduction_precision,
        field="runtime.reduction_precision",
    ))
    # Low-precision canonical parameters are explicitly cast to the requested
    # compute dtype for FSDP forward/backward. FP32 canonical parameters retain
    # the historical FP32 FSDP policy and use Accelerator autocast for compute.
    forward_dtype = authoritative if authoritative is torch.float32 else compute
    if int(getattr(plugin, "fsdp_version", 1)) == 1:
        from torch.distributed.fsdp import MixedPrecision

        plugin.mixed_precision_policy = MixedPrecision(
            param_dtype=forward_dtype,
            reduce_dtype=reduction,
            buffer_dtype=forward_dtype,
        )
    else:
        from torch.distributed.fsdp import MixedPrecisionPolicy

        plugin.mixed_precision_policy = MixedPrecisionPolicy(
            param_dtype=forward_dtype,
            reduce_dtype=reduction,
        )

__all__ = [
    "configure_fsdp_precision",
]
