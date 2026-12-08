"""Instance-local Gemma RMS arithmetic, independent of parameter precision."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_PROVIDER_INHERIT, RMS_NORM_TRITON_FUSED
from enactive.modeling.ops.config import OperatorSelection
from enactive.modeling.ops.arithmetic import apply_fused_gemma_rms_norm, shared_fp32_rms_norm


_REFERENCE_NORM = "_enactive_reference_gemma_norm"
_REFERENCE_FORWARD = "_enactive_reference_gemma_norm_forward"


def _shared_fp32_gemma_norm(module: GemmaRMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    return shared_fp32_rms_norm(hidden_states, module.eps)


def _fused_triton_gemma_rms_norm(module: GemmaRMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    return apply_fused_gemma_rms_norm(module, hidden_states, partial(GemmaRMSNorm.forward, module))


def _restore_norm_overrides(module: GemmaRMSNorm) -> None:
    original = module.__dict__.pop(_REFERENCE_NORM, None)
    if original is not None:
        had_override, method = original
        if had_override:
            module._norm = method
        else:
            module.__dict__.pop("_norm", None)
    original_fwd = module.__dict__.pop(_REFERENCE_FORWARD, None)
    if original_fwd is not None:
        had_override, method = original_fwd
        if had_override:
            module.forward = method
        else:
            module.__dict__.pop("forward", None)


def configure_gemma_rms_norm(
    model: nn.Module,
    *,
    selection: OperatorSelection | tuple[str, str] | Mapping[str, Any],
) -> int:
    resolved = normalize_optional_operator_selection("rms_norm", selection)
    count = 0
    for module in model.modules():
        if not isinstance(module, GemmaRMSNorm) or getattr(module, "dense", None) is not None:
            continue
        count += 1
        _restore_norm_overrides(module)
        if resolved == RMS_NORM_PROVIDER_INHERIT:
            module.__dict__.pop("_enactive_rms_norm_selection", None)
            continue
        module._enactive_rms_norm_selection = resolved
        if resolved == RMS_NORM_TRITON_FUSED:
            module.__dict__[_REFERENCE_FORWARD] = ("forward" in module.__dict__, module.__dict__.get("forward"))
            module.forward = partial(_fused_triton_gemma_rms_norm, module)
            continue
        module.__dict__[_REFERENCE_NORM] = ("_norm" in module.__dict__, module.__dict__.get("_norm"))
        module._norm = partial(_shared_fp32_gemma_norm, module)
    return count


__all__ = ["configure_gemma_rms_norm"]
