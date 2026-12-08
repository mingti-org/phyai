"""Explicit SigLIP attention backends, preserving live parameter ownership.

``input_dtype_softmax/torch_eager`` keeps scaling and softmax in the activation
dtype (including FP32 inputs). ``packed_qkv/torch_mha`` owns the complete packed
projection/attention/output operation. Its training and otherwise ineligible
execution uses packed QKV plus ``input_dtype_softmax/torch_eager`` with
``scalar_multiply/torch_eager`` scaling; the requested backend is never rewritten.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.modules.activation import _is_make_fx_tracing
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.siglip.modeling_siglip import SiglipAttention
from transformers.utils import logging

from enactive.modeling.components.vlm.vision_projection import (
    PackedSiglipAttention,
    _EXPLICIT_ATTENTION_OUTPUT,
    _projection_layers,
)
from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout
from enactive.modeling.ops.attention.packed_qkv import torch_packed_qkv_self_attention
from enactive.modeling.ops.attention.siglip import attention_with_input_dtype
from enactive.modeling.ops.config import OperatorSelection
from enactive.modeling.ops.arithmetic_spec import (
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
)

logger = logging.get_logger(__name__)


def _vision_attention_scaling(module: nn.Module | None) -> OperatorSelection:
    value = getattr(
        getattr(module, "config", None),
        "_enactive_vision_attention_scaling",
        VISION_SCALING_TENSOR_DIVIDE_EAGER,
    )
    return normalize_optional_operator_selection("vision_attention_scaling", value, default=VISION_SCALING_TENSOR_DIVIDE_EAGER)


def eager_input_dtype_attention_forward(
    module: nn.Module | None,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BHSD attention with activation-dtype softmax; return BSHD and BHSS."""
    scaling = _vision_attention_scaling(module)
    dropout = kwargs.get("dropout", 0.0)
    return attention_with_input_dtype(
        query,
        key,
        value,
        attention_mask,
        scaling=scaling,
        dropout=dropout,
        training=bool(dropout and module is not None and module.training),
    )


def _projected_packed_qkv_forbidden(*args, **kwargs):
    """HF validates names using this registry; full MHA is a module backend."""
    raise RuntimeError(
        f"{VISION_ATTENTION_PACKED_QKV.key} must be installed by the vision module backend before QKV projection; "
        "load through the PaliGemma backend and select vision_qkv_layout='packed'"
    )


INPUT_DTYPE_ATTENTION_EXECUTION_KEY = vision_attention_execution_key(VISION_ATTENTION_INPUT_DTYPE_EAGER)
PACKED_QKV_ATTENTION_EXECUTION_KEY = vision_attention_execution_key(VISION_ATTENTION_PACKED_QKV)
ALL_ATTENTION_FUNCTIONS.register(INPUT_DTYPE_ATTENTION_EXECUTION_KEY, eager_input_dtype_attention_forward)
ALL_ATTENTION_FUNCTIONS.register(PACKED_QKV_ATTENTION_EXECUTION_KEY, _projected_packed_qkv_forbidden)


def _fallback_reason(module: nn.Module, hidden: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    if module.training:
        return "training"
    if mask is not None:
        return "attention_mask"
    if module.is_causal:
        return "causal_attention"
    if hidden.dim() != 3 or hidden.is_nested:
        return "input_layout"
    if module.num_heads % 2:
        return "odd_num_heads"
    if not torch.backends.mha.get_fastpath_enabled():
        return "mha_fastpath_disabled"
    if hidden.device.type not in {"cpu", "cuda"}:
        return "device"
    if torch.is_autocast_enabled(hidden.device.type):
        return "autocast"
    if _is_make_fx_tracing():
        return "make_fx_tracing"
    layers = _projection_layers(module)
    output = module.out_proj
    if (
        type(output) is not nn.Linear
        or output.weight.shape != (module.embed_dim, module.embed_dim)
        or output.bias is None
        or any(layer.bias is None for layer in layers)
        or module.scale != module.head_dim**-0.5
    ):
        return "projection_structure"
    tensors = (
        hidden,
        output.weight,
        output.bias,
        *(tensor for layer in layers for tensor in (layer.weight, layer.bias)),
    )
    if torch.overrides.has_torch_function(tensors):
        return "tensor_override"
    if any(tensor.device != hidden.device or tensor.dtype != hidden.dtype for tensor in tensors):
        return "projection_dtype_or_device"
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        return "grad_enabled"
    return None


class PackedQKVSiglipAttention(PackedSiglipAttention):
    """Full MHA selected at the vision module boundary, never after projection."""

    def _attention_interface(self, output_attentions: bool):
        return eager_input_dtype_attention_forward

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.config._attn_implementation != PACKED_QKV_ATTENTION_EXECUTION_KEY:
            raise ValueError("Vision backend changed after module configuration; reconfigure before execution")
        if _vision_attention_scaling(self) != VISION_SCALING_SCALAR_MULTIPLY_EAGER:
            raise ValueError(
                f"{VISION_ATTENTION_PACKED_QKV.key} requires "
                f"operators.vision_attention_scaling={VISION_SCALING_SCALAR_MULTIPLY_EAGER.key!r}"
            )
        reason = _fallback_reason(self, hidden_states, attention_mask)
        self._enactive_attention_execution = {
            "requested": VISION_ATTENTION_PACKED_QKV,
            "executed": VISION_ATTENTION_INPUT_DTYPE_EAGER if reason else VISION_ATTENTION_PACKED_QKV,
            "fallback_reason": reason,
        }
        if reason:
            logger.warning_once(
                f"Vision {VISION_ATTENTION_PACKED_QKV.key} uses packed {VISION_ATTENTION_INPUT_DTYPE_EAGER.key} fallback: {reason}"
            )
            return super().forward(hidden_states, attention_mask, output_attentions, **kwargs)
        layers = _projection_layers(module=self)
        output, weights = torch_packed_qkv_self_attention(
            hidden_states,
            torch.cat([layer.weight for layer in layers]),
            torch.cat([layer.bias for layer in layers]),
            self.out_proj.weight,
            self.out_proj.bias,
            num_heads=self.num_heads,
        )
        if _EXPLICIT_ATTENTION_OUTPUT and not output_attentions:
            weights = None
        return output, weights


@dataclass(frozen=True)
class VisionAttentionBackend:
    """Module execution constraints; projected kernels stay in HF's registry."""

    module_type: type[SiglipAttention] | None = None
    projection: str | None = None
    scaling: OperatorSelection | None = None


VISION_ATTENTION_BACKENDS: dict[str, VisionAttentionBackend] = {
    "eager": VisionAttentionBackend(),
    "sdpa": VisionAttentionBackend(),
    INPUT_DTYPE_ATTENTION_EXECUTION_KEY: VisionAttentionBackend(),
    PACKED_QKV_ATTENTION_EXECUTION_KEY: VisionAttentionBackend(
        PackedQKVSiglipAttention,
        "packed",
        VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    ),
}


def admitted_packed_attention_types() -> tuple[type[SiglipAttention], ...]:
    return tuple(
        dict.fromkeys(
            (
                PackedSiglipAttention,
                *(
                    spec.module_type
                    for spec in VISION_ATTENTION_BACKENDS.values()
                    if spec.projection == "packed" and spec.module_type is not None
                ),
            )
        )
    )


def configure_siglip_attention(
    vision_model: nn.Module,
    *,
    projection: str,
    scaling: OperatorSelection | tuple[str, str] | Mapping[str, Any] | None = None,
) -> int:
    projection = normalize_vision_qkv_layout(projection)
    resolved_scaling = (
        normalize_optional_operator_selection("vision_attention_scaling", scaling, default=VISION_SCALING_TENSOR_DIVIDE_EAGER) if scaling is not None else None
    )
    modules = [module for module in vision_model.modules() if isinstance(module, SiglipAttention)]
    known_classes = {SiglipAttention, *admitted_packed_attention_types()}
    selections = []
    for module in modules:
        implementation = module.config._attn_implementation
        spec = VISION_ATTENTION_BACKENDS.get(implementation, VisionAttentionBackend())
        if spec.projection is not None and projection != spec.projection:
            raise ValueError(f"vision attention {implementation} requires vision_qkv_layout={spec.projection!r}")
        if spec.scaling is not None and resolved_scaling is not None and resolved_scaling != spec.scaling:
            raise ValueError(
                f"vision attention {implementation} requires operators.vision_attention_scaling={spec.scaling.key!r}"
            )
        selected = spec.module_type or (PackedSiglipAttention if projection == "packed" else SiglipAttention)
        if selected is not SiglipAttention:
            if type(module) not in known_classes or "forward" in module.__dict__:
                raise ValueError("Packed SigLIP QKV cannot replace a custom attention forward")
            _projection_layers(module)
        selections.append((module, selected))
    for module, selected in selections:
        if resolved_scaling is not None:
            module.config._enactive_vision_attention_scaling = resolved_scaling.to_dict()
        if type(module) in known_classes:
            module.__class__ = selected
        if selected is not PackedQKVSiglipAttention:
            module.__dict__.pop("_enactive_attention_execution", None)
    return len(modules)


def configure_vision_attention(vision_model: nn.Module) -> None:
    spec = VISION_ATTENTION_BACKENDS.get(vision_model.config._attn_implementation)
    if spec is not None and spec.module_type is not None:
        vision_model.config._enactive_vision_attention_scaling = spec.scaling.to_dict()
        configure_siglip_attention(vision_model, projection=spec.projection)
