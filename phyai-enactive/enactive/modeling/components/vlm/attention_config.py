"""Pure configuration contracts for component-owned two-part visual attention selections."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from enactive.modeling.ops.config import OperatorSelection, normalize_operator_selection
from enactive.modeling.ops.arithmetic_spec import VISION_SCALING_SCALAR_MULTIPLY_EAGER
from enactive.modeling.ops.attention_spec import (
    CUSTOM_VISION_ATTENTION,
    HF_BACKEND_TO_VISION_SELECTION,
    HF_VISION_ATTENTION_BACKENDS,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION,
)

VISION_ATTENTION_CONTRACT_VERSION = 1
VISION_SELECTION_BY_KEY = {selection.key: selection for selection in VISION_ATTENTION}


def vision_attention_execution_key(selection: OperatorSelection) -> str:
    """Return a slash-free HF registry key for one two-part vision selection."""

    return HF_VISION_ATTENTION_BACKENDS.get(selection, selection.key.replace("/", "__"))


VISION_SELECTION_BY_EXECUTION_KEY = {
    vision_attention_execution_key(selection): selection for selection in VISION_ATTENTION
}


def validate_vision_attention_contract_version(vlm_config: Mapping) -> None:
    version = vlm_config.get("vision_attention_contract_version")
    if type(version) is not int or version != VISION_ATTENTION_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported or missing vlm_config.vision_attention_contract_version: {version!r}. "
            "Old attention labels could select different arithmetic; use "
            "tools/checkpoint/migrate_artifact_schema.py --migrate-vision-attention "
            "to create a new artifact before loading."
        )


def hf_backend_for_vision_selection(selection: OperatorSelection) -> str | None:
    """Map a provider_default vision selection to the Hugging Face attn_implementation string."""
    return HF_VISION_ATTENTION_BACKENDS.get(selection)


def vision_selection_from_vlm_request(request: Any) -> OperatorSelection | None:
    """Interpret an HF vlm_config.attn_implementation value as a two-part OperatorSelection when possible."""
    if isinstance(request, Mapping):
        request = request.get("vision_config", request.get(""))
    if request is None:
        return None
    if isinstance(request, OperatorSelection):
        return normalize_operator_selection("vision_attention", request)
    if isinstance(request, Mapping):
        return normalize_operator_selection("vision_attention", request)
    if isinstance(request, str):
        if request == "enactive_pi05_jax_reference_siglip":
            raise ValueError(
                "Retired visual attention name; migrate the checkpoint with "
                "tools/checkpoint/migrate_artifact_schema.py --migrate-vision-attention"
            )
        if request in HF_BACKEND_TO_VISION_SELECTION:
            return HF_BACKEND_TO_VISION_SELECTION[request]
        if request in VISION_SELECTION_BY_KEY:
            return VISION_SELECTION_BY_KEY[request]
        if request in VISION_SELECTION_BY_EXECUTION_KEY:
            return VISION_SELECTION_BY_EXECUTION_KEY[request]
        raise ValueError(
            f"Unsupported vision attention string {request!r}; configure operators.vision_attention "
            "with a two-part {numerics, backend} pair."
        )
    raise ValueError("vlm_config.attn_implementation must be a string, OperatorSelection, or map")


def validate_vision_attention_selection(
    selection: OperatorSelection | tuple[str, str] | Mapping[str, Any] | None,
    *,
    supported_custom: Collection[OperatorSelection],
    projection: str | None = None,
    scaling: OperatorSelection | tuple[str, str] | Mapping[str, Any] | None = None,
) -> None:
    if selection is None:
        return
    resolved = normalize_operator_selection("vision_attention", selection)
    if resolved in CUSTOM_VISION_ATTENTION and resolved not in supported_custom:
        raise ValueError(f"This VLM backend does not support operators.vision_attention={resolved.key!r}")
    if resolved == VISION_ATTENTION_PACKED_QKV:
        if projection is not None and projection != "packed":
            raise ValueError(
                f"operators.vision_attention={VISION_ATTENTION_PACKED_QKV.key!r} requires vision_qkv_layout='packed'"
            )
        if scaling is not None:
            resolved_scaling = normalize_operator_selection("vision_attention_scaling", scaling)
            if resolved_scaling != VISION_SCALING_SCALAR_MULTIPLY_EAGER:
                raise ValueError(
                    f"operators.vision_attention={VISION_ATTENTION_PACKED_QKV.key!r} requires "
                    f"operators.vision_attention_scaling={VISION_SCALING_SCALAR_MULTIPLY_EAGER.key!r}"
                )
