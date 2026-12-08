"""Validate model-level two-part operator configuration and reject retired legacy artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.modeling.ops.config import OPERATORS, normalize_operators


_MIGRATION = "the offline migrate_artifact_schema.py command with split-operator-selection"

# Retired field/value tables used ONLY to reject legacy configs at load time and for offline migration.
OPERATOR_FIELD_RENAMES = {
    "vision_qkv_projection": "vision_qkv_layout",
    "vision_attention_scaling": "vision_attention_scaling_implementation",
    "text_embedding_scaling": "text_embedding_scaling_implementation",
}

OPERATOR_VALUE_RENAMES = {
    "mot_attention_implementation": {"flash_attn2": "flash_attention_2"},
    "prefix_attention_implementation": {"flash_attn2": "flash_attention_2"},
    "mlp_activation_implementation": {
        "reference_bf16_tanh": "eager_tanh",
        "fused_tanh": "torch_tanh",
        "fused_erf": "torch_erf",
        "fused_erf_glu": "compiled_erf_glu",
    },
    "rotary_embedding_implementation": {"fused": "compiled", "fused_static": "compiled_static"},
    "gated_residual_implementation": {"fused": "compiled"},
    "text_embedding_scaling_implementation": {"tensor": "tensor_multiply", "scalar": "scalar_multiply"},
}
VISION_ATTENTION_VALUE_RENAMES = {"bf16_eager": "eager_input_dtype"}
RETIRED_SINGLE_TOKEN_OPERATOR_FIELDS = frozenset(
    {f"{name}_implementation" for name in OPERATORS}
    | {"mlp_operator_contract_version", "mlp_activation_implementation"}
)


def _operator_scopes(config: Mapping[str, Any], *, path: str) -> list[tuple[str, Mapping[str, Any]]]:
    scopes = [(path, config)]
    dit_config = config.get("dit_config")
    if isinstance(dit_config, Mapping):
        generator = dit_config.get("generator_cfg")
        if isinstance(generator, Mapping):
            scopes.append((f"{path}.dit_config.generator_cfg", generator))
    return scopes


def reject_retired_operator_values(config: Mapping[str, Any], *, path: str = "model") -> None:
    """Reject retired single-token values in legacy operator selectors."""
    retired = []
    for scope_path, values in _operator_scopes(config, path=path):
        for field, renames in OPERATOR_VALUE_RENAMES.items():
            value = values.get(field)
            replacement = renames.get(value.strip().lower()) if isinstance(value, str) else None
            if replacement is not None:
                retired.append(f"{scope_path}.{field}={value!r} -> {replacement!r}")

    vlm = config.get("vlm_config")
    request = vlm.get("attn_implementation") if isinstance(vlm, Mapping) else None
    choices = request if isinstance(request, Mapping) else {None: request}
    for scope, value in choices.items():
        replacement = VISION_ATTENTION_VALUE_RENAMES.get(value.strip().lower()) if isinstance(value, str) else None
        if replacement is not None:
            scope_path = f"{path}.vlm_config.attn_implementation"
            if scope is not None:
                scope_path += f".{scope}"
            retired.append(f"{scope_path}={value!r} -> {replacement!r}")
    if retired:
        raise ValueError(
            "Retired operator configuration values: " + "; ".join(retired)
            + ". Use model.operators with two-part {numerics, backend} pairs; "
            f"for checkpoints use {_MIGRATION}."
        )


def reject_retired_operator_fields(config: Mapping[str, Any], *, path: str = "model") -> None:
    """Reject retired single-token operator fields before constructors can use defaults."""
    scopes = _operator_scopes(config, path=path)
    retired = [
        f"{scope_path}.{old} -> {new}"
        for scope_path, values in scopes
        for old, new in OPERATOR_FIELD_RENAMES.items()
        if old in values
    ]
    if retired:
        raise ValueError(
            "Retired operator configuration fields: " + "; ".join(retired)
            + f". Use model.operators or migrate checkpoints with {_MIGRATION}."
        )
    retired_single = [
        f"{scope_path}.{field}"
        for scope_path, values in scopes
        for field in sorted(RETIRED_SINGLE_TOKEN_OPERATOR_FIELDS.intersection(values))
    ]
    if retired_single:
        raise ValueError(
            f"Retired operator selectors {retired_single}. Use model.operators or migrate checkpoints with {_MIGRATION}."
        )
    reject_retired_operator_values(config, path=path)


def uses_scoped_vision_operator(config: Mapping[str, Any]) -> bool:
    family = str(config.get("model_type", "layerwise"))
    core = config.get("generator_core", "action_flow")
    return "vision_attention" in model_operator_spec(family, core).supported


def validate_operator_config(config: Mapping[str, Any]) -> None:
    """Reject retired or misplaced selectors and validate two-part model.operators."""
    reject_retired_operator_fields(config)
    for _, values in _operator_scopes(config, path="model"):
        if values is not config and "operators" in values:
            raise ValueError("operators belongs at model scope")
    vlm = config.get("vlm_config")
    attn = vlm.get("attn_implementation") if isinstance(vlm, Mapping) else None
    if isinstance(attn, Mapping) and "vision_config" in attn and uses_scoped_vision_operator(config):
        raise ValueError(
            f"vlm_config.attn_implementation.vision_config moved to operators.vision_attention. Use {_MIGRATION}."
        )
    normalize_operators(config.get("operators"))


def validate_saved_operator_config(config: Mapping[str, Any]) -> None:
    validate_operator_config(config)
    selected = config.get("operators") or {}
    spec = model_operator_spec(str(config.get("model_type", "")), config.get("generator_core"))
    missing = {name for name, _ in spec.defaults} - selected.keys()
    if missing:
        raise ValueError(f"Missing saved model.operators entries {sorted(missing)}. Use {_MIGRATION} before loading.")
    if spec.supported:
        normalize_operators(selected, allowed=spec.supported)


_RETIRED_MOT_CONFIGURATION_FIELDS = frozenset(
    {
        "mot_attn_implementation",
        "pi05_numerical_contract",
        "openpi_pi05_dtype_contract",
        "openpi_pi05_compute_dtype",
    }
)


def reject_retired_mot_configuration_fields(*configs: Mapping[str, Any]) -> None:
    retired = sorted({field for config in configs for field in _RETIRED_MOT_CONFIGURATION_FIELDS.intersection(config)})
    if retired:
        raise ValueError(
            f"Retired attention/numerical fields are not accepted by runtime code: {retired}. "
            "Use operators.mot_attention and runtime precision explicitly; "
            "convert old checkpoints with tools/checkpoint/migrate_artifact_schema.py."
        )
