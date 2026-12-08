#!/usr/bin/env python3
"""Create a brand-neutral v1 inference checkpoint from an earlier artifact."""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

import yaml

from enactive.core.common.action_representation import ACTION_REPRESENTATIONS, normalize_action_representation
from enactive.modeling.models.common.flow_matching_config import (
    LEGACY_PI_TRAINING_RTC_FIELDS,
    RETIRED_RTC_SAMPLING_FIELD,
)
from enactive.modeling.ops.config import OPERATORS, normalize_operator_selection, normalize_operators
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GATED_RESIDUAL_EAGER,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    RMS_NORM_FP32_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_FP32_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_POSTSCALED_FP32_EAGER,
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_EAGER,
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2,
    VISION_ATTENTION_PROVIDER_SDPA,
)
from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.modeling.models.common.operator_config import (
    OPERATOR_FIELD_RENAMES,
    OPERATOR_VALUE_RENAMES,
    VISION_ATTENTION_VALUE_RENAMES,
    reject_retired_operator_fields,
    uses_scoped_vision_operator,
    validate_saved_operator_config,
)
from enactive.core.checkpoint.action_tokenizer_assets import (
    bpe_asset_from_directory,
    validate_bpe_asset,
)
from enactive.core.checkpoint.loading import resolve_checkpoint_prompt_resource
from enactive.core.checkpoint.migrate import migrate_model_identity, reject_unsupported_legacy_identity
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
    VLA_METADATA_FILENAME,
    assert_brand_neutral_checkpoint_payload,
    checkpoint_model_family,
    finalize_policy_checkpoint,
    forbidden_checkpoint_brand_fragments,
    publish_path_no_replace,
    validate_checkpoint_manifest,
)
from enactive.core.checkpoint.sidecars import write_checkpoint_prompt_resource
from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME


_LEGACY_FIELD_TO_OPERATOR = {
    "mot_attention_implementation": "mot_attention",
    "prefix_attention_implementation": "prefix_attention",
    "vision_attention_implementation": "vision_attention",
    "gelu_implementation": "gelu",
    "glu_implementation": "glu",
    "rms_norm_implementation": "rms_norm",
    "rotary_embedding_implementation": "rotary_embedding",
    "gated_residual_implementation": "gated_residual",
    "pixel_normalization_implementation": "pixel_normalization",
    "vision_attention_scaling_implementation": "vision_attention_scaling",
    "text_embedding_scaling_implementation": "text_embedding_scaling",
}
IMPLEMENTATION_FIELDS = frozenset(_LEGACY_FIELD_TO_OPERATOR)
_GENERATOR_OPERATOR_VALUE_FIELDS = frozenset(
    {
        "mot_attention_implementation",
        "prefix_attention_implementation",
        "gated_residual_implementation",
    }
)
_MLP_OPERATOR_CONTRACT_VERSION = 1
_MLP_OPERATOR_FIELDS = frozenset({"gelu_implementation", "glu_implementation"})
_MLP_OPERATOR_SPLITS = {
    "eager_tanh": ("eager_tanh", "reference"),
    "reference_bf16_tanh": ("eager_tanh", "reference"),
    "torch_tanh": ("torch_tanh", "reference"),
    "fused_tanh": ("torch_tanh", "reference"),
    "torch_erf": ("torch_erf", "reference"),
    "fused_erf": ("torch_erf", "reference"),
    "compiled_erf_glu": ("torch_erf", "compiled"),
    "fused_erf_glu": ("torch_erf", "compiled"),
}
_LEGACY_VALUES: dict[str, dict[str, Any]] = {
    "mot_attention_implementation": {
        "sdpa": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        "grouped_fp32": ATTENTION_QK_SOFTMAX_FP32_EAGER,
        "flash_attn2": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        "flash_attention_2": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    },
    "prefix_attention_implementation": {
        "eager": ATTENTION_POSTSCALED_FP32_EAGER,
        "sdpa": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        "grouped_fp32": ATTENTION_QK_SOFTMAX_FP32_EAGER,
        "flash_attn2": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        "flash_attention_2": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        "inherit": ATTENTION_PROVIDER_DEFAULT_INHERIT,
    },
    "vision_attention_implementation": {
        "eager_input_dtype": VISION_ATTENTION_INPUT_DTYPE_EAGER,
        "native_mha": VISION_ATTENTION_PACKED_QKV,
        "eager": VISION_ATTENTION_PROVIDER_EAGER,
        "sdpa": VISION_ATTENTION_PROVIDER_SDPA,
        "flash_attention_2": VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2,
        "flash_attn2": VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2,
    },
    "gelu_implementation": {
        "eager_tanh": GELU_FLAX_TANH_EAGER,
        "reference_bf16_tanh": GELU_FLAX_TANH_EAGER,
        "torch_tanh": GELU_TANH_TORCH,
        "fused_tanh": GELU_TANH_TORCH,
        "torch_erf": GELU_ERF_TORCH,
        "fused_erf": GELU_ERF_TORCH,
    },
    "glu_implementation": {
        "reference": GLU_PRODUCT_EAGER,
        "compiled": GLU_PRODUCT_COMPILE,
        "fused_erf_glu": GLU_PRODUCT_COMPILE,
        "compiled_erf_glu": GLU_PRODUCT_COMPILE,
    },
    "rms_norm_implementation": {
        "reference": RMS_NORM_PROVIDER_INHERIT,
        "shared_fp32": RMS_NORM_FP32_EAGER,
    },
    "rotary_embedding_implementation": {
        "reference": ROTARY_PROVIDER_INHERIT,
        "compiled": ROTARY_FP32_COMPILE,
        "fused": ROTARY_FP32_COMPILE,
        "compiled_static": ROTARY_FP32_COMPILE_STATIC,
        "fused_static": ROTARY_FP32_COMPILE_STATIC,
    },
    "gated_residual_implementation": {
        "reference": GATED_RESIDUAL_EAGER,
        "compiled": GATED_RESIDUAL_COMPILE,
        "fused": GATED_RESIDUAL_COMPILE,
    },
    "pixel_normalization_implementation": {
        "reference": PIXEL_NORM_TENSOR_RESCALE_EAGER,
        "fp32_divide": PIXEL_NORM_FP32_DIVIDE_EAGER,
    },
    "vision_attention_scaling_implementation": {
        "tensor_divide": VISION_SCALING_TENSOR_DIVIDE_EAGER,
        "scalar_multiply": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    },
    "text_embedding_scaling_implementation": {
        "tensor_multiply": TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
        "scalar_multiply": TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    },
}


def _validate_mlp_operator_contract(config: Mapping[str, Any], *, required: bool = False) -> None:
    """Validate the retired intermediate split-MLP schema only during migration."""

    version_field = "mlp_operator_contract_version"
    present = _MLP_OPERATOR_FIELDS.intersection(config)
    if not present and version_field not in config:
        if required:
            raise ValueError(
                "Historical action-flow MLP selectors require explicit GELU, GLU, and "
                f"{version_field} declarations; migrate the artifact with split-operator-selection"
            )
        return
    missing = sorted(_MLP_OPERATOR_FIELDS.difference(config))
    if missing:
        raise ValueError(f"Historical MLP migration is missing explicit selectors: {missing}")
    version = config.get(version_field)
    if type(version) is not int or version != _MLP_OPERATOR_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported or missing model.{version_field}: {version!r}; "
            "migrate the artifact with split-operator-selection"
        )
    for field in _MLP_OPERATOR_FIELDS:
        value = config[field]
        if not isinstance(value, str) or value.strip().lower() not in _LEGACY_VALUES[field]:
            raise ValueError(f"Unsupported historical model.{field}: {value!r}")


def legacy_operator_selections_from_fields(fields: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Translate historical field/value names only in the offline migration tool."""

    normalized: dict[str, dict[str, str]] = {}
    for field, value in fields.items():
        name = _LEGACY_FIELD_TO_OPERATOR.get(field, field)
        if name not in OPERATORS:
            continue
        if isinstance(value, Mapping):
            selection = normalize_operator_selection(name, value)
        else:
            raw = str(value).strip().lower()
            try:
                selection = _LEGACY_VALUES[field][raw]
            except KeyError as exc:
                raise ValueError(f"Unsupported legacy {field} value {value!r}") from exc
        normalized[name] = selection.to_dict()
    return normalized


def _migrate_action_representation(value: Any, *, online_policy_contract: str) -> str:
    """Translate source vocabulary only during an explicit offline conversion."""
    raw = str(value).strip().lower()
    if raw in ACTION_REPRESENTATIONS:
        return raw
    if online_policy_contract not in {"navigation", "manipulation"}:
        raise ValueError(f"Unknown online policy contract {online_policy_contract!r}")
    if raw in {"relative", "rel", "delta", "delta_pose"}:
        return "step_delta"
    if raw in {"absolute", "abs", "abs_pose"}:
        return "chunk_anchor" if online_policy_contract == "navigation" else "absolute_target"
    return normalize_action_representation(value)


def _load_norm_contract_module():
    """Load the pure contract helpers without importing the Torch-backed dataset package."""
    path = (
        Path(__file__).resolve().parents[2]
        / "enactive"
        / "data"
        / "trajectory"
        / "sharded"
        / "norm_contract.py"
    )
    spec = importlib.util.spec_from_file_location("_artifact_migration_norm_contract", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load normalization contract helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_NORM_CONTRACT = _load_norm_contract_module()
finalize_norm_stats_contract = _NORM_CONTRACT.finalize_norm_stats_contract


_RETIRED_BRAND = "".join(("x", "nav"))
_PRODUCT_BRAND = "enactive"
_EARLIER_MANIFEST_FILENAME = "vla_metadata_manifest.json"
_EARLIER_DATA_CONFIG_FILENAME = "vla_data_config.yaml"
_EARLIER_NORMALIZATION_FILENAMES = (
    f"{_RETIRED_BRAND}_norm_stats.json",
    f"{_PRODUCT_BRAND}_norm_stats.json",
)
_EARLIER_MARKER_FILENAMES = (
    f".{_RETIRED_BRAND}_ddp_consistent",
    f".{_PRODUCT_BRAND}_ddp_consistent",
)

_PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    POLICY_TOKENIZER_FILENAME,
)
_PROCESSOR_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
)
_RUNTIME_KEYS = (
    "online_policy_contract",
    "trajectory_representation",
    "valid_action_dim",
    "memory_size",
    "understander_memory_size",
    "memory_step",
    "goal_step",
    "action_horizon",
    "key_action_horizon",
    "reduce_action_horizon_stats",
    "understander_sampling",
    "visual_memory",
    "understander_image_resolution",
    "canonical_history_target_path_length_m",
    "state_input_mode",
    "training_compute_precision",
    "parameter_precision",
    "optimizer_precision",
    "embodiment_id",
    "num_inference_steps",
    "policy_tokenizer_file",
)

_RETIRED_PI_OPERATOR_FIELDS = frozenset(
    {
        "pi_operator_contract",
        "understander_attention_implementation",
        "action_projection_compute_dtype",
        "time_embedding_calculation_dtype",
        "time_input_dtype",
        "time_mlp_compute_dtype",
    }
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=path.name)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _basename(value: str) -> str:
    return PureWindowsPath(value).name if "\\" in value else PurePosixPath(value).name


def _is_absolute_path(value: str) -> bool:
    return PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()


def _portable_config_value(value: Any, *, key: str | None = None) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for child_key, child_value in value.items():
            normalized_key = str(child_key).lower()
            if normalized_key in {
                "_name_or_path",
                "name_or_path",
                "architectures",
                "auto_map",
                "source_checkpoint",
                "source_model",
            }:
                continue
            portable = _portable_config_value(child_value, key=str(child_key))
            if portable is not None:
                result[str(child_key)] = portable
        return result
    if isinstance(value, (list, tuple)):
        return [_portable_config_value(item) for item in value]
    if isinstance(value, str) and _is_absolute_path(value):
        normalized_key = str(key or "").lower()
        if normalized_key in {"prompt_path", "prompt_recipe"}:
            return _basename(value)
        if normalized_key in {"processor_path", "tokenizer_path", "text_tokenizer_path"}:
            return "."
        return None
    return value


def _migrate_retired_pi_operator_fields(config: dict[str, Any]) -> None:
    """Rewrite the short-lived Pi selector into current generic config fields.

    Runtime code deliberately does not read these names. The migration tool is
    the only place that understands them, so an old artifact can be rewritten
    once and then loaded by the normal checkpoint path.
    """

    dit_config = config.get("dit_config")
    generator_cfg = dit_config.get("generator_cfg") if isinstance(dit_config, dict) else None
    if not isinstance(generator_cfg, dict):
        generator_cfg = None

    values: dict[str, Any] = {}
    for key in _RETIRED_PI_OPERATOR_FIELDS:
        if key in config:
            values[key] = config.pop(key)
        if generator_cfg is not None and key in generator_cfg:
            values.setdefault(key, generator_cfg.pop(key))

    if not values:
        return

    selector = values.get("pi_operator_contract")
    if selector is not None:
        selector = str(selector).strip().lower().replace("-", "_")
        selector = {
            "layer_aligned": "pi_like",
            "cached_suffix": "pi_like_bf16_mixed",
        }.get(selector, selector)
        if selector not in {"pi_like", "pi_like_bf16_mixed"}:
            raise ValueError(f"Unsupported retired pi_operator_contract value during migration: {selector!r}")

    attention = values.get("understander_attention_implementation")
    if attention is None and selector == "pi_like_bf16_mixed":
        attention = "eager"
    if attention is not None:
        normalized_attention = str(attention).strip().lower().replace("-", "_")
        if normalized_attention in {"flash_attention_2", "flash_attn2", "flashattention2"}:
            normalized_attention = "flash_attention_2"
        if normalized_attention == "eager":
            vlm_config = config.setdefault("vlm_config", {})
            if isinstance(vlm_config, dict):
                current = vlm_config.get("attn_implementation")
                if isinstance(current, dict):
                    attention_map = dict(current)
                else:
                    attention_map = {
                        "": current or "auto",
                        "vision_config": current or "auto",
                    }
                attention_map[""] = "eager"
                attention_map["text_config"] = "eager"
                vlm_config["attn_implementation"] = attention_map
        elif normalized_attention not in {"same_as_mot", "native", "sdpa", "grouped_fp32"}:
            raise ValueError(f"Unsupported retired understander attention value during migration: {attention!r}")


def _migrate_training_rtc_fields(
    config: dict[str, Any],
) -> None:
    """Remove the retired sampling axis and rewrite the earlier Pi RTC fields."""

    dit_config = config.get("dit_config")
    generator_cfg = dit_config.get("generator_cfg") if isinstance(dit_config, dict) else None
    if not isinstance(generator_cfg, dict):
        return

    has_retired_sampling = RETIRED_RTC_SAMPLING_FIELD in generator_cfg
    retired_sampling = generator_cfg.pop(RETIRED_RTC_SAMPLING_FIELD, None)
    if has_retired_sampling and str(retired_sampling).strip().lower() != "uniform":
        raise ValueError(f"{RETIRED_RTC_SAMPLING_FIELD} must be 'uniform' during migration; got {retired_sampling!r}")

    if not LEGACY_PI_TRAINING_RTC_FIELDS.intersection(generator_cfg):
        return
    if config.get("generator_core") != "action_flow":
        raise ValueError(
            "Legacy Pi RTC fields require generator_core='action_flow': "
            f"{sorted(LEGACY_PI_TRAINING_RTC_FIELDS.intersection(generator_cfg))}"
        )

    missing = sorted(LEGACY_PI_TRAINING_RTC_FIELDS.difference(generator_cfg))
    if missing:
        raise ValueError("Legacy Pi RTC migration requires all earlier fields; missing " + ", ".join(missing))

    enabled = generator_cfg.pop("pi0_use_training_rtc")
    max_delay = generator_cfg.pop("rtc_train_max_delay")
    sampling = str(generator_cfg.pop("rtc_train_delay_sampling") or "").strip().lower()
    if not isinstance(enabled, bool):
        raise ValueError("pi0_use_training_rtc must be a boolean")
    if isinstance(max_delay, bool) or not isinstance(max_delay, int):
        raise ValueError("rtc_train_max_delay must be an integer")
    if sampling != "uniform":
        raise ValueError(
            "Only uniform legacy Pi RTC checkpoints can migrate to the shared "
            f"training contract; got rtc_train_delay_sampling={sampling!r}"
        )
    resolved = max_delay if enabled else 0
    if resolved < 0:
        raise ValueError(f"rtc_train_max_delay must be non-negative, got {resolved}")
    current = generator_cfg.get("rtc_training_max_delay_steps")
    if current is not None:
        if isinstance(current, bool) or not isinstance(current, int):
            raise ValueError("rtc_training_max_delay_steps must be an integer")
        if current != resolved:
            raise ValueError(
                "Conflicting legacy and canonical trained-RTC maximum delays: "
                f"rtc_train_max_delay={resolved}, rtc_training_max_delay_steps={current}"
            )
    generator_cfg["rtc_training_max_delay_steps"] = resolved


def _rename_operator_fields(config: dict[str, Any]) -> dict[str, str]:
    """Rename selectors without changing values or accepting conflicting declarations."""
    dit_config = config.get("dit_config")
    if isinstance(dit_config, dict) and isinstance(dit_config.get("generator_cfg"), dict):
        generator = dit_config["generator_cfg"]
        operator_names = set(OPERATOR_FIELD_RENAMES) | set(OPERATOR_FIELD_RENAMES.values())
        misplaced = sorted(operator_names.intersection(generator))
        if misplaced:
            raise ValueError(
                "Cannot infer effective behavior for misplaced operator fields in "
                f"model.dit_config.generator_cfg: {misplaced}; verify model-scope values explicitly"
            )
    changes = {}
    for old, new in OPERATOR_FIELD_RENAMES.items():
        if old in config:
            if new in config and config[new] != config[old]:
                raise ValueError(
                    f"Conflicting operator field names: model.{old}={config[old]!r}, "
                    f"model.{new}={config[new]!r}"
                )
            changes[f"model.{old}"] = f"model.{new}"
    # Validate every conflict before making any mutation.
    for old, new in OPERATOR_FIELD_RENAMES.items():
        if old in config:
            config[new] = config.pop(old)
    return changes


def _rename_operator_values(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Rename values in their owning selectors; never recursively rewrite strings."""
    candidate = deepcopy(config)
    scopes = [("model", candidate)]
    dit_config = candidate.get("dit_config")
    if isinstance(dit_config, dict) and isinstance(dit_config.get("generator_cfg"), dict):
        scopes.append(("model.dit_config.generator_cfg", dit_config["generator_cfg"]))
    changes = {}
    for scope_path, values in scopes:
        for field, value in list(values.items()):
            canonical_field = OPERATOR_FIELD_RENAMES.get(field, field)
            renames = OPERATOR_VALUE_RENAMES.get(canonical_field, {})
            replacement = renames.get(value.strip().lower()) if isinstance(value, str) else None
            if replacement is None:
                continue
            if scope_path != "model" and canonical_field not in _GENERATOR_OPERATOR_VALUE_FIELDS:
                raise ValueError(
                    f"Cannot infer effective behavior for misplaced operator value {scope_path}.{field}={value!r}; "
                    "verify the model-scope selector explicitly"
                )
            values[field] = replacement
            changes[f"{scope_path}.{field}"] = {"before": value, "after": replacement}

    vlm = candidate.get("vlm_config")
    request = vlm.get("attn_implementation") if isinstance(vlm, dict) else None
    choices = request if isinstance(request, dict) else {None: request}
    for scope, value in list(choices.items()):
        replacement = VISION_ATTENTION_VALUE_RENAMES.get(value.strip().lower()) if isinstance(value, str) else None
        if replacement is None:
            continue
        if scope != "vision_config":
            raise ValueError(
                f"Cannot migrate visual attention {value!r} outside "
                "vlm_config.attn_implementation.vision_config; verify its original scope explicitly"
            )
        choices[scope] = replacement
        changes[f"model.vlm_config.attn_implementation.{scope}"] = {"before": value, "after": replacement}
    config.clear()
    config.update(candidate)
    return changes


def _split_mlp_operators(config: dict[str, Any]) -> dict[str, Any]:
    """Split the legacy selector only when its effective arithmetic is known."""
    legacy_field = "mlp_activation_implementation"
    version_field = "mlp_operator_contract_version"
    owned_fields = _MLP_OPERATOR_FIELDS | {legacy_field, version_field}
    dit_config = config.get("dit_config")
    generator = dit_config.get("generator_cfg") if isinstance(dit_config, dict) else None
    if isinstance(generator, dict) and owned_fields.intersection(generator):
        raise ValueError(
            "Cannot infer effective behavior for misplaced MLP operator fields in "
            f"model.dit_config.generator_cfg: {sorted(owned_fields.intersection(generator))}; "
            "verify model-scope declarations explicitly"
        )
    if version_field in config:
        version = config[version_field]
        if type(version) is not int or version != _MLP_OPERATOR_CONTRACT_VERSION:
            raise ValueError(f"Unsupported model.{version_field} during MLP migration: {version!r}")
    has_legacy = legacy_field in config
    if not has_legacy:
        if _MLP_OPERATOR_FIELDS.intersection(config) or version_field in config:
            # New names without versioned provenance cannot establish what an
            # older mixed-selector checkpoint actually executed.
            _validate_mlp_operator_contract(config, required=True)
            return {}
        if config.get("model_type") != "layerwise" or config.get("generator_core") != "action_flow":
            return {}
        # The action-flow constructor's earlier default was the eager tanh
        # activation with an ordinary elementwise gate multiplication.
        legacy = "eager_tanh"
    else:
        raw = config[legacy_field]
        if not isinstance(raw, str):
            raise ValueError(f"Unsupported legacy model.{legacy_field}: {raw!r}")
        legacy = raw.strip().lower()
        legacy = OPERATOR_VALUE_RENAMES[legacy_field].get(legacy, legacy)
    if legacy not in _MLP_OPERATOR_SPLITS:
        raise ValueError(f"Unsupported legacy model.{legacy_field}: {config.get(legacy_field)!r}")

    gelu, glu = _MLP_OPERATOR_SPLITS[legacy]
    resolved = {
        "gelu_implementation": gelu,
        "glu_implementation": glu,
        version_field: _MLP_OPERATOR_CONTRACT_VERSION,
    }
    for field in _MLP_OPERATOR_FIELDS:
        if field in config:
            declared = config[field]
            normalized = declared.strip().lower() if isinstance(declared, str) else declared
            if normalized != resolved[field]:
                raise ValueError(
                    f"Conflicting legacy and split MLP operators: model.{legacy_field}={config[legacy_field]!r} "
                    f"requires {field}={resolved[field]!r}, got {declared!r}"
                )
    # Do not mutate the config before every declaration has been checked.
    before = {field: config[field] for field in sorted(owned_fields) if field in config}
    config.pop(legacy_field, None)
    config.update(resolved)
    return {"before": before, "after": resolved, "used_legacy_default": not has_legacy}


def _migrate_vision_attention(config: dict[str, Any]) -> None:
    """Preserve the old implicit SigLIP arithmetic through offline conversion."""
    from enactive.modeling.components.vlm.attention_config import (
        VISION_ATTENTION_CONTRACT_VERSION,
        validate_vision_attention_contract_version,
    )
    from enactive.modeling.components.vlm.names import resolve_understander_backend_name

    if "operators" not in config or "mlp_activation_implementation" in config:
        _split_mlp_operators(config)
    _rename_operator_values(config)
    _rename_operator_fields(config)
    vlm = config.setdefault("vlm_config", {})
    backend = resolve_understander_backend_name(config.get("understander_backend"), vlm.get("backend"))
    if (
        config.get("model_type") != "layerwise"
        or config.get("generator_core") != "action_flow"
        or backend != "paligemma"
    ):
        raise ValueError(
            "--migrate-vision-attention requires a verified layerwise/action_flow checkpoint with the paligemma backend"
        )
    if "vision_attention_contract_version" in vlm:
        validate_vision_attention_contract_version(vlm)
        return
    request = vlm.get("attn_implementation")
    attention = dict(request) if isinstance(request, dict) else {"": request, "text_config": request}
    current = attention.get("vision_config")
    projection = config.get("vision_qkv_layout", "separate")
    if current in {"native_mha", "eager_input_dtype"}:
        if projection == "packed_mha":
            raise ValueError("Canonical vision attention conflicts with retired packed_mha projection")
        vlm["vision_attention_contract_version"] = VISION_ATTENTION_CONTRACT_VERSION
        return
    if vlm.get("model_path") is not None:
        raise ValueError(
            "Legacy vision attention migration requires an embedded vl_config; "
            "external model_path can override dropout and cannot be migrated implicitly"
        )
    selected = "eager_input_dtype"
    if projection == "packed_mha":
        config["vision_qkv_layout"] = "packed"
        if config.get("vision_attention_scaling_implementation", "tensor_divide") == "scalar_multiply":
            selected = "native_mha"
    attention["vision_config"] = selected
    vlm["attn_implementation"] = attention
    # The old implicit implementation ignored attention dropout even during
    # training. Make that effective behavior explicit, preserving RNG as well.
    if isinstance(vlm.get("vl_config"), dict):
        vlm["vl_config"].setdefault("vision_config", {})["attention_dropout"] = 0.0
    vlm["vision_attention_contract_version"] = VISION_ATTENTION_CONTRACT_VERSION


def migrate_operator_selectors(config: dict[str, Any]) -> None:
    """Translate a previously validated artifact's effective selectors offline."""
    fields = normalize_operators(config.get("operators"))
    dit = config.get("dit_config")
    generator = dit.get("generator_cfg") if isinstance(dit, Mapping) else None

    def add(field: str, value: Any) -> None:
        if value is None:
            return
        translated = legacy_operator_selections_from_fields({field: value})
        name, selection = next(iter(translated.items()))
        selection = normalize_operator_selection(name, selection)
        if name in fields and fields[name] != selection:
            raise ValueError(
                f"Conflicting operator declarations for operators.{name}: "
                f"{fields[name].key!r} and {selection.key!r}"
            )
        fields[name] = selection

    for field in IMPLEMENTATION_FIELDS:
        add(field, config.pop(field, None))
        if isinstance(generator, dict):
            add(field, generator.pop(field, None))
    config.pop("mlp_operator_contract_version", None)
    vlm = config.get("vlm_config")
    if uses_scoped_vision_operator(config) and isinstance(vlm, dict) and isinstance(vlm.get("attn_implementation"), dict):
        attention = vlm["attn_implementation"]
        vision_value = attention.get("vision_config")
        if vision_value is not None:
            from enactive.modeling.components.vlm.attention_config import (
                validate_vision_attention_contract_version,
            )

            validate_vision_attention_contract_version(vlm)
        add("vision_attention_implementation", attention.pop("vision_config", None))
    spec = model_operator_spec(str(config.get("model_type", "")), config.get("generator_core"))
    for field, value in spec.default_operators().items():
        fields.setdefault(field, value)
    if fields or "operators" in config:
        config["operators"] = {
            name: selection.to_dict()
            for name, selection in fields.items()
        }
    validate_saved_operator_config(config)


def _validate_migrated_action_flow_operators(config: Mapping[str, Any]) -> None:
    """Reject backend-incompatible arithmetic before publishing a migrated artifact."""

    if config.get("model_type") != "layerwise" or config.get("generator_core") != "action_flow":
        return
    from enactive.modeling.components.vlm.attention_config import validate_vision_attention_selection
    from enactive.modeling.components.vlm.names import (
        UNDERSTANDER_BACKEND_SPECS,
        resolve_understander_backend_name,
        understander_backend_numerical_capabilities,
    )
    from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER

    vlm = config.get("vlm_config") or {}
    backend = resolve_understander_backend_name(config.get("understander_backend"), vlm.get("backend"))
    capabilities = understander_backend_numerical_capabilities(backend or "auto")
    operators = normalize_operators(config.get("operators"))
    for name, default, capability in (
        ("gelu", GELU_FLAX_TANH_EAGER, "gelu_override"),
        ("glu", GLU_PRODUCT_EAGER, "glu_compiled"),
    ):
        selection = operators[name]
        if selection != default and capability not in capabilities:
            raise ValueError(
                f"Cannot establish effective historical arithmetic for operators.{name}={selection.key!r} "
                f"with understander_backend={backend!r}; a declared backend with capability {capability!r} "
                "is required. Verify the original effective operator before migrating."
            )
    supported = UNDERSTANDER_BACKEND_SPECS.get(backend or "", {}).get(
        "custom_vision_attention_selections",
        (),
    )
    validate_vision_attention_selection(
        operators.get("vision_attention"),
        supported_custom=supported,
        projection=config.get("vision_qkv_layout", "separate"),
        scaling=operators.get("vision_attention_scaling"),
    )


def _migrate_config(
    source: Path,
    *,
    model_family: str,
    migrate_vision_attention: bool = False,
    rename_operator_fields: bool = False,
    rename_operator_values: bool = False,
    split_mlp_operators: bool = False,
    split_operator_selection: bool = False,
    migration_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config_path = source / "config.json"
    source_config = _read_json(config_path)
    reject_unsupported_legacy_identity(source_config, path=config_path)
    config = _portable_config_value(source_config)
    family, generator_core = migrate_model_identity(
        model_family,
        config.get("generator_core"),
        path=config_path,
    )
    config["model_type"] = family
    if generator_core is not None:
        config["generator_core"] = generator_core
    config.pop("architectures", None)
    config.pop("checkpoint_format", None)
    config.pop("checkpoint_version", None)
    config.pop("model_family", None)
    config.pop("model_mode", None)
    _migrate_retired_pi_operator_fields(config)
    _migrate_training_rtc_fields(config)
    offline_migration = (
        migrate_vision_attention
        or rename_operator_fields
        or rename_operator_values
        or split_mlp_operators
        or split_operator_selection
    )
    split_operators = (
        migrate_vision_attention
        or rename_operator_values
        or split_mlp_operators
        or split_operator_selection
    )
    report = {}
    if split_operators and ("operators" not in config or "mlp_activation_implementation" in config):
        report["mlp_operator_split"] = _split_mlp_operators(config)
    if split_operators:
        report["operator_value_renames"] = _rename_operator_values(config)
    if rename_operator_fields or split_operators:
        report["operator_field_renames"] = _rename_operator_fields(config)
    if migrate_vision_attention:
        _migrate_vision_attention(config)
    if offline_migration:
        before = deepcopy(config)
        selection = config.get("operators")
        saved_mlp_fields = _MLP_OPERATOR_FIELDS | {"mlp_operator_contract_version"}
        if (
            not isinstance(selection, dict) or not {"gelu", "glu"}.issubset(selection)
            or saved_mlp_fields.intersection(config)
        ):
            _validate_mlp_operator_contract(config)
        migrate_operator_selectors(config)
        _validate_migrated_action_flow_operators(config)
        if config != before:
            report["operator_selection_split"] = {"operators": config.get("operators", {})}
    else:
        reject_retired_operator_fields(config)
        validate_saved_operator_config(config)
    prompt_path = config.get("prompt_path")
    if isinstance(prompt_path, str):
        config["prompt_path"] = _basename(prompt_path)
    checkpoint_model_family(config)
    if migration_report is not None:
        migration_report.update(report)
    return config


def _migrate_action_tokenizer(source: Path) -> dict[str, Any] | None:
    path = source / "action_tokenizer_config.json"
    if not path.is_file():
        return None
    raw_payload = _read_json(path)
    payload = _portable_config_value(raw_payload)
    tokenizer_type = str(payload.get("type", "")).strip().lower()
    source_bpe_dir = raw_payload.get("bpe_dir")
    source_bpe_asset = raw_payload.get("bpe_asset")
    payload.pop("bpe_dir", None)
    payload.pop("bpe_asset", None)
    if tokenizer_type == "pi_fast":
        if source_bpe_asset is not None:
            payload["bpe_asset"] = validate_bpe_asset(str(source_bpe_asset))
        elif source_bpe_dir is not None:
            payload["bpe_asset"] = bpe_asset_from_directory(str(source_bpe_dir))
        else:
            raise ValueError(
                "pi_fast source checkpoint has no BPE asset identity; register a portable bpe_asset before migration"
            )
    elif source_bpe_asset is not None or source_bpe_dir is not None:
        raise ValueError(f"BPE assets are only valid for pi_fast checkpoint tokenizers; got type={tokenizer_type!r}")
    prompt = payload.pop("prompt_path", None)
    if isinstance(prompt, str):
        payload["prompt_recipe"] = _basename(prompt)
    elif isinstance(payload.get("prompt_recipe"), str):
        payload["prompt_recipe"] = _basename(payload["prompt_recipe"])
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=path.name)
    return payload


def _migrate_normalization_value(value: Any) -> Any:
    retired_contract = f"__{_RETIRED_BRAND}_norm_stats_contract__"
    product_contract = f"__{_PRODUCT_BRAND}_norm_stats_contract__"
    retired_artifact = f"__{_RETIRED_BRAND}_norm_stats_artifact__"
    product_artifact = f"__{_PRODUCT_BRAND}_norm_stats_artifact__"
    key_map = {
        retired_contract: "__normalization_contract__",
        product_contract: "__normalization_contract__",
        retired_artifact: "__normalization_artifact__",
        product_artifact: "__normalization_artifact__",
    }
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, child in value.items():
            normalized_key = key_map.get(str(key).lower(), str(key))
            if normalized_key.lower() in {
                "dataset_config_path",
                "dataset_path",
                "source_path",
                "source_checkpoint",
            }:
                continue
            migrated_child = _migrate_normalization_value(child)
            if normalized_key == "__normalization_contract__":
                if not isinstance(migrated_child, dict) or not isinstance(migrated_child.get("spec"), dict):
                    raise ValueError("Normalization contract is missing its spec object")
                migrated_child = finalize_norm_stats_contract(migrated_child["spec"])
            result[normalized_key] = migrated_child
        return result
    if isinstance(value, list):
        return [_migrate_normalization_value(item) for item in value]
    if isinstance(value, str):
        lowered = value.lower()
        if "pipeline" in lowered and (_RETIRED_BRAND in lowered or _PRODUCT_BRAND in lowered):
            return "post_transform_normalization_v1"
        if _is_absolute_path(value):
            return None
    return value


def _load_normalization(source: Path) -> dict[str, Any] | None:
    candidates = [source / NORMALIZATION_FILENAME]
    candidates.extend(source / name for name in _EARLIER_NORMALIZATION_FILENAMES)
    for path in candidates:
        if path.is_file():
            payload = _migrate_normalization_value(_read_json(path))
            assert_brand_neutral_checkpoint_payload(payload, artifact_name=NORMALIZATION_FILENAME)
            return payload
    return None


def _load_external_data_config(source: Path) -> dict[str, Any]:
    path = source / _EARLIER_DATA_CONFIG_FILENAME
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        return {}
    return _migrate_data_config_contract(payload)


def _migrate_data_config_contract(payload: dict[str, Any]) -> dict[str, Any]:
    """Upgrade earlier routing into the source-adapter contract."""

    migrated = dict(payload)
    raw_backend = str(migrated.get("backend", "")).strip().lower()
    raw_kind = str(migrated.get("sample_kind", "")).strip().lower()
    adapter_names = {
        "vln_ce": "vln_ce_pose",
        "habitat_pose_only": "habitat_discrete_pose",
        "continuous_pose_only": "continuous_pose",
        "point_nav_pose_only": "point_goal_pose",
        "libero_panda": "libero_joint_action",
        "dagger_jsonl": "dagger_replay",
    }
    entries = []
    for raw_entry in migrated.get("datasets", []):
        if not isinstance(raw_entry, dict):
            entries.append(raw_entry)
            continue
        entry = dict(raw_entry)
        entry_backend = str(entry.get("backend", raw_backend)).strip().lower()
        entry_kind = str(entry.get("kind", entry.get("sample_kind", raw_kind))).strip().lower()
        profile = (
            entry.get("adapter")
            or entry.get("profile")
            or entry.get("dataset_type")
            or entry.get("config")
            or entry.get("gr00t_config")
        )
        is_dagger = str(entry.get("type", "")).lower() == "dagger_jsonl" or str(profile).lower() == "dagger_jsonl"
        if entry_kind == "vqa" or entry_backend == "vqa_dataset":
            entry["adapter"] = "vqa_jsonl"
            entry.pop("backend", None)
            entry.pop("sample_kind", None)
            entry.pop("kind", None)
            entries.append(entry)
            continue
        if entry_backend in {"openpi_lerobot", "openpi"}:
            profile = profile or "libero_panda"
        profile_key = "dagger_jsonl" if is_dagger else str(profile or "").strip().lower()
        entry["adapter"] = adapter_names.get(profile_key, profile_key)
        for key in (
            "backend",
            "dataset_backend",
            "dataset_type",
            "config",
            "gr00t_config",
            "sample_kind",
            "kind",
            "profile",
            "storage",
            "execution",
            "type",
            "weight",
        ):
            entry.pop(key, None)
        entries.append(entry)
    migrated["datasets"] = entries
    migrated.pop("backend", None)
    migrated.pop("sample_kind", None)
    return migrated


def _is_path_value(value: str, *, key: str | None) -> bool:
    normalized_key = str(key or "").strip().lower()
    return bool(
        _is_absolute_path(value)
        or "/" in value
        or "\\" in value
        or normalized_key.endswith(("_path", "_dir", "_root", "_file"))
        or normalized_key in {"path", "dir", "root", "file"}
    )


def _path_prefix_matches(value: str, prefix: str) -> bool:
    windows_style = bool(
        "\\" in value or "\\" in prefix or re.match(r"^[A-Za-z]:", value) or re.match(r"^[A-Za-z]:", prefix)
    )
    comparable_value = value.casefold() if windows_style else value
    comparable_prefix = prefix.casefold() if windows_style else prefix
    if comparable_value == comparable_prefix:
        return True
    if not comparable_value.startswith(comparable_prefix):
        return False
    if prefix.endswith(("/", "\\")):
        return True
    return value[len(prefix) : len(prefix) + 1] in {"/", "\\"}


def _mapped_path(value: str, path_map: Mapping[str, str]) -> str:
    for old_prefix, new_prefix in sorted(path_map.items(), key=lambda item: len(item[0]), reverse=True):
        if _path_prefix_matches(value, old_prefix):
            return new_prefix + value[len(old_prefix) :]
    if _RETIRED_BRAND in value.casefold():
        raise ValueError(f"An earlier-product data path requires an explicit --path-map OLD=NEW: {value}")
    return value


def _external_config_value(
    value: Any,
    *,
    path_map: Mapping[str, str],
    key: str | None = None,
) -> Any:
    if isinstance(value, dict):
        return {
            _external_config_value(map_key, path_map=path_map): _external_config_value(
                child,
                path_map=path_map,
                key=str(map_key),
            )
            for map_key, child in value.items()
        }
    if isinstance(value, list):
        return [_external_config_value(item, path_map=path_map, key=key) for item in value]
    if not isinstance(value, str):
        return value
    if _is_path_value(value, key=key):
        return _mapped_path(value, path_map)

    def replacement(match: re.Match[str]) -> str:
        token = match.group(0)
        return "Enactive" if token[:1].isupper() else _PRODUCT_BRAND

    return re.sub(re.escape(_RETIRED_BRAND), replacement, value, flags=re.IGNORECASE)


def _parse_path_map(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        old_prefix, separator, new_prefix = value.partition("=")
        if not separator or not old_prefix or not new_prefix:
            raise argparse.ArgumentTypeError(f"Invalid --path-map {value!r}; expected a non-empty OLD=NEW mapping")
        existing = result.get(old_prefix)
        if existing is not None and existing != new_prefix:
            raise argparse.ArgumentTypeError(f"Conflicting --path-map values for {old_prefix!r}")
        result[old_prefix] = new_prefix
    return result


def _manifest_runtime(
    source: Path,
    *,
    config: dict[str, Any],
    action_tokenizer: dict[str, Any] | None,
    normalization_present: bool,
    preserve_current_runtime: bool = False,
) -> tuple[dict[str, Any], int | None]:
    current_path = source / CHECKPOINT_MANIFEST_FILENAME
    current = _read_json(current_path) if current_path.is_file() else {}
    reject_unsupported_legacy_identity(current, path=current_path)
    current_runtime = current.get("runtime")
    if not isinstance(current_runtime, dict):
        current_runtime = {}
    if preserve_current_runtime and current_runtime.get("artifact_stage") is not None:
        # This tool exports inference weights. Keep the authoritative policy
        # runtime, including explicit nulls, without requiring resume weights.
        runtime = dict(current_runtime)
        runtime.pop("training_model_state_required", None)
        return runtime, current.get("global_step")
    earlier_path = source / _EARLIER_MANIFEST_FILENAME
    earlier = _read_json(earlier_path) if earlier_path.is_file() else {}
    reject_unsupported_legacy_identity(earlier, path=earlier_path)
    data_config = _load_external_data_config(source)
    runtime: dict[str, Any] = {}
    for key in _RUNTIME_KEYS:
        value = current_runtime.get(key)
        if value is None:
            value = earlier.get(key)
        if value is None:
            value = data_config.get(key)
        if value is None:
            value = config.get(key)
        if value is not None:
            runtime[key] = value

    if action_tokenizer:
        for key in ("understander_memory_size", "state_input_mode"):
            if action_tokenizer.get(key) is not None:
                runtime[key] = action_tokenizer[key]
        if runtime.get("action_horizon") is None:
            runtime["action_horizon"] = action_tokenizer.get("H_fut")

    canonical = data_config.get("canonical_action")
    if runtime.get("canonical_history_target_path_length_m") is None and isinstance(canonical, dict):
        if canonical.get("enabled", True):
            runtime["canonical_history_target_path_length_m"] = canonical.get("target_path_length_m")
    if runtime.get("canonical_history_target_path_length_m") is None:
        runtime["canonical_history_target_path_length_m"] = data_config.get("traj_align_length_m")

    if runtime.get("reduce_action_horizon_stats") is None:
        earlier_backend = str(earlier.get("backend") or "").lower()
        runtime["reduce_action_horizon_stats"] = bool(
            normalization_present
            and earlier_backend in {f"{_RETIRED_BRAND}_dataset", _PRODUCT_BRAND + "_dataset", "mixed"}
        )
    if runtime.get("trajectory_representation") is not None:
        runtime["trajectory_representation"] = _migrate_action_representation(
            runtime["trajectory_representation"],
            online_policy_contract=str(runtime.get("online_policy_contract") or "navigation"),
        )
    runtime.setdefault("embodiment_id", 0)
    runtime.setdefault("num_inference_steps", 4)
    runtime = {key: value for key, value in runtime.items() if value is not None}
    return runtime, current.get("global_step", earlier.get("global_step"))


def _coerce_global_step(value: Any, *, source: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{source} global_step must be a non-negative integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} global_step must be a non-negative integer") from exc
    if result < 0 or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{source} global_step must be a non-negative integer")
    return result


def _resolve_global_step(
    source: Path,
    *,
    override: int | None,
    earlier_manifest_value: Any,
) -> int | None:
    candidates: dict[str, int] = {}
    explicit = _coerce_global_step(override, source="--global-step")
    if explicit is not None:
        candidates["--global-step"] = explicit
    manifest_step = _coerce_global_step(earlier_manifest_value, source=_EARLIER_MANIFEST_FILENAME)
    if manifest_step is not None:
        candidates[_EARLIER_MANIFEST_FILENAME] = manifest_step
    trainer_state_path = source / "trainer_state.json"
    if trainer_state_path.is_file():
        trainer_state = _read_json(trainer_state_path)
        trainer_step = _coerce_global_step(trainer_state.get("global_step"), source=trainer_state_path.name)
        if trainer_step is not None:
            candidates[trainer_state_path.name] = trainer_step

    distinct_steps = set(candidates.values())
    if len(distinct_steps) > 1:
        detail = ", ".join(f"{name}={value}" for name, value in candidates.items())
        raise ValueError(f"Conflicting checkpoint global_step sources: {detail}")
    return next(iter(distinct_steps), None)


def _weight_files(source: Path) -> list[Path]:
    index = source / "model.safetensors.index.json"
    single = source / "model.safetensors"
    model_files = {path.name: path for path in source.glob("model*.safetensors") if path.is_file()}

    if index.is_file():
        if single.is_file():
            raise ValueError(
                "Source checkpoint has ambiguous safetensors weights: both "
                "model.safetensors and model.safetensors.index.json exist"
            )
        payload = _read_json(index)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Safetensors index requires a non-empty weight_map: {index}")
        indexed_shards: set[str] = set()
        for tensor_name, raw_filename in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise ValueError(f"Safetensors index contains an invalid tensor name: {index}")
            if not isinstance(raw_filename, str) or not raw_filename.strip():
                raise ValueError(f"Safetensors index weight_map[{tensor_name!r}] must be a local filename")
            filename = raw_filename.strip()
            if (
                PurePosixPath(filename).is_absolute()
                or PureWindowsPath(filename).is_absolute()
                or PurePosixPath(filename).name != filename
                or PureWindowsPath(filename).name != filename
                or not filename.endswith(".safetensors")
            ):
                raise ValueError(
                    f"Safetensors index weight_map[{tensor_name!r}] is not a local safetensors filename: {filename!r}"
                )
            indexed_shards.add(filename)

        missing = sorted(
            name for name in indexed_shards if name not in model_files or model_files[name].stat().st_size == 0
        )
        if missing:
            raise ValueError(f"Safetensors index references missing or empty shards: {missing}")
        actual_shards = set(model_files)
        if actual_shards != indexed_shards:
            raise ValueError(
                "Source safetensors files do not exactly match the weight index: "
                f"files={sorted(actual_shards)}, indexed={sorted(indexed_shards)}"
            )
        return [model_files[name] for name in sorted(indexed_shards)] + [index]

    if not model_files:
        raise FileNotFoundError(
            "No safetensors inference weights found in "
            f"{source}; opaque pickle weights are not accepted by the portable ABI"
        )
    if set(model_files) != {single.name} or single.stat().st_size == 0:
        raise ValueError(
            "An unindexed source checkpoint must contain exactly one non-empty "
            f"model.safetensors file; found={sorted(model_files)}"
        )
    return [single]


def _copy_or_link(source: Path, target: Path, *, link_large: bool) -> None:
    source = source.resolve(strict=True)
    if link_large:
        relative_target = os.path.relpath(source, start=target.parent.resolve())
        matches = forbidden_checkpoint_brand_fragments(relative_target)
        if matches:
            raise ValueError(
                f"Relative checkpoint link would contain forbidden fragments {list(matches)}: {relative_target}"
            )
        target.symlink_to(relative_target)
    else:
        shutil.copy2(source, target)


def _verify_text_artifacts(output: Path) -> None:
    for path in output.iterdir():
        if path.suffix.lower() not in {".json", ".txt", ".jinja"}:
            continue
        text = path.read_text(encoding="utf-8", errors="strict")
        matches = forbidden_checkpoint_brand_fragments(text)
        if matches:
            raise ValueError(f"{path.name} contains forbidden fragments: {list(matches)}")


def _write_external_config(path: Path, payload: dict[str, Any]) -> None:
    text = yaml.safe_dump(payload, sort_keys=False)
    if _RETIRED_BRAND in text.casefold():
        raise ValueError("External data config still contains an earlier-product fragment")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_no_replace(source: Path, target: Path) -> None:
    publish_path_no_replace(source, target)


def _has_local_processor_assets(root: Path) -> bool:
    return (
        (root / "preprocessor_config.json").is_file()
        and (root / "tokenizer_config.json").is_file()
        and any((root / name).is_file() for name in _PROCESSOR_TOKENIZER_FILES)
    )


def migrate_checkpoint(
    source: Path,
    output: Path,
    *,
    model_family: str,
    external_data_config: Path | None,
    link_large: bool,
    global_step: int | None = None,
    path_map: Mapping[str, str] | None = None,
    visual_history: dict[str, Any] | None = None,
    migrate_vision_attention: bool = False,
    rename_operator_fields: bool = False,
    rename_operator_values: bool = False,
    split_mlp_operators: bool = False,
    split_operator_selection: bool = False,
) -> dict[str, Any]:
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser().resolve(strict=False)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if forbidden_checkpoint_brand_fragments(output.name):
        raise ValueError(f"Checkpoint directory name is not brand-neutral: {output.name}")

    external_path = (
        external_data_config.expanduser().resolve(strict=False) if external_data_config is not None else None
    )
    if external_path is not None:
        if external_path.exists() or external_path.is_symlink():
            raise FileExistsError(f"External data config already exists: {external_path}")
        try:
            external_path.relative_to(output)
        except ValueError:
            pass
        else:
            raise ValueError("External data config must be outside the checkpoint directory")

    temp = output.with_name(f".{output.name}.migrating-{os.getpid()}")
    if temp.exists() or temp.is_symlink():
        raise FileExistsError(f"Temporary output already exists: {temp}")
    external_temp = (
        external_path.with_name(f".{external_path.name}.migrating-{os.getpid()}") if external_path is not None else None
    )
    if external_temp is not None and (external_temp.exists() or external_temp.is_symlink()):
        raise FileExistsError(f"Temporary external config already exists: {external_temp}")

    normalized_path_map = dict(path_map or {})
    for old_prefix, new_prefix in normalized_path_map.items():
        if not isinstance(old_prefix, str) or not old_prefix:
            raise ValueError("path_map keys must be non-empty strings")
        if not isinstance(new_prefix, str) or not new_prefix:
            raise ValueError("path_map values must be non-empty strings")

    published_output = False
    published_external = False
    operator_rename_report = {}
    # Earlier operator repair flags are explicit offline migrations too. An
    # intermediate schema is useful for validation but cannot be published.
    split_operator_selection = (
        split_operator_selection or migrate_vision_attention or rename_operator_fields
        or rename_operator_values or split_mlp_operators
    )
    temp.mkdir(parents=True)
    try:
        config = _migrate_config(
            source,
            model_family=model_family,
            migrate_vision_attention=migrate_vision_attention,
            rename_operator_fields=rename_operator_fields,
            rename_operator_values=rename_operator_values,
            split_mlp_operators=split_mlp_operators,
            split_operator_selection=split_operator_selection,
            migration_report=operator_rename_report,
        )
        model_family = config["model_type"]
        action_tokenizer = _migrate_action_tokenizer(source)
        normalization = _load_normalization(source)
        runtime, earlier_global_step = _manifest_runtime(
            source,
            config=config,
            action_tokenizer=action_tokenizer,
            normalization_present=normalization is not None,
            preserve_current_runtime=split_operator_selection,
        )
        config.pop("online_policy_contract", None)
        prompt = resolve_checkpoint_prompt_resource(source, repo_root=Path(__file__).resolve().parents[2])
        if prompt is not None:
            prompt_name = write_checkpoint_prompt_resource(temp, prompt[0])
            config["prompt_path"] = prompt_name
            if action_tokenizer is not None and "prompt_recipe" in action_tokenizer:
                action_tokenizer["prompt_recipe"] = prompt_name
        from enactive.core.config.visual_memory import normalize_visual_memory_config

        memory = dict(config.get("visual_memory") or runtime.get("visual_memory") or {})
        if visual_history is not None:
            required = {"num_frames", "views", "sampling"}
            if not isinstance(visual_history, dict) or not required.issubset(visual_history):
                raise ValueError("--visual-history requires explicit num_frames, views and sampling")
            memory["history"] = visual_history
        if runtime.get("understander_sampling") is not None and memory.get("history") is None:
            raise ValueError(
                "Legacy history requires a verified --visual-history contract; "
                "frame count and views will not be inferred from the prompt"
            )
        runtime.pop("understander_sampling", None)
        if memory:
            config["visual_memory"] = normalize_visual_memory_config(memory)
            runtime["visual_memory"] = config["visual_memory"]

        resolved_global_step = _resolve_global_step(
            source,
            override=global_step,
            earlier_manifest_value=earlier_global_step,
        )
        runtime = {**runtime, "artifact_stage": "converted_policy"}
        manifest: dict[str, Any] = {
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "version": CHECKPOINT_MANIFEST_VERSION,
            "model_family": model_family,
            "metadata_file": VLA_METADATA_FILENAME,
            "normalization_file": NORMALIZATION_FILENAME if normalization is not None else None,
            "runtime": runtime,
        }
        if resolved_global_step is not None:
            manifest["global_step"] = resolved_global_step
        if prompt is not None:
            manifest["prompt_resource_file"] = PROMPT_RESOURCE_FILENAME
        manifest = {key: value for key, value in manifest.items() if value is not None}

        _write_json(temp / "config.json", config)
        if action_tokenizer is not None:
            _write_json(temp / "action_tokenizer_config.json", action_tokenizer)
        if normalization is not None:
            _write_json(temp / NORMALIZATION_FILENAME, normalization)

        metadata_path = source / VLA_METADATA_FILENAME
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Source checkpoint is missing required metadata sidecar: {metadata_path}")
        metadata = _read_json(metadata_path)
        _write_json(temp / VLA_METADATA_FILENAME, metadata)

        for filename in _PROCESSOR_FILES:
            path = source / filename
            if path.is_file():
                shutil.copy2(path.resolve(strict=True), temp / filename)
        vlm_config = config.get("vlm_config")
        local_processor = isinstance(vlm_config, dict) and vlm_config.get("processor_path") == "."
        if local_processor and not _has_local_processor_assets(temp):
            raise FileNotFoundError(
                "Checkpoint declares checkpoint-local processor_path='.' but is missing "
                "processor/tokenizer assets; repair the source artifact before migration"
            )
        for path in _weight_files(source):
            _copy_or_link(path, temp / path.name, link_large=link_large)
        if any((source / name).exists() for name in _EARLIER_MARKER_FILENAMES):
            (temp / ".ddp_consistent").write_text("ok\n", encoding="ascii")

        if external_path is not None:
            data_config = _load_external_data_config(source)
            data_config.pop("understander_sampling", None)
            if data_config:
                external_path.parent.mkdir(parents=True, exist_ok=True)
                _write_external_config(
                    external_temp,
                    _external_config_value(
                        data_config,
                        path_map=normalized_path_map,
                    ),
                )

        # Publish the manifest last inside the temporary directory so no
        # intermediate state claims sidecars that have not been written yet.
        _write_json(temp / CHECKPOINT_MANIFEST_FILENAME, manifest)
        validate_checkpoint_manifest(
            manifest,
            config_payload=config,
            checkpoint_dir=temp,
        )
        _verify_text_artifacts(temp)
        finalize_policy_checkpoint(temp, purpose="load")
        if external_temp is not None and external_temp.exists():
            _publish_no_replace(external_temp, external_path)
            published_external = True
        _publish_no_replace(temp, output)
        published_output = True
    except Exception:
        if published_output:
            shutil.rmtree(output, ignore_errors=True)
        if published_external and external_path is not None:
            external_path.unlink(missing_ok=True)
        if external_temp is not None:
            external_temp.unlink(missing_ok=True)
        shutil.rmtree(temp, ignore_errors=True)
        raise

    return {
        "source": str(source),
        "output": str(output),
        "model_family": model_family,
        "runtime": runtime,
        "weights_linked": bool(link_large),
        "global_step": resolved_global_step,
        "external_data_config": str(external_path) if published_external else None,
        **operator_rename_report,
        **(
            {
                "vision_attention_migration": {
                    "before": _read_json(source / "config.json").get("vlm_config"),
                    "after": config["vlm_config"],
                }
            }
            if migrate_vision_attention
            else {}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-family", required=True)
    parser.add_argument(
        "--rename-operator-fields",
        action="store_true",
        help="Translate retired projection/scaling fields and publish the current operator schema; "
        "preserve values and source files, and reject conflicting old/new declarations. "
        "Use --rename-operator-values if values also use retired names.",
    )
    parser.add_argument(
        "--rename-operator-values",
        action="store_true",
        help="Rename retired operator values and fields in their owning configuration scopes; "
        "includes --split-mlp-operators and publishes the current operator schema.",
    )
    parser.add_argument(
        "--split-mlp-operators",
        action="store_true",
        help="Split the retired combined MLP selector into explicit GELU and GLU selections; "
        "includes operator field/value renames and preserves the source artifact and weights.",
    )
    parser.add_argument(
        "--split-operator-selection",
        action="store_true",
        help="Migrate explicit operator selections to versioned numerics/backend pairs. "
        "Combine with the earlier migration flags when the source predates their contracts.",
    )
    parser.add_argument(
        "--migrate-vision-attention",
        action="store_true",
        help="Preserve the old action-flow SigLIP override and packed_mha behavior "
        "as explicit vision attention, including operator field/value renames and --split-mlp-operators; "
        "source files remain unchanged.",
    )
    parser.add_argument("--external-data-config", type=Path)
    parser.add_argument(
        "--visual-history",
        type=json.loads,
        help="Verified JSON history contract with num_frames, views and sampling; never inferred.",
    )
    parser.add_argument(
        "--global-step",
        type=int,
        help=(
            "Override the migrated global step. Otherwise the earlier manifest and then "
            "trainer_state.json are consulted."
        ),
    )
    parser.add_argument(
        "--path-map",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help=("Explicitly rewrite a data-path prefix in the externalized config. Repeat for multiple prefixes."),
    )
    link_group = parser.add_mutually_exclusive_group()
    link_group.add_argument(
        "--copy-large",
        action="store_true",
        help="Copy weight files into the self-contained output (the default).",
    )
    link_group.add_argument(
        "--link-large",
        action="store_true",
        help="Create relative links to source weight files; output is not self-contained.",
    )
    args = parser.parse_args()
    result = migrate_checkpoint(
        args.source,
        args.output,
        model_family=args.model_family,
        external_data_config=args.external_data_config,
        link_large=args.link_large,
        global_step=args.global_step,
        path_map=_parse_path_map(args.path_map),
        visual_history=args.visual_history,
        migrate_vision_attention=args.migrate_vision_attention,
        rename_operator_fields=args.rename_operator_fields,
        rename_operator_values=args.rename_operator_values,
        split_mlp_operators=args.split_mlp_operators,
        split_operator_selection=args.split_operator_selection,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
