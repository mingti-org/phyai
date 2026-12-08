from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Dict, Optional

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.modeling.models.common.flow_matching_config import find_retired_training_rtc_fields
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORES,
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    ConditionedAssembly,
    resolve_conditioned_assembly,
    validate_conditioned_guidance_scale,
)
from enactive.modeling.models.conditioned.generator_config import (
    cross_attention_dit_defaults,
    default_attention_heads,
    joint_attention_dit_defaults,
)

DEFAULT_NUM_LATENT_TOKENS = 4


def conditioned_structure_mapping(value, *, field: str) -> dict:
    """Decode the same structure from YAML mappings or CLI JSON."""
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field} must be a JSON object: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return deepcopy(value)


_INFERRED_DIMENSIONS = {
    "bridge_config.vlm_hidden_dim",
    "bridge_config.q_former_num_heads",
    "dit_config.q_former_heads",
    "dit_config.generator_cfg.und_embedding_dim",
    "dit_config.generator_cfg.max_state_dim",
    "dit_config.generator_cfg.diffusion_model_cfg.cross_attention_dim",
    "dit_config.generator_cfg.vl_self_attention_cfg.num_attention_heads",
    "dit_config.generator_cfg.vl_self_attention_cfg.attention_head_dim",
}


def conditioned_structure_overrides(value: Any, *, field: str) -> dict:
    """A null inferred dimension makes no shape assertion when building or reloading."""
    def explicit(mapping: dict, prefix: str) -> dict:
        result = {}
        for key, child in mapping.items():
            path = f"{prefix}.{key}"
            if child is None and path in _INFERRED_DIMENSIONS:
                continue
            result[key] = explicit(child, path) if isinstance(child, dict) else child
        return result

    return explicit(conditioned_structure_mapping(value, field=field), field)


def merge_conditioned_structure(base: dict, updates: dict) -> dict:
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_conditioned_structure(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def require_conditioned_structure_match(actual: dict, requested: dict, *, path: str) -> None:
    """A loaded tensor structure cannot be changed by editing its metadata."""
    for key, value in requested.items():
        field = f"{path}.{key}" if path else key
        existing = actual.get(key)
        if isinstance(existing, (tuple, list)) and isinstance(value, (tuple, list)):
            existing, value = list(existing), list(value)
        if isinstance(value, dict) and isinstance(existing, dict):
            require_conditioned_structure_match(existing, value, path=field)
        elif existing != value:
            raise ValueError(
                f"{field} conflicts with the checkpoint structure: "
                f"checkpoint={existing!r}, requested={value!r}. "
                "Use a new initialization checkpoint to change the model structure."
            )


def conditioned_bridge_defaults() -> dict[str, Any]:
    return {
        "q_former_num_heads": None,
        "q_former_num_layers": 2,
        "q_former_dropout": 0.1,
    }


def resolve_conditioned_bridge_config(vlm_hidden_dim: int, bridge_config: dict | None) -> dict:
    requested = conditioned_structure_overrides(bridge_config, field="bridge_config")
    bridge = {**conditioned_bridge_defaults(), "vlm_hidden_dim": vlm_hidden_dim}
    if "vlm_hidden_dim" in requested:
        require_conditioned_structure_match(bridge, {"vlm_hidden_dim": requested["vlm_hidden_dim"]}, path="bridge_config")
    bridge.update(requested)
    if bridge["q_former_num_heads"] is None:
        bridge["q_former_num_heads"] = default_attention_heads(vlm_hidden_dim)
    return bridge


class ConditionedConfig(EnactiveConfig):
    """Conditioned-mode config: shared Enactive fields plus bridge/projector fields."""

    model_type = "conditioned"
    checkpoint_family = "conditioned"

    @classmethod
    def model_yaml_variants(cls) -> tuple[dict[str, str], ...]:
        """Match every explicit core before the unselected cross-core profile."""
        return (*({"conditioned_action_core": core} for core in sorted(CONDITIONED_ACTION_CORES)), {})

    @classmethod
    def model_yaml_defaults(cls, **selectors: str) -> dict[str, Any]:
        """Expand only the selected fresh core and its condition bridge."""
        defaults = super().model_yaml_defaults(**selectors)
        action_core = defaults["conditioned_action_core"]
        structure_defaults = {
            CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT: cross_attention_dit_defaults,
            CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT: joint_attention_dit_defaults,
        }
        defaults["model_type"] = cls.model_type
        defaults["dit_config"] = structure_defaults[action_core]()
        defaults["bridge_config"] = conditioned_bridge_defaults()
        return defaults

    def __init__(
        self,
        action_horizon: int | None = None,
        bridge_config: Dict = None,
        conditioned_action_core: str | None = None,
        conditioned_condition_source: str | None = None,
        conditioned_condition_projector: str | None = None,
        conditioned_condition_layer_index: int = -1,
        conditioned_condition_visual_layer_index: int | None = None,
        num_latent_tokens: int = DEFAULT_NUM_LATENT_TOKENS,
        bridge_use_per_token_output_proj: bool = True,
        bridge_use_two_stream: Optional[bool] = None,
        **kwargs,
    ):
        dit_config = conditioned_structure_mapping(kwargs.get("dit_config"), field="dit_config")
        if "conditioned_visual_source" in kwargs:
            raise ValueError(
                "conditioned_visual_source is retired; generator image consumption is an "
                "intrinsic capability of conditioned_action_core"
            )
        if "bridge_visual_layer_index" in kwargs:
            raise ValueError(
                "bridge_visual_layer_index is retired; use "
                "conditioned_condition_visual_layer_index"
            )
        if "generator_type" in dit_config:
            raise ValueError(
                "dit_config.generator_type is retired; migrate the checkpoint to the three "
                "top-level Conditioned assembly fields"
            )
        bridge_config = conditioned_structure_mapping(bridge_config, field="bridge_config")
        assert_brand_neutral_checkpoint_payload(
            {"bridge_config": bridge_config}, artifact_name="conditioned config"
        )
        if "bridge_type" in bridge_config:
            raise ValueError(
                "bridge_config.bridge_type is retired; use conditioned_condition_projector"
            )
        assembly = resolve_conditioned_assembly(
            action_core=conditioned_action_core,
            condition_source=conditioned_condition_source,
            condition_projector=conditioned_condition_projector,
        )
        if assembly.requires_latent_tokens and conditioned_condition_visual_layer_index is not None:
            raise ValueError(
                "conditioned_condition_visual_layer_index only applies to "
                "conditioned_condition_source='understander_hidden_states'"
            )
        generator_cfg = conditioned_structure_mapping(dit_config.get("generator_cfg"), field="dit_config.generator_cfg")
        validate_conditioned_guidance_scale(assembly.action_core, generator_cfg.get("cfg_scale"))
        if assembly.action_core == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT:
            generator_cfg["cfg_scale"] = 1.0
        retired_rtc_fields = find_retired_training_rtc_fields(kwargs, dit_config, generator_cfg)
        if retired_rtc_fields:
            raise ValueError(
                "Retired training RTC fields are not accepted by Conditioned runtime code: "
                f"{retired_rtc_fields}. Use rtc_training_max_delay_steps; "
                "migrate old checkpoints with tools/checkpoint/migrate_artifact_schema.py."
            )
        nested_horizon = generator_cfg.get("action_horizon")
        resolved_horizon = int(
            action_horizon
            if action_horizon is not None
            else (nested_horizon if nested_horizon is not None else 32)
        )
        if resolved_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {resolved_horizon}")
        if action_horizon is not None and nested_horizon is not None:
            if int(action_horizon) != int(nested_horizon):
                raise ValueError(
                    "Conflicting top-level and generator action_horizon values: "
                    f"{action_horizon!r} != {nested_horizon!r}"
                )
        generator_cfg["action_horizon"] = resolved_horizon
        dit_config["generator_cfg"] = generator_cfg
        kwargs["dit_config"] = dit_config
        super().__init__(**kwargs)
        self.action_horizon = resolved_horizon
        self.bridge_config = bridge_config
        for key, value in assembly.to_config_dict().items():
            setattr(self, key, value)
        if isinstance(num_latent_tokens, bool) or int(num_latent_tokens) <= 0 or int(num_latent_tokens) != num_latent_tokens:
            raise ValueError("num_latent_tokens must be a positive integer")
        self.num_latent_tokens = int(num_latent_tokens)
        self.conditioned_condition_layer_index = int(conditioned_condition_layer_index)
        self.conditioned_condition_visual_layer_index = (
            None
            if conditioned_condition_visual_layer_index is None
            else int(conditioned_condition_visual_layer_index)
        )
        self.bridge_use_per_token_output_proj = bool(bridge_use_per_token_output_proj)
        self.bridge_use_two_stream = None if bridge_use_two_stream is None else bool(bridge_use_two_stream)

    @property
    def conditioned_assembly(self) -> ConditionedAssembly:
        return resolve_conditioned_assembly(
            action_core=self.conditioned_action_core,
            condition_source=self.conditioned_condition_source,
            condition_projector=self.conditioned_condition_projector,
        )

    def apply_action_horizon_override(self, value: int) -> int:
        action_horizon = int(value)
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        self.action_horizon = action_horizon
        self.dit_config.setdefault("generator_cfg", {})["action_horizon"] = action_horizon
        return action_horizon

    def to_dict(self) -> dict:
        output = super().to_dict()
        output["action_horizon"] = int(self.action_horizon)
        output.setdefault("dit_config", {}).setdefault("generator_cfg", {})[
            "action_horizon"
        ] = int(self.action_horizon)
        return output
