from __future__ import annotations

from copy import copy
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, ClassVar, Dict

import torch
from transformers import PretrainedConfig

from enactive.core.checkpoint.schema import (
    assert_brand_neutral_checkpoint_payload,
    checkpoint_model_family,
)
from enactive.modeling.components.discrete_action_head import normalize_discrete_action_classifier_config
from enactive.modeling.components.cognitive_map.config import normalize_cognitive_map_config
from enactive.modeling.components.geometry_memory.config import (
    normalize_geometry_memory_config,
    reject_flat_geometry_memory_fields,
)
from enactive.core.config.visual_memory import visual_memory_config_from_model
from enactive.modeling.components.vlm.names import resolve_understander_backend_name
from enactive.modeling.models.common.state_input import normalize_understander_state_prompt_dims
from enactive.modeling.models.common.operator_config import reject_retired_operator_fields, validate_operator_config, validate_saved_operator_config


_IMPLEMENTATION_IDENTITY_KEYS = {
    "_auto_class",
    "auto_map",
    "model_class",
    "processor_class",
}


def _is_absolute_path(value: str) -> bool:
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _path_basename(value: str) -> str:
    windows_name = PureWindowsPath(value).name
    posix_name = PurePosixPath(value).name
    return windows_name if "\\" in value else posix_name


def _portable_checkpoint_value(value: Any, *, key: str | None = None) -> Any:
    """Remove machine-local source identity from a serialized checkpoint config."""

    # Runtime precision materialization stores real torch.dtype values. Older
    # Transformers releases only normalize their legacy torch_dtype field.
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, dict):
        output = {}
        for child_key, child_value in value.items():
            normalized_key = str(child_key).lower()
            if normalized_key in {
                "_name_or_path",
                "name_or_path",
                "architectures",
                *_IMPLEMENTATION_IDENTITY_KEYS,
            }:
                continue
            output[child_key] = _portable_checkpoint_value(child_value, key=str(child_key))
        return output
    if isinstance(value, (list, tuple)):
        return [_portable_checkpoint_value(item) for item in value]
    if isinstance(value, str) and key is not None:
        normalized_key = key.lower()
        if normalized_key == "prompt_path":
            return _path_basename(value)
        if _is_absolute_path(value):
            if normalized_key in {
                "processor_path",
                "text_tokenizer_path",
                "tokenizer_path",
            }:
                return "."
            # Self-contained checkpoints must not depend on an absolute source
            # model/component location.
            return None
    return value


def validate_neutral_checkpoint_config(config_data: dict[str, Any]) -> None:
    """Reject any product branding that would become part of the checkpoint ABI."""
    validate_saved_operator_config(config_data)
    assert_brand_neutral_checkpoint_payload(config_data, artifact_name="config.json")


class EnactiveConfig(PretrainedConfig):
    """Shared Hugging Face config base for Enactive policy families."""

    model_type = "enactive"
    checkpoint_family: ClassVar[str | None] = None

    @classmethod
    def model_yaml_variants(cls) -> tuple[dict[str, str], ...]:
        """Selections that change fresh configuration defaults, most specific first."""
        return ({},)

    @classmethod
    def model_yaml_defaults(cls, **selectors: str) -> dict[str, Any]:
        """Read fresh config values before checkpoint serialization compacts nested fields."""
        arguments: dict[str, Any] = {}
        for path, value in selectors.items():
            target = arguments
            *parents, name = path.split(".")
            for parent in parents:
                target = target.setdefault(parent, {})
            target[name] = value
        return vars(cls(**arguments)).copy()

    def __init__(
        self,
        vlm_config: Dict = None,
        dit_config: Dict = None,
        dtype: str = "float32",
        peft_config: Dict = None,
        has_understander_weights: bool = False,
        inject_rel_pose_generator: bool = False,
        use_absolute_trajectory: bool = False,
        prompt_path: str = None,
        inference_context_mix: str = None,
        visual_memory: Dict = None,
        geometry_memory: Dict = None,
        cognitive_map: Dict = None,
        discrete_action_classifier: Dict = None,
        understander_backend: str = None,
        enable_knowledge_insulation: bool = False,
        generator_attention_layout: str = None,
        generator_visibility_mode: str = None,
        policy_input: Dict = None,
        understander_state_prompt_dims: int = 4,
        **kwargs,
    ):
        reject_retired_operator_fields({**kwargs, "vlm_config": vlm_config, "dit_config": dit_config})
        reject_flat_geometry_memory_fields(kwargs)
        assert_brand_neutral_checkpoint_payload(
            {
                **kwargs,
                "vlm_config": vlm_config,
                "dit_config": dit_config,
                "peft_config": peft_config,
                "visual_memory": visual_memory,
                "geometry_memory": geometry_memory,
                "cognitive_map": cognitive_map,
                "discrete_action_classifier": discrete_action_classifier,
                "policy_input": policy_input,
            },
            artifact_name=f"{type(self).__name__} constructor",
        )
        serialized_model_type = str(kwargs.pop("model_type", type(self).model_type)).strip().lower()
        expected_family = type(self).checkpoint_family
        if expected_family is None and serialized_model_type == str(type(self).model_type):
            model_family = None
        else:
            model_family = checkpoint_model_family(
                {
                    "model_type": serialized_model_type,
                    "generator_core": getattr(self, "generator_core", kwargs.get("generator_core")),
                }
            )
        if expected_family is not None and model_family != expected_family:
            raise ValueError(f"{type(self).__name__} requires model_type={expected_family!r}, got {model_family!r}")

        legacy_keys = sorted(
            {
                "checkpoint_format",
                "checkpoint_version",
                "discrete_generator",
                "architectures",
                "model_family",
                "architecture_family",
                "model_mode",
                "vlm_backend",
                "online_policy_contract",
            }
            & set(kwargs)
        )
        if legacy_keys:
            raise ValueError(
                "Legacy config keys are no longer accepted in runtime code: "
                f"{legacy_keys}. Migrate the checkpoint namespace before training or evaluation."
            )
        retired = {"generator_attention_mode", "visual_memory_history"}.intersection(kwargs)
        if retired:
            raise ValueError(f"Unsupported model configuration fields: {sorted(retired)}")
        super().__init__(dtype=dtype, **kwargs)

        self.model_family = model_family

        self.vlm_config = vlm_config or {}
        nested_backend = self.vlm_config.get("backend") if isinstance(self.vlm_config, dict) else None
        self.understander_backend = resolve_understander_backend_name(understander_backend, nested_backend)
        if isinstance(self.vlm_config, dict) and self.understander_backend is not None:
            self.vlm_config.setdefault("backend", self.understander_backend)
        self.dit_config = dit_config or {}
        self.peft_config = peft_config
        self.has_understander_weights = has_understander_weights
        self.inject_rel_pose_generator = bool(inject_rel_pose_generator)
        self.use_absolute_trajectory = bool(use_absolute_trajectory)
        self.prompt_path = prompt_path
        self.inference_context_mix = inference_context_mix
        self.visual_memory = visual_memory_config_from_model({**kwargs, "visual_memory": visual_memory})
        self.geometry_memory = normalize_geometry_memory_config(geometry_memory)
        self.cognitive_map = normalize_cognitive_map_config(
            cognitive_map if cognitive_map is not None else kwargs.get("cognitive_map_enabled")
        )
        self.discrete_action_classifier = normalize_discrete_action_classifier_config(
            discrete_action_classifier
            if discrete_action_classifier is not None
            else kwargs.get("discrete_action_classifier_enabled")
        )
        self.enable_knowledge_insulation = bool(enable_knowledge_insulation)
        self.generator_attention_layout = generator_attention_layout
        self.generator_visibility_mode = generator_visibility_mode
        self.policy_input = dict(policy_input) if isinstance(policy_input, dict) else policy_input
        self.understander_state_prompt_dims = normalize_understander_state_prompt_dims(understander_state_prompt_dims)

        if isinstance(self.dit_config, dict):
            generator_cfg = self.dit_config.get("generator_cfg")
            if isinstance(generator_cfg, dict):
                generator_cfg.pop("norm_stats", None)
                generator_cfg["use_absolute_trajectory"] = self.use_absolute_trajectory

        self.vlm_config = self._sanitize_config(self.vlm_config)
        self.validate_composition()

    def validate_composition(self, **overrides: Any) -> None:
        """Validate component capabilities for a resolved model before allocation."""
        from enactive.core.config.composition import validate_model_composition

        model_type = getattr(self, "model_family", None)
        if model_type is None:
            return
        payload = self._checkpoint_payload({key: value for key, value in vars(self).items() if key != "model_family"})
        validate_model_composition({**payload, "model_type": model_type, **overrides})

    def validate_checkpoint_identity(self) -> None:
        expected_family = type(self).checkpoint_family
        if expected_family is not None and self.model_family != expected_family:
            raise ValueError(
                f"{type(self).__name__} requires model_type={expected_family!r}, got {self.model_family!r}"
            )

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        validate_saved_operator_config(config_dict)
        # Transformers otherwise applies config attributes after construction,
        # bypassing component validation and leaving derived dispatch stale.
        validate_operator_config(kwargs)
        overrides = kwargs.pop("operators", None)
        if overrides is not None:
            config_dict = dict(config_dict, operators={**config_dict.get("operators", {}), **overrides})
        # The constructor derives the scoped vision adapter config. A late HF
        # assignment would replace that derived choice with the raw VLM map.
        if "vlm_config" in kwargs:
            config_dict = dict(config_dict, vlm_config=kwargs.pop("vlm_config"))
        model_family = checkpoint_model_family(config_dict)
        expected_family = cls.checkpoint_family
        if expected_family is not None and model_family != expected_family:
            raise ValueError(f"{cls.__name__} requires model_type={expected_family!r}, got {model_family!r}")
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def from_json_file(cls, json_file):
        # HF otherwise invokes the constructor directly and fills missing
        # persisted operator metadata with fresh-construction defaults.
        return cls.from_dict(cls._dict_from_json_file(json_file))

    def to_dict(self) -> dict[str, Any]:
        output = _portable_checkpoint_value(self._checkpoint_payload(super().to_dict()))
        family = self.model_family or type(self).checkpoint_family
        if family is not None:
            output["model_type"] = family
        else:
            output["model_type"] = type(self).model_type
        output.pop("architectures", None)
        output.pop("checkpoint_format", None)
        output.pop("checkpoint_version", None)
        output.pop("model_family", None)
        output.pop("model_mode", None)
        output.pop("online_policy_contract", None)
        if output.get("generator_attention_layout") is None:
            output.pop("generator_attention_layout", None)
        if output.get("generator_visibility_mode") is None:
            output.pop("generator_visibility_mode", None)
        validate_neutral_checkpoint_config(output)
        return output

    def _checkpoint_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return the public configuration before portability and ABI validation."""
        return payload

    def save_pretrained(self, save_directory, **kwargs):
        from enactive.core.checkpoint.sidecars import save_checkpoint_prompt

        self.validate_checkpoint_identity()
        prompt_name = save_checkpoint_prompt(save_directory, self)
        if prompt_name is None or prompt_name == self.prompt_path:
            return super().save_pretrained(save_directory, **kwargs)
        checkpoint_config = copy(self)
        checkpoint_config.prompt_path = prompt_name
        return super(EnactiveConfig, checkpoint_config).save_pretrained(save_directory, **kwargs)

    def _sanitize_config(self, obj):
        if isinstance(obj, type):
            return obj.__name__
        if hasattr(obj, "to_dict"):
            return self._sanitize_config(obj.to_dict())
        if isinstance(obj, dict):
            return {k: self._sanitize_config(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [self._sanitize_config(x) for x in obj]
        if isinstance(obj, torch.dtype):
            return str(obj).replace("torch.", "")
        return obj


__all__ = [
    "EnactiveConfig",
    "validate_neutral_checkpoint_config",
]
