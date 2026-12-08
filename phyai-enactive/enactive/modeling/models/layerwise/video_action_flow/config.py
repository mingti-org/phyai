from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.modeling.components.vlm.names import normalize_understander_backend_name
from enactive.modeling.models.layerwise.config import LayerwiseConfig
from enactive.modeling.models.layerwise.components import generator_core_spec
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    GENERATOR_VISIBILITY_ALL_VISIBLE,
    GENERATOR_VISIBILITY_MODES,
    normalize_generator_attention_layout,
    normalize_generator_visibility_mode,
)
from enactive.modeling.models.common.operator_config import reject_retired_mot_configuration_fields
from enactive.modeling.models.common.operator_config import reject_retired_operator_fields
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.common.state_input import normalize_state_input_mode
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.ops.config import (
    OperatorSelection,
    normalize_operator_selection,
    normalize_operators,
    operators_to_dicts,
)

# Embodiment domain IDs and canonical action widths from the Cosmos3 unified
# action representation. Mirrored from pipeline_cosmos3_omni.py so Enactive
# configs can reference them without importing the pipeline.
EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,
    "galbot": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "agibot_gear_gripper": 15,
    "agibot_gear_gripper_ext": 15,
    "fractal": 20,
}

EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "camera_pose": 9,
    "pusht": 2,
    "umi": 10,
    "bridge_orig_lerobot": 10,
    "droid_lerobot": 10,
    "robomind-franka": 10,
    "robomind-franka-dual": 20,
    "robomind-ur": 10,
    "galbot": 30,
    "agibotworld": 29,
    "agibot_gear_gripper": 29,
    "agibot_gear_gripper_ext": 29,
    "fractal": 10,
    "hand_pose": 57,
}


def training_action_config_from_args(model_args: Any) -> dict[str, Any]:
    """Parse video/action flow overrides from the shared CLI argument object."""

    def mapping(value: Any, *, name: str) -> dict | None:
        if value is None or isinstance(value, dict):
            return value
        parsed = json.loads(str(value))
        if not isinstance(parsed, dict):
            raise ValueError(f"{name} must decode to a mapping, got {type(parsed).__name__}")
        return parsed

    return {
        name: mapping(getattr(model_args, name, None), name=name)
        for name in ("latent_action", "action_factorization")
    }


def normalize_action_config(
    *,
    action_dim: int,
    generator_visibility_mode: str,
    latent_action: dict[str, Any] | None = None,
    action_factorization: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Normalize the two action mechanisms once for config, export and training."""
    defaults = {
        "latent_action": {"enabled": False, "dim": 64, "source": "visual_transition", "dream_forcing": False},
        "action_factorization": {"enabled": False, "mobility_dim": action_dim, "manipulation_dim": action_dim},
    }
    result = {}
    for name, value in (("latent_action", latent_action), ("action_factorization", action_factorization)):
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{name} must be a mapping")
        unknown = set(value or {}) - set(defaults[name])
        if unknown:
            raise ValueError(f"Unsupported {name} fields: {sorted(unknown)}")
        result[name] = {**defaults[name], **(value or {})}
        for key, item in result[name].items():
            if key in {"enabled", "dream_forcing"} and type(item) is not bool:
                raise ValueError(f"{name}.{key} must be a boolean")
            if key in {"dim", "mobility_dim", "manipulation_dim"} and (type(item) is not int or item <= 0):
                raise ValueError(f"{name}.{key} must be a positive integer")
    latent = result["latent_action"]
    factor = result["action_factorization"]
    if latent["source"] != "visual_transition":
        raise ValueError("latent_action.source must be visual_transition")
    if factor["enabled"] and factor["mobility_dim"] + factor["manipulation_dim"] != action_dim:
        raise ValueError("action_factorization mobility/manipulation dims must sum to action_dim when enabled")
    if latent["dream_forcing"]:
        if not latent["enabled"]:
            raise ValueError("latent_action.dream_forcing=true requires latent_action.enabled=true")
        if generator_visibility_mode != "world_action_cascade":
            raise ValueError("latent_action.dream_forcing=true requires generator_visibility_mode='world_action_cascade'")
    return result



def _portable_config_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _portable_config_value(child)
            for key, child in value.items()
            if str(key).lower() not in {"_name_or_path", "architectures"}
        }
    if isinstance(value, list):
        return [_portable_config_value(item) for item in value]
    return value


def sanitize_vae_config(vae_config: dict[str, Any] | None) -> dict[str, Any]:
    """Keep VAE architecture config self-contained and free of source paths."""

    return _portable_config_value(dict(vae_config or {}))


# Qwen3-VL-2B understander defaults for the ViT-enabled video/action flow variant.
# A text-only understander (video + action, no image understanding) leaves transformer_cfg
# empty and image_pad_token_id None; the omni variant supplies these so the und
# stream also processes ViT image tokens.
QWEN3_VL_2B_TEXT_CFG: dict[str, Any] = {
    "head_dim": 128,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rope_scaling": {
        "mrope_interleaved": True,
        "mrope_section": [24, 20, 20],
        "rope_type": "default",
    },
    "rope_theta": 5000000.0,
    "vocab_size": 151936,
}


QWEN3_VL_2B_VISION_CFG: dict[str, Any] = {
    "depth": 24,
    "hidden_size": 1024,
    "in_channels": 3,
    "intermediate_size": 4096,
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


def default_qwen3vl_omni_transformer_cfg() -> dict[str, Any]:
    """transformer_cfg for the Qwen3-VL-2B omni variant (text + ViT image tokens)."""
    cfg = dict(QWEN3_VL_2B_TEXT_CFG)
    cfg["rope_scaling"] = dict(QWEN3_VL_2B_TEXT_CFG["rope_scaling"])
    cfg["vision_encoder_cfg"] = dict(QWEN3_VL_2B_VISION_CFG)
    return cfg


class VideoActionFlowConfig(LayerwiseConfig):
    """Config for LayerwiseModel (generator_core=video_action_flow).

    Training batch contract (keyword arguments accepted by forward):
        video_latents  [B, 48, T//4, H//16, W//16]  normalized Wan VAE latents
        actions        [B, action_horizon, action_dim]  raw ground-truth actions
        input_ids      [L] or [B, L]                  Qwen2 tokenized prompt
        condition_frame_mask  [B, T//4]  (optional) 1 = clean conditioning frame
    """

    model_type = "layerwise"
    checkpoint_family = "layerwise"
    generator_core = "video_action_flow"

    @classmethod
    def validate_generator_overrides(cls, config) -> None:
        get_value = config.get if isinstance(config, dict) else lambda name: getattr(config, name, None)
        dimensions = [
            name for name in ("generator_hidden_size", "generator_intermediate_size")
            if get_value(name) is not None
        ]
        for name in dimensions:
            if int(get_value(name)) <= 0:
                raise ValueError(f"{name} must be positive, got {get_value(name)!r}")
        normalize_operators(
            get_value("operators"),
            allowed=generator_core_spec(cls.generator_core).operators.supported,
        )

    def __init__(
        self,
        transformer_cfg: dict[str, Any] | None = None,
        vlm_config: dict[str, Any] | None = None,
        generator_hidden_size: int | None = None,
        generator_intermediate_size: int | None = None,
        vae_config: dict[str, Any] | None = None,
        vae_pretrained_path: str | None = None,
        text_tokenizer_path: str = "Qwen/Qwen2-7B",
        action_dim: int = 16,
        action_horizon: int = 8,
        state_input_mode: str = "gen",
        max_state_dim: int = 64,
        domain_name: str = "camera_pose",
        compute_dtype: str = "bfloat16",
        num_inference_steps: int = 35,
        guidance_scale: float = 1.0,
        fps: float = 24.0,
        vae_scale_factor_temporal: int = 4,
        generator_attention_layout: str | None = None,
        generator_visibility_mode: str | None = None,
        training_attention_execution: str | None = None,
        operators: Mapping[str, Any] | None = None,
        generator_vision_frames_per_block: int = 1,
        generator_action_tokens_per_block: int | None = None,
        latent_action: dict[str, Any] | None = None,
        action_factorization: dict[str, Any] | None = None,
        understander_vit_enabled: bool | None = None,
        image_pad_token_id: int | None = None,
        visual_memory: dict[str, Any] | None = None,
        geometry_memory: dict[str, Any] | None = None,
        generator_memory: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        reject_retired_operator_fields(kwargs)
        reject_retired_mot_configuration_fields(kwargs)
        retired = {"world_action", "action_streams"}.intersection(kwargs)
        if retired:
            raise ValueError(f"Removed action configuration fields: {sorted(retired)}; use latent_action and action_factorization")
        assert_brand_neutral_checkpoint_payload(
            {
                "transformer_cfg": transformer_cfg,
                "vae_config": vae_config,
                "latent_action": latent_action,
                "action_factorization": action_factorization,
            },
            artifact_name="video/action flow config",
        )
        self.validate_generator_overrides({
            **kwargs,
            "operators": operators,
            "generator_hidden_size": generator_hidden_size,
            "generator_intermediate_size": generator_intermediate_size,
        })
        spec = generator_core_spec(self.generator_core).operators
        selected = normalize_operators(operators, allowed=spec.supported)
        self.operators = operators_to_dicts({**spec.default_operators(), **selected})
        state_input_mode = normalize_state_input_mode(state_input_mode)
        if isinstance(max_state_dim, bool) or not isinstance(max_state_dim, int) or max_state_dim <= 0:
            raise ValueError("max_state_dim must be a positive integer")
        visual_memory = kwargs.pop("visual_memory", visual_memory)
        geometry_memory = kwargs.pop("geometry_memory", geometry_memory)
        transformer_cfg = dict(transformer_cfg or {})
        if "training_attention_execution" in transformer_cfg:
            raise ValueError("Set training_attention_execution on the model, outside transformer_cfg")
        self.training_attention_execution = normalize_training_attention_execution(training_attention_execution)
        inferred_vit = bool(vlm_config) or "vision_encoder_cfg" in transformer_cfg or image_pad_token_id is not None
        resolved_vit = bool(understander_vit_enabled) if understander_vit_enabled is not None else bool(inferred_vit)
        requested_understander = kwargs.get("understander_backend")
        if vlm_config:
            from enactive.modeling.components.vlm import (
                build_understander_backend,
                infer_understander_backend_name_from_hf_config,
            )

            if normalize_understander_backend_name(requested_understander) == "auto":
                requested_understander = vlm_config.get("backend")
            if normalize_understander_backend_name(requested_understander) == "auto":
                requested_understander = infer_understander_backend_name_from_hf_config(vlm_config["vl_config"])
            backend = build_understander_backend(requested_understander)
            resolved_understander = backend.name
            kwargs["vlm_config"] = vlm_config
            kwargs["understander_backend"] = resolved_understander
        else:
            normalized_understander = normalize_understander_backend_name(requested_understander)
            if normalized_understander not in {"auto", "qwen3_vl", "qwen3_5"}:
                raise ValueError("Native video checkpoint requires its original understander; supply vlm_config for a backend VLM.")
            resolved_understander = (
                ("qwen3_vl" if resolved_vit else "qwen3")
                if normalized_understander == "auto" else normalized_understander
            )
            kwargs["vlm_config"] = {}
            kwargs["understander_backend"] = None if resolved_understander == "qwen3" else resolved_understander
            if generator_hidden_size is not None or generator_intermediate_size is not None:
                raise ValueError("Independent generator dimensions require a VLM-backed initialization checkpoint (vlm_config).")
        self.generator_hidden_size = int(generator_hidden_size) if generator_hidden_size is not None else None
        self.generator_intermediate_size = int(generator_intermediate_size) if generator_intermediate_size is not None else None
        if self.generator_hidden_size is not None:
            transformer_cfg["hidden_size"] = self.generator_hidden_size
        if self.generator_intermediate_size is not None:
            transformer_cfg["intermediate_size"] = self.generator_intermediate_size
        attention_layout = normalize_generator_attention_layout(
            generator_attention_layout,
            default=GENERATOR_ATTENTION_LAYOUT_FULL,
        )
        if attention_layout != GENERATOR_ATTENTION_LAYOUT_FULL:
            raise ValueError(
                "video_action_flow currently supports only generator_attention_layout='full'; "
                f"got {attention_layout!r}"
            )
        visibility_mode = normalize_generator_visibility_mode(
            generator_visibility_mode,
            default=GENERATOR_VISIBILITY_ALL_VISIBLE,
        )
        self.generator_memory = normalize_generator_memory_config(generator_memory)
        super().__init__(
            visual_memory=visual_memory,
            geometry_memory=geometry_memory,
            generator_attention_layout=attention_layout,
            generator_visibility_mode=visibility_mode,
            **kwargs,
        )

        self.transformer_cfg: dict[str, Any] = transformer_cfg
        self.understander_vit_enabled: bool = resolved_vit
        if (
            not self.understander_vit_enabled
            and self.cognitive_map.get("enabled", False)
            and self.cognitive_map.get("use_visual", True)
        ):
            raise ValueError("cognitive_map.use_visual=true requires understander_vit_enabled=true; use use_visual=false for a pose-only map")
        if not self.understander_vit_enabled:
            self.transformer_cfg.pop("vision_encoder_cfg", None)
            image_pad_token_id = None
        elif image_pad_token_id is None and not vlm_config:
            raise ValueError("image_pad_token_id is required when understander_vit_enabled=true")
        self.vae_config: dict[str, Any] = sanitize_vae_config(vae_config)
        self.vae_pretrained_path: str | None = vae_pretrained_path
        self.text_tokenizer_path: str = str(text_tokenizer_path)
        self.action_dim: int = int(action_dim)
        self.action_horizon: int = int(action_horizon)
        self.state_input_mode = state_input_mode
        self.max_state_dim = max_state_dim
        self.domain_name: str = str(domain_name)
        self.compute_dtype: str = str(compute_dtype)
        self.num_inference_steps: int = int(num_inference_steps)
        self.guidance_scale: float = float(guidance_scale)
        self.fps: float = float(fps)
        self.vae_scale_factor_temporal: int = int(vae_scale_factor_temporal)
        if visibility_mode not in GENERATOR_VISIBILITY_MODES:
            raise ValueError(f"Unsupported generator_visibility_mode={visibility_mode!r}")
        vision_frames_per_block = int(generator_vision_frames_per_block)
        if vision_frames_per_block <= 0:
            raise ValueError(
                f"generator_vision_frames_per_block must be positive, got {vision_frames_per_block}"
            )
        if generator_action_tokens_per_block is None:
            action_tokens_per_block = None
        else:
            action_tokens_per_block = int(generator_action_tokens_per_block)
            if action_tokens_per_block <= 0:
                raise ValueError(
                    "generator_action_tokens_per_block must be positive when set, "
                    f"got {action_tokens_per_block}"
                )
        self.generator_vision_frames_per_block: int = vision_frames_per_block
        self.generator_action_tokens_per_block: int | None = action_tokens_per_block
        self.set_action_config(
            latent_action=latent_action,
            action_factorization=action_factorization,
        )
        # None -> text-only understander (no ViT); set -> omni variant with ViT image tokens.
        self.image_pad_token_id: int | None = image_pad_token_id

    def operator(self, name: str) -> OperatorSelection:
        if name not in self.operators:
            raise KeyError(f"Operator {name!r} is not configured in model.operators")
        return normalize_operator_selection(name, self.operators[name])

    def apply_operators_override(self, operators: Mapping[str, Any] | None = None) -> dict[str, dict[str, str]]:
        if operators:
            spec = generator_core_spec(self.generator_core).operators
            updates = normalize_operators(operators, allowed=spec.supported)
            self.operators = {
                **self.operators,
                **operators_to_dicts(updates),
            }
        return dict(self.operators)

    def set_action_config(
        self,
        *,
        latent_action: dict[str, Any] | None = None,
        action_factorization: dict[str, Any] | None = None,
    ) -> None:
        normalized = normalize_action_config(
            action_dim=self.action_dim,
            generator_visibility_mode=self.generator_visibility_mode,
            latent_action=latent_action,
            action_factorization=action_factorization,
        )
        self.latent_action = normalized["latent_action"]
        self.action_factorization = normalized["action_factorization"]

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        for name in ("latent_action", "action_factorization"):
            config = getattr(self, name)
            output[name] = dict(config) if config["enabled"] else {"enabled": False}
        return output

    def _checkpoint_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["operators"] = operators_to_dicts(
            normalize_operators(self.operators, allowed=generator_core_spec(self.generator_core).operators.supported)
        )
        return payload
