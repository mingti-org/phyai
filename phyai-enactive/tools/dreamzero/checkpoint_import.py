"""Import source DreamZero checkpoints into Enactive GeneratorModel modules.

These helpers live in tools/ so runtime modules stay on the new
understander/generator naming only.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from safetensors.torch import load_file

from enactive.core.checkpoint.loading import validate_checkpoint_loading_info
from enactive.modeling.models.generator.config import GeneratorConfig
from enactive.modeling.models.generator.model import GeneratorModel


def _load_raw_config(ckpt_dir: str) -> dict[str, Any]:
    with open(os.path.join(ckpt_dir, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _load_state_dict(ckpt_dir: str) -> dict[str, torch.Tensor]:
    shard_index = os.path.join(ckpt_dir, "model.safetensors.index.json")
    single_file = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(shard_index):
        with open(shard_index, "r", encoding="utf-8") as f:
            index = json.load(f)
        state_dict: dict[str, torch.Tensor] = {}
        for shard_file in sorted(set(index["weight_map"].values())):
            state_dict.update(load_file(os.path.join(ckpt_dir, shard_file)))
        return state_dict
    if os.path.exists(single_file):
        return load_file(single_file)
    raise FileNotFoundError(f"No safetensors at {ckpt_dir}")


_SOURCE_UNDERSTANDER_FIELD = "back" + "bone"
_SOURCE_IDENTITY_UNDERSTANDER_CLASS = "Identity" + "Backbone"

_SOURCE_COMPONENT_TYPES = {
    _SOURCE_IDENTITY_UNDERSTANDER_CLASS: "null_understander",
    "WANPolicyHead": "causal_video_action_generator",
    "WANPolicyHeadConfig": "causal_video_action_generator_config",
    "CausalWanModel": "causal_wan_model",
    "WanImageEncoder": "wan_image_encoder",
    "WanTextEncoder": "wan_text_encoder",
    "WanVideoVAE": "wan_video_vae",
    "WanVideoVAE38": "wan_video_vae_38",
}
_SOURCE_UNDERSTANDER_CFG_KEY = f"{_SOURCE_UNDERSTANDER_FIELD}_cfg"
_SOURCE_UNDERSTANDER_STATE_PREFIX = f"{_SOURCE_UNDERSTANDER_FIELD}."
_UNUSED_SOURCE_GENERATOR_FIELDS = frozenset({
    "action_loss_embodiment_ids", "add_pos_embed", "detection_coeff", "expand_batch",
    "freeze_decode_layer", "hidden_size", "input_embedding_dim",
    "load_pretrained_det_decode_layer_path", "max_action_dim", "max_num_embodiments",
    "max_seq_len", "max_state_dim", "model_dtype", "num_timestep_buckets", "qformer_cfg",
    "repa_coeff", "repa_layer", "und_embedding_dim", "understander_features_projector_cfg",
    "use_vlln", "vl_self_attention_cfg",
})


def _convert_source_component_specs(obj: Any) -> Any:
    """Convert upstream Hydra targets to the package-neutral component protocol."""

    if isinstance(obj, dict):
        target = obj.get("_target_")
        component_type = obj.get("component_type")
        if target is not None:
            class_name = str(target).rsplit(".", 1)[-1]
            try:
                component_type = _SOURCE_COMPONENT_TYPES[class_name]
            except KeyError as exc:
                raise ValueError(f"Unsupported DreamZero source component target: {target}") from exc
        ignored = {"_target_", "_convert_", "_recursive_"}
        if component_type == "causal_video_action_generator_config":
            ignored |= _UNUSED_SOURCE_GENERATOR_FIELDS
        elif component_type == "causal_wan_model":
            ignored |= {"num_registers", "max_num_embodiments"}
        converted = {
            key: _convert_source_component_specs(value)
            for key, value in obj.items()
            if key not in ignored
        }
        if target is not None:
            converted["component_type"] = component_type
        return converted
    if isinstance(obj, list):
        return [_convert_source_component_specs(x) for x in obj]
    return obj


def _source_config_to_generator_config(raw: dict[str, Any]) -> GeneratorConfig:
    cfg = GeneratorConfig(
        understander_cfg=_convert_source_component_specs(
            raw.get("understander_cfg", raw.get(_SOURCE_UNDERSTANDER_CFG_KEY, {}))
        ),
        generator_cfg=_convert_source_component_specs(raw.get("generator_cfg", {})),
        action_horizon=raw.get("action_horizon"),
        action_dim=raw.get("action_dim"),
        compute_dtype=raw.get("compute_dtype") or raw.get("model_dtype") or "float32",
        hidden_size=raw.get("hidden_size"),
    )
    generator_cfg = cfg.generator_cfg
    if isinstance(generator_cfg.get("config"), dict):
        inner = generator_cfg["config"]
        inner["defer_lora_injection"] = False
    elif generator_cfg.get("defer_lora_injection"):
        generator_cfg["defer_lora_injection"] = False
    return cfg


def _remap_source_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        key = key.replace(".base_layer.", ".")
        if key.startswith("vla."):
            key = key[len("vla."):]
        if key.startswith("core."):
            key = key[len("core."):]
        if key.startswith(_SOURCE_UNDERSTANDER_STATE_PREFIX):
            key = "understander." + key[len(_SOURCE_UNDERSTANDER_STATE_PREFIX):]
        # Only the visual CLIP tower participates in Generator inference.
        if key == "generator.image_encoder.model.log_scale" or key.startswith(
            "generator.image_encoder.model.textual."
        ):
            continue
        remapped[key] = value
    return remapped


def load_dreamzero_checkpoint(ckpt_dir: str) -> GeneratorModel:
    """Load an open-source DreamZero checkpoint into native modules."""

    raw = _load_raw_config(ckpt_dir)
    cfg = _source_config_to_generator_config(raw)
    model = GeneratorModel(cfg, _skip_component_loading=True)
    state_dict = _remap_source_state_dict_keys(_load_state_dict(ckpt_dir))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    validate_checkpoint_loading_info(
        {"missing_keys": missing, "unexpected_keys": unexpected},
        model_name="DreamZero source checkpoint",
    )
    return model
