from __future__ import annotations

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.ttt import TTTGeneratorMemory

import argparse
import gc
import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

from enactive.core.common.dtype import coerce_torch_dtype
from enactive.core.config.precision import normalize_parameter_precision_overrides
from enactive.modeling.components.vlm import build_understander_backend, infer_understander_backend_name_from_hf_config
from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import (
    assert_brand_neutral_checkpoint_payload,
    finalize_policy_checkpoint,
)
from enactive.modeling.models.common.state_input import normalize_state_input_mode, uses_gen_state
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA
from enactive.modeling.models.layerwise.video_action_flow.config import (
    VideoActionFlowConfig,
    normalize_action_config,
    sanitize_vae_config,
)
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    GENERATOR_VISIBILITY_ALL_VISIBLE,
    normalize_generator_attention_layout,
    normalize_generator_visibility_mode,
)
from enactive.modeling.components.vlm.names import normalize_understander_backend_name
from enactive.modeling.components.vlm.qwen3_5 import is_qwen35_config, qwen35_transformer_config_from_hf_config
from enactive.modeling.components.vlm.qwen3_vl import (
    qwen3vl_transformer_config_from_hf_config,
)

logger = logging.getLogger(__name__)

OMNI_TOKENIZER_FILES = (
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "chat_template.jinja",
    "chat_template.json",
    "configuration.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)

VIDEO_TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

_VIDEO_TRANSFORMER_KEEP_KEYS = {
    "attention_bias",
    "attention_dropout",
    "dtype",
    "head_dim",
    "hidden_size",
    "intermediate_size",
    "base_fps",
    "enable_fps_modulation",
    "latent_channel",
    "unified_3d_mrope_reset_spatial_ids",
    "unified_3d_mrope_temporal_modality_margin",
    "latent_patch_size",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "patch_latent_dim",
    "rms_norm_eps",
    "rope_scaling",
    "rope_theta",
    "action_dim",
    "action_gen",
    "num_embodiment_domains",
    "sound_dim",
    "sound_gen",
    "sound_latent_fps",
    "timestep_scale",
    "vocab_size",
}


def _dtype_name(torch_dtype: torch.dtype) -> str:
    if torch_dtype == torch.bfloat16:
        return "bfloat16"
    if torch_dtype == torch.float16:
        return "float16"
    if torch_dtype == torch.float32:
        return "float32"
    raise ValueError(f"Unsupported video/action flow export dtype: {torch_dtype}")


def _require_dir(path: str | Path | None, *, name: str) -> Path:
    if not path:
        raise ValueError(f"{name} is required to export video/action flow initialization.")
    resolved = Path(path).expanduser()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{name} directory not found: {resolved}")
    return resolved


def _load_safetensors_tree(directory: Path, *, file_stem: str) -> dict[str, torch.Tensor]:
    index_path = directory / f"{file_stem}.safetensors.index.json"
    single_path = directory / f"{file_stem}.safetensors"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            index = json.load(f)
        state_dict: dict[str, torch.Tensor] = {}
        for shard in sorted(set(index["weight_map"].values())):
            state_dict.update(load_file(directory / shard))
        return state_dict
    if single_path.exists():
        return load_file(single_path)
    raise FileNotFoundError(f"No {file_stem}.safetensors[.index.json] found under {directory}")


def _load_vae_config(vae_dir: Path) -> dict[str, Any]:
    config_path = vae_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Cosmos3/Wan VAE config.json not found under {vae_dir}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_vae_state_dict(vae_dir: Path) -> dict[str, torch.Tensor]:
    return _load_safetensors_tree(vae_dir, file_stem="diffusion_pytorch_model")


def _copy_tokenizer_files(source_dir: Path, output_dir: Path, filenames: tuple[str, ...]) -> None:
    copied = 0
    for name in filenames:
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
            copied += 1
    logger.info("Copied %d tokenizer/processor files from %s", copied, source_dir)


def _save_sharded_safetensors(
    state_dict: dict[str, torch.Tensor],
    output_dir: Path,
    *,
    max_shard_size: str,
) -> None:
    split = split_torch_state_dict_into_shards(
        state_dict,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )
    for filename, tensor_names in split.filename_to_tensors.items():
        shard = {name: state_dict[name] for name in tensor_names}
        save_file(shard, str(output_dir / filename), metadata={"format": "pt"})
        logger.info("Saved %s (%d tensors)", filename, len(shard))

    if split.is_sharded:
        index = {
            "metadata": split.metadata,
            "weight_map": split.tensor_to_filename,
        }
        with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, sort_keys=True)
        logger.info("Saved model.safetensors.index.json (%d tensors)", len(index["weight_map"]))


def _qwen3vl_text_key_to_generator(key: str) -> str | None:
    source_base = "model.language_model.layers."
    if not key.startswith(source_base):
        return None
    rest = key[len(source_base) :]
    layer_idx, tail = rest.split(".", 1)
    mapping = {
        "self_attn.q_proj.weight": "self_attn.add_q_proj.weight",
        "self_attn.k_proj.weight": "self_attn.add_k_proj.weight",
        "self_attn.v_proj.weight": "self_attn.add_v_proj.weight",
        "self_attn.o_proj.weight": "self_attn.to_add_out.weight",
        "self_attn.q_norm.weight": "self_attn.norm_added_q.weight",
        "self_attn.k_norm.weight": "self_attn.norm_added_k.weight",
        "mlp.gate_proj.weight": "mlp_moe_gen.gate_proj.weight",
        "mlp.up_proj.weight": "mlp_moe_gen.up_proj.weight",
        "mlp.down_proj.weight": "mlp_moe_gen.down_proj.weight",
        "input_layernorm.weight": "input_layernorm_moe_gen.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm_moe_gen.weight",
    }
    mapped_tail = mapping.get(tail)
    if mapped_tail is None:
        return None
    return f"generator.layers.{layer_idx}.{mapped_tail}"


def _qwen35_text_tensor_to_generator(
    key: str,
    tensor: torch.Tensor,
    *,
    head_dim: int,
) -> tuple[str, torch.Tensor] | None:
    source_base = "model.language_model.layers."
    if not key.startswith(source_base):
        return None
    rest = key[len(source_base) :]
    layer_idx, tail = rest.split(".", 1)
    mapping = {
        "self_attn.k_proj.weight": "self_attn.add_k_proj.weight",
        "self_attn.v_proj.weight": "self_attn.add_v_proj.weight",
        "self_attn.o_proj.weight": "self_attn.to_add_out.weight",
        "mlp.gate_proj.weight": "mlp_moe_gen.gate_proj.weight",
        "mlp.up_proj.weight": "mlp_moe_gen.up_proj.weight",
        "mlp.down_proj.weight": "mlp_moe_gen.down_proj.weight",
        "input_layernorm.weight": "input_layernorm_moe_gen.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm_moe_gen.weight",
    }
    if tail == "self_attn.q_proj.weight":
        if tensor.shape[0] % (2 * head_dim) != 0:
            raise ValueError(f"Invalid Qwen3.5 gated q_proj shape for {key}: {tuple(tensor.shape)}")
        tensor = tensor.view(-1, 2, head_dim, tensor.shape[1])[:, 0].reshape(-1, tensor.shape[1])
        mapped_tail = "self_attn.add_q_proj.weight"
    elif tail in {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}:
        mapped_tail = (
            "self_attn.norm_added_q.weight"
            if tail == "self_attn.q_norm.weight"
            else "self_attn.norm_added_k.weight"
        )
        tensor = tensor + 1
    else:
        mapped_tail = mapping.get(tail)
        if mapped_tail is None:
            return None
        if tail in {"input_layernorm.weight", "post_attention_layernorm.weight"}:
            tensor = tensor + 1
    return f"generator.layers.{layer_idx}.{mapped_tail}", tensor


def _load_source_vlm_config(vlm_dir: Path) -> dict[str, Any]:
    config_path = vlm_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"VLM config.json not found under {vlm_dir}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_omni_understander(
    vlm_dir: Path,
    requested_type: str | None,
) -> tuple[str, dict[str, Any], int | None]:
    source_config = _load_source_vlm_config(vlm_dir)
    inferred_type = infer_understander_backend_name_from_hf_config(source_config)
    normalized_requested = normalize_understander_backend_name(requested_type)
    resolved_type = inferred_type if normalized_requested == "auto" else normalized_requested
    if resolved_type != inferred_type:
        raise ValueError(
            f"Requested understander {resolved_type!r} does not match source "
            f"checkpoint type {inferred_type!r} at {vlm_dir}"
        )
    backend = build_understander_backend(resolved_type)
    if is_qwen35_config(source_config):
        transformer_cfg = qwen35_transformer_config_from_hf_config(source_config)
    elif resolved_type == "qwen3_vl":
        transformer_cfg = qwen3vl_transformer_config_from_hf_config(source_config)
    else:
        native_config = backend.load_config(str(vlm_dir))
        text = getattr(native_config, "text_config", native_config)
        transformer_cfg = {
            key: getattr(text, key) for key in (
                "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "vocab_size", "rms_norm_eps", "attention_dropout",
            ) if hasattr(text, key)
        }
        transformer_cfg["head_dim"] = int(getattr(text, "head_dim", text.hidden_size // text.num_attention_heads))
        # The generation stream uses its own 3-D RoPE. The VLM retains its native
        # positional encoding and exports rotated per-layer keys via its adapter.
        half_dim = transformer_cfg["head_dim"] // 2
        transformer_cfg["rope_scaling"] = {"mrope_section": [half_dim - 2 * (half_dim // 3), half_dim // 3, half_dim // 3]}
        transformer_cfg["rope_theta"] = float(getattr(text, "rope_theta", 10000.0))
    image_token_id = source_config.get("image_token_id", source_config.get("image_token_index"))
    if image_token_id is None:
        native_config = backend.load_config(str(vlm_dir))
        image_token_id = getattr(native_config, "image_token_id", getattr(native_config, "image_token_index", None))
    return resolved_type, transformer_cfg, None if image_token_id is None else int(image_token_id)



def _build_omni_config(
    *,
    vlm_dir: Path,
    vae_dir: Path,
    compute_dtype: str,
    action_dim: int,
    action_horizon: int,
    state_input_mode: str = "gen",
    max_state_dim: int = 64,
    generator_memory: dict[str, Any] | None = None,
    generator_attention_layout: str = GENERATOR_ATTENTION_LAYOUT_FULL,
    generator_visibility_mode: str = GENERATOR_VISIBILITY_ALL_VISIBLE,
    training_attention_execution: str | None = None,
    operators: Mapping[str, Any] | None = None,
    generator_vision_frames_per_block: int = 1,
    generator_action_tokens_per_block: int | None = None,
    latent_action: dict[str, Any] | None = None,
    action_factorization: dict[str, Any] | None = None,
    understander_type: str | None = "auto",
    understander_vit_enabled: bool = True,
    generator_hidden_size: int | None = None,
    generator_intermediate_size: int | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
) -> VideoActionFlowConfig:
    vae_config = _load_vae_config(vae_dir)
    resolved_understander, transformer_cfg, image_token_id = _resolve_omni_understander(
        vlm_dir,
        understander_type,
    )
    if "z_dim" not in vae_config:
        raise ValueError("Cosmos3/Wan VAE config must declare z_dim for the video latent projections")
    transformer_cfg["latent_channel"] = int(vae_config["z_dim"])
    transformer_cfg["patch_latent_dim"] = int(vae_config["z_dim"]) * int(transformer_cfg.get("latent_patch_size", 2)) ** 2
    backend = build_understander_backend(resolved_understander)
    vlm_config = backend.build_vlm_config_dict(
        vlm_config=backend.load_config(str(vlm_dir)), vlm_path=".",
        torch_dtype=torch_dtype, device="cpu", attn_implementation="eager",
    )
    vlm_config.pop("device_map", None)
    return VideoActionFlowConfig(
        vlm_config=vlm_config,
        generator_hidden_size=generator_hidden_size,
        generator_intermediate_size=generator_intermediate_size,
        dtype=torch_dtype,
        transformer_cfg=transformer_cfg,
        vae_config=vae_config,
        vae_pretrained_path=None,
        text_tokenizer_path=".",
        action_dim=action_dim,
        action_horizon=action_horizon,
        state_input_mode=state_input_mode,
        max_state_dim=max_state_dim,
        generator_memory=generator_memory,
        compute_dtype=compute_dtype,
        vae_scale_factor_temporal=int(vae_config.get("scale_factor_temporal", 4)),
        generator_attention_layout=generator_attention_layout,
        generator_visibility_mode=generator_visibility_mode,
        training_attention_execution=training_attention_execution,
        operators=operators,
        generator_vision_frames_per_block=generator_vision_frames_per_block,
        generator_action_tokens_per_block=generator_action_tokens_per_block,
        latent_action=latent_action,
        action_factorization=action_factorization,
        understander_vit_enabled=understander_vit_enabled,
        understander_backend=resolved_understander,
        image_pad_token_id=image_token_id,
        _name_or_path=str(vlm_dir),
    )


def _init_omni_state_dict(
    model: LayerwiseModel,
    vlm_state: dict[str, torch.Tensor],
    vae_state: dict[str, torch.Tensor],
    dtype: torch.dtype,
    *,
    generator_init: str,
    understander_type: str,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> dict[str, torch.Tensor]:
    overrides = normalize_parameter_precision_overrides(parameter_precision_overrides)
    for component in overrides:
        if not isinstance(getattr(model, component, None), torch.nn.Module):
            raise ValueError(f"parameter_precision_overrides names missing model component {component!r}")

    def storage_dtype(key):
        return coerce_torch_dtype(overrides.get(key.split(".", 1)[0]), default=dtype)

    state = {key: value.detach().cpu().to(dtype=storage_dtype(key)) if value.is_floating_point() else value.detach().cpu() for key, value in model.state_dict().items()}
    native_vlm = model.understander.vlm_model

    model_keys = set(state)
    loaded_understander = 0
    loaded_generator = 0
    loaded_vae = 0

    for key, tensor in vae_state.items():
        vae_key = f"vae.{key}"
        if vae_key not in model_keys:
            raise KeyError(f"Mapped VAE key {key} to missing model key {vae_key}")
        tensor = tensor.detach().cpu().to(dtype=storage_dtype(vae_key))
        if tuple(state[vae_key].shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch for {vae_key}: model={tuple(state[vae_key].shape)} "
                f"vae={tuple(tensor.shape)}"
            )
        state[vae_key] = tensor.clone()
        loaded_vae += 1

    for key, tensor in vlm_state.items():
        tensor = tensor.detach().cpu()
        understander_key = f"understander.vlm_model.{key}"
        if understander_key not in model_keys:
            raise KeyError(f"Mapped VLM key {key} to missing model key {understander_key}")
        if tuple(state[understander_key].shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch for {understander_key}: model={tuple(state[understander_key].shape)} "
                f"source={tuple(tensor.shape)}"
            )
        state[understander_key] = (tensor.to(dtype=storage_dtype(understander_key)) if tensor.is_floating_point() else tensor).clone()
        loaded_understander += 1

        generator_entry = None
        if generator_init == "qwen":
            if understander_type == "qwen3_5":
                generator_entry = _qwen35_text_tensor_to_generator(
                    key,
                    tensor,
                    head_dim=int(model.generator.config.head_dim),
                )
            else:
                generator_key = _qwen3vl_text_key_to_generator(key)
                if generator_key is not None:
                    generator_entry = (generator_key, tensor)
        if generator_entry is not None:
            generator_key, generator_tensor = generator_entry
            if generator_key not in model_keys:
                raise KeyError(f"Mapped Qwen key {key} to missing model key {generator_key}")
            if tuple(state[generator_key].shape) != tuple(generator_tensor.shape):
                raise ValueError(
                    f"Shape mismatch for {generator_key}: model={tuple(state[generator_key].shape)} "
                    f"qwen={tuple(generator_tensor.shape)}"
                )
            state[generator_key] = generator_tensor.to(dtype=storage_dtype(generator_key)).clone()
            loaded_generator += 1

    expected = {f"understander.vlm_model.{key}" for key in native_vlm.state_dict()}
    supplied = {f"understander.vlm_model.{key}" for key in vlm_state}
    if expected != supplied:
        raise ValueError(f"Incomplete VLM restore: missing={sorted(expected - supplied)}, unexpected={sorted(supplied - expected)}")

    logger.info("Video/action flow init loaded understander tensors: %d", loaded_understander)
    logger.info("Video/action flow generator_init=%s loaded tensors: %d", generator_init, loaded_generator)
    logger.info("Video/action flow init loaded VAE tensors: %d", loaded_vae)
    return state


def _export_omni_init(
    *,
    vlm_path: str | None,
    vae_path: str | None,
    output_path: Path,
    compute_dtype: str,
    action_dim: int,
    action_horizon: int,
    state_input_mode: str = "gen",
    max_state_dim: int = 64,
    generator_memory: dict[str, Any] | None = None,
    generator_init: str,
    understander_type: str | None,
    understander_vit_enabled: bool,
    max_shard_size: str,
    generator_attention_layout: str = GENERATOR_ATTENTION_LAYOUT_FULL,
    generator_visibility_mode: str = GENERATOR_VISIBILITY_ALL_VISIBLE,
    training_attention_execution: str | None = None,
    operators: Mapping[str, Any] | None = None,
    generator_vision_frames_per_block: int = 1,
    generator_action_tokens_per_block: int | None = None,
    latent_action: dict[str, Any] | None = None,
    action_factorization: dict[str, Any] | None = None,
    online_policy_contract: str = "navigation",
    generator_hidden_size: int | None = None,
    generator_intermediate_size: int | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> str:
    vlm_dir = _require_dir(vlm_path, name="vlm_path")
    vae_dir = _require_dir(vae_path, name="vae_path")
    dtype = torch_dtype
    begin_policy_export(output_path)

    logger.info(
        "Exporting Video/action flow init: vlm=%s vae=%s output=%s generator_init=%s",
        vlm_dir,
        vae_dir,
        output_path,
        generator_init,
    )
    config = _build_omni_config(
        vlm_dir=vlm_dir,
        vae_dir=vae_dir,
        compute_dtype=compute_dtype,
        action_dim=action_dim,
        action_horizon=action_horizon,
        state_input_mode=state_input_mode,
        max_state_dim=max_state_dim,
        generator_memory=generator_memory,
        generator_attention_layout=generator_attention_layout,
        generator_visibility_mode=generator_visibility_mode,
        training_attention_execution=training_attention_execution,
        operators=operators,
        generator_vision_frames_per_block=generator_vision_frames_per_block,
        generator_action_tokens_per_block=generator_action_tokens_per_block,
        latent_action=latent_action,
        action_factorization=action_factorization,
        understander_type=understander_type,
        understander_vit_enabled=understander_vit_enabled,
        generator_hidden_size=generator_hidden_size,
        generator_intermediate_size=generator_intermediate_size,
        torch_dtype=torch.float32,
    )
    config.dtype = torch_dtype
    model = LayerwiseModel(config, _skip_component_loading=True)
    backend = build_understander_backend(config.understander_backend)
    source = backend.load_model(str(vlm_dir), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager")
    vlm_state = source.state_dict()
    if generator_init == "qwen" and config.understander_backend not in {"qwen3_vl", "qwen3_5"}:
        raise ValueError("generator_init='qwen' imports Qwen decoder weights; use 'scratch' for this source VLM.")
    vae_state = _load_vae_state_dict(vae_dir)
    state = _init_omni_state_dict(
        model,
        vlm_state,
        vae_state,
        dtype,
        generator_init=generator_init,
        understander_type=config.understander_backend or "qwen3",
        parameter_precision_overrides=parameter_precision_overrides,
    )
    del model, source, vlm_state, vae_state
    gc.collect()

    config.save_pretrained(str(output_path))
    _copy_tokenizer_files(vlm_dir, output_path, OMNI_TOKENIZER_FILES)
    _save_sharded_safetensors(state, output_path, max_shard_size=max_shard_size)
    write_policy_export_contract(
        output_path,
        artifact_stage="initialization",
        action_horizon=int(action_horizon),
        runtime={"online_policy_contract": online_policy_contract},
    )
    finalize_policy_checkpoint(output_path, purpose="load")
    return str(output_path)


def _source_transformer_key_to_enactive(key: str) -> str | None:
    if key == "embed_tokens.weight":
        return "understander.embed_tokens.weight"
    if key == "lm_head.weight":
        return "understander.lm_head.weight"
    if key == "norm.weight":
        return "understander.norm.weight"
    if key == "norm_moe_gen.weight":
        return "generator.norm_moe_gen.weight"
    for key_base in ("proj_in.", "proj_out.", "time_embedder.", "action_proj_in.", "action_proj_out."):
        if key.startswith(key_base):
            return f"generator.{key}"
    if key == "action_modality_embed":
        return "generator.action_modality_embed"

    if not key.startswith("layers."):
        return None
    parts = key.split(".")
    if len(parts) < 4:
        return None
    layer_idx = parts[1]
    tail = ".".join(parts[2:])
    understander_mapping = {
        "self_attn.to_q.weight": "self_attn.q_proj.weight",
        "self_attn.to_k.weight": "self_attn.k_proj.weight",
        "self_attn.to_v.weight": "self_attn.v_proj.weight",
        "self_attn.to_out.weight": "self_attn.o_proj.weight",
        "self_attn.norm_q.weight": "self_attn.q_norm.weight",
        "self_attn.norm_k.weight": "self_attn.k_norm.weight",
        "input_layernorm.weight": "input_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    }
    if tail in understander_mapping:
        return f"understander.layers.{layer_idx}.{understander_mapping[tail]}"
    if tail.startswith("mlp."):
        return f"understander.layers.{layer_idx}.{tail}"

    generator_mapping = {
        "self_attn.add_q_proj.weight": "self_attn.add_q_proj.weight",
        "self_attn.add_k_proj.weight": "self_attn.add_k_proj.weight",
        "self_attn.add_v_proj.weight": "self_attn.add_v_proj.weight",
        "self_attn.to_add_out.weight": "self_attn.to_add_out.weight",
        "self_attn.norm_added_q.weight": "self_attn.norm_added_q.weight",
        "self_attn.norm_added_k.weight": "self_attn.norm_added_k.weight",
        "input_layernorm_moe_gen.weight": "input_layernorm_moe_gen.weight",
        "post_attention_layernorm_moe_gen.weight": "post_attention_layernorm_moe_gen.weight",
    }
    if tail in generator_mapping:
        return f"generator.layers.{layer_idx}.{generator_mapping[tail]}"
    if tail.startswith("mlp_moe_gen."):
        return f"generator.layers.{layer_idx}.{tail}"
    return None


def _export_video_init(
    *,
    reference_path: str | None,
    vae_path: str | None,
    output_path: Path,
    compute_dtype: str,
    action_dim: int,
    action_horizon: int,
    state_input_mode: str = "gen",
    max_state_dim: int = 64,
    generator_memory: dict[str, Any] | None = None,
    domain_name: str,
    max_shard_size: str,
    generator_attention_layout: str = GENERATOR_ATTENTION_LAYOUT_FULL,
    generator_visibility_mode: str = GENERATOR_VISIBILITY_ALL_VISIBLE,
    training_attention_execution: str | None = None,
    operators: Mapping[str, Any] | None = None,
    generator_vision_frames_per_block: int = 1,
    generator_action_tokens_per_block: int | None = None,
    latent_action: dict[str, Any],
    action_factorization: dict[str, Any],
    online_policy_contract: str = "navigation",
    torch_dtype: torch.dtype = torch.bfloat16,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> str:
    if latent_action["enabled"] or action_factorization["enabled"]:
        raise ValueError(
            "Video/action flow latent_action/action_factorization init requires understander_vit_enabled=true "
            "so the exporter can instantiate and save the new generator parameters. The video-only "
            "Cosmos3 reference export only remaps existing Cosmos3 tensors."
        )
    ref_dir = _require_dir(reference_path, name="source_checkpoint_path")
    transformer_dir = _require_dir(ref_dir / "transformer", name="source_checkpoint_path/transformer")
    tokenizer_dir = _require_dir(ref_dir / "text_tokenizer", name="source_checkpoint_path/text_tokenizer")
    vae_dir = _require_dir(vae_path or (ref_dir / "vae"), name="vae_path")
    begin_policy_export(output_path)

    logger.info("Exporting Cosmos3 video init: ref=%s vae=%s output=%s", ref_dir, vae_dir, output_path)
    with (transformer_dir / "config.json").open("r", encoding="utf-8") as f:
        ref_cfg: dict[str, Any] = json.load(f)
    source_action_dim = ref_cfg.get("action_dim")
    if source_action_dim is not None and int(action_dim) != int(source_action_dim):
        raise ValueError(
            "Native video_action_flow reference initialization preserves its action projection weights: "
            f"source action_dim={source_action_dim}, requested={action_dim}. "
            "Use the source action width or initialize a new generator from a VLM and VAE."
        )
    vae_config = _load_vae_config(vae_dir)

    transformer_cfg = {k: ref_cfg[k] for k in _VIDEO_TRANSFORMER_KEEP_KEYS if k in ref_cfg}
    transformer_cfg["sound_gen"] = False
    transformer_cfg["sound_dim"] = None
    transformer_cfg["action_gen"] = True
    transformer_cfg["action_dim"] = int(action_dim or transformer_cfg.get("action_dim", 64))

    enactive_config = {
        "model_type": "layerwise",
        "generator_core": "video_action_flow",
        "vlm_config": {},
        "understander_backend": None,
        "transformer_cfg": transformer_cfg,
        "vae_config": sanitize_vae_config(vae_config),
        "vae_pretrained_path": None,
        "text_tokenizer_path": ".",
        "action_dim": int(transformer_cfg.get("action_dim", action_dim)),
        "action_horizon": int(action_horizon),
        "state_input_mode": normalize_state_input_mode(state_input_mode),
        "max_state_dim": int(max_state_dim),
        "generator_memory": normalize_generator_memory_config(generator_memory),
        "domain_name": str(domain_name),
        "compute_dtype": compute_dtype,
        "dtype": _dtype_name(torch_dtype),
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "fps": 24.0,
        "vae_scale_factor_temporal": int(vae_config.get("scale_factor_temporal", 4)),
        "generator_attention_layout": normalize_generator_attention_layout(
            generator_attention_layout,
            default=GENERATOR_ATTENTION_LAYOUT_FULL,
        ),
        "generator_visibility_mode": normalize_generator_visibility_mode(generator_visibility_mode),
        "training_attention_execution": normalize_training_attention_execution(training_attention_execution),
        "operators": operators_to_dicts(
            normalize_operators(operators, allowed=("mot_attention",))
            or {"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA}
        ),
        "generator_vision_frames_per_block": int(generator_vision_frames_per_block),
        "generator_action_tokens_per_block": (
            None if generator_action_tokens_per_block is None else int(generator_action_tokens_per_block)
        ),
        "understander_vit_enabled": False,
        "image_pad_token_id": None,
    }
    enactive_config.update(latent_action=latent_action, action_factorization=action_factorization)
    assert_brand_neutral_checkpoint_payload(enactive_config, artifact_name="config.json")
    with (output_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(enactive_config, f, indent=2)

    state_dict: dict[str, torch.Tensor] = {}
    dropped = 0
    for key, tensor in _load_safetensors_tree(transformer_dir, file_stem="diffusion_pytorch_model").items():
        mapped = _source_transformer_key_to_enactive(key)
        if mapped is None:
            dropped += 1
            continue
        state_dict[mapped] = tensor
    logger.info("Remapped Cosmos3 video transformer tensors: %d (dropped %d)", len(state_dict), dropped)
    if uses_gen_state(state_input_mode):
        projection = torch.nn.Linear(max_state_dim, int(transformer_cfg["hidden_size"]))
        state_dict.update({f"generator.state_proj.{name}": tensor for name, tensor in projection.state_dict().items()})

    if enactive_config["generator_memory"]["type"] != "none":
        memory = TTTGeneratorMemory(
            enactive_config["generator_memory"], num_layers=int(transformer_cfg["num_hidden_layers"]),
            hidden_size=int(transformer_cfg["hidden_size"]), initializer_std=0.02,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        state_dict.update({f"generator.generator_memory.{name}": tensor for name, tensor in memory.state_dict().items()})

    vae_state = _load_vae_state_dict(vae_dir)
    for key, tensor in vae_state.items():
        state_dict[f"vae.{key}"] = tensor
    logger.info("Added Cosmos3 video VAE tensors: %d", len(vae_state))

    overrides = normalize_parameter_precision_overrides(parameter_precision_overrides)
    unexpected = set(overrides) - {"understander", "generator", "vae"}
    if unexpected:
        raise ValueError(f"parameter_precision_overrides names missing model components: {sorted(unexpected)}")
    state_dict = {
        key: tensor.to(dtype=coerce_torch_dtype(overrides.get(key.split(".", 1)[0]), default=torch_dtype))
        if tensor.is_floating_point() else tensor
        for key, tensor in state_dict.items()
    }
    _copy_tokenizer_files(tokenizer_dir, output_path, VIDEO_TOKENIZER_FILES)
    _save_sharded_safetensors(state_dict, output_path, max_shard_size=max_shard_size)
    write_policy_export_contract(
        output_path,
        artifact_stage="initialization",
        action_horizon=int(action_horizon),
        runtime={"online_policy_contract": online_policy_contract},
    )
    finalize_policy_checkpoint(output_path, purpose="load")
    return str(output_path)


def export_init(
    *,
    output_dir: str,
    vlm_path: str | None = None,
    source_checkpoint: str | None = None,
    vae_path: str | None = None,
    source_checkpoint_path: str | None = None,
    understander_vit_enabled: bool | None = None,
    understander_type: str | None = None,
    generator_init: str | None = None,
    generator_hidden_size: int | None = None,
    generator_intermediate_size: int | None = None,
    parameter_precision_overrides: dict[str, str] | None = None,
    action_dim: int | None = None,
    action_horizon: int | None = None,
    state_input_mode: str | None = None,
    max_state_dim: int | None = None,
    generator_memory: dict[str, Any] | None = None,
    domain_name: str | None = None,
    generator_attention_layout: str | None = None,
    generator_visibility_mode: str | None = None,
    training_attention_execution: str | None = None,
    operators: Mapping[str, Any] | None = None,
    generator_vision_frames_per_block: int | None = None,
    generator_action_tokens_per_block: int | None = None,
    latent_action: dict[str, Any] | None = None,
    action_factorization: dict[str, Any] | None = None,
    compute_dtype: str | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    max_shard_size: str = "5GB",
    online_policy_contract: str | None = None,
    verify: bool = False,
) -> str:
    """Export a self-contained layerwise video/action flow initialization checkpoint.

    The training stack calls this directly through enactive.core.checkpoint.ensure; it
    intentionally stays independent of optional demo tooling.
    """

    if source_checkpoint is not None:
        if vlm_path or source_checkpoint_path:
            raise ValueError("Choose source_checkpoint, vlm_path, or source_checkpoint_path as the initialization source")
        from enactive.modeling.models.layerwise.init_export import export_layerwise_source_init

        source_config = VideoActionFlowConfig.from_pretrained(source_checkpoint)
        if vae_path or parameter_precision_overrides or generator_init is not None:
            raise ValueError("Source initialization must preserve its VAE and generator parameter initialization")
        source_fields = {
            "action_dim": action_dim, "action_horizon": action_horizon,
            "state_input_mode": state_input_mode, "max_state_dim": max_state_dim,
            "domain_name": domain_name, "generator_attention_layout": generator_attention_layout,
            "generator_vision_frames_per_block": generator_vision_frames_per_block,
            "generator_action_tokens_per_block": generator_action_tokens_per_block,
            "understander_vit_enabled": understander_vit_enabled, "compute_dtype": compute_dtype,
        }
        for field, requested in source_fields.items():
            if requested is not None and requested != getattr(source_config, field):
                raise ValueError(f"Source initialization must preserve checkpoint-owned {field}")
        source_config.apply_operators_override(operators)
        if training_attention_execution is not None:
            source_config.training_attention_execution = normalize_training_attention_execution(training_attention_execution)
        if understander_type not in {None, "auto"} and normalize_understander_backend_name(understander_type) != source_config.understander_backend:
            raise ValueError("Source initialization must preserve checkpoint-owned understander_backend")
        for field, requested in (("generator_hidden_size", generator_hidden_size),
                                 ("generator_intermediate_size", generator_intermediate_size)):
            actual = getattr(source_config, field) or source_config.transformer_cfg[field.removeprefix("generator_")]
            if requested is not None and requested != actual:
                raise ValueError(f"Source initialization must preserve checkpoint-owned {field}")
        if generator_visibility_mode is not None and normalize_generator_visibility_mode(generator_visibility_mode) != source_config.generator_visibility_mode:
            raise ValueError("Source initialization must preserve checkpoint-owned generator_visibility_mode")
        requested_action_config = normalize_action_config(
            action_dim=source_config.action_dim, generator_visibility_mode=source_config.generator_visibility_mode,
            latent_action=source_config.latent_action if latent_action is None else latent_action,
            action_factorization=source_config.action_factorization if action_factorization is None else action_factorization,
        )
        if any(value != getattr(source_config, field) for field, value in requested_action_config.items()):
            raise ValueError("Source initialization must preserve checkpoint-owned action representation")
        return export_layerwise_source_init(
            source_checkpoint=source_checkpoint, output_dir=output_dir,
            generator_core="video_action_flow", generator_memory=generator_memory,
            online_policy_contract=online_policy_contract,
            torch_dtype=torch_dtype, device="cpu", verify=verify, config=source_config,
            max_shard_size=max_shard_size,
        )

    online_policy_contract = online_policy_contract or "navigation"
    understander_vit_enabled = True if understander_vit_enabled is None else understander_vit_enabled
    understander_type = "auto" if understander_type is None else understander_type
    generator_init = "scratch" if generator_init is None else generator_init
    action_dim = 16 if action_dim is None else action_dim
    action_horizon = 8 if action_horizon is None else action_horizon
    state_input_mode = "gen" if state_input_mode is None else state_input_mode
    max_state_dim = 64 if max_state_dim is None else max_state_dim
    domain_name = "camera_pose" if domain_name is None else domain_name
    generator_attention_layout = GENERATOR_ATTENTION_LAYOUT_FULL if generator_attention_layout is None else generator_attention_layout
    generator_vision_frames_per_block = 1 if generator_vision_frames_per_block is None else generator_vision_frames_per_block

    if generator_init not in {"scratch", "qwen"}:
        raise ValueError("generator_init must be 'scratch' or 'qwen'")
    state_input_mode = normalize_state_input_mode(state_input_mode)
    if type(max_state_dim) is not int or max_state_dim <= 0:
        raise ValueError("max_state_dim must be a positive integer")
    if not vlm_path:
        if understander_vit_enabled:
            raise ValueError("vlm_path is required when understander_vit_enabled=true")
        if generator_hidden_size is not None or generator_intermediate_size is not None:
            raise ValueError("Independent generator dimensions require VLM-backed initialization; reference generator tensor dimensions are fixed.")
        if normalize_understander_backend_name(understander_type) != "auto":
            raise ValueError(
                "Video-only initialization uses the native reference understander; "
                "understander_type must be 'auto' when vlm_path is absent."
            )
        if generator_init != "scratch":
            raise ValueError(
                "generator_init='qwen' applies only to VLM initialization; "
                "video-only initialization imports the reference generator weights."
            )
    output_path = Path(output_dir).expanduser()
    dtype_name = compute_dtype or _dtype_name(torch_dtype)
    operators = normalize_operators(operators, allowed=("mot_attention",))
    generator_visibility_mode = normalize_generator_visibility_mode(
        generator_visibility_mode,
        default=GENERATOR_VISIBILITY_ALL_VISIBLE,
    )
    normalized_action_config = normalize_action_config(
        action_dim=action_dim,
        generator_visibility_mode=generator_visibility_mode,
        latent_action=latent_action,
        action_factorization=action_factorization,
    )

    if vlm_path:
        path = _export_omni_init(
            vlm_path=vlm_path,
            vae_path=vae_path,
            output_path=output_path,
            compute_dtype=dtype_name,
            action_dim=action_dim,
            action_horizon=action_horizon,
            state_input_mode=state_input_mode,
            max_state_dim=max_state_dim,
            generator_memory=generator_memory,
            generator_init=generator_init,
            generator_hidden_size=generator_hidden_size,
            generator_intermediate_size=generator_intermediate_size,
            torch_dtype=torch_dtype,
            parameter_precision_overrides=parameter_precision_overrides,
            understander_type=understander_type,
            understander_vit_enabled=understander_vit_enabled,
            max_shard_size=max_shard_size,
            generator_attention_layout=generator_attention_layout,
            generator_visibility_mode=generator_visibility_mode,
            training_attention_execution=training_attention_execution,
            operators=operators,
            generator_vision_frames_per_block=generator_vision_frames_per_block,
            generator_action_tokens_per_block=generator_action_tokens_per_block,
            **normalized_action_config,
            online_policy_contract=online_policy_contract,
        )
    else:
        path = _export_video_init(
            reference_path=source_checkpoint_path,
            torch_dtype=torch_dtype,
            parameter_precision_overrides=parameter_precision_overrides,
            vae_path=vae_path,
            output_path=output_path,
            compute_dtype=dtype_name,
            action_dim=action_dim,
            action_horizon=action_horizon,
            state_input_mode=state_input_mode,
            max_state_dim=max_state_dim,
            generator_memory=generator_memory,
            domain_name=domain_name,
            max_shard_size=max_shard_size,
            generator_attention_layout=generator_attention_layout,
            generator_visibility_mode=generator_visibility_mode,
            training_attention_execution=training_attention_execution,
            operators=operators,
            generator_vision_frames_per_block=generator_vision_frames_per_block,
            generator_action_tokens_per_block=generator_action_tokens_per_block,
            **normalized_action_config,
            online_policy_contract=online_policy_contract,
        )

    if verify:
        LayerwiseModel.from_pretrained(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a self-contained Cosmos3 policy checkpoint.")
    parser.add_argument("--reference-path", required=True, help="Top-level Cosmos3-Nano snapshot directory.")
    parser.add_argument("--vae-path", default=None, help="Optional VAE directory; defaults to <reference>/vae.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--action-dim", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--domain-name", default="camera_pose")
    parser.add_argument("--compute-dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action_dim <= 0 or args.action_horizon <= 0:
        parser.error("--action-dim and --action-horizon must be positive")
    export_init(
        output_dir=args.output_dir,
        source_checkpoint_path=args.reference_path,
        vae_path=args.vae_path,
        understander_vit_enabled=False,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        state_input_mode="und",
        domain_name=args.domain_name,
        compute_dtype=args.compute_dtype,
        max_shard_size=args.max_shard_size,
        verify=args.verify,
    )
    return 0


__all__ = ["export_init"]


if __name__ == "__main__":
    raise SystemExit(main())
