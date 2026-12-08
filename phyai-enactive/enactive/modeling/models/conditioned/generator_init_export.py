from __future__ import annotations

import logging
import json
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors_file

from enactive.modeling.models.conditioned.component_schema import (
    begin_conditioned_generator_component_export,
    build_conditioned_generator_component_manifest,
    finalize_conditioned_generator_component_checkpoint,
    write_conditioned_generator_component_manifest,
)
from enactive.modeling.models.conditioned.generator_model import ConditionedGeneratorForGoalConditioning
from enactive.modeling.models.conditioned.generator_config import (
    CONDITIONED_GENERATOR_CONDITION_DIM,
    ConditionedGeneratorConfig,
    build_cross_attention_dit_config,
)

logger = logging.getLogger(__name__)


def map_gr00t_generator_state_dict(
    source_state_dict: dict[str, torch.Tensor],
    *,
    drop_state_output: bool,
) -> dict[str, torch.Tensor]:
    prefix = "generator."
    mapped = {
        key.removeprefix(prefix): value
        for key, value in source_state_dict.items()
        if key.startswith(prefix)
    }
    if not mapped:
        raise ValueError("GR00T checkpoint contains no generator.* tensors")
    if drop_state_output:
        mapped.pop("state_encoder.layer2.W", None)
        mapped.pop("state_encoder.layer2.b", None)
    return mapped


def load_gr00t_state_dict(checkpoint_path: str) -> dict[str, torch.Tensor]:
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"GR00T checkpoint not found: {checkpoint_path}")
    if checkpoint_path.is_dir():
        return load_gr00t_state_dict_from_dir(checkpoint_path)

    extension = checkpoint_path.suffix.lower()
    if extension in {".pth", ".pt", ".bin"}:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    elif extension == ".safetensors":
        state_dict = load_safetensors_file(str(checkpoint_path), device="cpu")
    else:
        raise ValueError(
            "Unsupported GR00T checkpoint format: "
            f"{checkpoint_path}. Expected .pth/.pt/.bin, .safetensors, or a model directory."
        )
    if not isinstance(state_dict, dict):
        raise TypeError(f"Loaded GR00T checkpoint is not a state_dict dict: {type(state_dict)}")
    return state_dict


def load_gr00t_state_dict_from_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    index_file = model_dir / "model.safetensors.index.json"
    state_dict = {}
    if index_file.exists():
        with index_file.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_names = sorted(set(index_data.get("weight_map", {}).values()))
        if not shard_names:
            raise ValueError(f"Invalid safetensors index file: {index_file}")
        for shard_name in shard_names:
            shard_path = model_dir / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
            state_dict.update(load_safetensors_file(str(shard_path), device="cpu"))
        return state_dict

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    if safetensors_files:
        for safetensors_file in safetensors_files:
            state_dict.update(load_safetensors_file(str(safetensors_file), device="cpu"))
        return state_dict

    pth_files = sorted(
        file_path for file_path in model_dir.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in {".pth", ".pt", ".bin"}
    )
    if len(pth_files) == 1:
        loaded = torch.load(pth_files[0], map_location="cpu")
        if not isinstance(loaded, dict):
            raise TypeError(f"Loaded GR00T checkpoint is not a state_dict dict: {type(loaded)}")
        return loaded

    raise FileNotFoundError(
        "No supported checkpoint files found in model directory: "
        f"{model_dir}. Expected model.safetensors.index.json, *.safetensors, or a single .pth/.pt/.bin file."
    )


def build_default_conditioned_generator_config(dinov2_encoder_name: str = "vits") -> ConditionedGeneratorConfig:
    structure = build_cross_attention_dit_config(
        und_embedding_dim=CONDITIONED_GENERATOR_CONDITION_DIM, model_dtype="float32",
        dinov2_encoder_name=dinov2_encoder_name,
    )
    return ConditionedGeneratorConfig(**structure)


def export_conditioned_generator_init(
    *,
    gr00t_checkpoint: str,
    depth_anything_checkpoint: str,
    output_dir: str,
    dinov2_encoder_name: str = "vits",
    device: str | None = None,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir).expanduser()
    config = build_default_conditioned_generator_config(dinov2_encoder_name=dinov2_encoder_name)
    config._name_or_path = ""
    config.trajectory_representation = "step_delta"
    config.action_horizon = int(config.generator_cfg.action_horizon)
    model = ConditionedGeneratorForGoalConditioning(config).to(device).eval()

    logger.info("Loading GR00T generator weights from %s", gr00t_checkpoint)
    gr00t_state_dict = load_gr00t_state_dict(gr00t_checkpoint)
    generator_state_dict = map_gr00t_generator_state_dict(
        gr00t_state_dict,
        drop_state_output="state" in config.generator_cfg.kv_sources,
    )
    model.generator.flow_model.load_state_dict(generator_state_dict, strict=False)

    logger.info("Loading DepthAnythingV2 vision weights from %s", depth_anything_checkpoint)
    depthanything_state_dict = torch.load(depth_anything_checkpoint, map_location="cpu")
    model.generator.vision_encoder.load_state_dict(depthanything_state_dict, strict=False)

    begin_conditioned_generator_component_export(output_path)
    model.save_pretrained(str(output_path))
    write_conditioned_generator_component_manifest(
        output_path,
        build_conditioned_generator_component_manifest(
            trajectory_representation=config.trajectory_representation,
            action_horizon=config.action_horizon,
        ),
    )
    finalize_conditioned_generator_component_checkpoint(output_path)
    return str(output_path)
