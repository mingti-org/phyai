"""Check an explicit training checkpoint on CPU before launching workers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.validate import load_checkpoint_config


def check_checkpoint_field(expected, actual, field: str) -> None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            check_checkpoint_field(value, actual.get(key), f"{field}.{key}")
    elif actual != expected:
        hint = " Convert the checkpoint's vision QKV layout first." if field == "vision_qkv_layout" else ""
        raise ValueError(f"Checkpoint mismatch for {field}: requested={expected!r}, checkpoint={actual!r}.{hint}")


def check_understander_architecture(expected, config: dict) -> None:
    if isinstance(expected, str):
        expected = json.loads(expected)
    if expected is not None:
        if not isinstance(expected, dict) or not expected:
            raise ValueError("understander_architecture requires a nonempty mapping of VLM dimensions")
        check_checkpoint_field(expected, config, "understander_architecture")


def _check_flow_stat_horizon(root: Path, horizon: int) -> None:
    """Compare the data horizon to stored normalization buffers without loading weights."""
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    single = root / "model.safetensors"

    def is_flow_stat(name: str) -> bool:
        return name.rsplit(".", 1)[-1] in {"traj_min", "traj_max"}

    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
        shards = {root / shard for key, shard in weights.items() if is_flow_stat(key)}
    else:
        shards = {single} if single.is_file() else set()
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in filter(is_flow_stat, handle.keys()):
                shape = handle.get_slice(key).get_shape()
                if shape:
                    check_checkpoint_field(horizon, shape[0], f"action_horizon ({key})")


def validate_training_init(path, model: dict, data: dict | None = None, *, resume: bool = False) -> str:
    model = model.get("model", model)
    if "understander_state_prompt_dims" in model:
        raise ValueError(
            "Remove model.understander_state_prompt_dims. "
            "Training derives it from Data and resume restores it from the checkpoint."
        )
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Training checkpoint directory does not exist: {root}")
    saved = load_checkpoint_config(root)
    generator = saved.get("dit_config", {}).get("generator_cfg", {})
    vlm = saved.get("vlm_config") or {}
    structural = {**generator, **saved}
    structural["vision_qkv_layout"] = saved.get("vision_qkv_layout", "separate")
    if model.get("generator_core") == "action_flow" and model.get("understander_backend") == "paligemma":
        from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout

        model = {**model, "vision_qkv_layout": normalize_vision_qkv_layout(model.get("vision_qkv_layout"))}
    for key in (
        "model_type",
        "generator_core",
        "understander_backend",
        "action_dim",
        "state_input_mode",
        "vision_qkv_layout",
        "conditioned_action_core",
        "conditioned_condition_source",
        "conditioned_condition_projector",
    ):
        expected = model.get(key)
        if expected is not None and not (key == "understander_backend" and expected == "auto"):
            check_checkpoint_field(expected, structural.get(key), key)
    from enactive.core.config.visual_memory import requested_visual_memory_type, visual_memory_config_from_model

    visual_type = requested_visual_memory_type(model)
    if visual_type is not None:
        check_checkpoint_field(visual_type, visual_memory_config_from_model(saved)["type"], "visual_memory.type")
    check_understander_architecture(model.get("understander_architecture"), vlm.get("vl_config", vlm))
    if resume:
        from enactive.core.checkpoint.schema import validate_policy_checkpoint_directory

        validate_policy_checkpoint_directory(root, purpose="resume")
    else:
        validate_loadable_policy_checkpoint(root)
    data = data or {}
    data = data.get("data", data)
    horizon = data.get("action_horizon")
    from enactive.modeling.models.common.registry import resolve_enactive_model_class

    # Use the same family-owned shape and operator rules as the training loader.
    family = resolve_enactive_model_class(saved["model_type"])
    config = family.prepare_training_load_config(
        str(root), SimpleNamespace(**model), action_horizon=horizon if "action_horizon" in saved else None
    )
    if getattr(config, "inject_rel_pose_generator", False):
        from enactive.training.sft.navigation_normalization import uses_task_normalization

        if uses_task_normalization(data):
            raise ValueError("Task navigation normalization does not support checkpoint inject_rel_pose_generator=true")
    if horizon is not None:
        _check_flow_stat_horizon(root, horizon)
    return str(root)


def validate_frozen_training_model(
    path: str | Path, model: dict, *, trainable_components: tuple[str, ...] = (),
) -> str:
    """Verify selected Model fields against frozen weights, without applying training overrides."""
    from enactive.modeling.models.common.registry import resolve_enactive_model_class
    from enactive.modeling.ops.config import normalize_operators, operators_to_dicts

    model = model.get("model", model)
    root = validate_training_init(path, model)
    saved = load_checkpoint_config(root)
    family = resolve_enactive_model_class(saved["model_type"])
    resolved = family.config_class.from_pretrained(root).to_dict()
    structural = {**resolved.get("dit_config", {}).get("generator_cfg", {}), **resolved}
    checked_source_fields = {"understander_architecture", "generator_hidden_size", "generator_intermediate_size"}
    for field, expected in model.items():
        if field in trainable_components or field in checked_source_fields or expected is None:
            continue
        if field == "understander_backend" and expected == "auto":
            continue
        if field == "operators":
            expected = operators_to_dicts(normalize_operators(expected))
        check_checkpoint_field(expected, structural.get(field), f"frozen model.{field}")
    return root
