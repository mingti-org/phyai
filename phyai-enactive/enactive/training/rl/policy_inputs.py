"""Compose the checkpoint-owned inputs consumed by on-policy RL."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.loading import checkpoint_sidecar_source_dirs, resolve_prompt_path
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.schema import VLA_METADATA_FILENAME
from enactive.core.common.action_representation import normalize_navigation_action_representation
from enactive.core.common.navigation_normalization import NAVIGATION_TASKS


def prepare_policy_action_tokenizer(model, processor, tokenizer_path: Path) -> None:
    from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

    action_tokenizer = load_action_tokenizer(str(tokenizer_path))
    if action_tokenizer.add_tokens_to_tokenizer(processor.tokenizer) and hasattr(model, "understander"):
        model.understander.resize_token_embeddings(len(processor.tokenizer))
    if not hasattr(model, "set_action_tokenizer"):
        raise RuntimeError(f"{type(model).__name__} does not support history action token injection")
    model.set_action_tokenizer(action_tokenizer)


def resolve_rl_prompt(checkpoint: Path, *, override: str | Path | None = None) -> str:
    resolved, _ = resolve_prompt_path(checkpoint, prompt_path=override, env_var=None, require_checkpoint=False)
    path = Path(resolved).resolve()
    if override is None and not path.is_relative_to(checkpoint.resolve()):
        raise ValueError(
            f"Checkpoint {checkpoint} must contain its declared prompt recipe. "
            "Set model.prompt_path explicitly to use a different prompt."
        )
    if path.suffix != ".py":
        raise ValueError(f"RL prompt recipe must be a Python file: {path}")
    return str(path)


def resolve_policy_inputs(model: Mapping[str, Any], *, navigation_task: str | None = None) -> dict[str, Any]:
    model_path = model.get("model_path")
    if not isinstance(model_path, (str, Path)) or not str(model_path).strip():
        raise ValueError("model.model_path must name a policy checkpoint")
    root = checkpoint_sidecar_source_dirs(model_path)[0].resolve()
    manifest = validate_loadable_policy_checkpoint(root)
    runtime = manifest["runtime"]
    saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
    dit = saved.get("dit_config") or {}
    generator = dit.get("generator_cfg") or {}
    action_dim = generator.get("action_dim")
    horizon = generator.get("action_horizon", dit.get("action_horizon"))
    valid_action_dim = runtime.get("valid_action_dim")
    if type(horizon) is not int or horizon <= 0 or type(action_dim) is not int or action_dim <= 0:
        raise ValueError("On-policy RL requires positive action_horizon and padded action_dim in checkpoint config.json")
    if runtime.get("action_horizon") not in (None, horizon):
        raise ValueError("Checkpoint runtime.action_horizon differs from the generator action_horizon")
    if type(valid_action_dim) is not int or not 0 < valid_action_dim <= action_dim:
        raise ValueError("On-policy RL requires checkpoint runtime.valid_action_dim within its padded action_dim")
    model_type = manifest["model_family"]
    if model_type != "layerwise" or saved.get("generator_core") != "action_flow":
        raise ValueError("On-policy RL requires a layerwise action_flow checkpoint for flow-matching rollout and replay")
    representation = normalize_navigation_action_representation(runtime.get("trajectory_representation"))
    embodiment_id = model.get("embodiment_id", runtime.get("embodiment_id", 0))
    if type(embodiment_id) is not int or embodiment_id < 0:
        raise ValueError("model.embodiment_id must be a non-negative integer")
    embodiment_count = generator.get("max_num_embodiments")
    if embodiment_count is not None and not 0 <= embodiment_id < int(embodiment_count):
        raise ValueError("model.embodiment_id is outside the checkpoint generator's embodiment table")
    for key, expected in {
        "model_type": model_type,
        "action_dim": action_dim,
        "num_action_chunks": horizon,
        "trajectory_representation": representation,
    }.items():
        if key in model and model[key] != expected:
            raise ValueError(f"model.{key} must match the checkpoint value {expected!r}. Omit it to derive the value.")

    prompt = model.get("prompt_path")
    metadata = model.get("metadata_path")
    for key, value in (("prompt_path", prompt), ("metadata_path", metadata)):
        if key in model and (not isinstance(value, (str, Path)) or not str(value).strip()):
            raise ValueError(f"model.{key} must be a non-empty path when supplied")
    prompt_path = resolve_rl_prompt(root, override=prompt)
    action_norm_mode = model.get("action_norm_mode")
    if "action_norm_mode" in model and action_norm_mode not in ("q99", "min_max"):
        raise ValueError("model.action_norm_mode must be q99 or min_max")
    normalization = _resolve_normalization(
        root, manifest, metadata, navigation_task=navigation_task, mode=action_norm_mode,
        representation=representation, valid_action_dim=valid_action_dim, horizon=horizon,
    )
    return {
        "model_path": str(root),
        "model_type": model_type,
        "action_dim": action_dim,
        "num_action_chunks": horizon,
        "valid_action_dim": valid_action_dim,
        "action_rollout_adapter": "flow_matching",
        "checkpoint_num_inference_steps": runtime.get("num_inference_steps") or generator.get("num_inference_timesteps", 4),
        "prompt_path": prompt_path,
        "embodiment_id": embodiment_id,
        "trajectory_representation": representation,
        **normalization,
    }


def _resolve_normalization(
    root, manifest, metadata, *, navigation_task, mode, representation, valid_action_dim, horizon
) -> dict[str, Any]:
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers, uses_task_normalization

    if metadata is None and uses_task_normalization(root):
        if navigation_task not in NAVIGATION_TASKS:
            raise ValueError(
                f"Checkpoint task normalization does not support {navigation_task!r} RL episodes. "
                "Select compatible legacy statistics explicitly via model.metadata_path."
            )
        if (valid_action_dim, representation) != (4, "step_delta") or mode not in (None, "q99"):
            raise ValueError("Checkpoint task normalization requires 4D step_delta actions and model.action_norm_mode=q99")
        normalizer = NavigationNormalizers(root).for_task(navigation_task)
        return {
            "metadata_path": None,
            "navigation_normalization_task": navigation_task,
            "action_norm_mode": normalizer.action_norm_mode,
            "reduce_action_horizon_stats": normalizer.reduce_action_horizon_stats,
        }
    if metadata is None and manifest.get("metadata_file") != VLA_METADATA_FILENAME:
        raise ValueError("On-policy RL requires checkpoint-local normalization or explicit model.metadata_path")
    path = root / VLA_METADATA_FILENAME if metadata is None else Path(metadata).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RL metadata file does not exist: {path}")
    reduce_stats = manifest["runtime"].get("reduce_action_horizon_stats", False)
    effective_mode = _validate_navigation_stats(
        path, representation=representation, mode=mode, reduce_stats=reduce_stats,
        valid_action_dim=valid_action_dim, horizon=horizon,
    )
    return {
        "metadata_path": str(path),
        "navigation_normalization_task": None,
        "action_norm_mode": effective_mode,
        "reduce_action_horizon_stats": reduce_stats,
    }


def _validate_navigation_stats(
    path: Path, *, representation: str, mode: str | None, reduce_stats: bool, valid_action_dim: int, horizon: int
) -> str:
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer

    try:
        normalizer = MetadataNormalizer(
            path, trajectory_representation=representation, action_norm_mode=mode, reduce_action_horizon_stats=reduce_stats
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid RL normalization metadata at {path}: {exc}") from exc
    for low, high in ((normalizer.state_min, normalizer.state_max), (normalizer.relpose_state_min, normalizer.relpose_state_max)):
        if low.shape != (4,) or high.shape != (4,) or not (low.isfinite() & high.isfinite() & (low <= high)).all():
            raise ValueError(f"RL metadata {path} must contain valid four-dimensional state bounds")
    action_shapes = {(valid_action_dim,), (1, valid_action_dim), (horizon, valid_action_dim)}
    for field in ("action_min", "action_max", "action_q01", "action_q99"):
        value = getattr(normalizer, field)
        if tuple(value.shape) not in action_shapes or not value.isfinite().all():
            raise ValueError(
                f"RL metadata {path} {field} must contain finite statistics for "
                f"valid_action_dim={valid_action_dim} and action_horizon={horizon}, got {tuple(value.shape)}"
            )
    for low, high in ((normalizer.action_min, normalizer.action_max), (normalizer.action_q01, normalizer.action_q99)):
        if low.shape != high.shape or (low > high).any():
            raise ValueError(f"RL metadata {path} contains inconsistent action normalization bounds")
    return normalizer.action_norm_mode
