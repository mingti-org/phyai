from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from enactive.core.common.action_representation import (
    CHUNK_ANCHOR,
    STEP_DELTA,
    normalize_action_representation,
)
from enactive.core.checkpoint.policy_tokenizer import checkpoint_policy_text_tokenizer
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    COMPONENT_MANIFEST_FILENAME,
    DEFAULT_NUM_INFERENCE_STEPS,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
    TRAINER_STATE_FILENAME,
    VLA_METADATA_FILENAME,
    _checkpoint_directory_global_step,
    _load_trainer_state_global_step,
    _validate_policy_weight_layout,
    checkpoint_model_family,
    validate_policy_checkpoint_directory,
    validate_checkpoint_runtime_abi,
)
from enactive.modeling.models.common.flow_matching_config import find_retired_training_rtc_fields


_PERIODIC_CHECKPOINT_PATTERN = re.compile(r"^checkpoint-\d+$")
_RUNTIME_KEYS = (
    "artifact_stage",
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
    "visual_memory",
    "understander_image_resolution",
    "canonical_history_target_path_length_m",
    "canonical_sampling_rule",
    "state_input_mode",
    "training_compute_precision",
    "training_model_state_required",
    "training_parameter_precision",
    "training_parameter_precision_overrides",
    "reduction_precision",
    "parameter_precision",
    "parameter_precision_overrides",
    "embodiment_id",
    "num_inference_steps",
    "policy_tokenizer_file",
    "optimizer_precision",
)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON from {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return payload


def _optional_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    # A present sidecar is part of the checkpoint's declared state.  Treating
    # malformed JSON as "missing" silently changes runtime defaults and can
    # load a policy with a different action/precision contract.
    return _read_json_object(path)


def _coerce_step(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        step = int(value)
    except (TypeError, ValueError):
        return None
    return step if step >= 0 else None


def _validate_manifest_free_policy_checkpoint(root: Path) -> dict[str, Any]:
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Loadable policy checkpoint is missing config.json: {config_path}")

    config = _read_json_object(config_path)
    from enactive.core.config.visual_memory import normalize_visual_memory_config
    from enactive.modeling.models.common.operator_config import validate_saved_operator_config

    validate_saved_operator_config(config)
    if "visual_memory" in config:
        normalize_visual_memory_config(config["visual_memory"])
    if "visual_memory_include_proprio" in config:
        raise ValueError("visual_memory_include_proprio has been removed; historical state checkpoints are unsupported")
    model_family = checkpoint_model_family(config)
    _validate_policy_weight_layout(root, purpose="load")

    tokenizer_path = root / POLICY_TOKENIZER_FILENAME
    if (tokenizer_path.exists() or tokenizer_path.is_symlink()) and checkpoint_policy_text_tokenizer(root) is None:
        raise ValueError(f"Checkpoint contains a missing or empty policy tokenizer: {tokenizer_path}")

    earlier = _optional_json_object(root / "vla_metadata_manifest.json")
    action_tokenizer = _optional_json_object(root / "action_tokenizer_config.json")
    if "understander_sampling" in earlier or "understander_sampling" in config:
        raise ValueError("Checkpoint understander_sampling is retired; declare visual_memory.history")
    runtime: dict[str, Any] = {}
    for key in _RUNTIME_KEYS:
        if key in earlier:
            runtime[key] = earlier[key]
            continue
        if key in config:
            runtime[key] = config[key]

    if action_tokenizer:
        for key in ("understander_memory_size", "state_input_mode"):
            if action_tokenizer.get(key) is not None:
                runtime[key] = action_tokenizer[key]
        if runtime.get("action_horizon") is None:
            runtime["action_horizon"] = action_tokenizer.get("H_fut")

    if runtime.get("trajectory_representation") is None:
        runtime["trajectory_representation"] = (
            CHUNK_ANCHOR if bool(config.get("use_absolute_trajectory")) else STEP_DELTA
        )
    else:
        runtime["trajectory_representation"] = normalize_action_representation(
            runtime["trajectory_representation"]
        )
    runtime.setdefault("embodiment_id", 0)
    if runtime.get("num_inference_steps") is None:
        steps = config.get("num_inference_steps")
        if steps is None:
            steps = config.get("online_num_inference_steps")
        runtime["num_inference_steps"] = DEFAULT_NUM_INFERENCE_STEPS if steps is None else steps
    runtime.setdefault(
        "artifact_stage",
        "training" if _PERIODIC_CHECKPOINT_PATTERN.fullmatch(root.name) else "converted_policy",
    )
    validate_checkpoint_runtime_abi(runtime)

    directory_step = _checkpoint_directory_global_step(root)
    trainer_step = _load_trainer_state_global_step(root, required=False)
    earlier_step = _coerce_step(earlier.get("global_step"))
    step_sources = {
        name: value
        for name, value in (
            ("checkpoint directory", directory_step),
            (TRAINER_STATE_FILENAME, trainer_step),
            ("vla_metadata_manifest.json", earlier_step),
        )
        if value is not None
    }
    if len(set(step_sources.values())) > 1:
        detail = ", ".join(f"{name}={value}" for name, value in step_sources.items())
        raise ValueError(f"Policy checkpoint has contradictory global_step sources: {detail}")

    manifest: dict[str, Any] = {
        "model_family": model_family,
        "runtime": runtime,
    }
    if step_sources:
        manifest["global_step"] = next(iter(step_sources.values()))
    if (root / VLA_METADATA_FILENAME).is_file():
        _read_json_object(root / VLA_METADATA_FILENAME)
        manifest["metadata_file"] = VLA_METADATA_FILENAME
    if (root / NORMALIZATION_FILENAME).is_file():
        _read_json_object(root / NORMALIZATION_FILENAME)
        manifest["normalization_file"] = NORMALIZATION_FILENAME
    return manifest


def validate_loadable_policy_checkpoint(
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Validate a policy before any model weights are deserialized.

    Published policies use the complete checkpoint contract. Legacy Hugging
    Face policies without either manifest retain their load-only compatibility
    path; their inferred defaults never fill an existing policy manifest.
    """

    root = Path(checkpoint_dir).expanduser()
    if root.is_file():
        root = root.parent
    if any(
        path.exists() or path.is_symlink()
        for path in (
            root / CHECKPOINT_MANIFEST_FILENAME,
            root / COMPONENT_MANIFEST_FILENAME,
        )
    ):
        manifest = validate_policy_checkpoint_directory(root, purpose="load", recursive=False)
    else:
        manifest = _validate_manifest_free_policy_checkpoint(root)

    config = _read_json_object(root / "config.json")
    retired_rtc_fields = find_retired_training_rtc_fields(config)
    if retired_rtc_fields:
        raise ValueError(
            "Checkpoint contains retired training RTC fields: "
            f"{list(retired_rtc_fields)}. Run tools/checkpoint/migrate_artifact_schema.py first."
        )

    is_periodic = _PERIODIC_CHECKPOINT_PATTERN.fullmatch(root.name) is not None
    artifact_stage = manifest["runtime"].get("artifact_stage")
    is_training_root = artifact_stage == "training"
    if is_training_root and not is_periodic:
        from enactive.core.checkpoint.training_lifecycle import validate_training_complete

        validate_training_complete(root)
    return manifest


def checkpoint_requires_understander_vocab_repair(
    checkpoint_dir: str | Path,
) -> bool:
    """Return whether serialized VLM vocabulary disagrees with model weights."""

    root = Path(checkpoint_dir).expanduser()
    if root.is_file():
        root = root.parent
    config = _optional_json_object(root / "config.json")
    vlm_config = config.get("vlm_config")
    vl_config = vlm_config.get("vl_config") if isinstance(vlm_config, dict) else None
    text_config = vl_config.get("text_config") if isinstance(vl_config, dict) else None
    if not isinstance(text_config, dict) or "vocab_size" not in text_config:
        return False
    try:
        configured_vocab = int(text_config["vocab_size"])
    except (TypeError, ValueError):
        return True
    if configured_vocab <= 0:
        return True
    embedding_shape = resolve_understander_embedding_shape(root)
    return embedding_shape is not None and configured_vocab != int(embedding_shape[0])


def resolve_understander_embedding_shape(root: Path) -> tuple[int, ...] | None:
    """Read the checkpoint-owned understander embedding shape without loading weights."""
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required to repair an invalid checkpoint vocabulary"
        ) from exc

    indexed: list[tuple[str, Path]] = []
    for index_path in sorted(root.glob("*.safetensors.index.json")):
        index = _read_json_object(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            continue
        for key, filename in weight_map.items():
            name = str(key)
            if name.startswith("understander.") and name.endswith(
                "embed_tokens.weight"
            ):
                indexed.append((name, root / str(filename)))

    candidates = indexed
    if not candidates:
        for weight_path in sorted(root.glob("*.safetensors")):
            with safe_open(str(weight_path), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith("understander.") and key.endswith(
                        "embed_tokens.weight"
                    ):
                        candidates.append((key, weight_path))

    for key, weight_path in candidates:
        if not weight_path.is_file():
            continue
        with safe_open(str(weight_path), framework="pt", device="cpu") as handle:
            shape = tuple(int(value) for value in handle.get_slice(key).get_shape())
        if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
            return shape
    return None


def repair_understander_vocab_for_load(
    config: Any,
    checkpoint_dir: str | Path,
) -> int | None:
    """Repair only the in-memory config from authoritative tensor metadata."""

    if not checkpoint_requires_understander_vocab_repair(checkpoint_dir):
        return None
    root = Path(checkpoint_dir).expanduser()
    if root.is_file():
        root = root.parent
    shape = resolve_understander_embedding_shape(root)
    if shape is None:
        raise ValueError(
            "Checkpoint declares an invalid understander vocabulary and its embedding "
            "tensor shape cannot be recovered"
        )

    vlm_config = getattr(config, "vlm_config", None)
    if not isinstance(vlm_config, dict):
        raise ValueError("Checkpoint has no mutable VLM config for vocabulary repair")
    repaired_vlm = dict(vlm_config)
    vl_config = dict(repaired_vlm.get("vl_config") or {})
    text_config = dict(vl_config.get("text_config") or {})
    text_config["vocab_size"] = int(shape[0])
    vl_config["text_config"] = text_config
    repaired_vlm["vl_config"] = vl_config
    config.vlm_config = repaired_vlm
    return int(shape[0])


__all__ = [
    "checkpoint_requires_understander_vocab_repair",
    "repair_understander_vocab_for_load",
    "resolve_understander_embedding_shape",
    "validate_loadable_policy_checkpoint",
]
