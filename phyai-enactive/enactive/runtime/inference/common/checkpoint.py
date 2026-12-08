from __future__ import annotations

import json
import os
from copy import deepcopy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enactive.core.checkpoint import loading
from enactive.core.checkpoint.schema import DEFAULT_NUM_INFERENCE_STEPS, config_state_input_mode_sources


_TRUE_ENV_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_ENV_VALUES = {"0", "false", "no", "n", "off"}


def _parse_env_bool(value: str, *, name: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in _TRUE_ENV_VALUES:
        return True
    if normalized in _FALSE_ENV_VALUES:
        return False
    raise ValueError(
        f"{name} must be one of {sorted(_TRUE_ENV_VALUES | _FALSE_ENV_VALUES)}, got {value!r}"
    )


def _positive_inference_steps(raw: Any, *, source: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise ValueError(f"{source} must be a positive integer, got {raw!r}")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{source} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{source} must be a positive integer, got {raw!r}")
    return value


def resolve_num_inference_steps(
    model_path: str | Path,
    default: int = DEFAULT_NUM_INFERENCE_STEPS,
    *,
    env_var: str = "ENACTIVE_SIM_NUM_INFERENCE_STEPS",
) -> int:
    """Use the explicit override, then the checkpoint, then the shared default."""
    checkpoint_exists = Path(model_path).expanduser().exists()
    runtime = loading.read_checkpoint_runtime(model_path) if checkpoint_exists else {}
    override = os.getenv(env_var, "").strip()
    if override:
        return _positive_inference_steps(override, source=env_var)

    if runtime.get("num_inference_steps") is not None:
        return runtime["num_inference_steps"]
    if checkpoint_exists:
        for source_dir in loading.checkpoint_sidecar_source_dirs(model_path):
            model_cfg = loading.safe_load_json(source_dir / "config.json")
            if not isinstance(model_cfg, dict):
                continue
            for field in ("num_inference_steps", "online_num_inference_steps"):
                if model_cfg.get(field) is not None:
                    return _positive_inference_steps(model_cfg[field], source=f"config.json {field}")

    return _positive_inference_steps(default, source="Default inference steps")


def resolve_state_input_mode(
    model_path: str | Path, default: str = "gen", *, override: str | None = None,
) -> str:
    from enactive.modeling.models.common.state_input import normalize_state_input_mode

    runtime = loading.read_checkpoint_runtime(model_path)
    if override:
        return normalize_state_input_mode(override)

    runtime_value = runtime.get("state_input_mode")
    if isinstance(runtime_value, str) and runtime_value.strip():
        return normalize_state_input_mode(runtime_value)

    for source_dir in loading.checkpoint_sidecar_source_dirs(model_path):
        model_cfg = loading.safe_load_json(source_dir / "config.json")
        if not isinstance(model_cfg, dict):
            continue
        for _, value in config_state_input_mode_sources(model_cfg):
            if isinstance(value, str) and value.strip():
                return normalize_state_input_mode(value)

    return normalize_state_input_mode(default)


def configure_state_input_mode(model: Any, mode: str) -> None:
    """Apply the resolved setting to both the policy and its model-owned inputs."""
    setter = getattr(model, "set_state_input_mode", None)
    if callable(setter):
        setter(mode)
    elif hasattr(model, "config"):
        model.config.state_input_mode = mode
        if isinstance(getattr(model.config, "dit_config", None), dict):
            model.config.dit_config.setdefault("generator_cfg", {})["state_input_mode"] = mode


def resolve_visual_memory_config(
    model_path: str | Path, *, history_override=None, diagnostics: dict | None = None,
    use_environment: bool = True,
    experimental_structure_env: Mapping[str, str] | None = None,
) -> dict:
    """Use checkpoint structure unless a diagnostic explicitly supplies its experiment settings."""
    from enactive.core.config.visual_memory import (
        normalize_visual_memory_config,
        normalize_visual_memory_history_config,
    )

    runtime = loading.read_checkpoint_runtime(model_path)
    model_cfg = None
    for source_dir in loading.checkpoint_sidecar_source_dirs(model_path):
        model_cfg = loading.safe_load_json(source_dir / "config.json")
        if isinstance(model_cfg, dict):
            break
    config = (model_cfg or {}).get("visual_memory")
    config = normalize_visual_memory_config(config)
    runtime_memory = runtime.get("visual_memory")
    source = "config.json"
    if isinstance(runtime_memory, dict):
        runtime_memory = normalize_visual_memory_config(runtime_memory)
        if (isinstance((model_cfg or {}).get("visual_memory"), dict)
                and runtime_memory["type"] != config["type"]):
            raise ValueError("Conflicting visual_memory.type in checkpoint config and runtime metadata")
        saved_history = runtime_memory.get("history")
        if saved_history is not None:
            if config.get("history") is not None and config["history"] != saved_history:
                raise ValueError("Conflicting visual_memory.history in checkpoint config and runtime metadata")
            if config.get("history") is None:
                if (model_cfg or {}).get("visual_memory") is None:
                    config = deepcopy(runtime_memory)
                else:
                    config["history"] = deepcopy(saved_history)
                source = "checkpoint runtime.visual_memory"
    if "understander_sampling" in runtime:
        raise ValueError("Checkpoint runtime.understander_sampling is retired; declare visual_memory.history")

    retired = [name for name in os.environ if (
        name.startswith("ENACTIVE_SIM_UNDERSTANDER_SAMPLING_")
        or name.startswith("ENACTIVE_SIM_HISTORY_SCHEDULER")
        or name.startswith("ENACTIVE_SIM_VISUAL_DIVERSE_")
    ) and os.environ[name].strip()] if use_environment else []
    if retired:
        raise ValueError(
            f"Retired history override(s): {sorted(retired)}; "
            "use ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE with a history mapping"
        )
    original = deepcopy(config.get("history"))
    env_override = os.getenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", "").strip() if use_environment else ""
    if env_override:
        try:
            from_environment = json.loads(env_override)
        except (ValueError, TypeError) as exc:
            raise ValueError("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE must be a JSON history mapping") from exc
        if history_override is not None and history_override != from_environment:
            raise ValueError("Explicit history override conflicts with ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE")
        history_override = from_environment
    if history_override is not None:
        if not isinstance(history_override, Mapping) or not history_override:
            raise ValueError("visual memory history override must be a nonempty mapping")
        allowed = {"num_frames", "sampling", "interval_seconds", "views"}
        if set(history_override) - allowed:
            raise ValueError(f"Unknown history override fields: {sorted(set(history_override) - allowed)}")
        if original is None and not {"num_frames", "sampling", "views"}.issubset(history_override):
            raise ValueError("A checkpoint without history requires explicit num_frames, sampling and views in its override")
        resolved_history = normalize_visual_memory_history_config({**(original or {}), **history_override})
        config["history"] = resolved_history
    if diagnostics is not None:
        diagnostics.update(
            source=source,
            checkpoint_history=original,
            history_override=deepcopy(dict(history_override)) if history_override is not None else None,
            effective_history=deepcopy(config.get("history")),
        )

    if experimental_structure_env is None:
        return normalize_visual_memory_config(config)

    env_type = experimental_structure_env.get("ENACTIVE_SIM_VISUAL_MEMORY_TYPE", "").strip()
    if env_type:
        config = dict(config) if isinstance(config, dict) else {}
        config["type"] = env_type

    config = normalize_visual_memory_config(config)

    env_every = experimental_structure_env.get("ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY", "").strip()
    if env_every:
        try:
            config["temporal_attention_every"] = int(env_every)
        except ValueError as exc:
            raise ValueError(
                "ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY must be an integer"
            ) from exc
        if config["temporal_attention_every"] <= 0:
            raise ValueError(
                "ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY must be positive"
            )
    env_causal = experimental_structure_env.get("ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_CAUSAL", "").strip()
    if env_causal:
        config["temporal_causal"] = _parse_env_bool(
            env_causal,
            name="ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_CAUSAL",
        )
    env_output_mode = experimental_structure_env.get("ENACTIVE_SIM_VIDEO_VIT_OUTPUT_MODE", "").strip()
    if env_output_mode:
        config["output_mode"] = env_output_mode

    return normalize_visual_memory_config(config)
