"""Navigation-specific checkpoint runtime contracts."""

from __future__ import annotations

import math
import os
from pathlib import Path

from enactive.core.common.understander_image_resolution import resolve_understander_image_size
from enactive.core.common.action_representation import (
    STEP_DELTA,
    normalize_navigation_action_representation,
)
from enactive.core.checkpoint.loading import (
    checkpoint_sidecar_source_dirs,
    find_action_tokenizer_config,
    read_checkpoint_runtime,
    safe_load_json,
)
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
from enactive.core.common.understander_sampling import normalize_understander_sampling_config


_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


def _env_bool(value: str, *, name: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"{name} must be one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}, got {value!r}"
    )


def _positive_int(value, *, name: str) -> int:
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


def resolve_reduce_action_horizon_stats(
    model_path: str | Path,
    *,
    default: bool = False,
) -> bool:
    """Read the checkpoint-owned navigation action-stat reduction contract."""

    runtime = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_REDUCE_ACTION_HORIZON_STATS", "").strip().lower()
    if env_value:
        return _env_bool(env_value, name="ENACTIVE_REDUCE_ACTION_HORIZON_STATS")
    value = runtime.get("reduce_action_horizon_stats")
    return value if isinstance(value, bool) else bool(default)


def resolve_understander_sampling_config(
    model_path: str | Path | None = None,
    *,
    visual_memory_config: dict | None = None,
) -> dict:
    """Read the resolved history sampler for a frame/pose observation stream.

    Explicit experiment overrides belong to the shared
    visual-memory resolver.  This consumer only checks its available sample
    axes: the navigation buffer stores frame indices and poses, not timestamps.
    """
    if visual_memory_config is None:
        if model_path is None:
            raise ValueError("A checkpoint or resolved visual_memory_config is required")
        visual_memory_config = resolve_visual_memory_config(model_path)
    visual_memory = visual_memory_config
    history = visual_memory.get("history")
    if not isinstance(history, dict):
        raise ValueError("Navigation requires explicit checkpoint visual_memory.history")
    if "include_proprio" in history:
        raise ValueError("visual_memory.history.include_proprio has been removed; omit the field")
    config = history.get("sampling")
    if config is None:
        raise ValueError("Frame/pose observation history requires an explicit history.sampling mode")
    config = dict(config)
    normalize_understander_sampling_config(config)
    if str(config.get("mode", "")).strip().lower() == "timestamp":
        raise ValueError("Frame/pose observation history does not provide the timestamp axis required by sampling.mode=timestamp")
    return config


def resolve_understander_image_size_from_checkpoint(
    model_path: str | Path,
    default: tuple[int, int] = (270, 480),
) -> tuple[int, int]:
    config = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_SIM_UNDERSTANDER_IMAGE_RESOLUTION", "").strip()
    if env_value:
        # An explicit deployment override is part of the operator's contract;
        # silently replacing a malformed value with the default can change the
        # VLM token grid and invalidate a checkpoint's input semantics.
        return resolve_understander_image_size(env_value)
    for key in ("understander_image_resolution", "understander_image_size"):
        if key in config:
            return resolve_understander_image_size(config.get(key))
    height = config.get("understander_image_height")
    width = config.get("understander_image_width")
    if height is not None and width is not None:
        return resolve_understander_image_size({"height": height, "width": width})
    return resolve_understander_image_size(default)


def resolve_trajectory_representation(model_path: str | Path, default: str = STEP_DELTA) -> str:
    runtime = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_SIM_TRAJECTORY_REPRESENTATION", "").strip().lower()
    if env_value:
        try:
            return normalize_navigation_action_representation(env_value)
        except ValueError as exc:
            raise ValueError(
                "ENACTIVE_SIM_TRAJECTORY_REPRESENTATION is invalid: " f"{env_value!r}"
            ) from exc
    runtime_value = runtime.get("trajectory_representation")
    if isinstance(runtime_value, str) and runtime_value.strip():
        return normalize_navigation_action_representation(
            runtime_value,
        )
    return normalize_navigation_action_representation(default)


def resolve_valid_action_dim(model_path: str | Path, default: int = 4) -> int:
    runtime = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_SIM_VALID_ACTION_DIM", "").strip()
    if env_value:
        return _positive_int(env_value, name="ENACTIVE_SIM_VALID_ACTION_DIM")
    runtime_value = runtime.get("valid_action_dim")
    if runtime_value is not None:
        return _positive_int(runtime_value, name="checkpoint runtime.valid_action_dim")
    return _positive_int(default, name="default valid_action_dim")


def resolve_hist_key_action_horizon(model_path: str | Path, default: int = 8) -> int:
    runtime = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_SIM_HIST_KEY_ACTION_HORIZON", "").strip()
    if env_value:
        return _positive_int(env_value, name="ENACTIVE_SIM_HIST_KEY_ACTION_HORIZON")
    tokenizer_config = safe_load_json(find_action_tokenizer_config(model_path))
    if isinstance(tokenizer_config, dict):
        for key in ("K_hist", "k_hist", "hist_action_horizon"):
            if key not in tokenizer_config or tokenizer_config.get(key) is None:
                continue
            return _positive_int(
                tokenizer_config[key],
                name=f"action_tokenizer_config.{key}",
            )
    model_configs = []
    for source_dir in checkpoint_sidecar_source_dirs(model_path):
        model_configs.append(safe_load_json(source_dir / "config.json"))
    for config in (runtime, *model_configs):
        if not isinstance(config, dict):
            continue
        candidates = [
            config.get("key_action_horizon"),
            config.get("dit_config", {}).get("key_action_horizon")
            if isinstance(config.get("dit_config"), dict)
            else None,
        ]
        for value in candidates:
            if value is None:
                continue
            try:
                horizon = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"checkpoint runtime.key_action_horizon must be a positive integer, got {value!r}"
                ) from exc
            if horizon <= 0:
                raise ValueError(
                    f"checkpoint runtime.key_action_horizon must be a positive integer, got {value!r}"
                )
            return horizon
    return _positive_int(default, name="default hist_key_action_horizon")


def resolve_embodiment_id(model_path: str | Path, default: int | None = None) -> int:
    """Resolve the navigation embodiment id used by action-side inputs."""

    runtime = read_checkpoint_runtime(model_path)
    fallback = int(0 if default is None else default)
    if fallback < 0:
        raise ValueError(f"default embodiment_id must be non-negative, got {default!r}")

    def parse(value) -> int | None:
        if isinstance(value, str):
            text = value.strip()
            if text.upper() == "DRONE":
                return 0
            try:
                return int(text)
            except (TypeError, ValueError):
                return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    env_value = os.getenv("ENACTIVE_SIM_EMBODIMENT_ID", "").strip()
    if env_value:
        parsed = parse(env_value)
        if parsed is None or parsed < 0:
            raise ValueError(
                "ENACTIVE_SIM_EMBODIMENT_ID must be a non-negative integer or DRONE, "
                f"got {env_value!r}"
            )
        return parsed
    model_configs = []
    for source_dir in checkpoint_sidecar_source_dirs(model_path):
        model_configs.append(safe_load_json(source_dir / "config.json"))
    for config in (runtime, *model_configs):
        if not isinstance(config, dict):
            continue
        for key in ("embodiment_id", "embodiment"):
            if key not in config or config.get(key) is None:
                continue
            parsed = parse(config.get(key))
            if parsed is None or parsed < 0:
                raise ValueError(
                    f"checkpoint runtime.{key} must be a non-negative integer or DRONE, "
                    f"got {config.get(key)!r}"
                )
            return parsed
    return fallback


def resolve_canonical_history_target_path_length_m(
    model_path: str | Path,
    default: float | None = None,
) -> float | None:
    runtime = read_checkpoint_runtime(model_path)
    env_value = os.getenv("ENACTIVE_SIM_CANONICAL_HISTORY_TARGET_PATH_LENGTH_M", "").strip()
    if env_value:
        if env_value.lower() in {"off", "none", "false", "no", "-1"}:
            return None
        try:
            value = float(env_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ENACTIVE_SIM_CANONICAL_HISTORY_TARGET_PATH_LENGTH_M must be a finite positive number"
            ) from exc
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                "ENACTIVE_SIM_CANONICAL_HISTORY_TARGET_PATH_LENGTH_M must be a finite positive number"
            )
        return value
    field = "canonical_history_target_path_length_m"
    if field in runtime:
        value = runtime[field]
        if value is None:
            return None
        try:
            target = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"checkpoint runtime.{field} must be a finite positive number, got {value!r}"
            ) from exc
        if not math.isfinite(target) or target <= 0.0:
            raise ValueError(
                f"checkpoint runtime.{field} must be a finite positive number, got {value!r}"
            )
        return target
    if default is None:
        return None
    if isinstance(default, bool):
        raise ValueError("default canonical history target path length must be numeric")
    target = float(default)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("default canonical history target path length must be finite and positive")
    return target


def resolve_hist_token_horizon(model_path: str | Path, default: int = 32) -> int:
    runtime = read_checkpoint_runtime(model_path)
    tokenizer_config = safe_load_json(find_action_tokenizer_config(model_path))
    tokenizer_horizon = 0
    if isinstance(tokenizer_config, dict):
        for key in ("H_fut", "h_fut", "action_horizon"):
            if key not in tokenizer_config or tokenizer_config.get(key) is None:
                continue
            tokenizer_horizon = _positive_int(
                tokenizer_config[key],
                name=f"action_tokenizer_config.{key}",
            )
            break

    try:
        runtime_horizon = int(runtime.get("action_horizon"))
    except (TypeError, ValueError):
        runtime_horizon = 0
    if runtime_horizon > 0:
        if tokenizer_horizon > 0 and tokenizer_horizon != runtime_horizon:
            raise ValueError(
                "Checkpoint action horizon mismatch: "
                f"runtime.action_horizon={runtime_horizon} versus "
                f"action_tokenizer_config.H_fut={tokenizer_horizon}"
            )
        return runtime_horizon
    if tokenizer_horizon > 0:
        return tokenizer_horizon

    # ``model_path`` may be a weight file (for example a safetensors shard),
    # so resolve config.json through the same checkpoint-local path helper used
    # by sidecars instead of appending a directory to the file name.
    for source_dir in checkpoint_sidecar_source_dirs(model_path):
        model_config = safe_load_json(source_dir / "config.json")
        if not isinstance(model_config, dict):
            continue
        candidates = [
            model_config.get("action_horizon"),
            (
                model_config.get("dit_config", {}).get("generator_cfg", {}).get("action_horizon")
                if isinstance(model_config.get("dit_config"), dict)
                and isinstance(model_config.get("dit_config", {}).get("generator_cfg"), dict)
                else None
            ),
        ]
        for value in candidates:
            if value is None:
                continue
            try:
                horizon = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"checkpoint config action_horizon must be a positive integer, got {value!r}"
                ) from exc
            if horizon <= 0:
                raise ValueError(
                    f"checkpoint config action_horizon must be a positive integer, got {value!r}"
                )
            return horizon
    return _positive_int(default, name="default hist_token_horizon")


__all__ = [
    "resolve_canonical_history_target_path_length_m",
    "resolve_embodiment_id",
    "resolve_hist_key_action_horizon",
    "resolve_hist_token_horizon",
    "resolve_reduce_action_horizon_stats",
    "resolve_trajectory_representation",
    "resolve_understander_image_size_from_checkpoint",
    "resolve_understander_sampling_config",
    "resolve_valid_action_dim",
]


def resolve_canonical_sampling_rule(model_path: str | Path) -> dict | None:
    from enactive.core.common.spatial_sampling import resolve_sampling_rule

    if resolve_canonical_history_target_path_length_m(model_path) is None:
        return None
    value = read_checkpoint_runtime(model_path).get("canonical_sampling_rule")
    if not isinstance(value, dict):
        raise ValueError("Checkpoint canonical sampling rule is missing; declare its verified training contract before serving")
    return resolve_sampling_rule(value)
