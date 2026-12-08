from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any


DEFAULT_COGNITIVE_MAP_CONFIG: dict[str, Any] = {
    "enabled": False,
    "type": "none",
}

SUPPORTED_COGNITIVE_MAP_TYPES = {"none", "slot_mlp"}
DEFAULT_ENABLED_COGNITIVE_MAP_TYPE = "slot_mlp"

_COGNITIVE_MAP_OPTIONS: dict[str, Any] = {
    "num_slots": 8,
    "num_tokens": 4,
    "visual_dim": 256,
    "grid_dim": 48,
    "meta_dim": 8,
    "hidden_dim": 256,
    "dropout": 0.0,
    "freeze_visual_vit": True,
    "max_nodes_from_window": 8,
    "zero_current_visual": True,
    "use_visual": True,
    "use_grid": True,
    "use_pose": True,
}
COGNITIVE_MAP_MODEL_ALIASES = frozenset(
    f"cognitive_map_{key}" for key in (*DEFAULT_COGNITIVE_MAP_CONFIG, *_COGNITIVE_MAP_OPTIONS)
    if key != "max_nodes_from_window"
)


def _decode_cognitive_map(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    raw = value.strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(value, (bool, dict, str)):
        raise ValueError(f"cognitive_map must be a bool, string, or mapping; got {type(value).__name__}")
    return value


def validate_cognitive_map_model_source(value: Any) -> None:
    grouped = _decode_cognitive_map(value)
    if isinstance(grouped, Mapping) and "freeze_landmark_vit" in grouped:
        raise ValueError("model.cognitive_map.freeze_landmark_vit is retired. Use model.cognitive_map.freeze_visual_vit.")


def cognitive_map_config_from_model(model: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the grouped form or the historical training aliases."""
    grouped = _decode_cognitive_map(model.get("cognitive_map"))
    if grouped is not None:
        return normalize_cognitive_map_config(grouped)

    cfg = {alias.removeprefix("cognitive_map_"): model[alias] for alias in sorted(COGNITIVE_MAP_MODEL_ALIASES) if alias in model}
    memory_type = str(cfg.get("type", "none"))
    enabled = bool(cfg.get("enabled")) or memory_type.strip().lower() != "none"
    cfg["enabled"] = enabled
    cfg["type"] = DEFAULT_ENABLED_COGNITIVE_MAP_TYPE if enabled and memory_type.strip().lower() == "none" else memory_type
    return normalize_cognitive_map_config(cfg)


def resolve_cognitive_map_type(value: Any, *, default: str = "none") -> str:
    if value is None:
        value = default
    if isinstance(value, Mapping):
        value = value.get("type", default)
    resolved = str(value).strip().lower()
    if resolved not in SUPPORTED_COGNITIVE_MAP_TYPES:
        raise ValueError(
            "cognitive_map.type must be one of "
            f"{sorted(SUPPORTED_COGNITIVE_MAP_TYPES)}, got {value!r}"
        )
    return resolved


def normalize_cognitive_map_config(value: Any = None) -> dict[str, Any]:
    if value is None:
        cfg: dict[str, Any] = dict(DEFAULT_COGNITIVE_MAP_CONFIG)
    elif isinstance(value, bool):
        cfg = {
            "enabled": value,
            "type": DEFAULT_ENABLED_COGNITIVE_MAP_TYPE if value else "none",
        }
    elif isinstance(value, str):
        cfg = {"type": value}
    elif isinstance(value, Mapping):
        cfg = dict(value)
    else:
        raise TypeError(
            "cognitive_map must be None, a bool, a type string, or a mapping with a 'type' field; "
            f"got {type(value).__name__}"
        )

    if cfg.get("enabled") is True and cfg.get("type") is None:
        cfg["type"] = DEFAULT_ENABLED_COGNITIVE_MAP_TYPE
    memory_type = resolve_cognitive_map_type(cfg.get("type"))
    enabled = bool(cfg.get("enabled", memory_type != "none"))
    if memory_type == "none":
        enabled = False
    if not enabled:
        memory_type = "none"

    cfg["enabled"] = enabled
    cfg["type"] = memory_type
    if "freeze_visual_vit" not in cfg and "freeze_landmark_vit" in cfg:
        cfg["freeze_visual_vit"] = bool(cfg["freeze_landmark_vit"])
    cfg.pop("freeze_landmark_vit", None)
    return {**_COGNITIVE_MAP_OPTIONS, **cfg}
