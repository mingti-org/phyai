from __future__ import annotations

import json
import math
from typing import Any


_TTT_DEFAULTS = {
    "fast_hidden_size": 1024,
    "num_register_tokens": 16,
    "inner_base_lr": 0.1,
    "rope_theta": 10000.0,
    "gate_init": 0.001,
}


def normalize_generator_memory_config(value: object) -> dict[str, Any]:
    """Validate public memory settings; decoder dimensions are derived at binding."""
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        return {"type": "none"}
    if not isinstance(value, dict):
        raise TypeError("generator_memory must be a mapping or a JSON object")
    memory_type = value.get("type", "none")
    if not isinstance(memory_type, str):
        raise TypeError("generator_memory.type must be a string")
    if memory_type not in {"none", "ttt"}:
        raise ValueError("generator_memory.type must be 'none' or 'ttt'")
    allowed = {"type"} | (set(_TTT_DEFAULTS) if memory_type == "ttt" else set())
    unknown = sorted(str(key) for key in set(value) - allowed)
    if unknown:
        raise ValueError(f"generator_memory has unknown fields: {unknown}")
    if memory_type == "none":
        return {"type": "none"}

    normalized = {"type": memory_type, **_TTT_DEFAULTS, **value}
    for name in ("fast_hidden_size", "num_register_tokens"):
        setting = normalized[name]
        if isinstance(setting, bool) or not isinstance(setting, int):
            raise TypeError(f"generator_memory.{name} must be an integer")
        if setting <= 0:
            raise ValueError(f"generator_memory.{name} must be positive")
    for name in ("inner_base_lr", "rope_theta", "gate_init"):
        setting = normalized[name]
        if isinstance(setting, bool) or not isinstance(setting, (int, float)):
            raise TypeError(f"generator_memory.{name} must be a real number")
        setting = float(setting)
        positive = name != "gate_init"
        if not math.isfinite(setting) or (positive and setting <= 0.0):
            qualifier = "finite and positive" if positive else "finite"
            raise ValueError(f"generator_memory.{name} must be {qualifier}")
        normalized[name] = setting
    return normalized
