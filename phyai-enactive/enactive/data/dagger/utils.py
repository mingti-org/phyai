from __future__ import annotations

import re
from typing import Any

import numpy as np

from enactive.core.common.json_utils import to_jsonable  # noqa: F401


def metric_float(metrics: dict[str, Any], key: str, default=None):
    try:
        if not isinstance(metrics, dict) or key not in metrics:
            return default
        value = float(np.asarray(metrics[key]).reshape(-1)[0])
        return value if np.isfinite(value) else default
    except Exception:
        return default


def metric_collision(metrics: dict[str, Any]) -> bool:
    collisions = metrics.get("collisions") if isinstance(metrics, dict) else None
    if isinstance(collisions, dict):
        return bool(collisions.get("is_collision", False))
    return False


def sanitize_episode_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown"))
    return safe[:80] or "unknown"


def first_json_safe_metric(metrics: dict[str, Any]) -> dict[str, Any]:
    return to_jsonable(metrics if isinstance(metrics, dict) else {})
