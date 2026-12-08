"""Task-table filtering and slicing helpers for online RL backends."""

from __future__ import annotations

from pathlib import Path
import random
import re
from typing import Any


def slice_task_table(
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Apply episode exclusions, deterministic shuffle, offset, and limit."""
    if not tasks:
        return []
    excluded = excluded_episode_ids(config, base_dir=base_dir)
    selected = [
        dict(task)
        for task in tasks
        if not _task_matches_episode_id(task, excluded)
    ]
    if bool(config.get("shuffle_tasks", False)):
        rng = random.Random(int(config.get("task_seed", 0)))
        rng.shuffle(selected)
    offset = int(config.get("task_offset", 0) or 0)
    if offset < 0:
        raise ValueError("task_offset must be non-negative")
    limit = config.get("task_limit", config.get("num_episodes"))
    end = None if limit is None else offset + max(0, int(limit))
    return selected[offset:end]


def excluded_episode_ids(
    config: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> set[str]:
    """Return normalized episode ids from inline values and optional files."""
    values: set[str] = set()
    values.update(_parse_id_values(config.get("exclude_episode_ids")))
    values.update(_parse_id_values(config.get("exclude_task_ids")))
    for key in ("exclude_episode_ids_path", "exclude_task_ids_path"):
        raw_path = str(config.get(key, "") or "").strip()
        if not raw_path:
            continue
        path = Path(raw_path).expanduser()
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        if not path.exists():
            raise FileNotFoundError(f"{key} does not exist: {path}")
        values.update(_parse_id_values(path.read_text(encoding="utf-8")))
    return values


def _parse_id_values(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, (str, bytes)):
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        tokens = []
        for line in text.splitlines():
            cleaned = line.split("#", 1)[0].strip()
            if cleaned:
                tokens.extend(re.split(r"[\s,]+", cleaned))
        return {str(token).strip() for token in tokens if str(token).strip()}
    if isinstance(raw, dict):
        raise TypeError("episode id exclusions must be a list, string, or path")
    values: set[str] = set()
    for item in raw:
        values.update(_parse_id_values(item))
    return values


def _task_matches_episode_id(task: dict[str, Any], excluded: set[str]) -> bool:
    if not excluded:
        return False
    for key in ("episode_id", "task_id"):
        value = str(task.get(key, "") or "").strip()
        if value and value in excluded:
            return True
    return False


__all__ = ["excluded_episode_ids", "slice_task_table"]
