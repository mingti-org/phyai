"""Read-only validation helpers for official OpenPI Orbax checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def validate_official_orbax_checkpoint(checkpoint: str | Path) -> dict[str, Any]:
    """Accept only an atomically committed official OpenPI parameter checkpoint."""

    root = Path(checkpoint)
    if not root.is_dir():
        raise FileNotFoundError(f"Official checkpoint directory is not ready: {root}")
    metadata_path = root / "_CHECKPOINT_METADATA"
    params_dir = root / "params"
    required = (
        metadata_path,
        params_dir / "_METADATA",
        params_dir / "_sharding",
        params_dir / "manifest.ocdbt",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Official checkpoint is not committed: missing={missing}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Official checkpoint metadata is invalid: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"Official checkpoint metadata must be a JSON object: {metadata_path}")
    handlers = metadata.get("item_handlers")
    if not isinstance(handlers, dict) or "params" not in handlers:
        raise ValueError(f"Official checkpoint metadata has no params handler: {metadata_path}")
    init_timestamp = metadata.get("init_timestamp_nsecs")
    commit_timestamp = metadata.get("commit_timestamp_nsecs")
    if (
        isinstance(init_timestamp, bool)
        or not isinstance(init_timestamp, int)
        or isinstance(commit_timestamp, bool)
        or not isinstance(commit_timestamp, int)
        or commit_timestamp < init_timestamp
    ):
        raise ValueError(f"Official checkpoint has invalid commit timestamps: {metadata_path}")
    return metadata


def validate_official_policy_checkpoint(checkpoint: str | Path) -> dict[str, Any]:
    """Validate either an official training checkpoint or a published GCS policy."""

    root = Path(checkpoint)
    if (root / "_CHECKPOINT_METADATA").is_file():
        return {
            "layout": "training_checkpoint",
            "metadata": validate_official_orbax_checkpoint(root),
        }

    manifest_path = root / "_gcs_manifest.json"
    if not root.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"Official policy checkpoint is not ready: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Official policy manifest is invalid: {manifest_path}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), list):
        raise ValueError(f"Official policy manifest must contain an items list: {manifest_path}")

    object_root = manifest.get("object_root")
    if not isinstance(object_root, str) or not object_root:
        raise ValueError(f"Official policy manifest has no object_root: {manifest_path}")
    expected_count = manifest.get("num_objects")
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        raise ValueError(f"Official policy manifest has invalid num_objects: {manifest_path}")
    if expected_count != len(manifest["items"]):
        raise ValueError(f"Official policy manifest object count does not match: {manifest_path}")

    missing_or_incomplete: list[str] = []
    for item in manifest["items"]:
        if not isinstance(item, dict):
            raise ValueError(f"Official policy manifest contains a non-object item: {manifest_path}")
        name = item.get("name")
        size = item.get("size")
        if (
            not isinstance(name, str)
            or not name.startswith(object_root)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
        ):
            raise ValueError(f"Official policy manifest contains an invalid item: {manifest_path}")
        relative = name[len(object_root) :].lstrip("/")
        path = root / relative
        aria2_control = path.with_name(f"{path.name}.aria2")
        if (
            not relative
            or not path.is_file()
            or path.stat().st_size != size
            or aria2_control.exists()
        ):
            missing_or_incomplete.append(str(path))
    if missing_or_incomplete:
        raise FileNotFoundError(
            "Official published policy is incomplete: "
            f"missing_or_wrong_size={missing_or_incomplete[:3]}"
        )

    required = (
        root / "params" / "_METADATA",
        root / "params" / "_sharding",
        root / "params" / "manifest.ocdbt",
    )
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Official published policy has no complete params tree: missing={missing}")
    return {"layout": "published_policy", "metadata": manifest}


def latest_official_orbax_checkpoint(checkpoint_root: str | Path) -> Path | None:
    """Return the newest committed numeric checkpoint, ignoring async temp dirs."""

    root = Path(checkpoint_root)
    if not root.is_dir():
        return None
    candidates = sorted(
        (child for child in root.iterdir() if child.is_dir() and child.name.isdecimal()),
        key=lambda path: int(path.name),
        reverse=True,
    )
    for candidate in candidates:
        try:
            validate_official_orbax_checkpoint(candidate)
        except (OSError, ValueError):
            continue
        return candidate
    return None


__all__ = [
    "latest_official_orbax_checkpoint",
    "validate_official_orbax_checkpoint",
    "validate_official_policy_checkpoint",
]
