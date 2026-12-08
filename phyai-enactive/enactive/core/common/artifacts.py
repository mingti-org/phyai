"""Artifact naming shared by policy services and simulator clients."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
from typing import Any

from enactive.core.common.wire_io import get_safe_folder_name


def normalize_artifact_split(split: str | None) -> str:
    value = str(split or "").strip().lower().replace("-", "_")
    for prefix in ("validation_", "val_"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    return get_safe_folder_name(value).lower() if value else ""


def artifact_group_name(
    task_type: str | None,
    split: str | None,
    *,
    backend: str | None = None,
) -> str:
    task = get_safe_folder_name(str(task_type or "").lower()) if task_type else ""
    normalized_split = normalize_artifact_split(split)
    if task and normalized_split:
        return f"{task}_{normalized_split}"
    if task:
        return task
    backend_name = (
        get_safe_folder_name(str(backend or "").lower()) if backend else ""
    )
    if backend_name and normalized_split:
        return f"{backend_name}_{normalized_split}"
    return backend_name or normalized_split or "unscoped"


def episode_artifact_name(
    episode_id: str | None,
    sanitized_instruction: str | None,
    *,
    artifact_id: str | None = None,
) -> str | None:
    """Return the human-readable leaf directory for one episode."""

    episode = str(artifact_id or episode_id or "").strip()
    instruction = str(sanitized_instruction or "").strip()
    if episode:
        safe_episode = get_safe_folder_name(episode)
        return (
            f"{safe_episode}_{instruction[:40]}".rstrip("._-")
            if instruction
            else safe_episode
        )
    return instruction.rstrip("._-") or None


def episode_artifact_relative_path(
    *,
    task_type: str | None,
    split: str | None,
    episode_id: str | None,
    instruction: str | None,
    backend: str | None = None,
    artifact_id: str | None = None,
) -> Path | None:
    leaf = episode_artifact_name(
        episode_id,
        get_safe_folder_name(instruction) if instruction else None,
        artifact_id=artifact_id,
    )
    if not leaf:
        return None
    return Path(artifact_group_name(task_type, split, backend=backend)) / leaf


def artifact_context_from_mapping(
    value: Mapping[str, Any] | None,
    *,
    default_backend: str | None = None,
) -> tuple[str, str, str]:
    """Read task/split/backend from a wire observation with context fallback."""

    payload = value if isinstance(value, Mapping) else {}
    context = payload.get("policy_context")
    if not isinstance(context, Mapping):
        context = {}
    task_type = str(
        payload.get("task_type") or context.get("task_type") or ""
    ).strip()
    split = str(payload.get("split") or context.get("split") or "").strip()
    backend = str(payload.get("backend") or default_backend or "").strip()
    return task_type, split, backend


def artifact_id_from_mapping(value: Mapping[str, Any] | None) -> str:
    payload = value if isinstance(value, Mapping) else {}
    context = payload.get("policy_context")
    if not isinstance(context, Mapping):
        context = {}
    return str(payload.get("artifact_id") or context.get("artifact_id") or "").strip()




def file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path_part(value: str, *, default: str = "unknown") -> str:
    """Sanitize a single path segment to safe ASCII-ish filename characters."""
    cleaned = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in str(value).strip()
    ).strip("._")
    return cleaned or default


__all__ = [
    "file_sha256",
    "safe_path_part",
    "artifact_context_from_mapping",
    "artifact_group_name",
    "artifact_id_from_mapping",
    "episode_artifact_name",
    "episode_artifact_relative_path",
    "normalize_artifact_split",
]
