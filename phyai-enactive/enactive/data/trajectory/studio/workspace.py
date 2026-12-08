"""Atomic on-disk workspace for Trajectory Studio annotation overlays."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from enactive.core.common.file_lock import FileLock
from enactive.core.common.json_utils import atomic_write_path

from .annotation import validate_annotation_revision


class AnnotationRevisionConflict(ValueError):
    """Raised when another editor saved a newer annotation revision."""


class AnnotationWorkspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def read(self, source_key: str, episode_id: str) -> dict[str, Any] | None:
        path = self.path(source_key, episode_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not isinstance(payload, dict):
            raise ValueError(f"Annotation workspace document must be an object: {path}")
        return payload

    def write(
        self,
        source_key: str,
        episode_id: str,
        document: dict[str, Any],
        *,
        expected_revision: int,
    ) -> dict[str, Any]:
        expected_revision = validate_annotation_revision(expected_revision)
        path = self.path(source_key, episode_id)
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(self.root / ".annotations.lock"):
            current_revision = validate_annotation_revision((self.read(source_key, episode_id) or {}).get("revision", 0))
            if current_revision != expected_revision:
                raise AnnotationRevisionConflict(
                    f"Annotation changed on disk: expected revision {expected_revision}, "
                    f"current revision is {current_revision}"
                )
            written = {**document, "revision": current_revision + 1}
            data = json.dumps(written, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            with atomic_write_path(path) as temporary:
                with temporary.open("w", encoding="utf-8") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
        return written

    def path(self, source_key: str, episode_id: str) -> Path:
        source = _slug(source_key)
        episode = _slug(episode_id)
        return self.root / source / f"episode-{episode}.json"


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-")
    if not text:
        raise ValueError("Annotation workspace identity must not be empty")
    return text[:160]


__all__ = ["AnnotationRevisionConflict", "AnnotationWorkspace"]
