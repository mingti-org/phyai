"""Atomic, content-addressed RGB artifact storage."""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def freeze_rgb(value: Any, *, label: str = "frame") -> np.ndarray:
    """Return an immutable uint8 RGB copy suitable for background writing."""

    if isinstance(value, Image.Image):
        array = np.asarray(value.convert("RGB"))
    else:
        array = np.asarray(value)
    if array.dtype != np.uint8:
        raise ValueError(f"{label} must use uint8 RGB, got dtype={array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"{label} must have shape [H, W, 3], got {array.shape}")
    frozen = np.array(array, dtype=np.uint8, copy=True, order="C")
    frozen.setflags(write=False)
    return frozen


def rgb_digest(rgb: np.ndarray) -> str:
    """Hash pixels together with their array contract."""

    digest = hashlib.sha256()
    digest.update(str(tuple(int(value) for value in rgb.shape)).encode("ascii"))
    digest.update(str(rgb.dtype).encode("ascii"))
    digest.update(rgb.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class RgbFrameArtifact:
    path: Path
    digest: str
    rgb: np.ndarray = field(repr=False, compare=False)


def prepare_rgb_artifact(path: str | Path, value: Any, *, label: str = "frame") -> RgbFrameArtifact:
    rgb = freeze_rgb(value, label=label)
    return RgbFrameArtifact(path=Path(path), digest=rgb_digest(rgb), rgb=rgb)


class AtomicRgbFrameWriter:
    """Write immutable RGB payloads once and reject identity/content conflicts."""

    def __init__(self) -> None:
        self._materialized_digests: dict[Path, str] = {}

    def materialize(self, artifact: RgbFrameArtifact) -> None:
        cached_digest = self._materialized_digests.get(artifact.path)
        if cached_digest is not None and cached_digest != artifact.digest:
            raise ValueError(f"RGB artifact path was reused with different pixels: {artifact.path}")
        if cached_digest == artifact.digest and artifact.path.is_file():
            return

        if artifact.path.is_file():
            with Image.open(artifact.path) as image:
                existing_rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
            if existing_rgb.shape != artifact.rgb.shape or rgb_digest(existing_rgb) != artifact.digest:
                raise ValueError(f"Existing RGB artifact does not match its content identity: {artifact.path}")
            self._materialized_digests[artifact.path] = artifact.digest
            return

        artifact.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = artifact.path.with_name(f".{artifact.path.stem}.{uuid.uuid4().hex}.tmp")
        try:
            with open(temporary_path, "xb") as handle:
                Image.fromarray(artifact.rgb, mode="RGB").save(handle, format="PNG")
            os.replace(temporary_path, artifact.path)
        finally:
            temporary_path.unlink(missing_ok=True)
        self._materialized_digests[artifact.path] = artifact.digest


__all__ = [
    "AtomicRgbFrameWriter",
    "RgbFrameArtifact",
    "freeze_rgb",
    "prepare_rgb_artifact",
    "rgb_digest",
]
