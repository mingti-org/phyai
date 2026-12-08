from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from enactive.core.common.frame_store import (
    AtomicRgbFrameWriter,
    RgbFrameArtifact,
    freeze_rgb,
    rgb_digest,
)
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS


def _freeze_rgb(
    value: Any,
    *,
    identity: int,
    view: str,
    size: tuple[int, int] | None,
) -> np.ndarray:
    if isinstance(value, Image.Image):
        array = np.asarray(value.convert("RGB"))
    else:
        array = np.asarray(value)
    if array.dtype != np.uint8:
        raise ValueError(
            "DAgger frame payload must use uint8 RGB: "
            f"identity={identity} view={view} dtype={array.dtype}"
        )
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "DAgger frame payload must have shape [H, W, 3]: "
            f"identity={identity} view={view} shape={array.shape}"
        )
    if size is not None and (int(array.shape[1]), int(array.shape[0])) != size:
        array = np.asarray(
            Image.fromarray(array, mode="RGB").resize(size, Image.BILINEAR)
        )
    return freeze_rgb(array, label=f"DAgger frame identity={identity} view={view}")


@dataclass(frozen=True)
class DaggerFramePayload:
    identity: int
    view: str
    path: Path
    digest: str
    rgb: np.ndarray = field(repr=False, compare=False)


class DaggerFrameStore:
    """Materialize canonical episode frames exactly once per identity and view."""

    def __init__(self) -> None:
        self._writer = AtomicRgbFrameWriter()

    def prepare(
        self,
        *,
        episode_dir: Path,
        identity: int,
        view: str,
        image: Any,
        size: tuple[int, int] | None = None,
    ) -> DaggerFramePayload:
        frame_identity = int(identity)
        if frame_identity < 0:
            raise ValueError(
                f"DAgger frame identity must be non-negative, got {frame_identity}"
            )
        view_name = str(view)
        if view_name not in NAVIGATION_RGB_VIEWS:
            raise ValueError(
                f"DAgger frame view must be one of {NAVIGATION_RGB_VIEWS}, got {view_name!r}"
            )
        rgb = _freeze_rgb(
            image,
            identity=frame_identity,
            view=view_name,
            size=size,
        )
        path = (
            Path(episode_dir)
            / "frames"
            / f"frame_{frame_identity:08d}"
            / f"{view_name}.png"
        )
        return DaggerFramePayload(
            identity=frame_identity,
            view=view_name,
            path=path,
            digest=rgb_digest(rgb),
            rgb=rgb,
        )

    @staticmethod
    def merge(
        payloads: dict[Path, DaggerFramePayload],
        payload: DaggerFramePayload,
    ) -> None:
        existing = payloads.get(payload.path)
        if existing is not None and existing.digest != payload.digest:
            raise ValueError(
                "DAgger frame identity was reused with different pixels: "
                f"identity={payload.identity} view={payload.view} path={payload.path}"
            )
        payloads.setdefault(payload.path, payload)

    def materialize(self, payloads: Iterable[DaggerFramePayload]) -> None:
        for payload in payloads:
            self._materialize_one(payload)

    def _materialize_one(self, payload: DaggerFramePayload) -> None:
        self._writer.materialize(
            RgbFrameArtifact(
                path=payload.path,
                digest=payload.digest,
                rgb=payload.rgb,
            )
        )


__all__ = ["DaggerFramePayload", "DaggerFrameStore"]
