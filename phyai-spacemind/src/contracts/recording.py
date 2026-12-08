"""Recording sink protocol and provenance-tagged image view (L0)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np


class RecordedImage(np.ndarray):
    """Image ndarray carrying its capture provenance metadata."""

    recording_source: Optional[Dict[str, Any]]

    def __array_finalize__(self, other: Any) -> None:
        self.recording_source = getattr(other, "recording_source", None)


def with_source(image: Any, source: Optional[Mapping[str, Any]]) -> Any:
    if not source:
        return image
    tagged = np.asarray(image).view(RecordedImage)
    tagged.recording_source = dict(source)
    return tagged


@runtime_checkable
class RecorderSink(Protocol):
    """Protocol consumed by VLM clients, adapters, and mission loops without importing src.recording."""

    def on_call(
        self,
        role: str,
        prompt: str,
        images: Sequence[Any],
        reply: Any,
        *,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> None: ...

    def on_event(self, event: Mapping[str, Any]) -> None: ...

    def on_frame(
        self,
        camera: str,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        timestamp_s: float,
    ) -> None: ...

    def on_environment(self, payload: Mapping[str, Any]) -> None: ...

    def on_control(self, payload: Mapping[str, Any]) -> None: ...
