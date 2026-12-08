"""Shared LeRobot feature-metadata normalization for dataset consumers."""

from __future__ import annotations

from typing import Any


def feature_axis_labels(feature: Any) -> tuple[str, ...]:
    """Return flat axis labels across common LeRobot metadata variants."""

    if not isinstance(feature, dict):
        return ()
    names = feature.get("names")
    if isinstance(names, dict):
        names = names.get("axes") or names.get("joints") or names.get("names")
    while isinstance(names, (list, tuple)) and len(names) == 1 and isinstance(
        names[0], (list, tuple)
    ):
        names = names[0]
    if not isinstance(names, (list, tuple)) or not all(isinstance(item, str) for item in names):
        return ()
    return tuple(item.strip() for item in names)


def feature_image_size(feature: Any) -> tuple[int, int] | None:
    """Resolve image width/height without assuming HWC or CHW storage."""

    if not isinstance(feature, dict):
        return None
    info = feature.get("info") if isinstance(feature.get("info"), dict) else {}
    width = _positive_int(info.get("video.width") or info.get("width"))
    height = _positive_int(info.get("video.height") or info.get("height"))
    if width is not None and height is not None:
        return width, height

    shape = feature.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) < 2:
        return None
    dimensions = feature_axis_labels(feature)
    lowered = tuple(item.casefold() for item in dimensions)
    if len(lowered) == len(shape) and "height" in lowered and "width" in lowered:
        height = _positive_int(shape[lowered.index("height")])
        width = _positive_int(shape[lowered.index("width")])
        if width is not None and height is not None:
            return width, height

    numeric_shape = tuple(_positive_int(item) for item in shape)
    if any(item is None for item in numeric_shape):
        return None
    values = tuple(int(item) for item in numeric_shape if item is not None)
    if len(values) == 2:
        return values[1], values[0]
    if len(values) == 3:
        channel_indices = [index for index, item in enumerate(values) if item in {1, 3, 4}]
        if len(channel_indices) == 1:
            spatial = [item for index, item in enumerate(values) if index != channel_indices[0]]
            return spatial[1], spatial[0]
    return None


def feature_image_channels(feature: Any) -> int | None:
    """Resolve channel count from encoded video metadata or named image axes."""

    if not isinstance(feature, dict):
        return None
    info = feature.get("info") if isinstance(feature.get("info"), dict) else {}
    channels = _positive_int(info.get("video.channels") or info.get("channels"))
    if channels is not None:
        return channels
    shape = feature.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        return None
    axes = tuple(item.casefold() for item in feature_axis_labels(feature))
    if len(axes) == len(shape) and "channels" in axes:
        return _positive_int(shape[axes.index("channels")])
    numeric_shape = [_positive_int(item) for item in shape]
    candidates = [value for value in numeric_shape if value in {1, 3, 4}]
    return candidates[0] if len(candidates) == 1 else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


__all__ = ["feature_axis_labels", "feature_image_channels", "feature_image_size"]
