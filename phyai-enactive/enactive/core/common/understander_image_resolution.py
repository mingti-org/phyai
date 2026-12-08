"""Shared understander image-resolution configuration."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

DEFAULT_UNDERSTANDER_IMAGE_RESOLUTION = 480
DEFAULT_UNDERSTANDER_IMAGE_HEIGHT = 270
DEFAULT_UNDERSTANDER_IMAGE_WIDTH = 480


def resolve_understander_image_size(value: Any = None) -> tuple[int, int]:
    """Resolve ``understander_image_resolution`` to ``(height, width)``.

    The scalar form follows the current training convention: ``480`` means the
    16:9 understander image size ``270x480``. Dict/list forms are accepted for exact
    overrides when needed.
    """

    if value is None:
        return DEFAULT_UNDERSTANDER_IMAGE_HEIGHT, DEFAULT_UNDERSTANDER_IMAGE_WIDTH

    if isinstance(value, dict):
        allowed = {"width", "height", "w", "h", "resolution"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(
                "understander_image_resolution contains unsupported field(s): "
                f"{unknown}"
            )
        width_keys = [key for key in ("width", "w", "resolution") if key in value]
        height_keys = [key for key in ("height", "h") if key in value]
        if len(width_keys) > 1 or len(height_keys) > 1:
            raise ValueError(
                "understander_image_resolution must not declare multiple aliases "
                "for the same dimension"
            )
        width = value.get("width", value.get("w", value.get("resolution")))
        height = value.get("height", value.get("h"))
        if width is None:
            raise ValueError("understander_image_resolution dict requires 'width' or 'resolution'")
        width_i = _positive_int(width, "understander_image_resolution.width")
        height_i = (
            _positive_int(height, "understander_image_resolution.height")
            if height is not None
            else _height_for_width(width_i)
        )
        return height_i, width_i

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != 2:
            raise ValueError("understander_image_resolution sequence must be [height, width]")
        height_i = _positive_int(value[0], "understander_image_resolution[0]")
        width_i = _positive_int(value[1], "understander_image_resolution[1]")
        return height_i, width_i

    width_i = _positive_int(_strip_p_suffix(value), "understander_image_resolution")
    return _height_for_width(width_i), width_i


def understander_image_metadata(value: Any = None) -> dict[str, int]:
    """Return normalized metadata keys for transform consumers."""

    height, width = resolve_understander_image_size(value)
    return {
        "understander_image_resolution": width,
        "understander_image_height": height,
        "understander_image_width": width,
    }


def _height_for_width(width: int) -> int:
    return max(1, int(round(float(width) * 9.0 / 16.0)))


def _strip_p_suffix(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip().lower()
        if text.endswith("p"):
            return text[:-1]
        return text
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(value, Integral):
        parsed = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed
