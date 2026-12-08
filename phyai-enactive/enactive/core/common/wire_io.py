"""Shared JSON wire helpers for policy, simulator, eval, and RL clients."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from typing import Any

import cv2
import numpy as np


logger = logging.getLogger(__name__)


def wire_safe_action_response(response: dict[str, Any]) -> dict[str, Any]:
    """Validate the exact JSON response before committing policy session state."""
    if not isinstance(response, dict):
        raise TypeError("simulator action response must be a dictionary")
    try:
        return json.loads(json.dumps(response, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("simulator action response is not valid JSON") from exc


def policy_payload_digest(payload: dict[str, Any]) -> str:
    """Hash logical JSON content, retaining NumPy dtype, shape and values."""
    import json_numpy

    encoded = json.dumps(
        payload,
        default=json_numpy.default,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def decode_image(b64_string: str) -> np.ndarray | None:
    """Decode a base64-encoded image into an RGB array."""

    try:
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]
        img_data = base64.b64decode(b64_string)
        np_arr = np.frombuffer(img_data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return None
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except Exception as exc:  # noqa: BLE001
        logger.error("Image decode failed: %s", exc)
        return None


def encode_image(
    rgb: Any,
    *,
    ext: str = ".jpg",
    quality: int = 85,
) -> str | None:
    """Encode an RGB array as a base64 image string."""

    try:
        array = np.asarray(rgb)
        if array.ndim == 3 and array.shape[-1] == 4:
            array = array[..., :3]
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"expected HxWx3 RGB image, got shape={array.shape}")
        array = np.ascontiguousarray(array.astype(np.uint8))
        bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        params: list[int] = []
        if str(ext).lower() in {".jpg", ".jpeg"}:
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        ok, encoded = cv2.imencode(ext, bgr, params)
        if not ok:
            raise ValueError(f"cv2.imencode failed for {ext}")
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception as exc:  # noqa: BLE001
        logger.error("Image encode failed: %s", exc)
        return None


def parse_numpy_field(field: Any, default: Any = None) -> Any:
    """Decode the shared JSON NumPy envelope or coerce a plain sequence."""

    if field is None:
        return default
    try:
        if isinstance(field, dict) and "__numpy__" in field and "shape" in field:
            blob = field.get("__numpy__")
            dtype = field.get("dtype", "float32")
            shape = field.get("shape")
            if isinstance(blob, str):
                blob = base64.b64decode(blob)
            array = np.frombuffer(blob, dtype=dtype)
            if shape is not None:
                array = array.reshape(shape)
            return array
        return np.asarray(field).reshape(-1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("NumPy field decode failed: %s; returning default", exc)
        return default


def get_safe_folder_name(value: Any) -> str:
    """Return a bounded filesystem-safe name for a wire metadata value."""

    safe_name = re.sub(r"[^\w\-_.]", "_", str(value))
    safe_name = re.sub(r"_+", "_", safe_name)
    safe_name = safe_name.strip("._-")[:60].rstrip("._-")
    return safe_name or "unknown_instruction"


__all__ = [
    "decode_image",
    "encode_image",
    "get_safe_folder_name",
    "parse_numpy_field",
    "policy_payload_digest",
    "wire_safe_action_response",
]
