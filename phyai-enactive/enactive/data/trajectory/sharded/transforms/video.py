"""Video transforms: resize, color jitter, crop.

Workers retain decoded THWC uint8 and sampled parameters; model ranks execute pixels.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from enactive.core.common.decoded_images import DeferredImageTensor

from .base import Transform


# ---------------------------------------------------------------------------
# VideoResizeTransform
# ---------------------------------------------------------------------------


class VideoResizeTransform(Transform):
    """Resize video frames to target dimensions."""

    def __init__(self, keys: list[str], height: int, width: int):
        super().__init__()
        self.keys = keys
        self.height = height
        self.width = width

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for key in self.keys:
            if key not in sample:
                continue
            video = sample[key]
            if not isinstance(video, (np.ndarray, DeferredImageTensor)) or video.ndim != 4:
                continue
            sample[key] = DeferredImageTensor.from_value(video).linear_resize_hwc((self.height, self.width))
        return sample


# ---------------------------------------------------------------------------
# Vectorized color-jitter helpers
# ---------------------------------------------------------------------------


def _batch_color_jitter(
    video: np.ndarray,
    b_factor: float,
    c_factor: float,
    s_factor: float,
    h_shift: float,
) -> np.ndarray:
    """Batch color jitter on (T,H,W,3) uint8.

    Brightness/contrast via cv2.convertScaleAbs (per-frame, no float alloc).
    Saturation via RGB-space grayscale mixing (cv2.addWeighted on tall image).
    Hue shift omitted for speed — ±14° max shift has negligible training impact.
    """
    T, H, W, C = video.shape

    # Brightness + contrast per frame (uint8 in-place, no float32 alloc)
    for t in range(T):
        mean_val = float(video[t].mean())
        beta = b_factor * 255.0 * c_factor + mean_val * (1.0 - c_factor)
        cv2.convertScaleAbs(video[t], video[t], alpha=c_factor, beta=beta)

    # Saturation via grayscale mixing in RGB space (no HSV conversion)
    tall = video.reshape(T * H, W, C)
    gray = cv2.cvtColor(tall, cv2.COLOR_RGB2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.addWeighted(tall, s_factor, gray_3ch, 1.0 - s_factor, 0, dst=tall)

    return video


# ---------------------------------------------------------------------------
# VideoColorJitterTransform
# ---------------------------------------------------------------------------


class VideoColorJitterTransform(Transform):
    """Random color jitter for video frames.

    Applies the same random jitter to all frames in a clip.
    """

    def __init__(
        self,
        keys: list[str],
        brightness: float = 0.3,
        contrast: float = 0.4,
        saturation: float = 0.5,
        hue: float = 0.08,
    ):
        super().__init__()
        self.keys = keys
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if not self.training:
            return sample
        rng = np.random.default_rng()
        b_factor = rng.uniform(-self.brightness, self.brightness)
        c_factor = rng.uniform(1.0 - self.contrast, 1.0 + self.contrast)
        s_factor = rng.uniform(1.0 - self.saturation, 1.0 + self.saturation)
        _h_shift = rng.uniform(-self.hue, self.hue) * 180.0
        for key in self.keys:
            if key not in sample:
                continue
            video = sample[key]
            if not isinstance(video, (np.ndarray, DeferredImageTensor)) or video.ndim != 4:
                continue
            sample[key] = DeferredImageTensor.from_value(video).legacy_color_jitter_hwc(
                float(b_factor), float(c_factor), float(s_factor)
            )
        return sample


# ---------------------------------------------------------------------------
# VideoCropTransform
# ---------------------------------------------------------------------------


class VideoCropTransform(Transform):
    """Crop each clip randomly in training and centrally in evaluation."""

    def __init__(
        self,
        keys: list[str],
        scale: float = 0.95,
        height: int = 270,
        width: int = 480,
    ):
        super().__init__()
        self.keys = keys
        self.scale = scale
        self.height = height
        self.width = width

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        rng = np.random.default_rng() if self.training else None
        crop_h = int(self.height * np.sqrt(self.scale))
        crop_w = int(self.width * np.sqrt(self.scale))

        for key in self.keys:
            if key not in sample:
                continue
            video = sample[key]
            if not isinstance(video, (np.ndarray, DeferredImageTensor)) or video.ndim != 4:
                continue
            height, width = video.shape[1:3]
            actual_crop_h = min(crop_h, height)
            actual_crop_w = min(crop_w, width)
            vertical_margin = height - actual_crop_h
            horizontal_margin = width - actual_crop_w

            if rng is None:
                top = round(vertical_margin / 2)
                left = round(horizontal_margin / 2)
            else:
                top = int(rng.integers(0, vertical_margin + 1))
                left = int(rng.integers(0, horizontal_margin + 1))

            sample[key] = DeferredImageTensor.from_value(video)[
                :, top : top + actual_crop_h, left : left + actual_crop_w, :
            ]
        return sample


class AssembleCurrentViewImagesTransform(Transform):
    """Assemble fixed-order current camera views for prompt image context."""

    def __init__(
        self,
        view_fields: dict[str, str],
        *,
        view_order: list[str] | tuple[str, ...],
        output_key: str = "understander_current_view_images",
        missing_view_strategy: str = "omit",
    ):
        super().__init__()
        self.view_fields = dict(view_fields)
        self.view_order = tuple(view_order)
        self.output_key = output_key
        self.missing_view_strategy = str(missing_view_strategy).strip().lower()
        if self.missing_view_strategy not in {"front", "zero", "error", "omit"}:
            raise ValueError("missing_view_strategy must be one of: front, zero, error, omit")

    @staticmethod
    def _current_frame(value: Any) -> np.ndarray | None:
        if not isinstance(value, (np.ndarray, DeferredImageTensor)) or value.ndim != 4 or value.shape[0] < 1:
            return None
        return value[-1:]

    def _fallback_frame(
        self, sample: dict[str, Any], front_frame: np.ndarray | None, view_name: str
    ) -> np.ndarray | None:
        if self.missing_view_strategy == "error":
            field = self.view_fields.get(view_name)
            raise KeyError(f"Missing current view {view_name!r} from field {field!r}")
        if self.missing_view_strategy == "omit":
            return None
        if front_frame is None:
            understander = self._current_frame(sample.get("understander_images"))
            if understander is not None:
                front_frame = understander
        if front_frame is None:
            raise KeyError("Cannot build understander_current_view_images without a front frame")
        if self.missing_view_strategy == "zero":
            return (
                DeferredImageTensor.from_value(front_frame).zeros_like()
                if isinstance(front_frame, DeferredImageTensor)
                else np.zeros_like(front_frame)
            )
        return (
            DeferredImageTensor.from_value(front_frame)
            if isinstance(front_frame, DeferredImageTensor)
            else front_frame.copy()
        )

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if not self.view_order:
            return sample

        front_field = self.view_fields.get("front")
        front_frame = self._current_frame(sample.get(front_field)) if front_field else None
        if front_frame is None:
            front_frame = self._current_frame(sample.get("understander_images"))

        frames: list[np.ndarray] = []
        for view_name in self.view_order:
            field = self.view_fields.get(view_name)
            frame = self._current_frame(sample.get(field)) if field else None
            if frame is None and view_name == "front":
                frame = front_frame
            if frame is None:
                frame = self._fallback_frame(sample, front_frame, view_name)
            if frame is None:
                sample.pop(self.output_key, None)
                return sample
            frames.append(frame)

        sample[self.output_key] = (
            DeferredImageTensor.concatenate(frames, dim=0)
            if any(isinstance(frame, DeferredImageTensor) for frame in frames)
            else np.concatenate(frames, axis=0)
        )
        return sample
