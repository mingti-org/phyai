"""Navigation observation view selection and quality checks."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def collect_current_view_rgbs(
    sim_obs,
    front_rgb: np.ndarray,
    *,
    view_names: tuple[str, ...],
    logger,
) -> dict[str, np.ndarray]:
    """Collect configured current views without changing temporal history."""

    front = np.asarray(front_rgb, dtype=np.uint8)
    if not view_names:
        return {"front": front}

    del logger
    available = sim_obs.rgb_views
    missing = [view_name for view_name in view_names if view_name not in available]
    if missing:
        raise ValueError(
            "Current-view prompt requires complete SimulatorObservation.rgb_views; "
            f"missing={missing}, available={list(available)}"
        )
    return {view_name: np.asarray(available[view_name], dtype=np.uint8) for view_name in view_names}


def ablate_visual_history_frames(
    frames: list[Image.Image | torch.Tensor], *, mode: str
) -> list[Image.Image | torch.Tensor]:
    """Diagnostic-only visual history ablation for closed-loop canaries."""
    if mode == "none" or len(frames) <= 1:
        return frames
    current = frames[-1]
    history = frames[:-1]
    if mode == "current_only":
        return [current.clone() if isinstance(current, torch.Tensor) else current.copy() for _ in frames]
    if mode == "gray":
        gray_history = [
            frame.float().mean((-2, -1), keepdim=True).to(frame.dtype).expand_as(frame).clone()
            if isinstance(frame, torch.Tensor)
            else Image.new("RGB", frame.size, tuple(int(v) for v in np.asarray(frame.convert("RGB")).mean(axis=(0, 1))))
            for frame in history
        ]
        return gray_history + [current]
    if mode == "reverse":
        return list(reversed(history)) + [current]
    if mode == "shuffle":
        return history[1::2] + history[0::2] + [current]
    return frames


def rgb_mapping_quality(rgb: np.ndarray) -> tuple[bool, dict]:
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return False, {"reason": "invalid_shape", "shape": list(arr.shape)}
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    mean = arr.mean(axis=(0, 1))
    arr_i = arr.astype(np.int16)
    hdiff = float(np.abs(np.diff(arr_i, axis=1)).mean())
    vdiff = float(np.abs(np.diff(arr_i, axis=0)).mean())
    std = float(arr.std(axis=(0, 1)).mean())
    black_frac = float((arr < 5).all(axis=2).mean())
    snow_like = hdiff > 50.0 and vdiff > 50.0 and std > 55.0
    purple_like = float(mean[1]) < 12.0 and float(mean[0]) > 50.0 and float(mean[2]) > 50.0
    stripe_like = hdiff > 80.0 and vdiff < 35.0 and std > 70.0
    sparse_artifact_like = black_frac > 0.75 and std > 50.0
    almost_black = black_frac > 0.95
    ok = not (snow_like or purple_like or stripe_like or sparse_artifact_like or almost_black)
    reason = "ok"
    if snow_like:
        reason = "snow_like"
    elif purple_like:
        reason = "purple_uninitialized_like"
    elif stripe_like:
        reason = "stripe_uninitialized_like"
    elif sparse_artifact_like:
        reason = "sparse_artifact_like"
    elif almost_black:
        reason = "almost_black"
    return ok, {
        "reason": reason,
        "mean": [float(mean[0]), float(mean[1]), float(mean[2])],
        "hdiff": hdiff,
        "vdiff": vdiff,
        "std": std,
        "black_frac": black_frac,
    }
