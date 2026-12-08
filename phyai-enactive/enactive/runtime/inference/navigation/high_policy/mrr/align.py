from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LingBotEnactiveAlignment:
    applied: bool
    world_points: np.ndarray | None
    scale: float = 1.0
    rotation_deg: float = 0.0
    reason: str = ""
    num_pairs: int = 0
    lingbot_motion_m: float = 0.0
    enactive_motion_m: float = 0.0
    rmse_m: float | None = None

    def debug(self) -> dict:
        return {
            "enabled": True,
            "applied": bool(self.applied),
            "scale": float(self.scale),
            "rotation_deg": float(self.rotation_deg),
            "reason": self.reason,
            "num_pairs": int(self.num_pairs),
            "lingbot_motion_m": float(self.lingbot_motion_m),
            "enactive_motion_m": float(self.enactive_motion_m),
            "rmse_m": None if self.rmse_m is None else float(self.rmse_m),
        }


def align_lingbot_points_to_enactive_local(
    *,
    world_points: np.ndarray,
    camera_extrinsic_w2c: np.ndarray | None,
    recent_states_xyzyaw: list[np.ndarray],
    ground_axes: tuple[int, int],
    height_axis: int,
    current_yaw_deg: float,
    min_motion_m: float = 0.20,
    max_rmse_m: float = 0.75,
) -> LingBotEnactiveAlignment:
    """Transform LingBot map points into Enactive's current local frame.

    LingBot's unprojected point map lives in its own camera-map frame.  Habitat
    states give the executed trajectory in Enactive coordinates.  Fit a 2D
    similarity transform from LingBot camera centers to recent Enactive states, then
    express all points in the latest Enactive local frame: x=forward, z=left,
    y=height.
    """

    pts = np.asarray(world_points, dtype=np.float32)
    centers = _camera_centers_from_w2c(camera_extrinsic_w2c)
    if centers is None:
        return LingBotEnactiveAlignment(False, None, reason="missing_or_invalid_camera_extrinsic")

    states = _states_to_array(recent_states_xyzyaw)
    n = min(int(centers.shape[0]), int(states.shape[0]))
    if n < 2:
        return LingBotEnactiveAlignment(False, None, reason="insufficient_pose_pairs", num_pairs=n)
    centers = centers[-n:]
    states = states[-n:]

    ling_xy = centers[:, [int(ground_axes[0]), int(ground_axes[1])]].astype(np.float32)
    enactive_xy = _states_to_current_local_xy(states, current_yaw_deg=current_yaw_deg).astype(np.float32)
    ling_rel = ling_xy - ling_xy[-1:]
    enactive_rel = enactive_xy - enactive_xy[-1:]
    ling_motion = float(np.linalg.norm(ling_rel[0] - ling_rel[-1]))
    enactive_motion = float(np.linalg.norm(enactive_rel[0] - enactive_rel[-1]))
    if ling_motion < float(min_motion_m) or enactive_motion < float(min_motion_m):
        return LingBotEnactiveAlignment(
            False,
            None,
            reason="insufficient_motion",
            num_pairs=n,
            lingbot_motion_m=ling_motion,
            enactive_motion_m=enactive_motion,
        )

    fit = _fit_similarity_2d(ling_rel, enactive_rel)
    if fit is None:
        return LingBotEnactiveAlignment(
            False,
            None,
            reason="similarity_fit_failed",
            num_pairs=n,
            lingbot_motion_m=ling_motion,
            enactive_motion_m=enactive_motion,
        )
    scale, rot, rmse = fit
    if not np.isfinite(scale) or scale <= 1e-4 or not np.isfinite(rmse) or rmse > float(max_rmse_m):
        return LingBotEnactiveAlignment(
            False,
            None,
            scale=float(scale) if np.isfinite(scale) else 1.0,
            rotation_deg=_rotation_deg(rot),
            reason="similarity_fit_rejected",
            num_pairs=n,
            lingbot_motion_m=ling_motion,
            enactive_motion_m=enactive_motion,
            rmse_m=float(rmse) if np.isfinite(rmse) else None,
        )

    flat = pts.reshape(-1, pts.shape[-1])
    raw_xy = flat[:, [int(ground_axes[0]), int(ground_axes[1])]].astype(np.float32)
    raw_h = flat[:, int(height_axis)].astype(np.float32)
    local_xy = (raw_xy - ling_xy[-1:]) @ rot.T * float(scale)
    # LingBot/OpenCV camera y points down in the observed outputs.  Use
    # positive-up height around the current camera center for stable rendering.
    local_h = -(raw_h - float(centers[-1, int(height_axis)])) * float(scale)
    aligned = np.zeros_like(flat, dtype=np.float32)
    aligned[:, 0] = local_xy[:, 0]
    aligned[:, 1] = local_h
    aligned[:, 2] = local_xy[:, 1]
    aligned = aligned.reshape(pts.shape).astype(np.float32)
    return LingBotEnactiveAlignment(
        True,
        aligned,
        scale=float(scale),
        rotation_deg=_rotation_deg(rot),
        reason="ok",
        num_pairs=n,
        lingbot_motion_m=ling_motion,
        enactive_motion_m=enactive_motion,
        rmse_m=float(rmse),
    )


def _camera_centers_from_w2c(extrinsic_w2c: np.ndarray | None) -> np.ndarray | None:
    if extrinsic_w2c is None:
        return None
    arr = np.asarray(extrinsic_w2c, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-2:] != (3, 4):
        return None
    mats = np.tile(np.eye(4, dtype=np.float32), (arr.shape[0], 1, 1))
    mats[:, :3, :4] = arr
    try:
        c2w = np.linalg.inv(mats)
    except np.linalg.LinAlgError:
        return None
    return c2w[:, :3, 3].astype(np.float32)


def _states_to_array(states: list[np.ndarray]) -> np.ndarray:
    rows = []
    for state in states:
        arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if arr.size >= 4 and np.isfinite(arr[:4]).all():
            rows.append(arr[:4])
    if not rows:
        return np.empty((0, 4), dtype=np.float32)
    return np.stack(rows, axis=0).astype(np.float32)


def _states_to_current_local_xy(states: np.ndarray, *, current_yaw_deg: float) -> np.ndarray:
    xy = np.asarray(states[:, :2], dtype=np.float32)
    rel = xy - xy[-1:]
    yaw = np.deg2rad(float(current_yaw_deg))
    cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
    local_x = rel[:, 0] * cos_y + rel[:, 1] * sin_y
    local_y = -rel[:, 0] * sin_y + rel[:, 1] * cos_y
    return np.stack([local_x, local_y], axis=1).astype(np.float32)


def _fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, float] | None:
    src = np.asarray(src, dtype=np.float32)
    dst = np.asarray(dst, dtype=np.float32)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        return None
    src_c = src - src.mean(axis=0, keepdims=True)
    dst_c = dst - dst.mean(axis=0, keepdims=True)
    denom = float(np.sum(src_c * src_c))
    if denom < 1e-8:
        return None
    h = src_c.T @ dst_c
    try:
        u, _, vt = np.linalg.svd(h)
    except np.linalg.LinAlgError:
        return None
    rot = (vt.T @ u.T).astype(np.float32)
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = (vt.T @ u.T).astype(np.float32)
    scale = float(np.trace((src_c @ rot.T).T @ dst_c) / denom)
    pred = src_c @ rot.T * scale
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst_c) ** 2, axis=1))))
    return scale, rot, rmse


def _rotation_deg(rot: np.ndarray) -> float:
    arr = np.asarray(rot, dtype=np.float32).reshape(2, 2)
    return float(np.rad2deg(np.arctan2(arr[1, 0], arr[0, 0])))
