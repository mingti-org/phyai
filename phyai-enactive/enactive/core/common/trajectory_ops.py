# -*- coding: utf-8 -*-
"""Trajectory geometry shared by dataset, inference, and RL runtimes."""

from __future__ import annotations

import signal
import threading
import warnings
import math

import numpy as np
import torch
from scipy.interpolate import CubicSpline


# video_vit P1: simple, dataset-independent pose normalization scales used by
# the temporal pose embedding. xyz are divided by POSE_XYZ_SCALE meters; yaw is
# divided by POSE_YAW_SCALE degrees. These fixed constants keep train and
# inference on the same scale without depending on dataset metadata.
POSE_XYZ_SCALE: float = 5.0
POSE_YAW_SCALE: float = 180.0


def decel_arc_schedule(
    start_s: float,
    end_s: float,
    horizon: int,
    *,
    available_arc_length: float,
    target_path_length_m: float,
    decelerate: bool = False,
    decel_zone_m: float = 1.5,
    tol: float = 1e-6,
) -> np.ndarray:
    """Arc-length sampling positions for canonical FORWARD resampling, with
    optional deceleration only inside the last ``decel_zone_m`` to the goal.

    Returns ``horizon + 1`` arc positions in ``[start_s, end_s]`` to feed
    ``np.interp(sample_s, arc, poses[:, dim])``. Single source of truth shared by
    every canonical FORWARD resampler (sharded trajectory + map trajectory + the gr00t
    post-transform stats sampler) so train/stats never diverge.

    Default (``decelerate=False``) returns ``np.linspace(start_s, end_s,
    horizon + 1)`` bit-for-bit.

    When ``decelerate`` is set, the path is walked one *nominal* step at a time
    (``nominal = target_path_length_m / horizon`` -- the normal cruising step),
    scaled by a speed factor ``v(d) = clip(d / decel_zone_m, 0, 1)`` where
    ``d = available_arc_length - s`` is the remaining arc to the episode goal:

    * ``d >= decel_zone_m`` (far from goal): ``v = 1`` -> nominal step (UNIFORM,
      no front-loading). Mid-episode windows are unchanged.
    * inside the zone: the step shrinks linearly with distance, so per-step
      displacement decelerates toward ~0 at the goal (smooth stop). Points stay
      on the path; the window simply covers less arc near the goal.

    HISTORY windows must call with ``decelerate=False`` -- decelerating the past
    is meaningless and would break canonical-history parity at inference.
    """
    horizon = int(horizon)
    if horizon < 1:
        return np.asarray([float(start_s)], dtype=np.float64)
    start_s = float(start_s)
    end_s = float(end_s)
    span = end_s - start_s
    if not decelerate or float(decel_zone_m) <= 0.0 or span <= float(tol):
        u = np.arange(horizon + 1, dtype=np.float64) / float(horizon)
        return start_s + span * u

    nominal = float(target_path_length_m) / float(horizon)
    zone = float(decel_zone_m)
    avail = float(available_arc_length)
    out = np.empty(horizon + 1, dtype=np.float64)
    out[0] = start_s
    s = start_s
    for k in range(1, horizon + 1):
        d = avail - s                      # remaining arc to goal
        v = d / zone
        v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        s = min(s + nominal * v, end_s)    # never pass the window end (<= goal)
        out[k] = s
    return out


def relative_pose_delta(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return start-frame xyz/yaw deltas; preserve the supplied unwrapped yaw."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    dx_w = float(end[0] - start[0])
    dy_w = float(end[1] - start[1])
    dz = float(end[2] - start[2])
    yaw0 = math.radians(float(start[3]))
    cos_a = math.cos(-yaw0)
    sin_a = math.sin(-yaw0)
    dx = dx_w * cos_a - dy_w * sin_a
    dy = dx_w * sin_a + dy_w * cos_a
    dyaw = float(end[3] - start[3])
    return np.asarray([dx, dy, dz, dyaw], dtype=np.float32)


def keypoints_to_relative_actions(keypoints: np.ndarray) -> np.ndarray:
    """Convert world xyz/yaw keypoints into successive ego-relative actions."""
    return np.stack(
        [relative_pose_delta(p0, p1) for p0, p1 in zip(keypoints[:-1], keypoints[1:])],
        axis=0,
    ).astype(np.float32)


def sample_forward_keypoints(
    poses: np.ndarray, *, base_index: int, horizon: int,
    target_path_length_m: float, decel_zone_m: float = 0.0,
    sampling_rule="arc_length_v1",
) -> np.ndarray:
    from enactive.core.common.spatial_sampling import sample_spatial_trajectory

    base_index = int(np.clip(base_index, 0, len(poses) - 1))
    return sample_spatial_trajectory(
        np.asarray(poses)[base_index:], horizon=horizon,
        target_path_length_m=target_path_length_m, decel_zone_m=decel_zone_m,
        sampling_rule=sampling_rule,
    ).keypoints


def sample_history_keypoints(
    poses: np.ndarray, *, base_index: int, horizon: int,
    target_path_length_m: float, sampling_rule="arc_length_v1",
) -> np.ndarray:
    from enactive.core.common.spatial_sampling import sample_spatial_trajectory

    base_index = int(np.clip(base_index, 0, len(poses) - 1))
    return sample_spatial_trajectory(
        np.asarray(poses)[:base_index + 1], horizon=horizon,
        target_path_length_m=target_path_length_m, direction="history",
        sampling_rule=sampling_rule,
    ).keypoints


def compute_goal_progress(
    abs_xy: np.ndarray,
    success_radius: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Goal-grounded per-frame navigation progress + completion label.

    Single source of truth shared by the map trajectory and sharded trajectory
    backends so the STOP/completion supervision is computed identically.

    Args:
        abs_xy: ``(T, >=2)`` absolute world-frame XY of the trajectory. The
            episode goal is taken as the final position ``abs_xy[-1]``. Must be
            the RAW episode poses, BEFORE any per-window canonical /
            dynamic-pose-window reframing (otherwise distance is corrupted).
        success_radius: success distance in meters (VLN-CE R2R/RxR = 3.0).

    Returns:
        progress: ``(T, 1)`` float32 in ``[0, 1]``, monotone by remaining arc
            length to the goal (1.0 = at goal). Smooth target, flow-friendly.
        done: ``(T, 1)`` float32 in ``{0, 1}``, 1 where straight-line distance
            to the goal ``<= success_radius`` (matches eval SR criterion).
    """
    abs_xy = np.asarray(abs_xy, dtype=np.float64)
    if abs_xy.ndim != 2 or abs_xy.shape[0] == 0:
        raise ValueError(f"abs_xy must be (T, >=2); got shape {abs_xy.shape}")
    xy = abs_xy[:, :2]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])  # arc length from start
    total = max(float(cum[-1]), 1e-6)
    remaining = total - cum
    progress = np.clip(1.0 - remaining / total, 0.0, 1.0)
    dist_to_goal = np.linalg.norm(xy - xy[-1:], axis=1)
    done = (dist_to_goal <= float(success_radius)).astype(np.float32)
    return progress.reshape(-1, 1).astype(np.float32), done.reshape(-1, 1).astype(np.float32)


def compute_understander_pose_delta_local(understander_states_xyz_yaw: np.ndarray) -> np.ndarray:
    """Compute per-frame pose delta in the current understander frame's body coords.

    Args:
        understander_states_xyz_yaw: shape ``[N, 4]`` array of ``(x, y, z, yaw_deg)``.
            The last row corresponds to the current understander frame.

    Returns:
        shape ``[N, 4]`` float32 array of normalized ``(dx, dy, dz, dyaw)``.
        The last row is exactly zero.
    """
    arr = np.asarray(understander_states_xyz_yaw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Expected [N, 4] xyz_yaw_deg array, got shape {arr.shape}")
    N = arr.shape[0]
    if N == 0:
        return np.zeros((0, 4), dtype=np.float32)

    cur = arr[-1]
    yaw_now_rad = math.radians(float(cur[3]))
    cos_a = math.cos(-yaw_now_rad)
    sin_a = math.sin(-yaw_now_rad)

    out = np.zeros((N, 4), dtype=np.float32)
    for k in range(N):
        dx_w = float(arr[k, 0] - cur[0])
        dy_w = float(arr[k, 1] - cur[1])
        dz = float(arr[k, 2] - cur[2])
        dyaw = float(arr[k, 3] - cur[3])
        dyaw = (dyaw + 180.0) % 360.0 - 180.0

        dx_local = dx_w * cos_a - dy_w * sin_a
        dy_local = dx_w * sin_a + dy_w * cos_a

        out[k, 0] = dx_local / POSE_XYZ_SCALE
        out[k, 1] = dy_local / POSE_XYZ_SCALE
        out[k, 2] = dz / POSE_XYZ_SCALE
        out[k, 3] = dyaw / POSE_YAW_SCALE

    out[-1, :] = 0.0
    np.clip(out, -3.0, 3.0, out=out)
    return out


def _cs_timeout_handler(signum, frame):
    raise TimeoutError("CubicSpline computation timed out")


def safe_cubic_spline(x, y, timeout_sec: float = 3.0):
    """Return a CubicSpline or None on timeout/error."""
    if threading.current_thread() is not threading.main_thread():
        try:
            return CubicSpline(x, y)
        except Exception:
            return None

    old_handler = signal.signal(signal.SIGALRM, _cs_timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        return CubicSpline(x, y)
    except Exception:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def smooth_resample_xyz_yaw(
    pts: np.ndarray,
    target_num_points: int,
    *,
    warning_context: str = "smooth_resample_xyz_yaw",
) -> np.ndarray:
    """CubicSpline smoothing + equal arc-length resampling for xyz/yaw_deg.

    Args:
        pts: ``(N, 4)`` array with columns ``x, y, z, yaw_deg``.
        target_num_points: desired output length.
        warning_context: label used in fallback warnings.
    """
    pts = np.asarray(pts, dtype=np.float64)
    N = pts.shape[0]

    if N == 0:
        return np.zeros((target_num_points, 4), dtype=np.float64)
    if N <= 1:
        return np.tile(pts[0], (target_num_points, 1))

    if not np.isfinite(pts).all():
        warnings.warn(f"{warning_context}: NaN/Inf fallback.", RuntimeWarning, stacklevel=2)
        t_orig = np.linspace(0, 1, N)
        t_target = np.linspace(0, 1, target_num_points)
        yaw_out = np.interp(t_target, t_orig, pts[:, 3])
        xyz_out = np.column_stack([np.interp(t_target, t_orig, pts[:, d]) for d in range(3)])
        return np.column_stack([xyz_out, yaw_out])

    steps = np.diff(pts[:, :3], axis=0)
    steps_sq = (steps ** 2).sum(axis=1)
    move_mask = steps_sq > 1e-6
    filtered_xyz = np.concatenate([pts[:1, :3], pts[1:, :3][move_mask]], axis=0)

    if len(filtered_xyz) < 2:
        t_orig = np.linspace(0, 1, N)
        t_target = np.linspace(0, 1, target_num_points)
        yaw_out = np.interp(t_target, t_orig, pts[:, 3])
        xyz_out = np.tile(pts[0, :3], (target_num_points, 1))
        return np.column_stack([xyz_out, yaw_out])

    diff_f = np.diff(filtered_xyz, axis=0)
    seg_lens = np.sqrt((diff_f ** 2).sum(axis=1))
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_dist = cum_dist[-1]

    if total_dist < 1e-8:
        t_orig = np.linspace(0, 1, N)
        t_target = np.linspace(0, 1, target_num_points)
        yaw_out = np.interp(t_target, t_orig, pts[:, 3])
        xyz_out = np.tile(pts[0, :3], (target_num_points, 1))
        return np.column_stack([xyz_out, yaw_out])

    dup_mask = np.concatenate([[True], np.diff(cum_dist) > 1e-12])
    if not dup_mask.all():
        cum_dist = cum_dist[dup_mask]
        filtered_xyz = filtered_xyz[dup_mask]
        if len(filtered_xyz) < 2:
            t_orig = np.linspace(0, 1, N)
            t_target = np.linspace(0, 1, target_num_points)
            yaw_out = np.interp(t_target, t_orig, pts[:, 3])
            xyz_out = np.tile(pts[0, :3], (target_num_points, 1))
            return np.column_stack([xyz_out, yaw_out])

    use_fallback = False
    if len(filtered_xyz) > 3:
        cs_list = []
        for d in range(3):
            cs = safe_cubic_spline(cum_dist, filtered_xyz[:, d], timeout_sec=3.0)
            if cs is None:
                use_fallback = True
                break
            cs_list.append(cs)

        if not use_fallback:
            dense_dists = np.linspace(0, total_dist, max(50, len(filtered_xyz) * 2))
            try:
                smooth_xyz = np.column_stack([c(dense_dists) for c in cs_list])
            except Exception:
                use_fallback = True

        if not use_fallback:
            smooth_diff = np.diff(smooth_xyz, axis=0)
            smooth_seg = np.sqrt((smooth_diff ** 2).sum(axis=1))
            smooth_cum = np.concatenate([[0.0], np.cumsum(smooth_seg)])
        else:
            warnings.warn(f"{warning_context}: xyz CubicSpline fallback.", RuntimeWarning, stacklevel=2)
            smooth_xyz = filtered_xyz
            smooth_cum = cum_dist
    else:
        smooth_xyz = filtered_xyz
        smooth_cum = cum_dist

    smooth_total = smooth_cum[-1]
    target_dists = np.linspace(0, smooth_total, target_num_points)

    xyz_resampled = np.zeros((target_num_points, 3))
    for i, target_dist in enumerate(target_dists):
        if target_dist >= smooth_cum[-1]:
            xyz_resampled[i] = smooth_xyz[-1]
            continue
        seg_idx = np.searchsorted(smooth_cum, target_dist, side="right") - 1
        seg_start = smooth_cum[seg_idx]
        seg_end = smooth_cum[seg_idx + 1]
        t = (target_dist - seg_start) / (seg_end - seg_start + 1e-12)
        xyz_resampled[i] = smooth_xyz[seg_idx] + t * (
            smooth_xyz[seg_idx + 1] - smooth_xyz[seg_idx]
        )

    t_orig = np.linspace(0, 1, N)
    t_target = np.linspace(0, 1, target_num_points)
    if N > 2:
        yaw_rad = np.deg2rad(pts[:, 3])
        yaw_unwrapped = np.unwrap(yaw_rad)
        cs_yaw = safe_cubic_spline(t_orig, yaw_unwrapped, timeout_sec=3.0)
        if cs_yaw is not None:
            try:
                yaw_resampled = np.rad2deg(cs_yaw(t_target))
                yaw_resampled = (yaw_resampled + 180.0) % 360.0 - 180.0
            except Exception:
                cs_yaw = None
        if cs_yaw is None:
            warnings.warn(f"{warning_context}: yaw CubicSpline fallback.", RuntimeWarning, stacklevel=2)
            yaw_resampled = np.interp(t_target, t_orig, pts[:, 3])
    else:
        yaw_resampled = np.interp(t_target, t_orig, pts[:, 3])

    return np.column_stack([xyz_resampled, yaw_resampled])


def torch_smooth_resample_xyz_yaw(
    global_path: torch.Tensor,
    target_num_points: int,
    *,
    warning_context: str = "smooth_resample_xyz_yaw",
) -> torch.Tensor:
    pts = global_path.detach().cpu().numpy().astype(np.float64)
    resampled = smooth_resample_xyz_yaw(
        pts,
        target_num_points,
        warning_context=warning_context,
    )
    return torch.from_numpy(resampled).to(
        dtype=global_path.dtype,
        device=global_path.device,
    )


def relative_deltas_to_absolute(actions_delta: np.ndarray) -> np.ndarray:
    """Convert ``[..., horizon, 4]`` local deltas to start-local xyz/yaw."""
    actions = np.asarray(actions_delta)
    if actions.ndim < 2 or actions.shape[-1] < 4:
        raise ValueError(
            "relative actions must have shape [..., horizon, >=4], "
            f"got {actions.shape}"
        )
    if actions.size == 0:
        return actions[..., :4].copy()

    work = actions[..., :4].astype(np.float64, copy=False)
    dx, dy, dz, dyaw = np.moveaxis(work, -1, 0)
    abs_yaw_raw = np.cumsum(dyaw, axis=-1)
    yaw_prev = np.concatenate(
        [np.zeros_like(abs_yaw_raw[..., :1]), abs_yaw_raw[..., :-1]],
        axis=-1,
    )
    yaw_prev_rad = np.deg2rad(yaw_prev)
    global_dx = dx * np.cos(yaw_prev_rad) - dy * np.sin(yaw_prev_rad)
    global_dy = dx * np.sin(yaw_prev_rad) + dy * np.cos(yaw_prev_rad)
    absolute = np.stack(
        [
            np.cumsum(global_dx, axis=-1),
            np.cumsum(global_dy, axis=-1),
            np.cumsum(dz, axis=-1),
            (abs_yaw_raw + 180.0) % 360.0 - 180.0,
        ],
        axis=-1,
    )
    return absolute.astype(actions.dtype, copy=False)


def torch_relative_deltas_to_absolute(actions_delta: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., horizon, 4]`` local deltas to start-local xyz/yaw."""
    if actions_delta.ndim < 2 or actions_delta.shape[-1] < 4:
        raise ValueError(
            "relative actions must have shape [..., horizon, >=4], "
            f"got {tuple(actions_delta.shape)}"
        )
    if actions_delta.numel() == 0:
        return actions_delta[..., :4]

    dx = actions_delta[..., 0].to(dtype=torch.float64)
    dy = actions_delta[..., 1].to(dtype=torch.float64)
    dz = actions_delta[..., 2].to(dtype=torch.float64)
    dyaw = actions_delta[..., 3].to(dtype=torch.float64)

    abs_yaw_raw = torch.cumsum(dyaw, dim=-1)
    yaw_prev = torch.cat(
        [torch.zeros_like(abs_yaw_raw[..., :1]), abs_yaw_raw[..., :-1]],
        dim=-1,
    )
    yaw_prev_rad = torch.deg2rad(yaw_prev)

    gdx = dx * torch.cos(yaw_prev_rad) - dy * torch.sin(yaw_prev_rad)
    gdy = dx * torch.sin(yaw_prev_rad) + dy * torch.cos(yaw_prev_rad)

    abs_x = torch.cumsum(gdx, dim=-1)
    abs_y = torch.cumsum(gdy, dim=-1)
    abs_z = torch.cumsum(dz, dim=-1)
    abs_yaw = (abs_yaw_raw + 180.0) % 360.0 - 180.0
    return torch.stack([abs_x, abs_y, abs_z, abs_yaw], dim=-1).to(
        dtype=actions_delta.dtype
    )
