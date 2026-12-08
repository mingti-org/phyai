from __future__ import annotations

import logging

import numpy as np
import torch

from enactive.core.common.trajectory_ops import torch_smooth_resample_xyz_yaw
from enactive.core.geometry.action import relative_action_to_trajectory

logger = logging.getLogger(__name__)


def past_actions_to_hist_abs(past_actions_t: torch.Tensor | None) -> np.ndarray | None:
    """Build the plotted absolute history path from injected hist action deltas."""
    if past_actions_t is None or past_actions_t.ndim < 3 or past_actions_t.shape[1] <= 0:
        return None
    try:
        pa_np = past_actions_t[0].detach().cpu().float().numpy()
        pa_reversed_neg = -pa_np[::-1].copy()
        hist_abs_backward = relative_action_to_trajectory(
            np.array([0, 0, 0, 0]), pa_reversed_neg, degree=True
        )
        return hist_abs_backward[::-1].copy()
    except Exception as exc:
        logger.warning("Failed to build hist-token trajectory: %s", exc)
        return None


def interpolate_hist_actions_like_training(
    hist_deltas: torch.Tensor,
    target_horizon: int,
) -> torch.Tensor:
    """Match ActionInterpolateTransform._interpolate_hist for online inference."""
    hist_deltas = hist_deltas.detach().cpu().float()
    target_horizon = int(target_horizon)
    if target_horizon <= 0:
        raise ValueError(f"target_horizon must be positive, got {target_horizon}")

    k = int(hist_deltas.shape[0])
    if k <= 0:
        return torch.zeros((target_horizon, 4), dtype=torch.float32)
    if k <= 1:
        return hist_deltas[:1, :4].expand(target_horizon, -1).clone().float()

    global_path = torch.zeros((k + 1, 4), dtype=torch.float64)
    cx = cy = cz = cyaw = torch.tensor(0.0, dtype=torch.float64)
    for i in range(k):
        dx, dy, dz, dyaw = hist_deltas[i, :4].to(torch.float64)
        theta = torch.deg2rad(cyaw)
        gx = dx * torch.cos(theta) - dy * torch.sin(theta)
        gy = dx * torch.sin(theta) + dy * torch.cos(theta)
        cx = cx + gx
        cy = cy + gy
        cz = cz + dz
        cyaw = cyaw + dyaw
        global_path[i + 1] = torch.tensor([cx, cy, cz, cyaw])

    smooth_traj = torch_smooth_resample_xyz_yaw(
        global_path,
        target_num_points=target_horizon + 1,
        warning_context="interpolate_hist_actions_like_training",
    )

    new_actions = []
    for i in range(target_horizon):
        p0 = smooth_traj[i]
        p1 = smooth_traj[i + 1]
        dgx = p1[0] - p0[0]
        dgy = p1[1] - p0[1]
        dz = p1[2] - p0[2]
        dyaw = p1[3] - p0[3]
        theta = torch.deg2rad(p0[3])
        ldx = dgx * torch.cos(theta) + dgy * torch.sin(theta)
        ldy = -dgx * torch.sin(theta) + dgy * torch.cos(theta)
        new_actions.append(torch.stack([ldx, ldy, dz, dyaw]))
    return torch.stack(new_actions).float()


def canonicalize_hist_actions_like_training(
    hist_deltas: torch.Tensor,
    target_horizon: int,
    target_path_length_m: float,
    *, sampling_rule="arc_length_v1",
) -> torch.Tensor:
    """Match CanonicalSpatialTrajectoryTransform for online history tokens.

    Reconstruct raw world poses, then use the checkpoint's explicit canonical
    sampler. Fixed-window interpolation is used only when alignment is off.
    """
    hist_np = hist_deltas.detach().cpu().float().numpy()
    target_horizon = int(target_horizon)
    if target_horizon <= 0:
        raise ValueError(f"target_horizon must be positive, got {target_horizon}")
    if hist_np.ndim != 2 or hist_np.shape[0] <= 0:
        return torch.zeros((target_horizon, 4), dtype=torch.float32)

    hist_np = hist_np[:, :4].astype(np.float64, copy=False)
    poses = np.zeros((hist_np.shape[0] + 1, 4), dtype=np.float64)
    for i, delta in enumerate(hist_np):
        dx, dy, dz, dyaw = [float(v) for v in delta[:4]]
        x0, y0, z0, yaw0 = poses[i]
        yaw_rad = np.deg2rad(yaw0)
        gx = dx * np.cos(yaw_rad) - dy * np.sin(yaw_rad)
        gy = dx * np.sin(yaw_rad) + dy * np.cos(yaw_rad)
        poses[i + 1] = [x0 + gx, y0 + gy, z0 + dz, yaw0 + dyaw]

    from enactive.core.common.spatial_sampling import sample_spatial_trajectory
    from enactive.core.common.trajectory_ops import keypoints_to_relative_actions

    sampled = sample_spatial_trajectory(
        poses, horizon=target_horizon, target_path_length_m=target_path_length_m,
        direction="history", sampling_rule=sampling_rule,
    )
    return torch.from_numpy(keypoints_to_relative_actions(sampled.keypoints))


def format_hist_token_debug(
    model, tokenizer, past_actions_t: torch.Tensor | None, *, history_action_bounds=None,
) -> str:
    """Return the actual action-token sequence injected by model.get_action."""
    if past_actions_t is None:
        return ""
    try:
        hist_ids = model._history_action_token_ids(past_actions_t, history_action_bounds=history_action_bounds)
        if not hist_ids:
            return ""
        token_ids = [int(x) for x in hist_ids[0]]
        token_names = tokenizer.convert_ids_to_tokens(token_ids)
        lines = [
            f"num_tokens: {len(token_ids)}",
            "token_ids: " + " ".join(str(x) for x in token_ids),
            "token_names: " + " ".join(str(x) for x in token_names),
        ]
        return "\n".join(lines)
    except Exception as exc:
        logger.warning("Failed to format hist tokens: %s", exc)
        return ""
