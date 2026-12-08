# -*- coding: utf-8 -*-
"""Action trajectory interpolation using CubicSpline + arc-length resampling."""
from __future__ import annotations

import torch
from pydantic import Field

from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform
from enactive.core.common.trajectory_ops import (
    torch_relative_deltas_to_absolute,
    torch_smooth_resample_xyz_yaw,
)


class ActionInterpolateTransform(InvertibleModalityTransform):
    """对动作序列进行插值处理。

    Delta -> (Cumsum) -> Absolute Trajectory -> (Interpolate) -> (Diff) -> New Delta
    """
    action_horizon: int = Field(..., description="目标动作序列长度")
    hist_action_horizon: int = Field(0, description="历史 action 前缀步数 (0=不分离)")
    use_absolute_trajectory: bool = Field(
        False,
        description="Legacy storage selector: step_delta (False) or chunk_anchor (True).",
    )

    @staticmethod
    def _smooth_resample_trajectory(global_path: torch.Tensor, target_num_points: int) -> torch.Tensor:
        """CubicSpline 平滑 + 等弧长重采样（带防护）"""
        return torch_smooth_resample_xyz_yaw(
            global_path,
            target_num_points,
            warning_context="_smooth_resample_trajectory",
        )

    def _interpolate_hist(self, hist_deltas: torch.Tensor, target_horizon: int) -> torch.Tensor:
        """对历史 delta actions 做与 future 相同的 CubicSpline 平滑 + 等弧长重采样。"""
        K = hist_deltas.shape[0]
        if K <= 1:
            return hist_deltas[:1].expand(target_horizon, -1).clone().float()

        global_path = torch.zeros((K + 1, 4), dtype=torch.float64)
        cx = cy = cz = cyaw = torch.tensor(0.0, dtype=torch.float64)
        for i in range(K):
            dx, dy, dz, dyaw = hist_deltas[i].to(torch.float64)
            theta = torch.deg2rad(cyaw)
            gx = dx * torch.cos(theta) - dy * torch.sin(theta)
            gy = dx * torch.sin(theta) + dy * torch.cos(theta)
            cx, cy, cz, cyaw = cx + gx, cy + gy, cz + dz, cyaw + dyaw
            global_path[i + 1] = torch.tensor([cx, cy, cz, cyaw])

        smooth_traj = self._smooth_resample_trajectory(global_path, target_num_points=target_horizon + 1)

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

    def apply(self, data: dict, **kwargs) -> dict:
        use_absolute = self.use_absolute_trajectory
        for key in self.apply_to:
            if key not in data:
                continue

            tensor_data = data[key]
            if not isinstance(tensor_data, torch.Tensor):
                tensor_data = torch.as_tensor(tensor_data)

            if tensor_data.shape[0] <= 1:
                continue

            if self.hist_action_horizon > 0:
                if "delta_pose" in key and "past_actions_raw" not in data:
                    hist_segment = tensor_data[:self.hist_action_horizon, :4]
                    data["past_actions_raw"] = self._interpolate_hist(hist_segment, self.action_horizon)
                tensor_data = tensor_data[self.hist_action_horizon:]

            actions_delta = tensor_data[:-1, :]

            if self.hist_action_horizon == 0 and "delta_pose" in key and "past_actions_raw" not in data:
                data["past_actions_raw"] = self._interpolate_hist(actions_delta[:, :4], self.action_horizon)

            goal_or_anchor = tensor_data[-1:, :]
            current_horizon = actions_delta.shape[0]
            target_horizon = self.action_horizon

            if current_horizon != target_horizon:
                global_path = torch.zeros((current_horizon + 1, 4), dtype=torch.float64)
                curr_x = torch.tensor(0.0, dtype=torch.float64)
                curr_y = torch.tensor(0.0, dtype=torch.float64)
                curr_z = torch.tensor(0.0, dtype=torch.float64)
                curr_yaw = torch.tensor(0.0, dtype=torch.float64)

                for i in range(current_horizon):
                    dx, dy, dz, dyaw = actions_delta[i]
                    theta = torch.deg2rad(curr_yaw)
                    g_dx = dx * torch.cos(theta) - dy * torch.sin(theta)
                    g_dy = dx * torch.sin(theta) + dy * torch.cos(theta)
                    curr_x += g_dx
                    curr_y += g_dy
                    curr_z += dz
                    curr_yaw += dyaw
                    global_path[i+1] = torch.tensor([curr_x, curr_y, curr_z, curr_yaw])

                new_traj = self._smooth_resample_trajectory(global_path, target_num_points=target_horizon + 1)

                if use_absolute:
                    out_actions = new_traj[1:].float()
                else:
                    DYAW_THRESHOLD = 0.1
                    new_actions = []
                    for i in range(target_horizon):
                        p_start = new_traj[i]
                        p_end = new_traj[i + 1]
                        d_global_x = p_end[0] - p_start[0]
                        d_global_y = p_end[1] - p_start[1]
                        d_z = p_end[2] - p_start[2]
                        d_yaw = p_end[3] - p_start[3]
                        if abs(float(d_yaw)) < DYAW_THRESHOLD:
                            d_yaw = torch.tensor(0.0, dtype=d_yaw.dtype, device=d_yaw.device)
                            p_end[3] = p_start[3]
                        theta = torch.deg2rad(p_start[3])
                        local_dx = d_global_x * torch.cos(theta) + d_global_y * torch.sin(theta)
                        local_dy = -d_global_x * torch.sin(theta) + d_global_y * torch.cos(theta)
                        new_actions.append(torch.stack([local_dx, local_dy, d_z, d_yaw]))
                    out_actions = torch.stack(new_actions).float()

                result_tensor = torch.cat([out_actions, goal_or_anchor.float()], dim=0)
                data[key] = result_tensor.detach().cpu().numpy()
                if use_absolute and "delta_pose" in key:
                    data[key.replace("delta_pose", "abs_pose")] = data[key]
            else:
                out_actions = (
                    torch_relative_deltas_to_absolute(actions_delta[:, :4]).float()
                    if use_absolute
                    else actions_delta[:, :4].float()
                )
                result_tensor = torch.cat([out_actions, goal_or_anchor.float()], dim=0)
                data[key] = result_tensor.detach().cpu().numpy()
                if use_absolute and "delta_pose" in key:
                    data[key.replace("delta_pose", "abs_pose")] = data[key]

        return data

    def unapply(self, data, **kwargs):
        return data
