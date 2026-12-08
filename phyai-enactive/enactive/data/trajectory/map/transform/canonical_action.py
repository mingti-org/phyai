# -*- coding: utf-8 -*-
"""Canonical spatial sampling and action representation transforms for map datasets."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from pydantic import Field

from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform
from enactive.core.common.trajectory_ops import (
    keypoints_to_relative_actions,
    relative_pose_delta,
    sample_forward_keypoints,
    sample_history_keypoints,
    torch_relative_deltas_to_absolute,
)


def _wrap_deg(angle: np.ndarray | float) -> np.ndarray | float:
    return ((angle + 180.0) % 360.0) - 180.0


class CanonicalActionTransform(InvertibleModalityTransform):
    """Replace source-specific raw actions with canonical spatial h-step actions.

    The transform reconstructs a world trajectory from `dataset.curr_traj_data`,
    samples a fixed future path length by XY arc length, then emits ego-relative
    `[dx, dy, dz, dyaw_deg]` actions. History actions are resampled with the
    same spatial rule and written to `past_actions_raw`.
    """

    sampling_rule: dict | str = Field("arc_length_v1", description="Canonical sampling contract.")
    action_horizon: int = Field(16, description="Canonical action horizon.")
    target_path_length_m: float = Field(
        ...,
        gt=0.0,
        description="Resolved canonical future path length in meters.",
    )
    state_column: str = Field("observation.state", description="World pose column [x, y, z, yaw_deg].")
    decel_zone_m: float = Field(0.0, description="Decel zone (m): within this distance to the goal the forward step decelerates to ~0; 0=uniform. gr00t default OFF (deferred; stats cache not decel-keyed).")

    def apply(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        dataset = kwargs.get("dataset")
        traj_df = getattr(dataset, "curr_traj_data", None)
        if traj_df is None or self.state_column not in traj_df.columns:
            return data

        poses = np.asarray(traj_df[self.state_column].to_list(), dtype=np.float64)
        if poses.ndim != 2 or poses.shape[0] == 0 or poses.shape[1] < 4:
            return data

        base_index = int(kwargs.get("base_index", 0))
        future_keypoints = sample_forward_keypoints(
            poses,
            base_index=base_index,
            horizon=int(self.action_horizon),
            target_path_length_m=float(self.target_path_length_m),
            sampling_rule=self.sampling_rule,
            decel_zone_m=float(self.decel_zone_m),
        )
        future_actions = keypoints_to_relative_actions(future_keypoints)

        history_keypoints = sample_history_keypoints(
            poses,
            base_index=base_index,
            horizon=int(self.action_horizon),
            target_path_length_m=float(self.target_path_length_m),
            sampling_rule=self.sampling_rule,
        )
        data["past_actions_raw"] = keypoints_to_relative_actions(history_keypoints)

        for key in self.apply_to:
            if key.endswith(".delta_pose"):
                anchor = np.zeros((1, 4), dtype=np.float32)
                data[key] = np.concatenate([future_actions, anchor], axis=0)
            elif key.endswith(".farthest_point"):
                farthest = np.zeros((int(self.action_horizon) + 1, 4), dtype=np.float32)
                farthest[-1] = relative_pose_delta(future_keypoints[0], future_keypoints[-1])
                farthest[-1, 3] = float(_wrap_deg(farthest[-1, 3]))
                data[key] = farthest

        return data

    def unapply(self, data, **kwargs):
        return data


class RelativeToAbsoluteActionTransform(InvertibleModalityTransform):
    """Integrate local [dx, dy, dz, dyaw_deg] deltas into start-local poses.

    Inputs have shape [H, 4]. Sources with an extra final anchor row set
    preserve_anchor=True; that row is copied unchanged, never integrated.
    """

    preserve_anchor: bool = Field(False, description="Preserve the final non-action anchor row.")

    def apply(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data or "delta_pose" not in key:
                continue
            actions = torch.as_tensor(data[key])
            if self.preserve_anchor and actions.shape[0] <= 1:
                continue
            deltas = actions[:-1, :4] if self.preserve_anchor else actions[:, :4]
            absolute = torch_relative_deltas_to_absolute(deltas)
            if self.preserve_anchor:
                absolute = torch.cat([absolute, actions[-1:]], dim=0)
            data[key.replace("delta_pose", "abs_pose")] = absolute
        return data

    def unapply(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return data
