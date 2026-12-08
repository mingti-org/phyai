"""Pose transforms: relative pose, consecutive delta, representation conversion.

All transforms support multiple pose representations via the ``repr`` parameter:
  - ``xyz_quat_xyzw``  (T, 7): position + quaternion (x,y,z,w)
  - ``xyz_yaw_deg``    (T, 4): position + yaw in degrees
  - ``xyz_yaw_rad``    (T, 4): position + yaw in radians
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .base import Transform
from enactive.core.common.spatial_sampling import resolve_sampling_rule, sample_spatial_trajectory
from enactive.core.common.trajectory_ops import (
    compute_understander_pose_delta_local,
    keypoints_to_relative_actions,
)


_SUPPORTED_REPRS = {
    "xyz_quat_xyzw",   # (T, 7): x,y,z, qx,qy,qz,qw
    "xyz_euler_ZYX",    # (T, 6): x,y,z, yaw,pitch,roll (radians)
    "xyz_yaw_deg",      # (T, 4): x,y,z, yaw (degrees)
    "xyz_yaw_rad",      # (T, 4): x,y,z, yaw (radians)
}


# ---------------------------------------------------------------------------
# RelativePoseTransform
# ---------------------------------------------------------------------------


class RelativePoseTransform(Transform):
    """Compute relative pose of trajectory points w.r.t. a reference pose.

    Args:
        trajectory_key: Key holding (T, D) trajectory.
        reference_key: Key holding reference pose array.
        ref_index: Which row of the reference to use (default -1 = last).
        repr: Pose representation — determines how rotation is handled.
    """

    def __init__(
        self,
        trajectory_key: str,
        reference_key: str,
        ref_index: int = -1,
        repr: str = "xyz_quat_xyzw",
    ):
        super().__init__()
        self.trajectory_key = trajectory_key
        self.reference_key = reference_key
        self.ref_index = ref_index
        self.repr = repr
        assert repr in _SUPPORTED_REPRS, f"Unknown repr: {repr}"

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        traj = np.asarray(sample[self.trajectory_key], dtype=np.float64)
        ref = np.asarray(sample[self.reference_key], dtype=np.float64)
        ref = ref[self.ref_index].reshape(-1)

        if self.repr == "xyz_quat_xyzw":
            result = self._relative_quat(traj, ref)
        elif self.repr in ("xyz_yaw_deg", "xyz_yaw_rad"):
            result = self._relative_yaw(traj, ref, degrees=(self.repr == "xyz_yaw_deg"))
        else:
            raise ValueError(f"RelativePoseTransform does not support repr={self.repr!r}")

        sample[self.trajectory_key] = result.astype(np.float32)
        return sample

    @staticmethod
    def _relative_quat(traj: np.ndarray, ref: np.ndarray) -> np.ndarray:
        ref_pos = ref[:3]
        ref_rot_inv = Rotation.from_quat(ref[3:7]).inv()

        result = np.empty_like(traj)
        result[:, :3] = ref_rot_inv.apply(traj[:, :3] - ref_pos)
        rel_rots = ref_rot_inv * Rotation.from_quat(traj[:, 3:7])
        result[:, 3:7] = rel_rots.as_quat()
        return result

    @staticmethod
    def _relative_yaw(
        traj: np.ndarray, ref: np.ndarray, *, degrees: bool
    ) -> np.ndarray:
        dx = traj[:, 0] - ref[0]
        dy = traj[:, 1] - ref[1]
        dz = traj[:, 2] - ref[2]

        theta = ref[3] if not degrees else np.deg2rad(ref[3])
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        result = np.empty_like(traj)
        result[:, 0] =  dx * cos_t + dy * sin_t
        result[:, 1] = -dx * sin_t + dy * cos_t
        result[:, 2] = dz
        dyaw = traj[:, 3] - ref[3]
        if degrees:
            dyaw = (dyaw + 180.0) % 360.0 - 180.0
        else:
            dyaw = (dyaw + np.pi) % (2.0 * np.pi) - np.pi
        result[:, 3] = dyaw
        return result


# ---------------------------------------------------------------------------
# TrajectoryRepresentationTransform
# ---------------------------------------------------------------------------


class TrajectoryRepresentationTransform(Transform):
    """Convert poses to step deltas or drop the origin for chunk-anchor actions.

    Input shape (T, D) → output shape (T-1, D).
    ``trajectory_representation`` overrides runtime metadata when set, so history
    and statistics can keep step deltas independently of the future-action mode.
    """

    def __init__(
        self, key: str, repr: str = "xyz_quat_xyzw", *,
        trajectory_representation: str | None = None,
    ) -> None:
        super().__init__()
        self.key = key
        self.repr = repr
        self.trajectory_representation = trajectory_representation
        assert repr in _SUPPORTED_REPRS, f"Unknown repr: {repr}"

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        mode = str(
            self.trajectory_representation
            if self.trajectory_representation is not None
            else self._metadata.get("trajectory_representation", "step_delta")
        ).lower()
        if mode not in {"step_delta", "chunk_anchor"}:
            raise ValueError(
                "trajectory_representation must be 'step_delta' or 'chunk_anchor', "
                f"got {mode!r}"
            )
        traj = np.asarray(sample[self.key], dtype=np.float64)
        T = traj.shape[0]
        if T < 2:
            D = traj.shape[-1] if traj.ndim > 1 else 0
            sample[self.key] = np.zeros((0, D), dtype=np.float32)
            return sample

        if mode == "chunk_anchor":
            deltas = traj[1:]
        elif self.repr == "xyz_quat_xyzw":
            deltas = self._delta_quat(traj)
        elif self.repr in ("xyz_yaw_deg", "xyz_yaw_rad"):
            deltas = self._delta_yaw(traj, degrees=(self.repr == "xyz_yaw_deg"))
        else:
            raise ValueError(f"TrajectoryRepresentationTransform does not support repr={self.repr!r}")

        sample[self.key] = deltas.astype(np.float32)
        return sample

    @staticmethod
    def _delta_quat(traj: np.ndarray) -> np.ndarray:
        rot_prev = Rotation.from_quat(traj[:-1, 3:7])
        rot_next = Rotation.from_quat(traj[1:, 3:7])
        rot_prev_inv = rot_prev.inv()

        delta_pos = rot_prev_inv.apply(traj[1:, :3] - traj[:-1, :3])
        delta_rot = (rot_prev_inv * rot_next).as_quat()
        return np.column_stack([delta_pos, delta_rot])

    @staticmethod
    def _delta_yaw(traj: np.ndarray, *, degrees: bool) -> np.ndarray:
        d_pos = traj[1:, :3] - traj[:-1, :3]
        yaw_prev = traj[:-1, 3]
        theta = yaw_prev if not degrees else np.deg2rad(yaw_prev)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        dx_local =  d_pos[:, 0] * cos_t + d_pos[:, 1] * sin_t
        dy_local = -d_pos[:, 0] * sin_t + d_pos[:, 1] * cos_t
        dz = d_pos[:, 2]
        dyaw = traj[1:, 3] - yaw_prev
        if degrees:
            dyaw = (dyaw + 180.0) % 360.0 - 180.0
        else:
            dyaw = (dyaw + np.pi) % (2.0 * np.pi) - np.pi
        return np.column_stack([dx_local, dy_local, dz, dyaw])


# ---------------------------------------------------------------------------
# CanonicalSpatialTrajectoryTransform
# ---------------------------------------------------------------------------


class CanonicalSpatialTrajectoryTransform(Transform):
    """Spatially resample future/history trajectories into canonical actions.

    This mirrors the map execution canonical action path for LeRobot pose
    datasets: sample a fixed XY arc length from a world pose trajectory, then
    emit ego-relative [dx, dy, dz, dyaw_deg] controls. It lets mixed upload
    sources train in the same action space even when their raw step cadence or
    camera setup differs.
    """

    def __init__(
        self,
        action_key: str = "action",
        past_action_key: str | None = "past_action",
        action_horizon: int = 16,
        target_path_length_m: float | None = None,
        decel_zone_m: float = 0.0,
        sampling_rule="arc_length_v1",
    ):
        super().__init__()
        self.action_key = action_key
        self.past_action_key = past_action_key
        self.action_horizon = int(action_horizon)
        if target_path_length_m is None:
            raise ValueError(
                "CanonicalSpatialTrajectoryTransform requires an explicitly "
                "resolved target_path_length_m"
            )
        self.target_path_length_m = float(target_path_length_m)
        # Within decel_zone_m of the goal the forward step decelerates linearly to
        # ~0 (smooth stop); uniform cruising beyond. 0 = uniform (original). Only
        # forward is affected; history stays uniform.
        self.decel_zone_m = float(decel_zone_m)
        self.sampling_rule = resolve_sampling_rule(sampling_rule)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        mode = str(self._metadata.get("trajectory_representation", "step_delta")).lower()
        if mode != "step_delta":
            raise ValueError("canonical spatial action currently supports only step_delta")

        # Straight-line distance from the current pose to the episode goal (last
        # frame), injected via the ``goal_state`` field. Used to gate the forward
        # deceleration so it only kicks in within ``decel_zone_m`` of the TRUE
        # goal -- the ~1.5m future window alone cannot tell far from near.
        goal_dist = self._remaining_to_goal(sample)

        if self.action_key in sample:
            keypoints = self._sample_forward_keypoints(
                np.asarray(sample[self.action_key], dtype=np.float64), goal_dist=goal_dist
            )
            sample[self.action_key] = keypoints_to_relative_actions(keypoints)

        if self.past_action_key and self.past_action_key in sample:
            keypoints = self._sample_history_keypoints(np.asarray(sample[self.past_action_key], dtype=np.float64))
            sample[self.past_action_key] = keypoints_to_relative_actions(keypoints)

        return sample

    @staticmethod
    def _remaining_to_goal(sample: dict[str, Any]) -> float | None:
        gs = sample.get("goal_state")
        st = sample.get("state")
        if gs is None or st is None:
            return None
        g = np.atleast_2d(np.asarray(gs, dtype=np.float64))
        s = np.atleast_2d(np.asarray(st, dtype=np.float64))
        if g.shape[1] < 2 or s.shape[1] < 2:
            return None
        return float(np.linalg.norm(g[0, :2] - s[0, :2]))

    def _sample_forward_keypoints(self, poses: np.ndarray, goal_dist: float | None = None) -> np.ndarray:
        return sample_spatial_trajectory(
            poses, horizon=self.action_horizon, target_path_length_m=self.target_path_length_m,
            decel_zone_m=self.decel_zone_m, goal_dist=goal_dist, sampling_rule=self.sampling_rule,
        ).keypoints

    def _sample_history_keypoints(self, poses: np.ndarray) -> np.ndarray:
        return sample_spatial_trajectory(
            poses, horizon=self.action_horizon, target_path_length_m=self.target_path_length_m,
            direction="history", sampling_rule=self.sampling_rule,
        ).keypoints


# ---------------------------------------------------------------------------
# PoseConversionTransform
# ---------------------------------------------------------------------------


class PoseConversionTransform(Transform):
    """Convert between pose representations.

    Args:
        keys: Keys in sample dict to convert.
        from_repr: Source representation.
        to_repr: Target representation.
    """

    def __init__(
        self,
        keys: list[str],
        from_repr: str = "xyz_quat_xyzw",
        to_repr: str = "xyz_yaw_deg",
    ):
        super().__init__()
        self.keys = keys
        self.from_repr = from_repr
        self.to_repr = to_repr
        assert from_repr in _SUPPORTED_REPRS, f"Unknown repr: {from_repr}"
        assert to_repr in _SUPPORTED_REPRS, f"Unknown repr: {to_repr}"

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for key in self.keys:
            if key not in sample:
                continue
            arr = np.asarray(sample[key], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
                squeeze = True
            else:
                squeeze = False
            result = self._convert(arr)
            if squeeze:
                result = result.squeeze(0)
            sample[key] = result.astype(np.float32)
        return sample

    def _convert(self, arr: np.ndarray) -> np.ndarray:
        xyz, rot = self._decompose(arr, self.from_repr)
        return self._compose(xyz, rot, self.to_repr)

    @staticmethod
    def _decompose(arr: np.ndarray, repr_: str) -> tuple[np.ndarray, Rotation]:
        xyz = arr[:, :3]
        if repr_ == "xyz_quat_xyzw":
            rot = Rotation.from_quat(arr[:, 3:7])
        elif repr_ == "xyz_euler_ZYX":
            rot = Rotation.from_euler("ZYX", arr[:, 3:6])
        elif repr_ == "xyz_yaw_deg":
            yaw_rad = np.deg2rad(arr[:, 3])
            euler_ZYX = np.column_stack([yaw_rad, np.zeros_like(yaw_rad), np.zeros_like(yaw_rad)])
            rot = Rotation.from_euler("ZYX", euler_ZYX)
        elif repr_ == "xyz_yaw_rad":
            euler_ZYX = np.column_stack([arr[:, 3], np.zeros(len(arr)), np.zeros(len(arr))])
            rot = Rotation.from_euler("ZYX", euler_ZYX)
        else:
            raise ValueError(f"Unknown repr: {repr_}")
        return xyz, rot

    @staticmethod
    def _compose(xyz: np.ndarray, rot: Rotation, repr_: str) -> np.ndarray:
        if repr_ == "xyz_quat_xyzw":
            return np.column_stack([xyz, rot.as_quat()])
        elif repr_ == "xyz_euler_ZYX":
            return np.column_stack([xyz, rot.as_euler("ZYX")])
        elif repr_ == "xyz_yaw_deg":
            euler = rot.as_euler("ZYX", degrees=True)
            return np.column_stack([xyz, euler[:, 0]])
        elif repr_ == "xyz_yaw_rad":
            euler = rot.as_euler("ZYX", degrees=False)
            return np.column_stack([xyz, euler[:, 0]])
        else:
            raise ValueError(f"Unknown repr: {repr_}")


# ---------------------------------------------------------------------------
# VisualMemoryPoseTransform
# ---------------------------------------------------------------------------


class VisualMemoryPoseTransform(Transform):
    """Build video_vit P1 ego-motion inputs for sharded trajectory samples.

    The step extractor should provide:
      - ``understander_state_raw``: states at the same indices as ``understander_images``.
      - ``understander_frame_indices``: the absolute frame indices used for
        ``understander_images``.

    The output keys match the canonical trajectory sample contract:
      - ``visual_memory_pose_delta``: ``[N, 4]`` normalized relative pose.
      - ``visual_memory_frame_gaps``: ``[N]`` signed frame gaps, current = 0.
    """

    def __init__(
        self,
        state_key: str = "understander_state_raw",
        frame_index_key: str = "understander_frame_indices",
        output_pose_key: str = "visual_memory_pose_delta",
        output_gap_key: str = "visual_memory_frame_gaps",
        repr: str = "xyz_quat_xyzw",
    ):
        super().__init__()
        self.state_key = state_key
        self.frame_index_key = frame_index_key
        self.output_pose_key = output_pose_key
        self.output_gap_key = output_gap_key
        self.repr = repr
        assert repr in _SUPPORTED_REPRS, f"Unknown repr: {repr}"

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if self.state_key not in sample:
            return sample
        states = np.asarray(sample[self.state_key], dtype=np.float64)
        if states.ndim != 2 or states.shape[0] == 0:
            return sample

        states_4d = self._to_xyz_yaw_deg(states)
        sample[self.output_pose_key] = compute_understander_pose_delta_local(states_4d)

        if self.frame_index_key in sample:
            indices = np.asarray(sample[self.frame_index_key], dtype=np.int64).reshape(-1)
            if indices.size == states.shape[0]:
                sample[self.output_gap_key] = (
                    indices.astype(np.int64) - int(indices[-1])
                ).astype(np.int64)
            else:
                sample[self.output_gap_key] = (
                    np.arange(states.shape[0], dtype=np.int64) - (states.shape[0] - 1)
                )
        else:
            sample[self.output_gap_key] = (
                np.arange(states.shape[0], dtype=np.int64) - (states.shape[0] - 1)
            )
        return sample

    def _to_xyz_yaw_deg(self, states: np.ndarray) -> np.ndarray:
        if self.repr == "xyz_yaw_deg":
            return states[:, :4].astype(np.float32)
        if self.repr == "xyz_yaw_rad":
            out = states[:, :4].copy()
            out[:, 3] = np.rad2deg(out[:, 3])
            return out.astype(np.float32)
        xyz, rot = PoseConversionTransform._decompose(states, self.repr)
        yaw = rot.as_euler("ZYX", degrees=True)[:, 0]
        return np.column_stack([xyz, yaw]).astype(np.float32)
