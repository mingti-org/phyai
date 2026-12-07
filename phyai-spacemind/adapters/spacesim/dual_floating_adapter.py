"""Clean 14D SpaceSim dual-arm free-floating adapter (L5)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import CameraFrame, Pose, SerialChainProtocol
from src.contracts.profiles import EnvProfile
from src.contracts.recording import RecorderSink
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    EvaluationReport,
    GripperReading,
    HardwareSnapshot,
)
from src.kinematics.serial_chain import SerialChain
from src.kinematics.trajectory import (
    chunk_rows,
    combine_bimanual_rows,
    interpolate_gripper,
    pose_to_eef7,
    primitive_to_eef7_trajectory,
)
from src.kinematics.transforms import quat_wxyz_to_matrix, rotation_magnitude

from .client import SpaceSimClient, SpaceSimError
from .config import SpaceSimConfig
from .session import SpaceSimSessionCore, decode_camera_frame


def _extract_dual_pose(raw_obs: Mapping[str, Any], side: str) -> Pose:
    arms = raw_obs.get("arms_pose")
    if isinstance(arms, Mapping) and isinstance(arms.get(side), Mapping):
        entry = arms[side]
        return Pose.of(
            entry.get("position_m") or (0.0, 0.0, 0.0),
            quat_wxyz_to_matrix(entry.get("orientation_wxyz") or (1.0, 0.0, 0.0, 0.0)),
        )
    raise SpaceSimError(f"Dual-arm observation missing arms_pose[{side!r}]")


def _extract_dual_gripper(raw_obs: Mapping[str, Any], side: str) -> float:
    arms = raw_obs.get("arms_pose")
    if isinstance(arms, Mapping) and isinstance(arms.get(side), Mapping):
        val = arms[side].get("gripper_opening_normalized")
        if val is not None:
            return float(val)
    state = raw_obs.get("state") or []
    idx = 6 if side == "left" else 13
    return float(state[idx]) if len(state) > idx else 1.0


class SpaceSimDualFloatingAdapter:
    """Clean 14D dual-arm free-floating ``RobotAdapter`` over ``SpaceSimSessionCore``."""

    def __init__(
        self,
        config: Optional[SpaceSimConfig] = None,
        *,
        client: Optional[SpaceSimClient] = None,
        env_profile: Optional[EnvProfile] = None,
    ) -> None:
        self.config = config or SpaceSimConfig.for_dual_floating()
        self.env_profile = env_profile
        owns = client is None
        if client is None:
            user, pwd = self.config.resolve_credentials()
            client = SpaceSimClient(
                self.config.base_url, user, pwd, timeout_s=self.config.request_timeout_s
            )
        self.session = SpaceSimSessionCore(client, owns_client=owns)
        self.task_instruction: str = self.config.instruction
        self.task_suite_name: str = "spacesim_dual_floating"
        self._active_arm: str = "left"
        self._gripper_target: Dict[str, float] = {"left": 1.0, "right": 1.0}
        self._gripper_cmd: Dict[str, Optional[str]] = {"left": "open", "right": "open"}
        self._home_poses: Dict[str, Pose] = {}
        self._chains: Dict[str, SerialChain] = {}
        self._camera_id_map: Dict[str, str] = dict(
            (env_profile.camera_id_map if env_profile else None)
            or self.config.camera_map
            or {
                "scene": "base",
                "left_wrist": "left_wrist",
                "right_wrist": "right_wrist",
            }
        )

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self.session.bind_recorder(recorder)

    def connect(self) -> None:
        self.session.client.login()
        if self.config.start_scene:
            self.session.client.start_recorded_scene(
                template_id=self.config.template_id,
                source_episode_id=self.config.source_episode_id,
                capture_rate_hz=self.config.control_hz,
            )
            self.session.client.wait_for_scene_ready()
        self.session.start_session(
            instruction=self.config.effective_instruction(),
            task_name=self.config.task_name or self.config.source_episode_id,
            max_steps=self.config.max_episode_steps,
            idle_timeout_s=self.config.idle_timeout_s,
            record=self.config.record_lerobot,
            gripper_mode=self.config.gripper_mode,
        )
        obs = self.session.raw_obs
        self.task_instruction = str(
            obs.get("instruction") or self.config.instruction or ""
        )
        for side in ("left", "right"):
            self._home_poses[side] = _extract_dual_pose(obs, side)
            g = _extract_dual_gripper(obs, side)
            self._gripper_target[side] = g
            self._gripper_cmd[side] = "open" if g >= 0.5 else "close"
        kin = obs.get("kinematics")
        chains = kin.get("chains") if isinstance(kin, Mapping) else None
        if isinstance(chains, Mapping):
            for side in ("left", "right"):
                if isinstance(chains.get(side), Mapping):
                    self._chains[side] = SerialChain.from_declaration(chains[side])

    def set_active_arm(self, arm_id: str) -> None:
        if arm_id not in ("left", "right"):
            raise ValueError(
                f"Dual-floating adapter supports 'left' or 'right', got {arm_id!r}"
            )
        self._active_arm = arm_id

    def capabilities(self) -> Capabilities:
        arms = tuple(
            ArmSpec(
                arm_id=side,
                dof=6,
                actuator_kind="parallel_jaw",
                wrist_camera=f"{side}_wrist",
                reach_m=self.config.reach_m,
                reach_origin_m=self.config.arm_shoulder_xyz.get(side, (0.0, 0.0, 0.0)),
                reach_shape="sphere_3d",
                gripper_open_span_m=self.config.gripper_open_span_m,
                gripper_empty_band_m=self.config.gripper_empty_band_m,
                gripper_empty_band_fraction=self.config.gripper_empty_band_fraction,
                gripper_wide_open_fraction=self.config.gripper_wide_open_fraction,
            )
            for side in ("left", "right")
        )
        legend = (
            self.env_profile.camera_legend
            if self.env_profile
            else self.config.camera_legend
        )
        return Capabilities(
            backend_name="spacesim_dual_floating",
            frame_name="cubesat_bus",
            frame_epoch=0,
            arms=arms,
            active_arm=self._active_arm,
            control_hz=self.config.control_hz,
            max_translation_m=self.config.max_translation_m,
            max_rotation_rad=self.config.max_rotation_rad,
            max_speed_m_s=self.config.max_linear_speed_m_s,
            max_rotation_speed_rad_s=self.config.max_angular_speed_rad_s,
            default_speed_m_s=self.config.default_linear_speed_m_s,
            default_rotation_speed_rad_s=self.config.default_angular_speed_rad_s,
            max_command_translation_m=self.config.max_command_translation_m,
            max_command_rotation_rad=self.config.max_command_rotation_rad,
            arrival_tolerance_m=self.config.arrival_tolerance_m,
            has_table=False,
            has_depth=True,
            has_wrist_wrench=False,
            supports_joint_servo=bool(self._chains),
            supports_contact_stop=False,
            supports_home=True,
            gravity=False,
            camera_legend=legend,
        )

    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]:
        return self._chains.get(arm_id or self._active_arm)

    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot:
        obs = self.session.raw_obs
        state = obs.get("state") or []
        arm_poses = {s: _extract_dual_pose(obs, s) for s in ("left", "right")}
        arm_joints = {
            "left": tuple(float(v) for v in state[:6]) if len(state) >= 6 else (),
            "right": tuple(float(v) for v in state[7:13]) if len(state) >= 13 else (),
        }
        grippers: Dict[str, GripperReading] = {}
        for side in ("left", "right"):
            g = _extract_dual_gripper(obs, side)
            grippers[side] = GripperReading(
                opening_m=g * float(self.config.gripper_open_span_m),
                raw=g,
                raw_open=1.0,
                raw_closed=0.0,
                open_span_m=self.config.gripper_open_span_m,
                commanded=self._gripper_cmd[side],
                moving=False,
            )
        raw_images = obs.get("images") if isinstance(obs.get("images"), Mapping) else {}
        ts_ns = int(obs.get("sim_time_ns") or 0)
        wanted = set(cameras) if cameras else set(self._camera_id_map.keys())
        cam_frames: Dict[str, CameraFrame] = {}
        for canonical, sim_key in self._camera_id_map.items():
            if canonical not in wanted:
                continue
            entry = raw_images.get(sim_key) or raw_images.get(canonical)
            if entry is None and canonical == "scene":
                entry = raw_images.get("global")
            if isinstance(entry, Mapping):
                cam_frames[canonical] = decode_camera_frame(
                    canonical, entry, timestamp_ns=ts_ns
                )
        return HardwareSnapshot(
            sim_time_s=self.session.sim_time_s,
            frame_name="cubesat_bus",
            frame_epoch=0,
            active_arm=self._active_arm,
            arm_poses=arm_poses,
            arm_joints=arm_joints,
            grippers=grippers,
            cameras=cam_frames,
        )

    def _other_hold_row(self) -> list[float]:
        other = "right" if self._active_arm == "left" else "left"
        return pose_to_eef7(
            _extract_dual_pose(self.session.raw_obs, other), self._gripper_target[other]
        )

    def move_cartesian(
        self,
        goal: Pose,
        *,
        linear_speed_m_s: float,
        angular_speed_rad_s: float,
        stop_on_contact: bool = False,
        contact_force_limit_n: Optional[float] = None,
        contact_torque_limit_nm: Optional[float] = None,
    ) -> CartesianMoveResult:
        t0 = self.session.sim_time_s
        side = self._active_arm
        before = _extract_dual_pose(self.session.raw_obs, side)
        rows_7d = primitive_to_eef7_trajectory(
            before,
            goal,
            self._gripper_target[side],
            dt=self.config.control_dt,
            linear_speed_m_s=min(
                float(linear_speed_m_s), self.config.max_linear_speed_m_s
            ),
            angular_speed_rad_s=min(
                float(angular_speed_rad_s), self.config.max_angular_speed_rad_s
            ),
        )
        rows_14d = combine_bimanual_rows(side, rows_7d, self._other_hold_row())
        executed = 0
        for chunk in chunk_rows(rows_14d, max_chunk=self.config.max_chunk_steps):
            if self.session.state.episode_over:
                break
            self.session.step_actions(
                chunk,
                action_space="eef_pose_absolute",
                gripper_mode=self.config.gripper_mode,
            )
            executed += len(chunk)
        after = _extract_dual_pose(self.session.raw_obs, side)
        dp = after.position_m - before.position_m
        req = goal.position_m - before.position_m
        req_norm = float(np.linalg.norm(req))
        if req_norm > 1e-6:
            ax = req / req_norm
            along = float(dp @ ax)
            lateral = float(np.linalg.norm(dp - along * ax))
        else:
            along, lateral = float(np.linalg.norm(dp)), 0.0
        return CartesianMoveResult(
            outcome="completed" if not self.session.state.episode_over else "limited",
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(dp)),
            along_axis_m=along,
            lateral_m=lateral,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=max(0.0, self.session.sim_time_s - t0),
            executed_steps=executed,
        )

    def step_joint_targets(
        self,
        joint_rows: Sequence[Sequence[float]],
        *,
        gripper_opening_norm: Optional[float] = None,
    ) -> HardwareSnapshot:
        side = self._active_arm
        g = (
            self._gripper_target[side]
            if gripper_opening_norm is None
            else float(np.clip(gripper_opening_norm, 0.0, 1.0))
        )
        self._gripper_target[side] = g
        state = self.session.raw_obs.get("state") or [0.0] * 14
        other = "right" if side == "left" else "left"
        other_q = [float(v) for v in (state[:6] if other == "left" else state[7:13])]
        other_7d = [*other_q, self._gripper_target[other]]
        active_7d = [[*(float(v) for v in q[:6]), g] for q in joint_rows]
        rows_14d = combine_bimanual_rows(side, active_7d, other_7d)
        if rows_14d:
            self.session.step_actions(
                rows_14d,
                action_space="joint_position",
                gripper_mode=self.config.gripper_mode,
            )
        return self.observe_hardware()

    def actuate_gripper(
        self, state: str, *, width_mm: Optional[float] = None
    ) -> HardwareSnapshot:
        st = str(state).strip().lower()
        if st not in ("open", "close"):
            raise ValueError(f"gripper state must be 'open' or 'close', got {state!r}")
        side = self._active_arm
        self._gripper_cmd[side] = st
        target_g = (
            0.0
            if st == "close"
            else (
                float(
                    np.clip(
                        (float(width_mm) / 1000.0) / self.config.gripper_open_span_m,
                        0.0,
                        1.0,
                    )
                )
                if width_mm is not None and self.config.gripper_open_span_m > 1e-6
                else 1.0
            )
        )
        pose = _extract_dual_pose(self.session.raw_obs, side)
        rows_7d = interpolate_gripper(
            pose,
            self._gripper_target[side],
            target_g,
            dt=self.config.control_dt,
            gripper_rate_per_s=self.config.gripper_close_rate_per_s,
            settle_steps=self.config.gripper_settle_steps,
        )
        self._gripper_target[side] = target_g
        rows_14d = combine_bimanual_rows(side, rows_7d, self._other_hold_row())
        for chunk in chunk_rows(rows_14d, max_chunk=self.config.gripper_chunk_steps):
            if self.session.state.episode_over:
                break
            self.session.step_actions(
                chunk,
                action_space="eef_pose_absolute",
                gripper_mode=self.config.gripper_mode,
            )
        return self.observe_hardware()

    def wait_seconds(self, seconds: float) -> HardwareSnapshot:
        steps = max(
            1,
            int(
                round(
                    max(float(seconds), self.config.control_dt) / self.config.control_dt
                )
            ),
        )
        side = self._active_arm
        act_row = pose_to_eef7(
            _extract_dual_pose(self.session.raw_obs, side), self._gripper_target[side]
        )
        rows_14d = combine_bimanual_rows(
            side, [act_row for _ in range(steps)], self._other_hold_row()
        )
        for chunk in chunk_rows(rows_14d, max_chunk=self.config.max_chunk_steps):
            if self.session.state.episode_over:
                break
            self.session.step_actions(
                chunk,
                action_space="eef_pose_absolute",
                gripper_mode=self.config.gripper_mode,
            )
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        pose = self._home_poses.get(self._active_arm)
        if pose is None:
            raise SpaceSimError("Home pose not initialized")
        return self.move_cartesian(
            pose,
            linear_speed_m_s=self.config.default_linear_speed_m_s,
            angular_speed_rad_s=self.config.default_angular_speed_rad_s,
        )

    def sample_history_frames(
        self, window_s: float = 5.0, step_s: float = 1.0, min_gap_s: float = 0.6
    ) -> Sequence[Tuple[float, Mapping[str, np.ndarray]]]:
        return self.session.history.sample(
            window_s=window_s, step_s=step_s, min_gap_s=min_gap_s
        )

    def episode_over(self) -> bool:
        return bool(self.session.state.episode_over)

    def step_counters(self) -> Mapping[str, Any]:
        return self.session.step_counters()

    def stop(self) -> None:
        if self.session.state.session_id is None or self.session.state.episode_over:
            return
        self.wait_seconds(self.config.control_dt)

    def close(self) -> None:
        self.session.close(stop_scene=self.config.stop_scene_on_close)

    def collect_evaluation(self) -> EvaluationReport:
        return self.session.collect_evaluation()
