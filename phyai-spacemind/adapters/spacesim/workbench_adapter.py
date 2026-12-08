"""Clean 7D SpaceSim single-arm workbench adapter (L5, zero task heuristics)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import CameraFrame, Pose, SerialChainProtocol, WrenchWindow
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
    interpolate_gripper,
    pose_to_eef7,
    primitive_to_eef7_trajectory,
)
from src.kinematics.transforms import quat_wxyz_to_matrix, rotation_magnitude

from .client import SpaceSimClient, SpaceSimError
from .config import SpaceSimConfig
from .session import SpaceSimSessionCore, decode_camera_frame, decode_wrench_window


def _pose_from_arm_entry(entry: Mapping[str, Any]) -> Pose:
    pos = entry.get("position_m") or (0.0, 0.0, 0.0)
    quat = entry.get("orientation_wxyz") or (1.0, 0.0, 0.0, 0.0)
    return Pose.of(pos, quat_wxyz_to_matrix(quat))


def _extract_single_arm_pose(raw_obs: Mapping[str, Any]) -> Pose:
    arms = raw_obs.get("arms_pose")
    if isinstance(arms, Mapping):
        for key in ("single", "main", "right", "left", "operating"):
            if isinstance(arms.get(key), Mapping):
                return _pose_from_arm_entry(arms[key])
    eef = raw_obs.get("eef_pose")
    if isinstance(eef, Mapping):
        return _pose_from_arm_entry(eef)
    raise SpaceSimError("Observation missing arms_pose / eef_pose")


def _extract_single_gripper_norm(raw_obs: Mapping[str, Any]) -> float:
    if raw_obs.get("gripper_opening_normalized") is not None:
        return float(raw_obs["gripper_opening_normalized"])
    state = raw_obs.get("state") or []
    return float(state[6]) if len(state) > 6 else 1.0


class SpaceSimWorkbenchAdapter:
    """Clean 7D single-arm workbench ``RobotAdapter`` over ``SpaceSimSessionCore``."""

    def __init__(
        self,
        config: Optional[SpaceSimConfig] = None,
        *,
        client: Optional[SpaceSimClient] = None,
        env_profile: Optional[EnvProfile] = None,
    ) -> None:
        self.config = config or SpaceSimConfig.for_single_workbench()
        self.env_profile = env_profile
        owns = client is None
        if client is None:
            user, pwd = self.config.resolve_credentials()
            client = SpaceSimClient(
                self.config.base_url, user, pwd, timeout_s=self.config.request_timeout_s
            )
        self.session = SpaceSimSessionCore(client, owns_client=owns)
        self.task_instruction: str = self.config.instruction
        self.task_suite_name: str = "spacesim_single_workbench"
        self._active_arm: str = "main"
        self._gripper_target: float = 1.0
        self._gripper_cmd: Optional[str] = None
        self._last_gripper_norm: Optional[float] = None
        self._chain: Optional[SerialChain] = None
        self._home_pose: Optional[Pose] = None
        self._camera_id_map: Dict[str, str] = dict(
            (env_profile.camera_id_map if env_profile else None)
            or self.config.camera_map
            or {"scene": "base", "wrist": "left_wrist"}
        )

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self.session.bind_recorder(recorder)

    def connect(self) -> None:
        self.session.client.login()
        if self.config.start_scene:
            self.session.client.start_layout_scene(
                layout_pool_path=self.config.layout_pool_path or None,
                layout_id=self.config.layout_id or None,
                policy_evaluation_task=self.config.policy_evaluation_task,
                gripper_variant=self.config.gripper_variant,
                capture_rate_hz=self.config.control_hz,
            )
            self.session.client.wait_for_scene_ready()
        self.session.start_session(
            instruction=self.config.effective_instruction(),
            task_name=self.config.task_name or self.config.policy_evaluation_task,
            max_steps=self.config.max_episode_steps,
            idle_timeout_s=self.config.idle_timeout_s,
            record=self.config.record_lerobot,
            gripper_mode=self.config.gripper_mode,
        )
        obs = self.session.raw_obs
        self.task_instruction = str(
            obs.get("instruction") or self.config.instruction or ""
        )
        self._home_pose = _extract_single_arm_pose(obs)
        self._gripper_target = _extract_single_gripper_norm(obs)
        self._last_gripper_norm = self._gripper_target
        self._gripper_cmd = "open" if self._gripper_target >= 0.5 else "close"
        self._chain = self._parse_serial_chain(obs)

    def _parse_serial_chain(self, obs: Mapping[str, Any]) -> Optional[SerialChain]:
        kin = obs.get("kinematics")
        if not isinstance(kin, Mapping):
            return None
        if kin.get("schema") == "serial_chain_fk_v1":
            return SerialChain.from_declaration(kin)
        chains = kin.get("chains")
        if isinstance(chains, Mapping):
            for key in ("main", "operating", "right", "left"):
                if isinstance(chains.get(key), Mapping):
                    return SerialChain.from_declaration(chains[key])
        return None

    def capabilities(self) -> Capabilities:
        spec = ArmSpec(
            arm_id="main",
            dof=6,
            actuator_kind="parallel_jaw",
            wrist_camera="wrist",
            reach_m=self.config.reach_m,
            reach_origin_m=self.config.single_arm_shoulder_xyz,
            reach_shape="sphere_3d",
            gripper_open_span_m=self.config.gripper_open_span_m,
            gripper_pad_length_m=self.config.gripper_pad_length_m,
            gripper_empty_band_m=self.config.gripper_empty_band_m,
            gripper_empty_band_fraction=self.config.gripper_empty_band_fraction,
            gripper_wide_open_fraction=self.config.gripper_wide_open_fraction,
        )
        legend = (
            self.env_profile.camera_legend
            if self.env_profile
            else self.config.camera_legend
        )
        return Capabilities(
            backend_name="spacesim_workbench",
            frame_name="cubesat_bus",
            frame_epoch=0,
            arms=(spec,),
            active_arm="main",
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
            has_table=True,
            has_depth=True,
            has_wrist_wrench=True,
            supports_joint_servo=self._chain is not None,
            supports_contact_stop=True,
            contact_stop_trusted=True,
            supports_home=True,
            gravity=False,
            table_z_m=self.config.table_z_m,
            floor_above_table_m=self.config.floor_above_table_m,
            camera_legend=legend,
        )

    def set_active_arm(self, arm_id: str) -> None:
        if arm_id not in ("main", ""):
            raise ValueError(f"Single-arm workbench does not support arm {arm_id!r}")
        self._active_arm = "main"

    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]:
        return self._chain

    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot:
        obs = self.session.raw_obs
        pose = _extract_single_arm_pose(obs)
        state = obs.get("state") or []
        joints = tuple(float(v) for v in state[:6]) if len(state) >= 6 else ()
        g_norm = _extract_single_gripper_norm(obs)
        moving = (
            self._last_gripper_norm is not None
            and abs(g_norm - self._last_gripper_norm)
            > self.config.gripper_moving_threshold
        )
        self._last_gripper_norm = g_norm
        reading = GripperReading(
            opening_m=g_norm * float(self.config.gripper_open_span_m),
            raw=g_norm,
            raw_open=1.0,
            raw_closed=0.0,
            open_span_m=self.config.gripper_open_span_m,
            commanded=self._gripper_cmd,
            moving=moving,
        )
        raw_images = obs.get("images") if isinstance(obs.get("images"), Mapping) else {}
        ts_ns = int(obs.get("sim_time_ns") or 0)
        wanted = set(cameras) if cameras else set(self._camera_id_map.keys())
        cam_frames: Dict[str, CameraFrame] = {}
        for canonical, sim_key in self._camera_id_map.items():
            if canonical not in wanted:
                continue
            entry = raw_images.get(sim_key) or raw_images.get(canonical)
            if isinstance(entry, Mapping):
                cam_frames[canonical] = decode_camera_frame(
                    canonical, entry, timestamp_ns=ts_ns
                )
        wrench: Optional[WrenchWindow] = decode_wrench_window(
            obs,
            key="wrist_wrench_samples",
            frame_name="cubesat_bus",
            sensor_rotation_in_frame=pose.rotation,
        )
        return HardwareSnapshot(
            sim_time_s=self.session.sim_time_s,
            frame_name="cubesat_bus",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": pose},
            arm_joints={"main": joints},
            grippers={"main": reading},
            cameras=cam_frames,
            wrist_wrench=wrench,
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
        before = _extract_single_arm_pose(self.session.raw_obs)
        rows = primitive_to_eef7_trajectory(
            before,
            goal,
            self._gripper_target,
            dt=self.config.control_dt,
            linear_speed_m_s=min(
                float(linear_speed_m_s), self.config.max_linear_speed_m_s
            ),
            angular_speed_rad_s=min(
                float(angular_speed_rad_s), self.config.max_angular_speed_rad_s
            ),
            terminal_speed_m_s=self.config.close_approach_linear_speed_m_s,
            terminal_distance_m=self.config.close_approach_distance_m,
        )
        executed = 0
        outcome = "completed"
        abort_reason = ""
        peak_f = 0.0
        peak_t = 0.0
        f_lim = (
            float(contact_force_limit_n) if contact_force_limit_n is not None else 12.0
        )
        t_lim = (
            float(contact_torque_limit_nm)
            if contact_torque_limit_nm is not None
            else 1.5
        )

        for chunk in chunk_rows(rows, max_chunk=self.config.max_chunk_steps):
            if self.session.state.episode_over:
                outcome, abort_reason = "limited", "episode_over"
                break
            self.session.step_actions(
                chunk,
                action_space="eef_pose_absolute",
                gripper_mode=self.config.gripper_mode,
            )
            executed += len(chunk)
            cur_pose = _extract_single_arm_pose(self.session.raw_obs)
            wrench = decode_wrench_window(
                self.session.raw_obs,
                key="wrist_wrench_samples",
                frame_name="cubesat_bus",
                sensor_rotation_in_frame=cur_pose.rotation,
            )
            if wrench is not None:
                peak_f = max(peak_f, wrench.peak_force_n)
                peak_t = max(peak_t, wrench.peak_torque_nm)
                if stop_on_contact and (
                    wrench.peak_force_n >= f_lim or wrench.peak_torque_nm >= t_lim
                ):
                    outcome = "contact_stopped"
                    abort_reason = (
                        "contact_force_limit"
                        if wrench.peak_force_n >= f_lim
                        else "contact_torque_limit"
                    )
                    break

        after = _extract_single_arm_pose(self.session.raw_obs)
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
            outcome=outcome,
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(dp)),
            along_axis_m=along,
            lateral_m=lateral,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=max(0.0, self.session.sim_time_s - t0),
            executed_steps=executed,
            abort_reason=abort_reason,
            peak_force_n=peak_f if peak_f > 0.0 else None,
            peak_torque_nm=peak_t if peak_t > 0.0 else None,
        )

    def step_joint_targets(
        self,
        joint_rows: Sequence[Sequence[float]],
        *,
        gripper_opening_norm: Optional[float] = None,
    ) -> HardwareSnapshot:
        g = (
            self._gripper_target
            if gripper_opening_norm is None
            else float(np.clip(gripper_opening_norm, 0.0, 1.0))
        )
        self._gripper_target = g
        rows_7d = [[*(float(v) for v in q[:6]), g] for q in joint_rows]
        if rows_7d:
            self.session.step_actions(
                rows_7d,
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
        self._gripper_cmd = st
        if st == "close":
            target_g = 0.0
        elif width_mm is not None and self.config.gripper_open_span_m > 1e-6:
            target_g = float(
                np.clip(
                    (float(width_mm) / 1000.0) / self.config.gripper_open_span_m,
                    0.0,
                    1.0,
                )
            )
        else:
            target_g = 1.0
        pose = _extract_single_arm_pose(self.session.raw_obs)
        rows = interpolate_gripper(
            pose,
            self._gripper_target,
            target_g,
            dt=self.config.control_dt,
            gripper_rate_per_s=self.config.gripper_close_rate_per_s,
            settle_steps=self.config.gripper_settle_steps,
        )
        self._gripper_target = target_g
        for chunk in chunk_rows(rows, max_chunk=self.config.gripper_chunk_steps):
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
        pose = _extract_single_arm_pose(self.session.raw_obs)
        row = pose_to_eef7(pose, self._gripper_target)
        for chunk in chunk_rows(
            [row for _ in range(steps)], max_chunk=self.config.max_chunk_steps
        ):
            if self.session.state.episode_over:
                break
            self.session.step_actions(
                chunk,
                action_space="eef_pose_absolute",
                gripper_mode=self.config.gripper_mode,
            )
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        if self._home_pose is None:
            raise SpaceSimError("Home pose not initialized; call connect() first")
        return self.move_cartesian(
            self._home_pose,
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
        pose = _extract_single_arm_pose(self.session.raw_obs)
        self.session.step_actions(
            [pose_to_eef7(pose, self._gripper_target)],
            action_space="eef_pose_absolute",
            gripper_mode=self.config.gripper_mode,
        )

    def close(self) -> None:
        self.session.close(stop_scene=self.config.stop_scene_on_close)

    def collect_evaluation(self) -> EvaluationReport:
        return self.session.collect_evaluation()
