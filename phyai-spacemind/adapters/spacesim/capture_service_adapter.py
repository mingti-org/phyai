"""Honest 15D heterogeneous dual-arm capture-service adapter (L5, fixes P0-1..P0-5)."""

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
from src.kinematics.trajectory import chunk_rows, interpolate_gripper, interpolate_poses
from src.kinematics.transforms import quat_wxyz_to_matrix, rotation_magnitude

from .capture_hold import CaptureArmActuator, CaptureHoldRegulator
from .client import SpaceSimClient, SpaceSimError
from .config import SpaceSimConfig
from .panel_frame import TargetPanelFrame, measure_clamp_axis_roll_error_rad
from .session import (
    SpaceSimSessionCore,
    decode_camera_frame,
    decode_capture_jaws,
    decode_wrench_window,
    extract_wrist_to_tcp_offset_m,
)
from .worksurface_transit import (
    OVERHEAD_READY_POS_W,
    OVERHEAD_READY_ROT_W,
    SERVICE_READY_ROT_BUS,
    build_quintic_joint_rows,
    build_worksurface_transit_rows,
    plan_clamp_roll_trim_trajectory,
    preserve_worksurface_yaw_rotation,
    solve_service_overhead_ready_q,
    solve_target_overhead_ready_q,
)


def _pose_from_entry(entry: Mapping[str, Any]) -> Pose:
    pos = entry.get("position_m") or (0.0, 0.0, 0.0)
    quat = entry.get("orientation_wxyz") or (1.0, 0.0, 0.0, 0.0)
    return Pose.of(pos, quat_wxyz_to_matrix(quat))


class SpaceSimCaptureServiceAdapter:
    """Explicit dual-arm 15D ``RobotAdapter`` + ``CaptureCapablePort`` (zero proxy masquerading)."""

    def __init__(
        self,
        config: Optional[SpaceSimConfig] = None,
        *,
        client: Optional[SpaceSimClient] = None,
        env_profile: Optional[EnvProfile] = None,
    ) -> None:
        self.config = config or SpaceSimConfig.for_capture_service()
        self.env_profile = env_profile
        owns = client is None
        if client is None:
            user, pwd = self.config.resolve_credentials()
            client = SpaceSimClient(
                self.config.base_url, user, pwd, timeout_s=self.config.request_timeout_s
            )
        self.session = SpaceSimSessionCore(
            client, owns_client=owns, ignored_cameras=("capture_global",)
        )
        self.hold_regulator = CaptureHoldRegulator()
        self.task_instruction: str = self.config.instruction
        self.task_suite_name: str = "spacesim_capture_service"
        self._active_arm: str = "capture"
        self._frame_name: str = "cubesat_bus"
        self._frame_epoch: int = 0
        self._panel_frame: Optional[TargetPanelFrame] = None
        self._cap_decl_bus: Optional[Dict[str, Any]] = None
        self._op_decl_bus: Optional[Dict[str, Any]] = None
        self._cap_chain_bus: Optional[SerialChain] = None
        self._op_chain_active: Optional[SerialChain] = None
        self._op_shoulder_w: Tuple[float, float, float] = (
            self.config.single_arm_shoulder_xyz
        )
        self._op_gripper_target: float = 1.0
        self._op_gripper_cmd: Optional[str] = "open"
        self._home_op_pose_w: Optional[Pose] = None

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self.session.bind_recorder(recorder)

    def connect(self) -> None:
        self.session.client.login()
        if self.config.start_scene:
            cfg = self.config
            self.session.client.start_capture_service_scene(
                policy_evaluation_task=cfg.policy_evaluation_task
                or "capture_then_locking_rod_cycle",
                template_id=cfg.template_id or "panel400-dual-service",
                capture_initial_state=cfg.capture_initial_state,
                capture_source_colors=bool(cfg.capture_source_colors),
                target_spacecraft=cfg.target_spacecraft or None,
                layout_pool_path=cfg.layout_pool_path or None,
                target_layout_id=cfg.target_layout_id or cfg.layout_id or None,
                service_layout_id=cfg.service_layout_id or None,
                gripper_variant=cfg.gripper_variant,
                capture_rate_hz=cfg.control_hz,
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
        self._active_arm = "capture"
        self._frame_name = "cubesat_bus"
        self._frame_epoch = 0
        self._panel_frame = None
        self.hold_regulator.clear()
        chains = (obs.get("kinematics") or {}).get("chains") or {}
        if "capture" in chains:
            self._cap_decl_bus = dict(chains["capture"])
            self._cap_chain_bus = SerialChain.from_declaration(self._cap_decl_bus)
        if "operating" in chains:
            self._op_decl_bus = dict(chains["operating"])
            self._op_chain_active = SerialChain.from_declaration(self._op_decl_bus)
        state = obs.get("state") or []
        self._op_gripper_target = float(state[14]) if len(state) > 14 else 1.0
        self._op_gripper_cmd = "open" if self._op_gripper_target >= 0.5 else "close"

    def set_active_arm(self, arm_id: str) -> None:
        if arm_id not in ("capture", "operating"):
            raise ValueError(
                f"Capture-service adapter supports 'capture' or 'operating', got {arm_id!r}"
            )
        if arm_id == "operating" and self._panel_frame is None:
            raise SpaceSimError(
                "Cannot activate operating arm before capture handoff and panel calibration complete"
            )
        self._active_arm = arm_id

    def capabilities(self) -> Capabilities:
        cap_arm = ArmSpec(
            arm_id="capture",
            dof=6,
            actuator_kind="four_jaw_capture",
            wrist_camera="capture_wrist",
            reach_m=1.25,
            reach_origin_m=(0.0, 0.0, 0.0),
            reach_shape="sphere_3d",
        )
        op_arm = ArmSpec(
            arm_id="operating",
            dof=6,
            actuator_kind="parallel_jaw",
            wrist_camera="wrist",
            reach_m=self.config.reach_m,
            reach_origin_m=self._op_shoulder_w,
            reach_shape="sphere_3d",
            gripper_open_span_m=self.config.gripper_open_span_m,
            gripper_empty_band_m=self.config.gripper_empty_band_m,
            gripper_empty_band_fraction=self.config.gripper_empty_band_fraction,
            gripper_wide_open_fraction=self.config.gripper_wide_open_fraction,
        )
        legend = (
            self.env_profile.camera_legend
            if self.env_profile
            else self.config.camera_legend
        )
        on_worksurface = self._frame_name in ("target_panel", "service_panel")
        frame_source = (
            "cubesat_bus_deck"
            if self._frame_name == "service_panel"
            else (None if self._panel_frame is None else self._panel_frame.source)
        )
        return Capabilities(
            backend_name="spacesim_capture_service",
            frame_name=self._frame_name,
            frame_epoch=self._frame_epoch,
            arms=(cap_arm, op_arm),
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
            has_table=on_worksurface,
            has_depth=True,
            has_wrist_wrench=True,
            supports_joint_servo=self._op_chain_active is not None,
            supports_contact_stop=True,
            contact_stop_trusted=True,
            supports_home=self._home_op_pose_w is not None,
            gravity=False,
            table_z_m=0.0 if on_worksurface else None,
            floor_above_table_m=self.config.floor_above_table_m
            if on_worksurface
            else None,
            ceiling_above_table_m=(
                self.config.ceiling_above_table_m
                if self._frame_name == "target_panel"
                else (0.55 if self._frame_name == "service_panel" else None)
            ),
            camera_legend=legend,
            panel_frame_source=frame_source,
            available_worksurfaces=self.available_worksurfaces(),
        )

    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]:
        target = arm_id or self._active_arm
        if target == "capture":
            return self._cap_chain_bus
        return self._op_chain_active

    def _arm_poses_in_active_frame(self, obs: Mapping[str, Any]) -> Dict[str, Pose]:
        arms = obs.get("arms_pose") if isinstance(obs.get("arms_pose"), Mapping) else {}
        cap_bus = (
            _pose_from_entry(arms["capture"])
            if isinstance(arms.get("capture"), Mapping)
            else Pose.identity()
        )
        op_bus = (
            _pose_from_entry(arms["operating"])
            if isinstance(arms.get("operating"), Mapping)
            else Pose.identity()
        )
        if self._panel_frame is not None and self._frame_name == "target_panel":
            return {
                "capture": self._panel_frame.transform_pose(cap_bus),
                "operating": self._panel_frame.transform_pose(op_bus),
            }
        return {"capture": cap_bus, "operating": op_bus}

    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot:
        obs = self.session.raw_obs
        state = obs.get("state") or []
        arm_poses = self._arm_poses_in_active_frame(obs)
        arm_joints = {
            "capture": tuple(float(v) for v in state[:6]) if len(state) >= 6 else (),
            "operating": tuple(float(v) for v in state[8:14])
            if len(state) >= 14
            else (),
        }
        jaws = decode_capture_jaws(obs)
        op_g = float(state[14]) if len(state) > 14 else self._op_gripper_target
        grippers = {
            "capture": GripperReading(
                raw=float(state[7]) if len(state) > 7 else None,
                commanded="close" if (jaws and jaws.all_in_contact) else "open",
            ),
            "operating": GripperReading(
                opening_m=op_g * float(self.config.gripper_open_span_m),
                raw=op_g,
                raw_open=1.0,
                raw_closed=0.0,
                open_span_m=self.config.gripper_open_span_m,
                commanded=self._op_gripper_cmd,
                moving=False,
            ),
        }
        cam_frames = self._decode_cameras_for_phase(obs, cameras)
        wrench = self._decode_active_wrench(obs)
        handoff_goal = (
            dict(obs["handoff_goal"])
            if isinstance(obs.get("handoff_goal"), Mapping)
            else None
        )
        return HardwareSnapshot(
            sim_time_s=self.session.sim_time_s,
            frame_name=self._frame_name,
            frame_epoch=self._frame_epoch,
            active_arm=self._active_arm,
            arm_poses=arm_poses,
            arm_joints=arm_joints,
            grippers=grippers,
            cameras=cam_frames,
            wrist_wrench=wrench,
            capture_jaws=jaws,
            handoff_goal=handoff_goal,
        )

    def _decode_cameras_for_phase(
        self, obs: Mapping[str, Any], cameras: Optional[Sequence[str]]
    ) -> Dict[str, CameraFrame]:
        raw_images = obs.get("images") if isinstance(obs.get("images"), Mapping) else {}
        ts_ns = int(obs.get("sim_time_ns") or 0)
        # Fixed onboard 3-camera rig (physical service spacecraft cameras only; no external third-person god-view)
        scene_key = "base" if "base" in raw_images else "capture_global"
        if self._active_arm == "capture":
            mapping = {
                "scene": scene_key,
                "capture_wrist": "capture_wrist",
                "operating_wrist": "operating_wrist",
            }
        else:
            mapping = {
                "scene": scene_key,
                "wrist": "operating_wrist",
                "capture_wrist": "capture_wrist",
            }
        wanted = set(cameras) if cameras else set(mapping.keys())
        out: Dict[str, CameraFrame] = {}
        for canonical, sim_key in mapping.items():
            if canonical not in wanted:
                continue
            entry = raw_images.get(sim_key) or raw_images.get(canonical)
            if not isinstance(entry, Mapping):
                continue
            c2b = entry.get("cam2base")
            if (
                c2b is not None
                and self._panel_frame is not None
                and self._frame_name == "target_panel"
            ):
                c2b = self._panel_frame.transform_cam2base(c2b)
            out[canonical] = decode_camera_frame(
                canonical, entry, timestamp_ns=ts_ns, cam2base_override=c2b
            )
        return out

    def _decode_active_wrench(self, obs: Mapping[str, Any]) -> Optional[WrenchWindow]:
        state = obs.get("state") or []
        if self._active_arm == "capture":
            rot_bus: Optional[np.ndarray] = None
            if self._cap_chain_bus is not None and len(state) >= 6:
                _, rot_bus = self._cap_chain_bus.forward(
                    np.asarray(state[:6], dtype=float)
                )
            return decode_wrench_window(
                obs,
                key="capture_wrist_wrench_samples",
                frame_name="cubesat_bus",
                sensor_rotation_in_frame=rot_bus,
            )
        op_rot_bus: Optional[np.ndarray] = None
        if self._op_decl_bus is not None and len(state) >= 14:
            _, op_rot_bus = SerialChain.from_declaration(self._op_decl_bus).forward(
                np.asarray(state[8:14], dtype=float)
            )
        raw_w = decode_wrench_window(
            obs,
            key="wrist_wrench_samples",
            frame_name="cubesat_bus",
            sensor_rotation_in_frame=op_rot_bus,
            sensor_to_tcp_m=extract_wrist_to_tcp_offset_m(self._op_decl_bus),
        )
        if (
            raw_w is not None
            and self._panel_frame is not None
            and self._frame_name == "target_panel"
        ):
            return self._panel_frame.transform_wrench(raw_w)
        return raw_w

    # ------------------------------------------------------------------ CaptureCapablePort

    def step_capture_arm_8d(
        self,
        capture_action_rows_8d: Sequence[Sequence[float]],
        *,
        operating_prepark_rows_7d: Optional[Sequence[Sequence[float]]] = None,
    ) -> HardwareSnapshot:
        """Step capture arm with 8D joint+jaw commands while holding or pre-parking operating arm."""
        state = self.session.raw_obs.get("state") or [0.0] * 15
        op_hold = [
            *(float(v) for v in state[8:14]),
            float(state[14]) if len(state) > 14 else 1.0,
        ]
        rows_15d: List[List[float]] = []
        for idx, cap8 in enumerate(capture_action_rows_8d):
            if len(cap8) != 8:
                raise ValueError(f"Expected 8D capture action, got {len(cap8)}")
            op7 = (
                [float(v) for v in operating_prepark_rows_7d[idx]]
                if operating_prepark_rows_7d is not None
                and idx < len(operating_prepark_rows_7d)
                else op_hold
            )
            rows_15d.append([*(float(v) for v in cap8), *op7])
        if rows_15d and not self.session.state.episode_over:
            self.session.step_actions(
                rows_15d,
                action_space="joint_position",
                gripper_mode=self.config.gripper_mode,
            )
        return self.observe_hardware(cameras=("capture_wrist",))

    def complete_handoff_and_calibrate_panel(
        self,
    ) -> Tuple[HardwareSnapshot, Mapping[str, float | int | bool | str]]:
        """Fix P0-4: latch capture hold → park operating arm overhead using W0 → fit 3-DoF panel plane → switch frame."""
        obs = self.session.raw_obs
        state = obs.get("state") or []
        applied = obs.get("applied_action") or state
        q_cap, ax_m, _ = CaptureArmActuator.decode_state(
            applied if len(applied) >= 8 else state
        )
        self.hold_regulator.latch(q_cap, ax_m, -0.012)

        hg = obs.get("handoff_goal")
        if not isinstance(hg, Mapping):
            raise SpaceSimError(
                "Cannot calibrate target_panel: observation missing public handoff_goal"
            )
        if self._op_decl_bus is None:
            raise SpaceSimError(
                "Cannot calibrate target_panel: missing operating serial_chain_fk_v1"
            )

        # Step 1: Build coarse nominal W0 strictly from public handoff_goal (zero target truth)
        w0 = TargetPanelFrame.from_nominal_handoff_goal(hg)
        op_chain_w0 = SerialChain.from_declaration(
            w0.transform_serial_chain(self._op_decl_bus)
        )
        q_op_start = np.asarray(state[8:14], dtype=float)
        grip_start = float(state[14]) if len(state) > 14 else 1.0
        q_ready = solve_target_overhead_ready_q(op_chain_w0, q_op_start)
        park_rows_7d = build_quintic_joint_rows(
            q_op_start,
            grip_start,
            q_ready,
            1.0,
            dt=self.config.control_dt,
            settle_steps=25,
        )
        for sub in chunk_rows(park_rows_7d, max_chunk=10):
            if self.session.state.episode_over:
                break
            self._step_operating_joint_rows(sub)

        # Step 3: Run 3-DoF RGB-D plane fit and close the loop on any 1-DoF torsional roll slip
        w_calibrated, roll_trim_deg = self._calibrate_and_trim_panel_roll(w0)
        self._panel_frame = w_calibrated
        self._op_chain_active = SerialChain.from_declaration(
            w_calibrated.transform_serial_chain(self._op_decl_bus)
        )
        self._op_shoulder_w = w_calibrated.shoulder_in_w(self._op_decl_bus)
        self._active_arm, self._frame_name = "operating", "target_panel"
        self._frame_epoch += 1
        self._op_gripper_target, self._op_gripper_cmd = 1.0, "open"
        snap = self.observe_hardware()
        self._home_op_pose_w = snap.arm_poses["operating"]
        return snap, {
            "panel_frame_source": w_calibrated.source,
            "panel_inliers": w_calibrated.inlier_count,
            "panel_height_correction_mm": w_calibrated.height_correction_mm,
            "panel_tilt_correction_deg": w_calibrated.tilt_correction_deg,
            "handoff_roll_trim_deg": round(roll_trim_deg, 3),
            "frame_epoch": self._frame_epoch,
        }

    def _calibrate_panel_from_current_obs(
        self, w0: TargetPanelFrame
    ) -> TargetPanelFrame:
        obs = self.session.raw_obs
        op_wrist_raw = (obs.get("images") or {}).get("operating_wrist")
        op_wrist_frame = (
            decode_camera_frame(
                "operating_wrist",
                op_wrist_raw,
                timestamp_ns=int(obs.get("sim_time_ns") or 0),
            )
            if isinstance(op_wrist_raw, Mapping)
            else None
        )
        return w0.calibrate_from_wrist_rgbd(op_wrist_frame)

    def _calibrate_and_trim_panel_roll(
        self, w0: TargetPanelFrame
    ) -> Tuple[TargetPanelFrame, float]:
        w_cal = self._calibrate_panel_from_current_obs(w0)
        if self._cap_chain_bus is None or self.session.state.episode_over:
            return w_cal, 0.0
        if w_cal.source != "wrist_rgbd_3dof_plane" or w_cal.inlier_count < 1500:
            return w_cal, 0.0
        state = self.session.raw_obs.get("state") or []
        if len(state) < 15:
            return w_cal, 0.0
        q_cap = np.asarray(state[:6], dtype=float)
        _, r_grip = self._cap_chain_bus.forward(q_cap)
        theta_err = measure_clamp_axis_roll_error_rad(w0, w_cal, r_grip[:, 2])
        if theta_err is None:
            return w_cal, 0.0
        planned = plan_clamp_roll_trim_trajectory(
            self._cap_chain_bus, q_cap, theta_err, dt=self.config.control_dt
        )
        if planned is None:
            return w_cal, 0.0
        q_trim, q_seq, trim_deg = planned
        op_hold = [
            *(float(np.clip(float(v), -3.140, 3.140)) for v in state[8:14]),
            float(state[14]),
        ]
        for sub_q in chunk_rows(q_seq, max_chunk=10):
            if self.session.state.episode_over:
                break
            jaws = decode_capture_jaws(self.session.raw_obs)
            cur_state = self.session.raw_obs.get("state") or state
            chunk_15d: List[List[float]] = []
            for qi in sub_q:
                self.hold_regulator.latch(qi, self.hold_regulator.cmd_axial_m, -0.012)
                chunk_15d.append(
                    [*self.hold_regulator.next_hold_8d(jaws, cur_state), *op_hold]
                )
            self.session.step_actions(
                chunk_15d,
                action_space="joint_position",
                gripper_mode=self.config.gripper_mode,
            )
        self.hold_regulator.latch(q_trim, self.hold_regulator.cmd_axial_m, -0.012)
        return self._calibrate_panel_from_current_obs(w0), trim_deg

    # ------------------------------------------------------------------ WorksurfacePort

    def available_worksurfaces(self) -> Tuple[str, ...]:
        if self._panel_frame is None:
            return ()
        return ("target_panel", "service_panel")

    def switch_worksurface(
        self,
        worksurface: str,
    ) -> Tuple[HardwareSnapshot, Mapping[str, float | int | bool | str]]:
        """Smoothly transit operating arm between calibrated target_panel and service_panel, bumping frame_epoch."""
        dest = str(worksurface).strip().lower()
        if dest not in ("target_panel", "service_panel"):
            raise ValueError(
                f"Unsupported worksurface {worksurface!r}; expected 'target_panel' or 'service_panel'"
            )
        if (
            self._active_arm != "operating"
            or self._panel_frame is None
            or self._op_decl_bus is None
            or self._op_chain_active is None
        ):
            raise SpaceSimError(
                "Switching worksurface requires active_arm=='operating' after capture handoff"
            )

        state = self.session.raw_obs.get("state") or [0.0] * 15
        q_start = np.asarray(state[8:14], dtype=float)
        _, r_start_from = self._op_chain_active.forward(q_start)
        op_chain_bus = SerialChain.from_declaration(self._op_decl_bus)
        op_chain_target = SerialChain.from_declaration(
            self._panel_frame.transform_serial_chain(self._op_decl_bus)
        )
        if dest == "service_panel":
            des_rot = preserve_worksurface_yaw_rotation(
                r_start_from, SERVICE_READY_ROT_BUS
            )
            q_goal = solve_service_overhead_ready_q(
                op_chain_bus, q_start, target_rot=des_rot
            )
        else:
            des_rot = preserve_worksurface_yaw_rotation(
                r_start_from, OVERHEAD_READY_ROT_W
            )
            q_goal = solve_target_overhead_ready_q(
                op_chain_target, q_start, target_rot=des_rot
            )

        transit_rows = build_worksurface_transit_rows(
            self._op_chain_active,
            q_start,
            self._op_gripper_target,
            q_goal,
            dt=self.config.control_dt,
        )
        executed = 0
        aborted = False
        abort_reason = ""
        peak_f = 0.0
        peak_t = 0.0
        for sub in chunk_rows(transit_rows, max_chunk=10):
            if self.session.state.episode_over:
                aborted, abort_reason = True, "episode_over"
                break
            self._step_operating_joint_rows(sub)
            executed += len(sub)
            wrench = self._decode_active_wrench(self.session.raw_obs)
            if wrench is not None:
                peak_f = max(peak_f, wrench.peak_force_n)
                peak_t = max(peak_t, wrench.peak_torque_nm)
                if wrench.peak_force_n >= 45.0 or wrench.peak_torque_nm >= 5.0:
                    aborted = True
                    abort_reason = (
                        "emergency_collision_force_limit"
                        if wrench.peak_force_n >= 45.0
                        else "emergency_collision_torque_limit"
                    )
                    break

        if not aborted:
            self._frame_name = dest
            if dest == "service_panel":
                self._op_chain_active = op_chain_bus
                self._op_shoulder_w = self.config.single_arm_shoulder_xyz
            else:
                self._op_chain_active = op_chain_target
                self._op_shoulder_w = self._panel_frame.shoulder_in_w(self._op_decl_bus)
            self._frame_epoch += 1

        snap = self.observe_hardware()
        if not aborted:
            self._home_op_pose_w = snap.arm_poses["operating"]
        diag: Dict[str, float | int | bool | str] = {
            "worksurface": self._frame_name,
            "requested_worksurface": dest,
            "frame_epoch": self._frame_epoch,
            "executed_steps": executed,
            "aborted": aborted,
            "abort_reason": abort_reason,
            "peak_force_n": round(peak_f, 2),
            "peak_torque_nm": round(peak_t, 3),
        }
        return snap, diag

    # ------------------------------------------------------------------ Operating-arm LowLevelControlPort

    def _step_operating_joint_rows(self, op_rows_7d: Sequence[Sequence[float]]) -> None:
        if not op_rows_7d or self.session.state.episode_over:
            return
        state = self.session.raw_obs.get("state") or [0.0] * 15
        jaws = decode_capture_jaws(self.session.raw_obs)
        chunk_15d = self.hold_regulator.compose_15d_chunk(op_rows_7d, jaws, state)
        self.session.step_actions(
            chunk_15d,
            action_space="joint_position",
            gripper_mode=self.config.gripper_mode,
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
        if self._active_arm != "operating" or self._op_chain_active is None:
            raise SpaceSimError(
                "Operating Cartesian move requires completed capture handoff and target_panel calibration"
            )
        t0 = self.session.sim_time_s
        before = self._arm_poses_in_active_frame(self.session.raw_obs)["operating"]
        poses = interpolate_poses(
            before,
            goal,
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
        q_cur = np.asarray(
            (self.session.raw_obs.get("state") or [0.0] * 15)[8:14], dtype=float
        )
        op_rows: List[List[float]] = []
        max_ik_pos_err = 0.0
        ik_truncated = False
        for target_pose in poses:
            q_next, pos_err, rot_err = self._op_chain_active.solve_pose_ik(
                q_cur, target_pose.position_m, target_pose.rotation, max_iters=25
            )
            dq_max = float(np.max(np.abs(q_next - q_cur)))
            if float(pos_err) > 0.008 or float(rot_err) > 0.08 or dq_max > 0.30:
                ik_truncated = True
                break
            max_ik_pos_err = max(max_ik_pos_err, float(pos_err))
            q_cur = q_next
            op_rows.append([*(float(v) for v in q_cur), self._op_gripper_target])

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
        # Universal collision protection on unguarded moves using live 200 Hz wrist F/T sensor
        emerg_f_lim = max(45.0, f_lim)
        emerg_t_lim = max(5.0, t_lim)

        chunk_cap = 3 if stop_on_contact else self.config.max_chunk_steps
        for chunk in chunk_rows(op_rows, max_chunk=chunk_cap):
            if self.session.state.episode_over:
                outcome, abort_reason = "limited", "episode_over"
                break
            self._step_operating_joint_rows(chunk)
            executed += len(chunk)
            wrench = self._decode_active_wrench(self.session.raw_obs)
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
                if not stop_on_contact and (
                    wrench.peak_force_n >= emerg_f_lim
                    or wrench.peak_torque_nm >= emerg_t_lim
                ):
                    outcome = "contact_stopped"
                    abort_reason = (
                        "emergency_collision_force_limit"
                        if wrench.peak_force_n >= emerg_f_lim
                        else "emergency_collision_torque_limit"
                    )
                    break

        after = self._arm_poses_in_active_frame(self.session.raw_obs)["operating"]
        dp = after.position_m - before.position_m
        req = goal.position_m - before.position_m
        req_norm = float(np.linalg.norm(req))
        if req_norm > 1e-6:
            ax = req / req_norm
            along = float(dp @ ax)
            lateral = float(np.linalg.norm(dp - along * ax))
        else:
            along, lateral = float(np.linalg.norm(dp)), 0.0
        if outcome == "completed" and (
            ik_truncated
            or (req_norm >= 0.02 and (along < 0.5 * req_norm or max_ik_pos_err > 0.025))
        ):
            outcome = "limited"
            abort_reason = "workspace_or_ik_limit"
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
            self._op_gripper_target
            if gripper_opening_norm is None
            else float(np.clip(gripper_opening_norm, 0.0, 1.0))
        )
        self._op_gripper_target = g
        op_rows = [[*(float(v) for v in q[:6]), g] for q in joint_rows]
        self._step_operating_joint_rows(op_rows)
        return self.observe_hardware()

    def actuate_gripper(
        self, state: str, *, width_mm: Optional[float] = None
    ) -> HardwareSnapshot:
        if self._active_arm != "operating":
            raise SpaceSimError(
                "Parallel-jaw gripper actuation requires active_arm == 'operating'"
            )
        st = str(state).strip().lower()
        if st not in ("open", "close"):
            raise ValueError(f"gripper state must be 'open' or 'close', got {state!r}")
        self._op_gripper_cmd = st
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
        q_cur = [
            float(np.clip(float(v), -3.140, 3.140))
            for v in (self.session.raw_obs.get("state") or [0.0] * 15)[8:14]
        ]
        rows_eef = interpolate_gripper(
            Pose.identity(),
            self._op_gripper_target,
            target_g,
            dt=self.config.control_dt,
            gripper_rate_per_s=self.config.gripper_close_rate_per_s,
            settle_steps=self.config.gripper_settle_steps,
        )
        op_rows = [[*q_cur, row[6]] for row in rows_eef]
        self._op_gripper_target = target_g
        for chunk in chunk_rows(op_rows, max_chunk=self.config.gripper_chunk_steps):
            if self.session.state.episode_over:
                break
            self._step_operating_joint_rows(chunk)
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
        state = self.session.raw_obs.get("state") or [0.0] * 15
        if self._active_arm == "operating":
            op_hold = [
                *(float(np.clip(float(v), -3.140, 3.140)) for v in state[8:14]),
                self._op_gripper_target,
            ]
            for chunk in chunk_rows(
                [op_hold for _ in range(steps)], max_chunk=self.config.max_chunk_steps
            ):
                if self.session.state.episode_over:
                    break
                self._step_operating_joint_rows(chunk)
        else:
            cap_hold = [float(v) for v in state[:8]]
            for chunk in chunk_rows(
                [cap_hold for _ in range(steps)], max_chunk=self.config.max_chunk_steps
            ):
                if self.session.state.episode_over:
                    break
                self.step_capture_arm_8d(chunk)
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        if self._home_op_pose_w is None:
            raise SpaceSimError("Operating home pose not available before handoff")
        return self.move_cartesian(
            self._home_op_pose_w,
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
