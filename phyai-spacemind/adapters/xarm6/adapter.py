"""Real xArm6 adapter implementing the canonical L0 RobotAdapter contract (L5)."""

from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from src.contracts.pose import CameraFrame, Pose, SerialChainProtocol
from src.contracts.recording import RecorderSink
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    EvaluationReport,
    GripperReading,
    HardwareSnapshot,
)
from src.kinematics.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    rotation_magnitude,
)

from .bridge_client import BridgeClient, BridgeError, fault_of
from .conventions import (
    _wrap,
    flange_pose_from_bridge,
    flange_pose_to_bridge,
    flange_to_tool,
    matrix_to_rpy,
    tool_to_flange,
)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
ROBOT_YAML = os.path.join(CONFIG_DIR, "robot.yaml")
DEFAULT_RIG = "x-arm6"
SLOWDOWN_FACTOR = 2.5
SLOWDOWN_TRIES = 4
MAX_DURATION_S = 120.0
HOME_MARGIN_S = 90.0
FAULT_WORDS = re.compile(r"collision|\bC\d+\b|error[ _]?code", re.IGNORECASE)


def _laid_over(base: Dict[str, Any], top: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in top.items():
        out[key] = (
            _laid_over(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else value
        )
    return out


def load_config(path: str = ROBOT_YAML, rig: Optional[str] = None) -> Dict[str, Any]:
    chosen = rig or os.environ.get("STORM_RIG") or DEFAULT_RIG
    profile = (
        chosen
        if chosen.endswith(".yaml")
        else os.path.join(CONFIG_DIR, "rigs", f"{chosen}.yaml")
    )
    if not os.path.exists(profile):
        raise FileNotFoundError(
            f"no rig profile {profile} -- copy adapters/xarm6/config/rigs/TEMPLATE.yaml"
        )
    with open(path, encoding="utf-8") as base, open(profile, encoding="utf-8") as top:
        return _laid_over(yaml.safe_load(base), yaml.safe_load(top))


class XArm6Adapter:
    """Real xArm6 ``RobotAdapter`` talking to the HTTP bridge on the robot PC."""

    def __init__(
        self,
        client: Optional[BridgeClient] = None,
        config_path: str = ROBOT_YAML,
        url: Optional[str] = None,
        token: str = "",
        rig: Optional[str] = None,
    ) -> None:
        self.config = load_config(config_path, rig)
        bridge = self.config.get("bridge") or {}
        self.client = client or BridgeClient(
            url or bridge.get("url", "http://127.0.0.1:18765"),
            token or os.environ.get(bridge.get("token_env", "XARM_BRIDGE_TOKEN"), ""),
            heartbeat_period_s=float(bridge.get("heartbeat_period_s", 0.3)),
        )
        limits = self.config["limits"]
        robot = self.config["robot"]
        defaults = self.config["defaults"]
        workspace = self.config.get("workspace") or {}
        self.offset_m = float(robot.get("grip_site_offset_m", 0.0))
        self.expected_tcp_offset = robot.get("expected_bridge_tcp_offset_mm")
        self.offset_tolerance_mm = float(robot.get("tcp_offset_tolerance_mm", 1.0))
        self.max_translation_m = float(limits["max_translation_mm"]) / 1000.0
        self.max_rotation_rad = float(limits["max_rotation_rad"])
        self.min_duration_s = float(limits["min_duration_s"])
        self.max_duration_s = float(limits["max_duration_s"])
        self.max_chunks = int(limits.get("max_chunks", 12))
        self.contact = dict(defaults.get("contact") or {})
        self.contact_trusted = bool(self.contact.pop("trusted", False))
        self.margin_s = float(defaults.get("completion_margin_s", 1.5))
        table_z_mm = workspace.get("table_z_mm")
        self.table_z_m = None if table_z_mm is None else float(table_z_mm) / 1000.0
        floor_mm = workspace.get("floor_above_table_mm")
        self.floor_above_table_m = (
            None
            if floor_mm is None or self.table_z_m is None
            else float(floor_mm) / 1000.0
        )
        self._gripper_config: Dict[str, Any] = {}
        self._ready_confirmed = False
        self._latched_fault = ""
        self._recorder: Optional[RecorderSink] = None
        self._driven_steps = 0
        self._t0 = time.monotonic()
        self.task_instruction: str = ""
        self.task_suite_name: str = "xarm6"

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self._recorder = recorder

    def capabilities(self) -> Capabilities:
        limits = self.config["limits"]
        robot = self.config["robot"]
        defaults = self.config["defaults"]
        workspace = self.config.get("workspace") or {}
        reach_m = (
            (
                float(robot["rated_reach_mm"])
                - float(robot.get("reach_margin_mm") or 0.0)
            )
            / 1000.0
            if robot.get("rated_reach_mm")
            else None
        )
        arm = ArmSpec(
            arm_id="main",
            dof=6,
            actuator_kind="parallel_jaw",
            wrist_camera="wrist",
            reach_m=reach_m,
            reach_shape="cylinder_xy",
            gripper_open_span_m=float(
                robot.get("gripper", {}).get("full_open_gap_m") or 0.0
            )
            or None,
            gripper_pad_length_m=float(
                robot.get("gripper", {}).get("pad_length_m") or 0.0
            )
            or None,
        )
        return Capabilities(
            backend_name="xarm6",
            frame_name="base",
            frame_epoch=0,
            arms=(arm,),
            active_arm="main",
            control_hz=20.0,
            max_translation_m=self.max_translation_m,
            max_rotation_rad=self.max_rotation_rad,
            max_speed_m_s=float(limits["max_speed_mm_s"]) / 1000.0,
            max_rotation_speed_rad_s=math.radians(float(limits["max_rot_speed_deg_s"])),
            default_speed_m_s=float(defaults["speed_mm_s"]) / 1000.0,
            default_rotation_speed_rad_s=math.radians(
                float(defaults["rot_speed_deg_s"])
            ),
            control_point_offset_m=0.0,
            mission_budget_s=float(defaults.get("mission_budget_s") or 0.0) or None,
            has_table=True,
            has_depth=True,
            has_wrist_wrench=False,
            supports_joint_servo=False,
            supports_contact_stop=True,
            contact_stop_trusted=self.contact_trusted,
            supports_home=True,
            gravity=True,
            table_z_m=self.table_z_m,
            floor_above_table_m=self.floor_above_table_m,
            max_object_height_m=float(workspace.get("max_object_height_mm") or 0.0)
            / 1000.0
            or None,
        )

    def connect(self) -> None:
        health = self.client.check_health(
            self.expected_tcp_offset, self.offset_tolerance_mm
        )
        self._gripper_config = dict(health.get("gripper_config") or {})
        self._t0 = time.monotonic()

    def set_active_arm(self, arm_id: str) -> None:
        if arm_id not in ("main", ""):
            raise ValueError(f"xArm6 supports only 'main', got {arm_id!r}")

    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]:
        return None

    def camera_names(self) -> List[str]:
        try:
            cams = list(self.client.health().get("cameras") or [])
            if cams:
                return cams
        except BridgeError:
            pass
        cfg_cams = self.config.get("cameras") or {}
        return (
            list(cfg_cams.keys())
            if isinstance(cfg_cams, dict) and cfg_cams
            else ["scene", "wrist"]
        )

    def _tcp_pose(self) -> Pose:
        return flange_to_tool(
            flange_pose_from_bridge(self.client.state()["tcp_pose"]), self.offset_m
        )

    def _gripper_reading(self, state: Mapping[str, Any]) -> GripperReading:
        grip = state.get("gripper") or {}
        gap = grip.get("gap_m")
        empty = self.config["robot"].get("gripper", {}).get("empty_close_raw")
        return GripperReading(
            opening_m=float(gap) if isinstance(gap, (int, float)) else None,
            raw=grip.get("raw"),
            raw_open=self._gripper_config.get("open_raw"),
            raw_closed=empty
            if empty is not None
            else self._gripper_config.get("close_raw"),
            open_span_m=float(
                self.config["robot"].get("gripper", {}).get("full_open_gap_m") or 0.0
            )
            or None,
            commanded=grip.get("command"),
            moving=bool(grip.get("moving")),
        )

    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot:
        state = self.client.state()
        pose = flange_to_tool(flange_pose_from_bridge(state["tcp_pose"]), self.offset_m)
        grip = self._gripper_reading(state)
        bridge = self.config.get("bridge") or {}
        wanted = list(cameras) if cameras else self.camera_names()
        payload = self.client.frames(
            cameras=",".join(wanted), size=int(bridge.get("frames_size", 256))
        )
        cam_frames: Dict[str, CameraFrame] = {}
        for name, raw in ((payload or {}).get("cameras") or {}).items():
            if not isinstance(raw, Mapping):
                continue
            facts = (self.config.get("cameras") or {}).get(name) or {}
            min_r = raw.get("depth_min_range_m", facts.get("depth_min_range_m"))
            band = raw.get(
                "depth_floor_band_share", facts.get("depth_floor_band_share", 0.0)
            )
            k = raw.get("intrinsic")
            c2b = raw.get("cam2base")
            rgb_b64 = raw.get("rgb_jpeg")
            rgb_arr: Optional[np.ndarray] = None
            w = int(raw.get("width") or 0)
            h = int(raw.get("height") or 0)
            if isinstance(rgb_b64, str) and rgb_b64:
                import base64
                import io
                from PIL import Image

                jpeg_bytes = base64.b64decode(rgb_b64)
                with Image.open(io.BytesIO(jpeg_bytes)) as img:
                    rgb_arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                if self._recorder is not None:
                    self._recorder.on_frame(
                        str(name),
                        jpeg_bytes,
                        w,
                        h,
                        max(0.0, time.monotonic() - self._t0),
                    )
            cam_frames[str(name)] = CameraFrame(
                name=str(name),
                width=w,
                height=h,
                rgb_jpeg=rgb_b64,
                rgb_array=rgb_arr,
                depth_png16=raw.get("depth_png16"),
                depth_scale=float(raw.get("depth_scale", 0.001)),
                depth_min_range_m=None if min_r is None else float(min_r),
                depth_floor_band_share=float(band or 0.0),
                intrinsic=None
                if k is None
                else tuple(tuple(float(v) for v in row) for row in k),
                cam2base=None
                if c2b is None
                else tuple(tuple(float(v) for v in row) for row in c2b),
            )
        return HardwareSnapshot(
            sim_time_s=max(0.0, time.monotonic() - self._t0),
            frame_name="base",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": pose},
            arm_joints={"main": tuple(float(v) for v in (state.get("joints") or ()))},
            grippers={"main": grip},
            cameras=cam_frames,
        )

    @staticmethod
    def _parked(health: Mapping[str, Any]) -> bool:
        if health.get("motion_ready") is False:
            return True
        robot = health.get("robot") or {}
        return bool(robot.get("state") == 4 or robot.get("error_code"))

    def clear_fault(self) -> None:
        self._latched_fault = ""
        self._ready_confirmed = False

    def _ensure_ready(self) -> None:
        if self._latched_fault:
            raise BridgeError(
                f"arm stopped on latched fault '{self._latched_fault}'; operator must clear it"
            )
        if self._ready_confirmed:
            return
        health = self.client.health()
        if self._parked(health):
            try:
                state = self.client.state()
            except BridgeError:
                state = None
            fault = fault_of(health, state, False)
            if fault:
                raise BridgeError(f"arm refused motion: {fault}")
            self.client.stop()
            health = self.client.health()
            if self._parked(health):
                raise BridgeError("arm remained parked after POST /stop")
        self._ready_confirmed = True

    def _chunk_flange_targets(
        self, start: Pose, goal: Pose
    ) -> List[Tuple[Pose, float, float]]:
        axis, total_turn = matrix_to_axis_angle(goal.rotation @ start.rotation.T)
        flange_travel = float(
            np.linalg.norm(
                tool_to_flange(goal, self.offset_m).position_m
                - tool_to_flange(start, self.offset_m).position_m
            )
        )
        n = max(
            1,
            math.ceil(flange_travel / self.max_translation_m - 1e-9),
            math.ceil(total_turn / self.max_rotation_rad - 1e-9),
        )
        for _ in range(6):
            chunks: List[Tuple[Pose, float, float]] = []
            prev, over = start, False
            for i in range(1, n + 1):
                frac = i / float(n)
                here = Pose(
                    start.position_m + (goal.position_m - start.position_m) * frac,
                    axis_angle_to_matrix(axis, total_turn * frac) @ start.rotation,
                )
                fh = tool_to_flange(here, self.offset_m)
                fp = tool_to_flange(prev, self.offset_m)
                hop = float(np.linalg.norm(fh.position_m - fp.position_m))
                turn = rotation_magnitude(fh.rotation @ fp.rotation.T)
                comp = max(
                    abs(_wrap(b - a))
                    for a, b in zip(
                        matrix_to_rpy(fp.rotation), matrix_to_rpy(fh.rotation)
                    )
                )
                if (
                    hop > self.max_translation_m + 1e-9
                    or turn > self.max_rotation_rad + 1e-12
                    or comp > self.max_rotation_rad + 1e-12
                ):
                    over = True
                    break
                chunks.append((fh, hop, turn))
                prev = here
            if not over:
                return chunks
            n += 1
            if n > self.max_chunks:
                break
        raise ValueError(f"move exceeds max_chunks={self.max_chunks} bridge limits")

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
        self._ensure_ready()
        before = self._tcp_pose()
        chunks = self._chunk_flange_targets(before, goal)
        t0 = time.monotonic()
        outcome, abort = "completed", ""
        steps_done = 0
        for flange_goal, hop, turn in chunks:
            dur = min(
                self.max_duration_s,
                max(
                    self.min_duration_s,
                    hop / max(linear_speed_m_s, 1e-4),
                    turn / max(angular_speed_rad_s, 1e-4),
                ),
            )
            body: Dict[str, Any] = {
                "target_pose": [
                    round(v, 4) for v in flange_pose_to_bridge(flange_goal)
                ],
                "duration": round(dur, 3),
                "stop_on_contact": bool(stop_on_contact),
                "contact": dict(self.contact) if stop_on_contact else {},
            }
            check = self.client.validate("cartesian", body)
            tries = 0
            while (
                check.get("valid") is False
                and tries < SLOWDOWN_TRIES
                and "velocit" in str(check.get("reason", "")).lower()
            ):
                tries += 1
                body["duration"] = round(
                    min(float(body["duration"]) * SLOWDOWN_FACTOR, MAX_DURATION_S), 3
                )
                check = self.client.validate("cartesian", body)
            if check.get("valid") is False:
                outcome, abort = "refused", str(check.get("reason", "bridge refused"))
                break
            res = self.client.run_job(
                "cartesian",
                body,
                expected_s=float(body["duration"]),
                margin_s=self.margin_s,
            )
            steps_done += 1
            self._driven_steps += 1
            status = str(res.get("status") or "")
            if status != "complete":
                self._ready_confirmed = False
                if status == "stopped" and res.get("contact"):
                    outcome, abort = "contact_stopped", "contact"
                elif status == "stopped":
                    outcome, abort = "limited", "blocked"
                else:
                    outcome, abort = "failed", str(res.get("message") or "failed")
                    if FAULT_WORDS.search(abort):
                        self._latched_fault = abort
                break
        after = self._tcp_pose()
        dp = after.position_m - before.position_m
        req = goal.position_m - before.position_m
        rn = float(np.linalg.norm(req))
        along = float(dp @ (req / rn)) if rn > 1e-6 else float(np.linalg.norm(dp))
        lateral = float(np.linalg.norm(dp - along * (req / rn))) if rn > 1e-6 else 0.0
        return CartesianMoveResult(
            outcome=outcome,
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(dp)),
            along_axis_m=along,
            lateral_m=lateral,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=max(0.0, time.monotonic() - t0),
            executed_steps=steps_done,
            abort_reason=abort,
        )

    def step_joint_targets(
        self,
        joint_rows: Sequence[Sequence[float]],
        *,
        gripper_opening_norm: Optional[float] = None,
    ) -> HardwareSnapshot:
        raise NotImplementedError(
            "xArm6 bridge does not support raw 50 Hz joint_position_absolute streaming"
        )

    def actuate_gripper(
        self, state: str, *, width_mm: Optional[float] = None
    ) -> HardwareSnapshot:
        self._ensure_ready()
        self.client.gripper(str(state).strip().lower())
        time.sleep(1.5)
        self._driven_steps += 1
        return self.observe_hardware()

    def wait_seconds(self, seconds: float) -> HardwareSnapshot:
        time.sleep(max(0.0, float(seconds)))
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        self._ensure_ready()
        before = self._tcp_pose()
        t0 = time.monotonic()
        res = self.client.run_job("home", {}, expected_s=8.0, margin_s=HOME_MARGIN_S)
        after = self._tcp_pose()
        dp = after.position_m - before.position_m
        status = str(res.get("status") or "")
        return CartesianMoveResult(
            outcome="completed" if status == "complete" else "failed",
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(dp)),
            along_axis_m=float(np.linalg.norm(dp)),
            lateral_m=0.0,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=max(0.0, time.monotonic() - t0),
            executed_steps=1,
            abort_reason="" if status == "complete" else str(res.get("message") or ""),
        )

    def sample_history_frames(
        self, window_s: float = 5.0, step_s: float = 1.0, min_gap_s: float = 0.6
    ) -> Sequence[Tuple[float, Mapping[str, np.ndarray]]]:
        return ()

    def episode_over(self) -> bool:
        return False

    def step_counters(self) -> Mapping[str, Any]:
        return {
            "driven_steps": int(self._driven_steps),
            "max_steps": None,
            "sim_time_s": round(time.monotonic() - self._t0, 3),
        }

    def stop(self) -> None:
        self.client.stop()
        self._ready_confirmed = False

    def close(self) -> None:
        return

    def collect_evaluation(self) -> EvaluationReport:
        return EvaluationReport(available=False, passed=None, status="real_hardware")
