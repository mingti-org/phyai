"""LIBERO / robosuite Panda adapter migrated to the canonical L0 RobotAdapter contract (L5)."""

from __future__ import annotations

import base64
import importlib.util
import io
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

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
from src.kinematics.camera_geometry import decode_depth_metres, points_in_box
from src.kinematics.transforms import (
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
    rotation_magnitude,
    rotation_vector,
)

LIBERO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SIDE_AIM_BASE_XY = (0.47, 0.0)
SIDE_ELEVATION_DEG = 35.0
SIDE_SIGN_Y = 1.0
SIDE_CAMERA_PX = 768
GRIPPER_CLOSE = 1.0
GRIPPER_OPEN = -1.0
GRIPPER_HOLD = 0.0
MOVING_PER_STEP_M = 0.0005


def use_repo_libero() -> None:
    """Point LIBERO at vendored LIBERO_DATA without touching ~/.libero."""
    if "LIBERO_CONFIG_PATH" in os.environ:
        return
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        return
    package = next(iter(spec.submodule_search_locations))
    assets = os.path.join(LIBERO_DATA, "assets")
    if not os.path.isdir(assets):
        assets = os.path.join(package, "libero", "assets")
    table = "".join(
        f"{k}: {v if os.path.isabs(v) else os.path.join(LIBERO_DATA, v)}\n"
        for k, v in (
            ("assets", assets),
            ("bddl_files", "bddl_files"),
            ("init_states", "init_files"),
            ("datasets", "datasets"),
            ("benchmark_root", os.path.join(package, "libero")),
        )
    )
    config = os.path.join(LIBERO_DATA, ".config", "config.yaml")
    if not os.path.exists(config) or open(config, encoding="utf-8").read() != table:
        os.makedirs(os.path.dirname(config), exist_ok=True)
        with open(config, "w", encoding="utf-8") as fh:
            fh.write(table)
    os.environ["LIBERO_CONFIG_PATH"] = os.path.dirname(config)


def _look_at_quat(
    eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)
) -> np.ndarray:
    e = np.asarray(eye, dtype=float)
    fwd = np.asarray(target, dtype=float) - e
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=float))
    right = right / np.linalg.norm(right)
    frame = np.column_stack((right, np.cross(right, fwd), -fwd))
    return np.asarray(matrix_to_quat_wxyz(frame), dtype=float)


def _pose_from_obs(
    obs: Mapping[str, Any],
    base_pos: Optional[np.ndarray],
    base_rot: Optional[np.ndarray],
) -> Pose:
    x, y, z, w = (float(v) for v in obs["robot0_eef_quat"])
    pos = np.asarray(obs["robot0_eef_pos"], dtype=float)
    rot = quat_wxyz_to_matrix([w, x, y, z])
    if base_pos is not None and base_rot is not None:
        pos = base_rot.T @ (pos - base_pos)
        rot = base_rot.T @ rot
    return Pose.of(pos, rot)


class LiberoAdapter:
    """LIBERO 20 Hz OSC_POSE Panda ``RobotAdapter`` (L5, zero legacy src.controller deps)."""

    DEPTH_MIN_RANGE_M = 0.21
    EPISODE_HORIZON = 300000
    REACH_M = 0.78
    COMFORTABLE_REACH_M = 0.727
    CAMERAS = (
        ("scene", "agentview_image"),
        ("side", "sideview_image"),
        ("wrist", "robot0_eye_in_hand_image"),
    )
    DEPTHS = {"scene": "agentview_depth", "wrist": "robot0_eye_in_hand_depth"}
    MUJOCO_CAMERAS = {
        "scene": "agentview",
        "side": "sideview",
        "wrist": "robot0_eye_in_hand",
    }

    def __init__(
        self,
        env: Any = None,
        suite: str = "libero_10",
        task_id: int = 0,
        seed: int = 0,
        camera_size: int = 768,
        side_camera_size: Optional[int] = None,
        settle_steps: int = 32,
        horizon: Optional[int] = None,
        position_tolerance_m: float = 0.003,
        rotation_tolerance_rad: float = 0.03,
        max_steps_per_segment: int = 200,
    ) -> None:
        self._env = env
        self.suite_name = suite
        self.task_suite_name = suite
        self.task_instruction = ""
        self.task_id = int(task_id)
        self.seed = int(seed)
        self._init_states: Optional[np.ndarray] = None
        self.camera_size = int(camera_size)
        self.side_camera_size = (
            SIDE_CAMERA_PX if side_camera_size is None else int(side_camera_size)
        )
        self.settle_steps = int(settle_steps)
        self.horizon = self.EPISODE_HORIZON if horizon is None else int(horizon)
        self.position_tolerance_m = float(position_tolerance_m)
        self.rotation_tolerance_rad = float(rotation_tolerance_rad)
        self.max_steps_per_segment = int(max_steps_per_segment)
        self._obs: Optional[Dict[str, Any]] = None
        self._gripper = GRIPPER_OPEN
        self._last_opening: Optional[float] = None
        self._opening_creep = 0.0
        self._frame_time = 0.0
        self._recorder: Optional[RecorderSink] = None
        self._observation_lock = threading.RLock()
        self._episode_over = False
        self._ticks = 0
        self._task_done = False
        self._final_evaluation: Optional[EvaluationReport] = None
        self._base_pos: Optional[np.ndarray] = None
        self._base_rot: Optional[np.ndarray] = None
        self._table_z_m: Optional[float] = None
        self._pool: Optional[ThreadPoolExecutor] = None
        self.max_translation_m = 0.05
        self.max_rotation_rad = 0.5
        self.control_dt = 0.05
        self.open_span_m = 0.0788
        self.pad_length_m = 0.017

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self._recorder = recorder

    def capabilities(self) -> Capabilities:
        arm = ArmSpec(
            arm_id="main",
            dof=7,
            actuator_kind="parallel_jaw",
            wrist_camera="wrist",
            reach_m=self.REACH_M,
            reach_shape="cylinder_xy",
            gripper_open_span_m=self.open_span_m,
            gripper_pad_length_m=self.pad_length_m,
        )
        return Capabilities(
            backend_name="libero",
            frame_name="base",
            frame_epoch=0,
            arms=(arm,),
            active_arm="main",
            control_hz=1.0 / self.control_dt,
            max_translation_m=self.max_translation_m,
            max_rotation_rad=self.max_rotation_rad,
            max_speed_m_s=self.max_translation_m / self.control_dt,
            max_rotation_speed_rad_s=self.max_rotation_rad / self.control_dt,
            default_speed_m_s=0.05,
            default_rotation_speed_rad_s=math.radians(60.0),
            arrival_tolerance_m=self.position_tolerance_m,
            has_table=True,
            has_depth=True,
            has_wrist_wrench=False,
            supports_joint_servo=False,
            supports_contact_stop=True,
            contact_stop_trusted=True,
            supports_home=True,
            gravity=True,
            table_z_m=self._table_z_m,
            comfortable_reach_m=self.COMFORTABLE_REACH_M,
            max_object_height_m=0.16,
        )

    def connect(self) -> None:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="libero-env"
            )
        self._on_env_thread(self._connect_now)

    def _on_env_thread(self, fn: Any, *args: Any) -> Any:
        if self._pool is None:
            return fn(*args)
        return self._pool.submit(fn, *args).result()

    def _connect_now(self) -> None:
        if self._env is None:
            use_repo_libero()
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            from . import pro

            pro.register()
            suite = benchmark.get_benchmark_dict()[self.suite_name]()
            task = suite.get_task(self.task_id)
            try:
                states = np.asarray(suite.get_task_init_states(self.task_id))
                self._init_states = states if len(states) > 0 else None
            except (KeyError, ValueError, OSError):
                self._init_states = None
            bddl = os.path.join(
                get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
            )
            self.task_instruction = str(task.language)
            self.task_suite_name = str(task.problem_folder)
            names = [self.MUJOCO_CAMERAS[n] for n, _ in self.CAMERAS]
            sizes = [
                self.side_camera_size if n == "side" else self.camera_size
                for n, _ in self.CAMERAS
            ]
            depths = [n in self.DEPTHS for n, _ in self.CAMERAS]
            self._env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_names=names,
                camera_heights=sizes,
                camera_widths=sizes,
                camera_depths=depths,
                horizon=self.horizon,
            )
        self._reset_and_settle()
        self._frame_time = 0.0
        controller = self._env.env.robots[0].controller
        self.max_translation_m = float(np.max(controller.output_max[:3]))
        self.max_rotation_rad = float(np.max(controller.output_max[3:]))
        self.control_dt = 1.0 / float(self._env.env.control_freq)
        self._read_base_frame()
        self._table_z_m = self._measure_table()

    def _reset_and_settle(self) -> None:
        self._env.reset()
        self._place_side_camera()
        if self._init_states is not None:
            self._obs = self._env.set_init_state(self._init_states[self.seed])
        self._drive_now(np.zeros(6, dtype=float), self.settle_steps)

    def _place_side_camera(self) -> None:
        try:
            sim = self._env.env.sim
            model, data = sim.model, sim.data
            side = model.camera_name2id("sideview")
            scene = model.camera_name2id(self.MUJOCO_CAMERAS["scene"])
        except (AttributeError, KeyError, ValueError):
            return
        idx = self._base_body(model)
        if idx is None:
            return
        base = np.asarray(data.body_xpos[idx], dtype=float)
        aim = np.array(
            [
                base[0] + SIDE_AIM_BASE_XY[0],
                base[1] + SIDE_AIM_BASE_XY[1],
                float(base[2]),
            ],
            dtype=float,
        )
        standoff = float(
            np.linalg.norm(np.asarray(model.cam_pos[scene], dtype=float) - aim)
        )
        elev = math.radians(SIDE_ELEVATION_DEG)
        eye = aim + np.array(
            [0.0, SIDE_SIGN_Y * standoff * math.cos(elev), standoff * math.sin(elev)],
            dtype=float,
        )
        model.cam_pos[side] = eye
        model.cam_quat[side] = _look_at_quat(eye, aim)
        model.cam_fovy[side] = float(model.cam_fovy[scene])
        sim.forward()

    @staticmethod
    def _base_body(model: Any) -> Optional[int]:
        for name in ("robot0_base", "robot0_link0", "robot0_fixed_base_link"):
            try:
                return int(model.body_name2id(name))
            except (KeyError, ValueError):
                continue
        return None

    def _read_base_frame(self) -> None:
        sim = self._env.env.sim
        idx = self._base_body(sim.model)
        if idx is None:
            self._base_pos = self._base_rot = None
            return
        self._base_pos = np.asarray(sim.data.body_xpos[idx], dtype=float).copy()
        self._base_rot = (
            np.asarray(sim.data.body_xmat[idx], dtype=float).reshape(3, 3).copy()
        )

    def base_from_world(self, point_m: np.ndarray) -> np.ndarray:
        pt = np.asarray(point_m, dtype=float).reshape(3)
        if self._base_pos is None or self._base_rot is None:
            return pt
        return self._base_rot.T @ (pt - self._base_pos)

    def _to_base_frame(self, transform: np.ndarray) -> np.ndarray:
        mat = np.asarray(transform, dtype=float)
        if self._base_pos is None or self._base_rot is None:
            return mat
        base = np.eye(4, dtype=float)
        base[:3, :3] = self._base_rot
        base[:3, 3] = self._base_pos
        return np.linalg.inv(base) @ mat

    def _measure_table(self) -> Optional[float]:
        snap = self._observe_now(["scene"], include_scene_depth=True)
        cam = snap.cameras.get("scene")
        if cam is None:
            return None
        depth = decode_depth_metres(cam)
        pts = (
            None
            if depth is None
            else points_in_box(cam, [0, 0, cam.width, cam.height], depth, step=2)
        )
        if pts is None or len(pts) < 100:
            return None
        z = pts[:, 2]
        counts, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.01, 0.005))
        mode = float(edges[int(np.argmax(counts))]) + 0.0025
        return float(np.median(z[np.abs(z - mode) <= 0.005]))

    def set_active_arm(self, arm_id: str) -> None:
        if arm_id not in ("main", ""):
            raise ValueError(f"LIBERO supports only 'main', got {arm_id!r}")

    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]:
        return None

    def _opening(self) -> Optional[float]:
        qpos = (self._obs or {}).get("robot0_gripper_qpos")
        return None if qpos is None else abs(float(qpos[0]) - float(qpos[1]))

    def _gripper_reading(self) -> GripperReading:
        opening = self._opening()
        cmd = "close" if self._gripper > 0 else "open"
        if opening is None:
            return GripperReading(commanded=cmd)
        return GripperReading(
            opening_m=opening,
            open_span_m=self.open_span_m,
            commanded=cmd,
            moving=self._opening_creep > MOVING_PER_STEP_M,
        )

    def _depth_png16(self, name: str, sim: Any) -> Optional[str]:
        raw = (self._obs or {}).get(self.DEPTHS.get(name, ""))
        if raw is None:
            return None
        try:
            from robosuite.utils.camera_utils import get_real_depth_map

            metres = np.asarray(get_real_depth_map(sim, np.asarray(raw))).squeeze()
        except (ImportError, ValueError, RuntimeError):
            return None
        mm = np.clip(np.nan_to_num(metres[::-1]) * 1000.0, 0, 65535).astype(np.uint16)
        buf = io.BytesIO()
        Image.fromarray(mm).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _observe_now(
        self, cameras: Optional[Sequence[str]], *, include_scene_depth: bool = False
    ) -> HardwareSnapshot:
        if self._obs is None:
            raise RuntimeError("Call connect() before observe_hardware()")
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
        )

        sim = self._env.env.sim
        wanted = set(cameras) if cameras else {name for name, _ in self.CAMERAS}
        cam_frames: Dict[str, CameraFrame] = {}
        for name, key in self.CAMERAS:
            if name not in wanted or key not in self._obs:
                continue
            upright = np.asarray(self._obs[key])[::-1].astype(np.uint8)
            h, w = int(upright.shape[0]), int(upright.shape[1])
            buf = io.BytesIO()
            Image.fromarray(upright).save(buf, format="JPEG", quality=90)
            jpeg_bytes = buf.getvalue()
            if self._recorder is not None:
                self._recorder.on_frame(name, jpeg_bytes, w, h, self._frame_time)
            ext = self._to_base_frame(
                get_camera_extrinsic_matrix(sim, self.MUJOCO_CAMERAS[name])
            )
            intr = np.asarray(
                get_camera_intrinsic_matrix(sim, self.MUJOCO_CAMERAS[name], h, w),
                dtype=float,
            )
            depth_b64 = (
                self._depth_png16(name, sim)
                if (name == "wrist" or (include_scene_depth and name == "scene"))
                else None
            )
            cam_frames[name] = CameraFrame(
                name=name,
                width=w,
                height=h,
                rgb_jpeg=base64.b64encode(jpeg_bytes).decode("ascii"),
                rgb_array=upright,
                depth_png16=depth_b64,
                depth_min_range_m=self.DEPTH_MIN_RANGE_M,
                intrinsic=tuple(tuple(float(v) for v in row) for row in intr.tolist()),
                cam2base=tuple(tuple(float(v) for v in row) for row in ext.tolist()),
            )
        pose = _pose_from_obs(self._obs, self._base_pos, self._base_rot)
        return HardwareSnapshot(
            sim_time_s=self._frame_time,
            frame_name="base",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": pose},
            arm_joints={
                "main": tuple(float(v) for v in self._obs.get("robot0_joint_pos", ()))
            },
            grippers={"main": self._gripper_reading()},
            cameras=cam_frames,
        )

    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot:
        return self._on_env_thread(self._observe_now, cameras)

    def _drive_now(self, delta6: np.ndarray, steps: int = 1) -> None:
        controller = self._env.env.robots[0].controller
        scale = np.concatenate([controller.output_max[:3], controller.output_max[3:]])
        action = np.zeros(7, dtype=float)
        action[:6] = np.clip(np.asarray(delta6, dtype=float) / scale, -1.0, 1.0)
        action[6] = self._gripper
        for _ in range(max(1, int(steps))):
            self._obs, _, done, _ = self._env.step(action)
            self._frame_time += self.control_dt
            self._ticks += 1
            if bool(getattr(getattr(self._env, "env", None), "done", False)):
                self._episode_over = True
                break
            self._task_done = self._task_done or bool(done)
            opening = self._opening()
            if opening is not None:
                self._opening_creep = (
                    abs(opening - self._last_opening)
                    if self._last_opening is not None
                    else 0.0
                )
                self._last_opening = opening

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
        t0 = self._frame_time
        before = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
        outcome, abort = "completed", ""
        steps = 0
        stall_ticks = 0
        prev_pos = before.position_m.copy()
        for _ in range(self.max_steps_per_segment):
            if self._episode_over:
                outcome, abort = "limited", "episode_over"
                break
            cur = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
            dp = goal.position_m - cur.position_m
            dr = rotation_vector(goal.rotation @ cur.rotation.T)
            if (
                float(np.linalg.norm(dp)) <= self.position_tolerance_m
                and float(np.linalg.norm(dr)) <= self.rotation_tolerance_rad
            ):
                break
            step_lin = min(
                self.max_translation_m, max(linear_speed_m_s * self.control_dt, 1e-4)
            )
            step_ang = min(
                self.max_rotation_rad, max(angular_speed_rad_s * self.control_dt, 1e-4)
            )
            dp_cmd = dp * min(1.0, step_lin / max(float(np.linalg.norm(dp)), 1e-9))
            dr_cmd = dr * min(1.0, step_ang / max(float(np.linalg.norm(dr)), 1e-9))
            self._on_env_thread(self._drive_now, np.concatenate((dp_cmd, dr_cmd)), 1)
            steps += 1
            now = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
            if (
                stop_on_contact
                and float(np.linalg.norm(now.position_m - prev_pos)) < 0.0004
            ):
                stall_ticks += 1
                if stall_ticks >= 8:
                    outcome, abort = "contact_stopped", "blocked"
                    break
            else:
                stall_ticks = 0
            prev_pos = now.position_m.copy()
        after = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
        moved = after.position_m - before.position_m
        req = goal.position_m - before.position_m
        rn = float(np.linalg.norm(req))
        along = float(moved @ (req / rn)) if rn > 1e-6 else float(np.linalg.norm(moved))
        lateral = (
            float(np.linalg.norm(moved - along * (req / rn))) if rn > 1e-6 else 0.0
        )
        return CartesianMoveResult(
            outcome=outcome,
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(moved)),
            along_axis_m=along,
            lateral_m=lateral,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=max(0.0, self._frame_time - t0),
            executed_steps=steps,
            abort_reason=abort,
        )

    def step_joint_targets(
        self,
        joint_rows: Sequence[Sequence[float]],
        *,
        gripper_opening_norm: Optional[float] = None,
    ) -> HardwareSnapshot:
        raise NotImplementedError(
            "LIBERO OSC_POSE backend does not support joint-space streaming"
        )

    def actuate_gripper(
        self, state: str, *, width_mm: Optional[float] = None
    ) -> HardwareSnapshot:
        st = str(state).strip().lower()
        self._gripper = GRIPPER_CLOSE if st == "close" else GRIPPER_OPEN
        if st == "open" and width_mm is not None:
            target_m = max(0.0, float(width_mm) / 1000.0)
            for _ in range(max(1, self.settle_steps)):
                opening = self._opening()
                if opening is not None and opening >= target_m:
                    break
                self._on_env_thread(self._drive_now, np.zeros(6, dtype=float), 1)
            self._gripper = GRIPPER_HOLD
        self._on_env_thread(
            self._drive_now, np.zeros(6, dtype=float), self.settle_steps
        )
        return self.observe_hardware()

    def wait_seconds(self, seconds: float) -> HardwareSnapshot:
        steps = max(
            1, int(round(max(float(seconds), self.control_dt) / self.control_dt))
        )
        self._on_env_thread(self._drive_now, np.zeros(6, dtype=float), steps)
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        before = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
        self._on_env_thread(self._reset_and_settle)
        after = _pose_from_obs(self._obs or {}, self._base_pos, self._base_rot)
        return CartesianMoveResult(
            outcome="completed",
            pose_before=before,
            pose_after=after,
            moved_m=float(np.linalg.norm(after.position_m - before.position_m)),
            along_axis_m=float(np.linalg.norm(after.position_m - before.position_m)),
            lateral_m=0.0,
            turned_rad=rotation_magnitude(after.rotation @ before.rotation.T),
            elapsed_s=self.settle_steps * self.control_dt,
            executed_steps=self.settle_steps,
        )

    def sample_history_frames(
        self, window_s: float = 5.0, step_s: float = 1.0, min_gap_s: float = 0.6
    ) -> Sequence[Tuple[float, Mapping[str, np.ndarray]]]:
        return ()

    def episode_over(self) -> bool:
        return bool(self._episode_over)

    def step_counters(self) -> Mapping[str, Any]:
        return {
            "driven_steps": int(self._ticks),
            "max_steps": self.horizon,
            "sim_time_s": round(self._frame_time, 3),
        }

    def stop(self) -> None:
        return

    def close(self) -> None:
        if self._env is not None:
            if self._final_evaluation is None:
                self._final_evaluation = self.collect_evaluation()
            self._on_env_thread(self._env.close)
            self._env = None
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def query_eval_predicate(self, name: str) -> Any:
        """Public post-episode evaluation helper for evals/checks.py (replaces adapter._env access)."""
        if self._env is None:
            return None
        if name == "sim_data":
            return self._env.env.sim.data
        if name == "sim_model":
            return self._env.env.sim.model
        if name == "check_success":
            return bool(self._env.check_success())
        return getattr(self._env.env, name, None)

    def collect_evaluation(self) -> EvaluationReport:
        if self._final_evaluation is not None:
            return self._final_evaluation
        if self._env is None:
            return EvaluationReport(available=False, passed=None)
        passed = bool(self._task_done or self._env.check_success())
        return EvaluationReport(
            available=True,
            passed=passed,
            score=100.0 if passed else 0.0,
            status="success" if passed else "incomplete",
        )
