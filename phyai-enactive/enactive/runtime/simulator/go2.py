"""Unitree Go2 simulator adapter (server side).

The policy server produces one backend-neutral action plan: a full model chunk
plus an execution prefix (normally 8 steps, or 1 in DAgger single-step mode).
Simulator clients receive the same canonical relative chunk contract and own
SE(2) reconstruction plus backend-native execution. The policy server gates
STOP as a separate boolean.

The Go2 client sends canonical model-frame pose directly (no Habitat GPS
y-flip): observation = {rgb, state_xyzyaw, x_forward, y_left, camera_height,
yaw_deg, instruction, episode_id, step_id, [depth]}.
"""

from __future__ import annotations

import cv2
import ctypes
import json
import logging
import math
import multiprocessing as mp
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from enactive.core.common.wire_io import decode_image, encode_image, parse_numpy_field

from .base import (
    EpisodeSpec,
    SimulatorActionPlan,
    SimulatorClient,
    SimulatorClientCapabilities,
    SimulatorObservation,
    NAVIGATION_RGB_VIEWS,
)
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    canonical_continuous_response_fields,
    canonical_response_to_trajectory,
)


GO2_CAMERA_PITCH_DEG = 30.0
GO2_MODEL_CAMERA_VIEWS = NAVIGATION_RGB_VIEWS
GO2_SINGLE_CAMERA_VIEWS = ("front",)
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_FOURCAM_MAPPING_PATH = _REPO_ROOT / "yrj_tests" / "fourcam_direction_mapping.json"
_DEFAULT_FOURCAM_USB_BUSES = {
    "front": "usb-3610000.xhci-2.3.2",
    "left": "usb-3610000.xhci-2.3.3",
    "right": "usb-3610000.xhci-2.2",
    "rear": "usb-3610000.xhci-2.1",
}
logger = logging.getLogger("enactive_simulator.go2")


def _coerce_view_sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return ()
        if text in {"four", "fourcam", "four-view", "4view", "current4view", "multiview"}:
            return GO2_MODEL_CAMERA_VIEWS
        if text in {"single", "d435", "d435i", "realsense"}:
            return GO2_SINGLE_CAMERA_VIEWS
        raw_items = text.replace(";", ",").split(",")
    else:
        raw_items = list(value) if isinstance(value, (list, tuple, set)) else [value]
    views: list[str] = []
    for item in raw_items:
        name = str(item).strip().lower()
        if not name:
            continue
        if name in {"d435", "d435i", "realsense"}:
            name = "front"
        if name not in GO2_MODEL_CAMERA_VIEWS:
            raise ValueError(
                "Go2 camera view must be one of front,left,right,rear; "
                f"got {name!r}"
            )
        if name not in views:
            views.append(name)
    return tuple(views)


def normalize_go2_camera_views(
    value: Any,
    *,
    server_current_view_names: Any = (),
) -> tuple[str, ...]:
    """Resolve the Go2 camera source contract.

    Go2 intentionally supports two model-facing modes:

    - ``front``: legacy RealSense D435/D435i RGB-D.
    - ``front,left,right,rear``: the four added UVC webcams, matching UE current4view.
    """

    text = str(value).strip().lower() if isinstance(value, str) else ""
    if value is None or text in {"", "auto"}:
        server_views = _coerce_view_sequence(server_current_view_names)
        if all(name in server_views for name in GO2_MODEL_CAMERA_VIEWS):
            return GO2_MODEL_CAMERA_VIEWS
        return GO2_SINGLE_CAMERA_VIEWS
    requested = _coerce_view_sequence(value)
    if requested == GO2_SINGLE_CAMERA_VIEWS:
        return GO2_SINGLE_CAMERA_VIEWS
    if all(name in requested for name in GO2_MODEL_CAMERA_VIEWS):
        return GO2_MODEL_CAMERA_VIEWS
    raise ValueError(
        "Go2 supports either the legacy D435 front view or all four USB camera "
        f"views {GO2_MODEL_CAMERA_VIEWS}; got {requested!r}"
    )


def _load_fourcam_mapping(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {
        view: {"usb_bus": usb_bus}
        for view, usb_bus in _DEFAULT_FOURCAM_USB_BUSES.items()
    }
    candidate = Path(path).expanduser() if path else _DEFAULT_FOURCAM_MAPPING_PATH
    if candidate.is_file():
        try:
            loaded = json.loads(candidate.read_text())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ignoring invalid Go2 four-camera mapping %s: %s", candidate, exc)
        else:
            if isinstance(loaded, dict):
                for view in GO2_MODEL_CAMERA_VIEWS:
                    spec = loaded.get(view)
                    if isinstance(spec, dict):
                        merged = dict(mapping.get(view, {}))
                        merged.update({str(k): str(v) for k, v in spec.items() if v is not None})
                        mapping[view] = merged
    return mapping


def _video_device_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    suffix = name[5:] if name.startswith("video") else ""
    return (int(suffix) if suffix.isdigit() else 10_000, str(path))


def _bus_route_variants(usb_bus: str) -> tuple[str, ...]:
    normalized = str(usb_bus or "").strip()
    if not normalized:
        return ()
    variants = {normalized, normalized.replace("usb-", "", 1)}
    tail = normalized.rsplit("-", 1)[-1]
    if tail:
        variants.add(tail)
        parts = tail.split(".")
        if len(parts) >= 2:
            variants.add(f"0:{tail}")
    return tuple(sorted(variants, key=len, reverse=True))


def _path_matches_usb_bus(path: Path | str, usb_bus: str) -> bool:
    text = str(path)
    if not usb_bus:
        return False
    variants = _bus_route_variants(usb_bus)
    if any(variant and variant in text for variant in variants):
        controller = str(usb_bus).replace("usb-", "", 1).split("-", 1)[0]
        return not controller or controller in text or not controller.endswith(".xhci")
    return False


def _device_matches_usb_bus(device: Path, usb_bus: str) -> bool:
    if not usb_bus:
        return False
    candidates = [device]
    sys_device = Path("/sys/class/video4linux") / device.name / "device"
    try:
        candidates.append(sys_device.resolve())
    except OSError:
        pass
    return any(_path_matches_usb_bus(candidate, usb_bus) for candidate in candidates)


def _candidate_video_devices(spec: dict[str, str]) -> list[str]:
    candidates: list[str] = []

    def add(path: Path | str) -> None:
        text = str(path)
        if text not in candidates:
            candidates.append(text)

    device = str(spec.get("device") or "").strip()
    usb_bus = str(spec.get("usb_bus") or "").strip()
    if device and (not usb_bus or _device_matches_usb_bus(Path(device), usb_bus)):
        add(device)
    by_path_dir = Path("/dev/v4l/by-path")
    by_path_candidates: list[str] = []
    if usb_bus and by_path_dir.is_dir():
        for link in sorted(by_path_dir.iterdir()):
            if "video-index0" not in link.name:
                continue
            if _path_matches_usb_bus(link.name, usb_bus):
                by_path_candidates.append(str(link))
    for candidate in by_path_candidates:
        add(candidate)
    if by_path_candidates:
        return candidates
    if usb_bus:
        for dev in sorted(Path("/dev").glob("video*"), key=_video_device_sort_key):
            if _device_matches_usb_bus(dev, usb_bus):
                add(dev)
    return candidates


def _open_cv_capture(
    device: str,
    *,
    width: int,
    height: int,
    fps: int,
) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, int(fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(8):
        ok, frame = cap.read()
        if ok and frame is not None and getattr(frame, "ndim", 0) == 3:
            return cap
        time.sleep(0.03)
    cap.release()
    return None


class _UvcCameraGroup:
    """OpenCV UVC camera group for the added Go2 four-view USB webcams."""

    def __init__(
        self,
        *,
        views: tuple[str, ...],
        mapping: dict[str, dict[str, str]],
        width: int,
        height: int,
        fps: int,
        capture_mode: str = "auto",
    ):
        self.views = tuple(views)
        self.mapping = mapping
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.fps = max(1, int(fps))
        self.capture_mode = str(capture_mode or "auto").strip().lower()
        if self.capture_mode not in {"auto", "stream", "snapshot"}:
            raise ValueError("go2 four-camera capture mode must be auto, stream, or snapshot")
        self._mode = "snapshot" if self.capture_mode == "snapshot" else "stream"
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._devices: dict[str, str] = {}

    @property
    def active_mode(self) -> str:
        return self._mode

    def start(self) -> None:
        if self._caps or self._mode == "snapshot":
            if self._mode == "snapshot":
                self._probe_snapshot()
            return
        try:
            self._start_streaming()
        except Exception:
            self.stop()
            if self.capture_mode != "auto":
                raise
            logger.warning(
                "Go2 four-camera streaming failed; falling back to sequential snapshots.",
                exc_info=True,
            )
            self._mode = "snapshot"
            self._probe_snapshot()

    def _resolve_device(self, view: str) -> str:
        spec = self.mapping.get(view, {})
        attempted: list[str] = []
        for device in _candidate_video_devices(spec):
            attempted.append(device)
            cap = _open_cv_capture(device, width=self.width, height=self.height, fps=self.fps)
            if cap is not None:
                cap.release()
                self._devices[view] = device
                return device
        hint = ", ".join(attempted) if attempted else "no candidates"
        raise RuntimeError(f"Go2 {view} USB camera not available ({hint})")

    def _open_view(self, view: str) -> cv2.VideoCapture:
        device = self._devices.get(view) or self._resolve_device(view)
        cap = _open_cv_capture(device, width=self.width, height=self.height, fps=self.fps)
        if cap is None:
            self._devices.pop(view, None)
            device = self._resolve_device(view)
            cap = _open_cv_capture(device, width=self.width, height=self.height, fps=self.fps)
        if cap is None:
            raise RuntimeError(f"Go2 {view} USB camera could not be opened at {device}")
        return cap

    def _start_streaming(self) -> None:
        for view in self.views:
            self._caps[view] = self._open_view(view)
        for _ in range(4):
            self.read()

    def _probe_snapshot(self) -> None:
        for view in self.views:
            cap = self._open_view(view)
            cap.release()

    def _read_frame(self, view: str, cap: cv2.VideoCapture) -> np.ndarray:
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Go2 {view} USB camera read failed")
        return np.ascontiguousarray(frame[..., ::-1]).astype(np.uint8)

    def read(self, timeout_ms: int = 1000) -> dict[str, np.ndarray]:  # noqa: ARG002
        if self._mode == "snapshot":
            frames: dict[str, np.ndarray] = {}
            for view in self.views:
                cap = self._open_view(view)
                try:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Go2 {view} USB camera snapshot failed")
                    frames[view] = np.ascontiguousarray(frame[..., ::-1]).astype(np.uint8)
                finally:
                    cap.release()
            return frames
        for cap in self._caps.values():
            cap.grab()
        return {
            view: self._read_frame(view, self._caps[view])
            for view in self.views
        }

    def stop(self) -> None:
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()


class Go2Adapter:
    name = "go2"
    action_transport = "chunk"
    supported_action_transports = ("chunk",)
    discretizes = False  # Go2 follows the continuous trajectory; never discretised.
    supports_oracle_goal = False
    positive_yaw_action = 2  # retained only for DAgger parity

    def __init__(self, *, debug_dir_fallback: Path):
        self.debug_dir_fallback = Path(debug_dir_fallback)

    def _parse_rgb(self, obs: dict[str, Any]) -> np.ndarray:
        rgb_field = obs.get("rgb")
        if rgb_field is None:
            rgb_field = obs.get("image")
        if rgb_field is None:
            rgb_field = obs.get("rgb_front")
        if isinstance(rgb_field, str):
            return np.asarray(decode_image(rgb_field), dtype=np.uint8)
        if isinstance(rgb_field, dict) and "__numpy__" in rgb_field:
            arr = parse_numpy_field(rgb_field, default=None)
        else:
            arr = np.asarray(rgb_field)
        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return arr.astype(np.uint8)

    def _parse_rgb_views(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return {
            str(name): self._parse_rgb({"rgb": value})
            for name, value in obs["rgb_views"].items()
        }

    def _parse_history_samples(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        raw_samples = obs.get("history_samples")
        if not isinstance(raw_samples, list):
            return []
        parsed: list[dict[str, Any]] = []
        for item in raw_samples:
            if not isinstance(item, dict):
                continue
            try:
                rgb = self._parse_rgb(item)
                state = np.array(
                    [
                        float(item.get("x_forward", 0.0)),
                        float(item.get("y_left", 0.0)),
                        float(item.get("camera_height", obs.get("camera_height", 0.42))),
                        float(item.get("yaw_deg", 0.0)),
                    ],
                    dtype=np.float32,
                )
            except Exception:
                continue
            parsed.append(
                {
                    "seq": self._opt_int(item.get("seq")),
                    "timestamp_s": self._opt_float(item.get("timestamp_s")),
                    "rgb": rgb,
                    "state_xyzyaw": state,
                }
            )
        parsed.sort(
            key=lambda sample: (
                float("inf") if sample.get("timestamp_s") is None else float(sample["timestamp_s"]),
                -1 if sample.get("seq") is None else int(sample["seq"]),
            )
        )
        return parsed

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        obs = req_data.get("observation", {}) if isinstance(req_data, dict) else {}
        if not isinstance(obs, dict):
            obs = {}

        def _f(key: str, default: float = 0.0) -> float:
            arr = parse_numpy_field(obs.get(key), default=None)
            if arr is not None and np.asarray(arr).size >= 1:
                return float(np.asarray(arr).reshape(-1)[0])
            try:
                return float(obs.get(key, default))
            except (TypeError, ValueError):
                return default

        # Go2 reports model-frame pose directly (x forward, y left, yaw_deg) -- no flip.
        state_xyzyaw = np.array(
            [_f("x_forward"), _f("y_left"), _f("camera_height", 0.42), _f("yaw_deg")],
            dtype=np.float32,
        )
        depth = parse_numpy_field(obs.get("depth"), default=None)
        debug_path = str(req_data.get("debug_output_path", "")).strip() if isinstance(req_data, dict) else ""
        rgb_views = self._parse_rgb_views(obs)
        return SimulatorObservation(
            rgb=rgb_views["front"],
            depth=depth,
            state_xyzyaw=state_xyzyaw,
            instruction=str(obs.get("instruction", "Move forward.")),
            step_id=self._opt_int(obs.get("step_id")),
            episode_id=str(obs.get("episode_id", "") or ""),
            scene_id=str(obs.get("scene_id", "") or ""),
            debug_output_path=Path(debug_path) if debug_path else self.debug_dir_fallback,
            raw=dict(obs),
            history_samples=self._parse_history_samples(obs),
            rgb_views=rgb_views,
        )

    @staticmethod
    def _opt_int(value: Any) -> int | None:
        try:
            return int(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None

    @staticmethod
    def _opt_float(value: Any) -> float | None:
        try:
            return float(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        raise NotImplementedError("Go2 follows continuous trajectories; do not discretize.")

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        # Every continuous backend returns the same canonical chunk contract.
        extra = dict(plan.extra)
        for key in (
            "stop",
            "actions",
            "replan_required",
            "trajectory",
            "continuous_action",
            "schema_version",
            "control_mode",
            "action_horizon",
            "valid_action_dim",
            "execution_semantics",
            "action_format",
            "action_unit",
            "chunk_execute_horizon",
        ):
            extra.pop(key, None)
        if plan.replan_required:
            if plan.wants_stop:
                raise ValueError("Go2 replan control cannot also request STOP")
            for key in (
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            return {
                "schema_version": CONTINUOUS_SCHEMA_VERSION,
                "control_mode": "continuous",
                "stop": False,
                "replan_required": True,
                **extra,
            }
        if plan.discrete_actions and not plan.wants_stop:
            raise ValueError(
                "Go2 does not accept discrete motion actions; provide a continuous action chunk"
            )
        if plan.wants_stop:
            for key in (
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            return {
                "schema_version": CONTINUOUS_SCHEMA_VERSION,
                "control_mode": "continuous",
                "stop": True,
                **extra,
            }
        if extra.get("oracle_goal_gps") is not None:
            raise ValueError("Go2 does not support oracle_goal_gps execution")
        continuous_action = plan.action_chunk
        trajectory_representation = str(plan.trajectory_representation or "step_delta").strip().lower()
        if continuous_action is not None:
            continuous_fields = canonical_continuous_response_fields(
                continuous_action,
                trajectory_representation=trajectory_representation,
                execute_horizon=plan.execute_horizon,
                consumer="Go2",
            )
        else:
            raise ValueError("non-stop Go2 response requires a continuous action chunk")
        return {**continuous_fields, "stop": False, **extra}


class _AlignedRealSense:
    """pyrealsense2 colour+depth pipeline with depth aligned to colour."""

    def __init__(self, color=(640, 480, 30), depth=(640, 480, 30), serial: str | None = None):
        self.color, self.depth, self.serial = color, depth, serial
        self.pipeline = None
        self.align = None
        self.depth_scale = 1.0
        self.intrinsics = None

    def start(self) -> None:
        if self.pipeline is not None:
            return
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cw, ch, cf = self.color
        dw, dh, df = self.depth
        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cf)
        cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, df)
        profile = self.pipeline.start(cfg)
        self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        self.align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = np.array(
            [[intr.fx, 0, intr.ppx, 0], [0, intr.fy, intr.ppy, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        for _ in range(15):
            self.pipeline.wait_for_frames()

    def read(self, timeout_ms: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        frames = self.align.process(self.pipeline.wait_for_frames(timeout_ms))
        bgr = np.asanyarray(frames.get_color_frame().get_data())
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        depth_m = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
        return rgb, depth_m

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None


def _unitree_process(odom_shm, cmd_shm, iface: str):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    ChannelFactoryInitialize(0, iface) if iface else ChannelFactoryInitialize(0)

    def on_state(msg: SportModeState_):
        odom_shm[1], odom_shm[2], odom_shm[3] = msg.position[0], msg.position[1], msg.position[2]
        q = msg.imu_state.quaternion
        odom_shm[4], odom_shm[5], odom_shm[6], odom_shm[7] = q[0], q[1], q[2], q[3]
        odom_shm[0] = 1.0

    sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    sub.Init(on_state, 10)
    sport = SportClient()
    sport.SetTimeout(5.0)
    sport.Init()
    try:
        sport.BalanceStand()
        time.sleep(0.5)
        sport.SpeedLevel(1)
    except Exception:
        pass
    while True:
        if cmd_shm[0] > 0.5:
            sport.Move(float(cmd_shm[1]), float(cmd_shm[2]), float(cmd_shm[3]))
            cmd_shm[0] = 0.0
        time.sleep(0.02)


class Go2SimulatorClient(SimulatorClient):
    """Client-side Unitree Go2 driver for live Enactive deployment."""

    name = "go2"
    capabilities = SimulatorClientCapabilities(
        default_camera_pitch_deg=GO2_CAMERA_PITCH_DEG,
    )

    def __init__(
        self,
        instruction: str,
        camera_height: float = 0.42,
        net_iface: str = "",
        max_act_calls: int = 200,
        goal_tol_m: float = 0.08,
        goal_tol_deg: float = 6.0,
        max_v: float = 0.5,
        max_w: float = 0.6,
        cam_width: int = 640,
        cam_height: int = 480,
        cam_fps: int = 30,
        history_fps: float = 10.0,
        history_width: int = 480,
        history_height: int = 270,
        camera_views: Any = GO2_SINGLE_CAMERA_VIEWS,
        server_current_view_names: Any = (),
        fourcam_map: str = "",
        fourcam_width: int = 480,
        fourcam_height: int = 270,
        fourcam_fps: int = 10,
        fourcam_capture_mode: str = "auto",
        action_execute_horizon: int | None = None,
    ):
        self.instr = instruction
        self._instr_provider = None
        self._instr_rev = -1
        self._episode_tag = "go2_live"
        self.camera_height = float(camera_height)
        self.camera_pitch_deg = GO2_CAMERA_PITCH_DEG
        self.net_iface = net_iface
        self.max_act_calls = max_act_calls
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("Go2 action_execute_horizon must be positive")
        self.goal_tol_m, self.goal_tol_deg = goal_tol_m, math.radians(goal_tol_deg)
        self.max_v, self.max_w = max_v, max_w
        self.history_fps = max(0.1, float(history_fps))
        self.history_width = max(1, int(history_width))
        self.history_height = max(1, int(history_height))
        self.camera_views = normalize_go2_camera_views(
            camera_views,
            server_current_view_names=server_current_view_names,
        )
        self._using_fourcam = self.camera_views == GO2_MODEL_CAMERA_VIEWS
        self._camera_source = "usb_fourcam" if self._using_fourcam else "d435"
        if self._using_fourcam:
            self._cam = _UvcCameraGroup(
                views=self.camera_views,
                mapping=_load_fourcam_mapping(fourcam_map),
                width=fourcam_width,
                height=fourcam_height,
                fps=fourcam_fps,
                capture_mode=fourcam_capture_mode,
            )
        else:
            self._cam = _AlignedRealSense(
                color=(cam_width, cam_height, cam_fps),
                depth=(cam_width, cam_height, cam_fps),
            )
        self._odom = mp.Array(ctypes.c_double, 8, lock=False)
        self._cmd = mp.Array(ctypes.c_double, 4, lock=False)
        self._proc: mp.Process | None = None
        self._ctrl_stop = threading.Event()
        self._ctrl_thread: threading.Thread | None = None
        self._capture_stop = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._frame_cond = threading.Condition()
        self._latest_views: dict[str, np.ndarray] = {}
        self._latest_depth: np.ndarray | None = None
        self._latest_capture_ts = 0.0
        self._history_samples: list[dict[str, Any]] = []
        self._history_sent_count = 0
        self._history_lock = threading.Lock()
        self._preview_callback = None
        self._live_preview_callback = None
        self._origin = None
        self._obs_origin = None
        self._path: list[tuple[float, float, float]] = []
        self._path_progress_s = 0.0
        self._path_lock = threading.Lock()
        self._calls = 0
        self._done = False
        self._motion_commanded = False

    @staticmethod
    def _model_pose_from_raw(
        px: float,
        py: float,
        yaw: float,
        origin: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        ox, oy, oyaw = origin
        dx, dy = px - ox, py - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        x_fwd = c * dx - s * dy
        y_left = s * dx + c * dy
        yaw_deg = math.degrees((yaw - oyaw + math.pi) % (2 * math.pi) - math.pi)
        return x_fwd, y_left, yaw_deg

    def _raw_pose(self) -> tuple[float, float, float]:
        px, py = self._odom[1], self._odom[2]
        qw, qz = self._odom[4], self._odom[7]
        yaw = math.atan2(2 * qz * qw, 1 - 2 * qz * qz)
        return px, py, yaw

    def _model_pose(self) -> tuple[float, float, float]:
        return self._model_pose_from_raw(*self._raw_pose(), self._origin)

    def episodes(self) -> list[EpisodeSpec]:
        return [
            EpisodeSpec(
                episode_id="go2_live",
                instruction=self.instr,
                scene_id="go2",
                extra={
                    "task_type": "realworld",
                    "split": "live",
                    "backend": self.name,
                    "camera_views": list(self.camera_views),
                    "camera_source": self._camera_source_label(),
                },
            )
        ]

    def dashboard_initial_instruction(self) -> str:
        return self.instr

    def reset(self, spec: EpisodeSpec) -> None:
        try:
            self._cam.start()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Go2 camera start failed ({self._camera_source_label()}): {exc}"
            ) from exc
        if self._capture_thread is None or not self._capture_thread.is_alive():
            self._capture_stop.clear()
            self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._capture_thread.start()
        if self._proc is None:
            self._proc = mp.Process(
                target=_unitree_process,
                args=(self._odom, self._cmd, self.net_iface),
                daemon=True,
            )
            self._proc.start()
        for _ in range(500):
            if self._odom[0] > 0.5:
                break
            time.sleep(0.02)
        if self._odom[0] <= 0.5:
            raise RuntimeError("no Unitree odometry (rt/sportmodestate); check net iface / SDK")
        px, py, yaw = self._raw_pose()
        self._origin = (px, py, yaw)
        self._obs_origin = (px, py, yaw)
        with self._path_lock:
            self._path = []
            self._path_progress_s = 0.0
        self._reset_history_samples()
        self._calls = 0
        self._done = False
        if self._ctrl_thread is None:
            self._ctrl_stop.clear()
            self._ctrl_thread = threading.Thread(target=self._control_loop, daemon=True)
            self._ctrl_thread.start()

    def set_preview_callback(self, callback) -> None:
        self._preview_callback = callback

    def set_live_preview_callback(self, callback) -> None:
        self._live_preview_callback = callback

    def set_instruction_provider(self, getter) -> None:
        self._instr_provider = getter

    def _poll_instruction(self) -> None:
        if self._instr_provider is None:
            return
        text, rev = self._instr_provider()
        if rev != self._instr_rev:
            self._instr_rev = rev
            if text:
                self.instr = text
            self._episode_tag = f"go2_live_{rev}"
            px, py, yaw = self._raw_pose()
            self._origin = (px, py, yaw)
            self._obs_origin = (px, py, yaw)
            self._calls = 0
            self._done = False
            with self._path_lock:
                self._path = []
                self._path_progress_s = 0.0
            self._reset_history_samples()

    def get_observation(self) -> dict[str, Any]:
        self._poll_instruction()
        views, depth, capture_ts = self._latest_camera_bundle()
        self._obs_origin = self._raw_pose()
        x, y, yaw = self._model_pose()
        self._record_history_sample(views["front"], capture_ts or time.monotonic())
        return self._build_observation_payload(
            views,
            depth,
            x_forward=x,
            y_left=y,
            yaw_deg=yaw,
            step_id=int(self._calls),
        )

    def _camera_source_label(self) -> str:
        if not self._using_fourcam:
            return "d435"
        mode = getattr(self._cam, "active_mode", "")
        return f"usb_fourcam_{mode}" if mode else "usb_fourcam"

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            "camera_views": list(self.camera_views),
            "camera_source": self._camera_source_label(),
        }

    def _build_observation_payload(
        self,
        views: dict[str, np.ndarray],
        depth: np.ndarray | None,
        *,
        x_forward: float,
        y_left: float,
        yaw_deg: float,
        step_id: int,
    ) -> dict[str, Any]:
        if self._using_fourcam:
            missing = [name for name in GO2_MODEL_CAMERA_VIEWS if name not in views]
            if missing:
                raise RuntimeError(f"missing Go2 four-camera views: {missing}")
            model_views = {
                name: self._resize_history_rgb(views[name])
                for name in GO2_MODEL_CAMERA_VIEWS
            }
        else:
            model_views = {"front": np.ascontiguousarray(views["front"]).astype(np.uint8)}
        front = model_views["front"]
        obs: dict[str, Any] = {
            "rgb": front,
            "rgb_views": model_views,
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "state_xyzyaw": [
                float(x_forward),
                float(y_left),
                float(self.camera_height),
                float(yaw_deg),
            ],
            "x_forward": float(x_forward),
            "y_left": float(y_left),
            "camera_height": float(self.camera_height),
            "camera_pitch_deg": float(self.camera_pitch_deg),
            "yaw_deg": float(yaw_deg),
            "instruction": self.instr,
            "episode_id": self._episode_tag,
            "step_id": int(step_id),
            "scene_id": "go2",
            "task_type": "realworld",
            "split": "live",
            "backend": self.name,
            "camera_views": list(self.camera_views),
            "camera_source": self._camera_source_label(),
        }
        if depth is not None:
            obs["depth"] = np.ascontiguousarray(depth, dtype=np.float32)
        return obs

    def reset_episode_history(self) -> None:
        self._reset_history_samples()

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        prepared = super().prepare_observation_for_act(obs)
        history_samples = self._consume_history_samples()
        if history_samples:
            prepared["history_samples"] = history_samples
            prepared["history_fps"] = float(self.history_fps)
            prepared["history_image_width"] = int(self.history_width)
            prepared["history_image_height"] = int(self.history_height)
        return prepared

    def _latest_camera_bundle(
        self,
        timeout_s: float = 15.0,
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None, float]:
        deadline = time.monotonic() + timeout_s
        with self._frame_cond:
            while (
                "front" not in self._latest_views
                or (not self._using_fourcam and self._latest_depth is None)
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"no Go2 camera frame available ({self._camera_source_label()})")
                self._frame_cond.wait(timeout=remaining)
            return (
                {name: frame.copy() for name, frame in self._latest_views.items()},
                None if self._latest_depth is None else self._latest_depth.copy(),
                float(self._latest_capture_ts),
            )

    def _read_camera(self) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        if self._using_fourcam:
            return self._cam.read(), None
        rgb, depth = self._cam.read()
        return {"front": rgb}, depth

    def _preview_observation(self, views: dict[str, np.ndarray]) -> dict[str, Any]:
        x, y, yaw = self.pose_xyyaw()
        obs = self._build_observation_payload(
            views,
            None,
            x_forward=x,
            y_left=y,
            yaw_deg=yaw,
            step_id=int(self._calls),
        )
        obs["_dashboard_pose"] = [float(x), float(y), float(yaw)]
        return obs

    def _capture_loop(self) -> None:
        last_preview = 0.0
        while not self._capture_stop.is_set():
            try:
                views, depth = self._read_camera()
            except Exception:
                if self._capture_stop.is_set():
                    break
                time.sleep(0.05)
                continue
            now = time.monotonic()
            front = np.ascontiguousarray(views["front"]).astype(np.uint8)
            with self._frame_cond:
                self._latest_views = {
                    name: np.ascontiguousarray(frame).astype(np.uint8)
                    for name, frame in views.items()
                }
                self._latest_depth = (
                    None if depth is None else np.ascontiguousarray(depth, dtype=np.float32)
                )
                self._latest_capture_ts = now
                self._frame_cond.notify_all()
            self._record_history_sample(front, now)
            live_callback = self._live_preview_callback
            callback = self._preview_callback
            if (live_callback is not None or callback is not None) and now - last_preview >= 1.0 / 15.0:
                last_preview = now
                try:
                    if live_callback is not None:
                        live_callback(self._preview_observation(self._latest_views))
                    if callback is not None:
                        callback(front)
                except Exception:
                    pass

    def apply_actions(self, result: dict[str, Any]) -> None:
        ox, oy, oyaw = self._obs_origin or self._raw_pose()
        c, s = math.cos(oyaw), math.sin(oyaw)
        path: list[tuple[float, float, float]] = [(ox, oy, oyaw)]
        trajectory = canonical_response_to_trajectory(result, consumer="Go2")
        for waypoint in trajectory:
            rx, ry = float(waypoint[0]), float(waypoint[1])
            relative_yaw = math.radians(float(waypoint[3]))
            path.append(
                (
                    ox + rx * c - ry * s,
                    oy + rx * s + ry * c,
                    oyaw + relative_yaw,
                )
            )
        if len(path) < 2:
            return
        with self._path_lock:
            self._path = path
            self._path_progress_s = 0.0
        path_len = self._path_length(path)
        yaw_span = abs(self._wrap_angle(path[-1][2] - path[0][2]))
        budget = 2.0 + 2.8 * path_len / max(self.max_v, 0.1) + 1.2 * yaw_span / max(self.max_w, 0.2)
        t0 = time.monotonic()
        while time.monotonic() - t0 < budget:
            with self._path_lock:
                if not self._path:
                    break
            time.sleep(0.05)
        with self._path_lock:
            timed_out = bool(self._path)
            if timed_out:
                self._path = []
                self._path_progress_s = 0.0
        if timed_out:
            self._send(0.0, 0.0)
        self._calls += 1
        if self._calls >= self.max_act_calls:
            self._done = True

    def handle_policy_error(self) -> None:
        with self._path_lock:
            self._path = []
            self._path_progress_s = 0.0
        self._send(0.0, 0.0)

    def is_done(self) -> bool:
        return self._done

    def pose_xyyaw(self) -> tuple[float, float, float]:
        return self._model_pose() if self._origin else (0.0, 0.0, 0.0)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2 * math.pi) - math.pi

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    @classmethod
    def _interp_yaw(cls, yaw0: float, yaw1: float, t: float) -> float:
        return yaw0 + cls._wrap_angle(yaw1 - yaw0) * t

    @staticmethod
    def _path_lengths(path: list[tuple[float, float, float]]) -> list[float]:
        lengths = [0.0]
        total = 0.0
        for a, b in zip(path, path[1:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
            lengths.append(total)
        return lengths

    @classmethod
    def _path_length(cls, path: list[tuple[float, float, float]]) -> float:
        return cls._path_lengths(path)[-1] if len(path) >= 2 else 0.0

    @classmethod
    def _path_state_at(
        cls,
        path: list[tuple[float, float, float]],
        lengths: list[float],
        s_value: float,
    ) -> tuple[float, float, float, float, float]:
        if len(path) == 1:
            x, y, yaw = path[0]
            return x, y, yaw, yaw, 0.0
        s_value = max(0.0, min(lengths[-1], s_value))
        for idx in range(len(path) - 1):
            seg_start, seg_end = lengths[idx], lengths[idx + 1]
            if s_value > seg_end and idx < len(path) - 2:
                continue
            ax, ay, ayaw = path[idx]
            bx, by, byaw = path[idx + 1]
            seg_len = max(seg_end - seg_start, 1e-6)
            t = max(0.0, min(1.0, (s_value - seg_start) / seg_len))
            heading = math.atan2(by - ay, bx - ax)
            yaw_delta = cls._wrap_angle(byaw - ayaw)
            return (
                ax + (bx - ax) * t,
                ay + (by - ay) * t,
                cls._interp_yaw(ayaw, byaw, t),
                heading,
                yaw_delta / seg_len,
            )
        x, y, yaw = path[-1]
        px, py, _ = path[-2]
        return x, y, yaw, math.atan2(y - py, x - px), 0.0

    @staticmethod
    def _project_path(
        path: list[tuple[float, float, float]],
        lengths: list[float],
        px: float,
        py: float,
    ) -> float:
        best_s = 0.0
        best_dist2 = float("inf")
        for idx in range(len(path) - 1):
            ax, ay, _ = path[idx]
            bx, by, _ = path[idx + 1]
            vx, vy = bx - ax, by - ay
            seg_len2 = vx * vx + vy * vy
            if seg_len2 <= 1e-9:
                t = 0.0
            else:
                t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len2))
            qx, qy = ax + vx * t, ay + vy * t
            dist2 = (px - qx) * (px - qx) + (py - qy) * (py - qy)
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_s = lengths[idx] + math.sqrt(seg_len2) * t
        return best_s

    def _control_loop(self) -> None:
        while not self._ctrl_stop.is_set():
            if self._done:
                self._send(0.0, 0.0)
                time.sleep(0.1)
                continue
            with self._path_lock:
                path = list(self._path)
                prev_progress_s = self._path_progress_s
            if len(path) < 2:
                self._send(0.0, 0.0)
                time.sleep(0.05)
                continue
            px, py, yaw = self._raw_pose()
            lengths = self._path_lengths(path)
            total_s = lengths[-1]
            progress_s = max(prev_progress_s, self._project_path(path, lengths, px, py))
            progress_s = min(total_s, progress_s)
            end_x, end_y, end_yaw = path[-1]
            end_dist = math.hypot(end_x - px, end_y - py)
            end_yaw_err = self._wrap_angle(end_yaw - yaw)
            if end_dist <= self.goal_tol_m and abs(end_yaw_err) <= self.goal_tol_deg:
                with self._path_lock:
                    self._path = []
                    self._path_progress_s = 0.0
                self._send(0.0, 0.0)
                continue
            if end_dist <= max(self.goal_tol_m * 1.2, 0.035):
                self._send(0.0, 0.0, self._clamp(1.2 * end_yaw_err, self.max_w))
                time.sleep(0.05)
                continue

            lookahead_m = min(max(0.14, 2.0 * self.goal_tol_m, 0.22 * self.max_v), max(0.08, 0.55 * total_s))
            target_s = min(total_s, progress_s + lookahead_m)
            tx, ty, tyaw, heading, yaw_per_m = self._path_state_at(path, lengths, target_s)
            remaining_s = max(0.0, total_s - progress_s)
            cruise_v = self.max_v
            slow_scale = max(0.20, min(1.0, remaining_s / max(lookahead_m, 1e-6)))
            feed_v = cruise_v * slow_scale
            pos_kp = 1.4 + 0.8 * min(1.0, self.max_v / 0.7)
            desired_gx = feed_v * math.cos(heading) + pos_kp * (tx - px)
            desired_gy = feed_v * math.sin(heading) + pos_kp * (ty - py)
            speed = math.hypot(desired_gx, desired_gy)
            if speed > self.max_v:
                scale = self.max_v / speed
                desired_gx *= scale
                desired_gy *= scale

            cy, sy = math.cos(yaw), math.sin(yaw)
            vx = cy * desired_gx + sy * desired_gy
            vy = -sy * desired_gx + cy * desired_gy
            yaw_err = self._wrap_angle(tyaw - yaw)
            w = self._clamp(feed_v * yaw_per_m + 1.1 * yaw_err, self.max_w)
            with self._path_lock:
                if self._path:
                    self._path_progress_s = max(self._path_progress_s, progress_s)
            self._send(vx, vy, w)
            time.sleep(0.05)

    def _send(self, vx: float, vy: float = 0.0, vyaw: float = 0.0) -> None:
        if abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(vyaw) < 1e-4:
            if not self._motion_commanded:
                return
            self._motion_commanded = False
        else:
            self._motion_commanded = True
        self._cmd[1], self._cmd[2], self._cmd[3] = float(vx), float(vy), float(vyaw)
        self._cmd[0] = 1.0

    def _resize_history_rgb(self, rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb)
        if arr.shape[0] == self.history_height and arr.shape[1] == self.history_width:
            return np.ascontiguousarray(arr[..., :3]).astype(np.uint8)
        return cv2.resize(
            np.ascontiguousarray(arr[..., :3]).astype(np.uint8),
            (self.history_width, self.history_height),
            interpolation=cv2.INTER_AREA,
        )

    def _reset_history_samples(self) -> None:
        with self._history_lock:
            self._history_samples = []
            self._history_sent_count = 0

    def _record_history_sample(self, rgb: np.ndarray, timestamp_s: float) -> None:
        if self._origin is None:
            return
        with self._history_lock:
            if self._history_samples:
                last_ts = float(self._history_samples[-1].get("timestamp_s", 0.0))
                if timestamp_s - last_ts < (1.0 / self.history_fps) * 0.95:
                    return
            seq = len(self._history_samples)
        px, py, yaw = self._raw_pose()
        x_fwd, y_left, yaw_deg = self._model_pose_from_raw(px, py, yaw, self._origin)
        rgb_small = self._resize_history_rgb(rgb)
        rgb_b64 = encode_image(rgb_small, ext=".jpg", quality=88)
        if not rgb_b64:
            return
        sample = {
            "seq": int(seq),
            "timestamp_s": float(timestamp_s),
            "rgb": rgb_b64,
            "state_xyzyaw": [
                float(x_fwd),
                float(y_left),
                float(self.camera_height),
                float(yaw_deg),
            ],
            "x_forward": float(x_fwd),
            "y_left": float(y_left),
            "camera_height": float(self.camera_height),
            "yaw_deg": float(yaw_deg),
        }
        with self._history_lock:
            if seq == len(self._history_samples):
                self._history_samples.append(sample)

    def _consume_history_samples(self) -> list[dict[str, Any]]:
        with self._history_lock:
            new_samples = self._history_samples[self._history_sent_count :]
            self._history_sent_count = len(self._history_samples)
        return [dict(sample) for sample in new_samples]

    def close(self) -> None:
        self._ctrl_stop.set()
        self._capture_stop.set()
        self._send(0.0, 0.0)
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
        try:
            self._cam.stop()
        except Exception:
            pass
        if self._proc is not None:
            self._proc.terminate()


def build_simulator_client(**options: Any) -> Go2SimulatorClient:
    """Build the Go2 client from shared deploy options owned by this backend."""

    return Go2SimulatorClient(
        instruction=str(options.get("instruction") or "Move forward."),
        camera_height=float(options.get("camera_height", 0.42)),
        net_iface=str(options.get("go2_iface", "")),
        max_act_calls=int(options.get("max_act_calls", 200)),
        cam_width=int(options.get("cam_width", 640)),
        cam_height=int(options.get("cam_height", 480)),
        history_fps=float(options.get("history_fps", 10.0)),
        history_width=int(options.get("history_width", 480)),
        history_height=int(options.get("history_height", 270)),
        camera_views=options.get("go2_camera_views", "front"),
        server_current_view_names=options.get("server_current_view_names", ()),
        fourcam_map=str(options.get("go2_fourcam_map", "")),
        fourcam_width=int(options.get("go2_fourcam_width", 480)),
        fourcam_height=int(options.get("go2_fourcam_height", 270)),
        fourcam_fps=int(options.get("go2_fourcam_fps", 10)),
        fourcam_capture_mode=str(options.get("go2_fourcam_capture_mode", "auto")),
        action_execute_horizon=(
            int(options["action_execute_horizon"])
            if options.get("action_execute_horizon") is not None
            else None
        ),
    )
