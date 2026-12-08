from __future__ import annotations

import ctypes
import math
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass

import numpy as np

from tools.realworld_data_collection.lerobot_format import (
    EpisodeFrame,
    yaw_to_quat_z_w,
)


def _unitree_odom_process(odom_shm, iface: str) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    ChannelFactoryInitialize(0, iface) if iface else ChannelFactoryInitialize(0)

    def on_state(msg: SportModeState_) -> None:
        odom_shm[1], odom_shm[2], odom_shm[3] = msg.position[0], msg.position[1], msg.position[2]
        q = msg.imu_state.quaternion
        odom_shm[4], odom_shm[5], odom_shm[6], odom_shm[7] = q[0], q[1], q[2], q[3]
        odom_shm[8] = time.time()
        odom_shm[0] = 1.0

    sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    sub.Init(on_state, 10)
    while True:
        time.sleep(0.1)


class RealSenseRgb:
    def __init__(self, *, width: int = 640, height: int = 480, fps: int = 30, serial: str = ""):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = str(serial or "")
        self.pipeline = None
        self.intrinsics = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.pipeline is not None:
            return
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        profile = self.pipeline.start(cfg)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = [float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy)]
        for _ in range(10):
            self.pipeline.wait_for_frames()

    def read(self, timeout_ms: int = 1000) -> np.ndarray:
        with self._lock:
            if self.pipeline is None:
                raise RuntimeError("RealSense pipeline is not started")
            frames = self.pipeline.wait_for_frames(timeout_ms)
            color = frames.get_color_frame()
            if not color:
                raise RuntimeError("RealSense color frame missing")
            bgr = np.asanyarray(color.get_data())
            return np.ascontiguousarray(bgr[..., ::-1])

    def stop(self) -> None:
        with self._lock:
            if self.pipeline is not None:
                self.pipeline.stop()
                self.pipeline = None


@dataclass
class CaptureStatus:
    running: bool
    armed_instruction: str
    current_episode_index: int | None
    current_frame_count: int
    last_error: str
    odom_ready: bool
    camera_ready: bool
    latest_pose: list[float]


class Go2EpisodeRecorder:
    """Record RGB + Unitree odom at fixed 10 FPS while the robot is teleoperated."""

    def __init__(
        self,
        *,
        iface: str = "",
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: int = 30,
        target_fps: int = 10,
        camera_serial: str = "",
        z_m: float = 0.0,
    ):
        self.iface = iface
        self.target_fps = int(target_fps)
        self.z_m = float(z_m)
        self.camera = RealSenseRgb(
            width=camera_width,
            height=camera_height,
            fps=camera_fps,
            serial=camera_serial,
        )
        self._odom = mp.Array(ctypes.c_double, 9, lock=False)
        self._odom_proc: mp.Process | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frames: list[EpisodeFrame] = []
        self._origin: tuple[float, float, float] | None = None
        self._instruction = ""
        self._episode_index: int | None = None
        self._last_error = ""
        self._camera_ready = False

    def start_devices(self) -> None:
        if self._odom_proc is None or not self._odom_proc.is_alive():
            self._odom_proc = mp.Process(
                target=_unitree_odom_process,
                args=(self._odom, self.iface),
                daemon=True,
            )
            self._odom_proc.start()
        self.camera.start()
        self._camera_ready = True

    def wait_until_ready(self, timeout_s: float = 8.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._odom[0] > 0.5:
                return
            time.sleep(0.05)
        raise RuntimeError("no Unitree odometry from rt/sportmodestate; check Go2 network iface")

    def begin_episode(self, *, instruction: str, episode_index: int) -> None:
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("instruction is required before recording")
        self.start_devices()
        self.wait_until_ready()
        px, py, yaw = self.raw_pose()
        with self._lock:
            if self.is_running_locked():
                raise RuntimeError("an episode is already recording")
            self._frames = []
            self._origin = (px, py, yaw)
            self._instruction = instruction
            self._episode_index = int(episode_index)
            self._last_error = ""
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()

    def stop_episode(self) -> list[EpisodeFrame]:
        with self._lock:
            thread = self._thread
        if thread is not None:
            self._stop_event.set()
            thread.join(timeout=3.0)
        with self._lock:
            frames = list(self._frames)
            self._thread = None
            self._stop_event.clear()
        return frames

    def abort_episode(self) -> None:
        self.stop_episode()
        with self._lock:
            self._frames = []
            self._instruction = ""
            self._episode_index = None

    def latest_rgb(self) -> np.ndarray | None:
        try:
            return self.camera.read(timeout_ms=100)
        except Exception:
            return None

    def status(self) -> CaptureStatus:
        with self._lock:
            running = self.is_running_locked()
            frame_count = len(self._frames)
            instr = self._instruction
            episode_index = self._episode_index
            last_error = self._last_error
        x, y, yaw = self.episode_pose()
        return CaptureStatus(
            running=running,
            armed_instruction=instr,
            current_episode_index=episode_index,
            current_frame_count=frame_count,
            last_error=last_error,
            odom_ready=bool(self._odom[0] > 0.5),
            camera_ready=bool(self._camera_ready),
            latest_pose=[round(x, 4), round(y, 4), round(math.degrees(yaw), 2)],
        )

    def raw_pose(self) -> tuple[float, float, float]:
        px, py = float(self._odom[1]), float(self._odom[2])
        qw, qz = float(self._odom[4]), float(self._odom[7])
        yaw = math.atan2(2.0 * qz * qw, 1.0 - 2.0 * qz * qz)
        return px, py, yaw

    def episode_pose(self) -> tuple[float, float, float]:
        with self._lock:
            origin = self._origin
        px, py, yaw = self.raw_pose()
        if origin is None:
            return 0.0, 0.0, 0.0
        ox, oy, oyaw = origin
        dx, dy = px - ox, py - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        x_fwd = c * dx - s * dy
        y_left = s * dx + c * dy
        rel_yaw = (yaw - oyaw + math.pi) % (2.0 * math.pi) - math.pi
        return x_fwd, y_left, rel_yaw

    def state_7d(self) -> np.ndarray:
        x_fwd, y_left, rel_yaw = self.episode_pose()
        qx, qy, qz, qw = yaw_to_quat_z_w(rel_yaw)
        return np.asarray([x_fwd, y_left, self.z_m, qx, qy, qz, qw], dtype=np.float32)

    def _record_loop(self) -> None:
        period = 1.0 / max(1, self.target_fps)
        next_t = time.monotonic()
        while not self._stop_event.is_set():
            try:
                rgb = self.camera.read(timeout_ms=1000)
                state = self.state_7d()
                px, py, yaw = self.raw_pose()
                frame = EpisodeFrame(
                    rgb=rgb,
                    timestamp=time.time(),
                    state=state,
                    raw_odom={
                        "x": px,
                        "y": py,
                        "yaw_rad": yaw,
                        "odom_timestamp": float(self._odom[8]),
                    },
                )
                with self._lock:
                    self._frames.append(frame)
                    self._last_error = ""
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = str(exc)
                time.sleep(0.05)
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()

    def is_running_locked(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self.abort_episode()
        try:
            self.camera.stop()
        except Exception:
            pass
        if self._odom_proc is not None:
            self._odom_proc.terminate()
            self._odom_proc = None
