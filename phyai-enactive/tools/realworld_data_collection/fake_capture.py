from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from tools.realworld_data_collection.lerobot_format import EpisodeFrame, yaw_to_quat_z_w


@dataclass
class FakeStatus:
    running: bool
    armed_instruction: str
    current_episode_index: int | None
    current_frame_count: int
    last_error: str
    odom_ready: bool
    camera_ready: bool
    latest_pose: list[float]


class _FakeCamera:
    def __init__(self, width: int = 640, height: int = 480):
        self.width = int(width)
        self.height = int(height)
        self.intrinsics = [388.1910400390625, 388.1910400390625, (self.width - 1) / 2.0, (self.height - 1) / 2.0]


class FakeEpisodeRecorder:
    """Device-free recorder with the same public API as Go2EpisodeRecorder."""

    def __init__(self, *, target_fps: int = 10, camera_width: int = 640, camera_height: int = 480):
        self.target_fps = int(target_fps)
        self.camera = _FakeCamera(camera_width, camera_height)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frames: list[EpisodeFrame] = []
        self._instruction = ""
        self._episode_index: int | None = None
        self._latest_pose = (0.0, 0.0, 0.0)
        self._t0 = 0.0

    def start_devices(self) -> None:
        return

    def wait_until_ready(self, timeout_s: float = 0.0) -> None:
        return

    def begin_episode(self, *, instruction: str, episode_index: int) -> None:
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("instruction is required before recording")
        with self._lock:
            if self.is_running_locked():
                raise RuntimeError("an episode is already recording")
            self._frames = []
            self._instruction = instruction
            self._episode_index = int(episode_index)
            self._latest_pose = (0.0, 0.0, 0.0)
            self._t0 = time.monotonic()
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
            self._latest_pose = (0.0, 0.0, 0.0)

    def latest_rgb(self) -> np.ndarray | None:
        with self._lock:
            n = len(self._frames)
            instruction = self._instruction
        return self._render_frame(max(0, n), instruction)

    def status(self) -> FakeStatus:
        with self._lock:
            running = self.is_running_locked()
            n = len(self._frames)
            instr = self._instruction
            episode_index = self._episode_index
            x, y, yaw = self._latest_pose
        return FakeStatus(
            running=running,
            armed_instruction=instr,
            current_episode_index=episode_index,
            current_frame_count=n,
            last_error="",
            odom_ready=True,
            camera_ready=True,
            latest_pose=[round(x, 4), round(y, 4), round(math.degrees(yaw), 2)],
        )

    def _record_loop(self) -> None:
        period = 1.0 / max(1, self.target_fps)
        next_t = time.monotonic()
        idx = 0
        while not self._stop_event.is_set():
            with self._lock:
                instruction = self._instruction
            x, y, yaw = self._pose_at_index(idx)
            qx, qy, qz, qw = yaw_to_quat_z_w(yaw)
            state = np.asarray([x, y, 0.0, qx, qy, qz, qw], dtype=np.float32)
            frame = EpisodeFrame(
                rgb=self._render_frame(idx, instruction),
                timestamp=time.time(),
                state=state,
                raw_odom={"fake_index": idx, "x": x, "y": y, "yaw_rad": yaw},
            )
            with self._lock:
                self._frames.append(frame)
                self._latest_pose = (x, y, yaw)
            idx += 1
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()

    @staticmethod
    def _pose_at_index(idx: int) -> tuple[float, float, float]:
        t = idx / 10.0
        if t < 1.5:
            return 0.60 * t, 0.0, 0.0
        dt = t - 1.5
        yaw = min(math.radians(55.0), math.radians(32.0) * dt)
        x = 0.90 + 0.55 * dt * math.cos(0.5 * yaw)
        y = 0.02 + 0.55 * dt * math.sin(0.5 * yaw)
        return x, y, yaw

    def _render_frame(self, idx: int, instruction: str) -> np.ndarray:
        h, w = self.camera.height, self.camera.width
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (38, 42, 48)
        cv2.rectangle(img, (0, int(h * 0.56)), (w, h), (68, 72, 76), -1)
        for x in range(0, w, 80):
            cv2.line(img, (x, int(h * 0.56)), (x + 80, h), (94, 98, 102), 1)
        for y in range(int(h * 0.6), h, 45):
            cv2.line(img, (0, y), (w, y), (88, 92, 96), 1)
        cv2.rectangle(img, (int(w * 0.68), int(h * 0.22)), (int(w * 0.86), int(h * 0.58)), (95, 122, 126), -1)
        cv2.rectangle(img, (int(w * 0.69), int(h * 0.24)), (int(w * 0.85), int(h * 0.58)), (32, 38, 42), 3)
        cx = int(90 + (idx * 9) % max(1, w - 180))
        cv2.circle(img, (cx, int(h * 0.70)), 22, (70, 160, 210), -1)
        cv2.putText(img, f"fake Go2 10FPS frame {idx:03d}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2)
        cv2.putText(img, instruction[:58], (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 180), 1)
        return img

    def is_running_locked(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self.abort_episode()
