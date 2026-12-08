#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import ctypes
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def yaw_to_quat_z_w(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return 0.0, 0.0, math.sin(half), math.cos(half)


class RealSenseRgb:
    def __init__(self, *, width: int = 640, height: int = 480, fps: int = 30, serial: str = ""):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = str(serial or "")
        self.pipeline = None

    def start(self) -> None:
        if self.pipeline is not None:
            return
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.pipeline.start(cfg)
        for _ in range(10):
            self.pipeline.wait_for_frames()

    def read(self, timeout_ms: int = 1000) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("RealSense pipeline is not started")
        frames = self.pipeline.wait_for_frames(timeout_ms)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense color frame missing")
        bgr = np.asanyarray(color.get_data())
        return np.ascontiguousarray(bgr[..., ::-1])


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


class Go2UploadClient:
    def __init__(
        self,
        *,
        server_url: str,
        iface: str,
        client_id: str,
        camera_width: int,
        camera_height: int,
        camera_fps: int,
        camera_serial: str,
        jpeg_quality: int,
        preview_width: int,
        preview_height: int,
        preview_quality: int,
        preview_fps: float,
        poll_s: float,
    ):
        self.server_url = server_url.rstrip("/")
        self.iface = iface
        self.client_id = client_id
        self.jpeg_quality = int(jpeg_quality)
        self.preview_width = int(preview_width)
        self.preview_height = int(preview_height)
        self.preview_quality = int(preview_quality)
        self.preview_fps = float(preview_fps)
        self.poll_s = float(poll_s)
        self.camera = RealSenseRgb(
            width=camera_width,
            height=camera_height,
            fps=camera_fps,
            serial=camera_serial,
        )
        self._odom = mp.Array(ctypes.c_double, 9, lock=False)
        self._odom_proc: mp.Process | None = None
        self._origin: tuple[float, float, float] | None = None
        self._episode_index: int | None = None
        self._frame_index = 0
        self._last_preview_t = 0.0

    def start_devices(self) -> None:
        if self._odom_proc is None or not self._odom_proc.is_alive():
            self._odom_proc = mp.Process(target=_unitree_odom_process, args=(self._odom, self.iface), daemon=True)
            self._odom_proc.start()
        self.camera.start()

    def wait_until_ready(self, timeout_s: float = 8.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._odom[0] > 0.5:
                return
            time.sleep(0.05)
        raise RuntimeError("no Unitree odometry from rt/sportmodestate; check Go2 network iface")

    def run(self) -> None:
        self.start_devices()
        self.wait_until_ready()
        print(f"[go2-upload-client] ready; polling {self.server_url}/api/session", flush=True)
        while True:
            try:
                session = self._get_session()
                if bool(session.get("running")):
                    self._run_episode(session)
                else:
                    self._send_idle_preview(max_hz=self.preview_fps)
                    self._clear_episode()
                    time.sleep(self.poll_s)
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[go2-upload-client] error: {exc}", flush=True)
                time.sleep(max(0.5, self.poll_s))

    def _get_session(self) -> dict[str, Any]:
        resp = requests.get(f"{self.server_url}/api/session", params={"client_id": self.client_id}, timeout=2.0)
        resp.raise_for_status()
        return resp.json()

    def _run_episode(self, session: dict[str, Any]) -> None:
        episode_index = int(session["episode_index"])
        target_fps = int(session.get("target_fps") or 10)
        if self._episode_index != episode_index:
            px, py, yaw = self.raw_pose()
            self._origin = (px, py, yaw)
            self._episode_index = episode_index
            self._frame_index = 0
            print(
                f"[go2-upload-client] start episode_{episode_index:06d}: {session.get('instruction', '')}",
                flush=True,
            )
        period = 1.0 / max(1, target_fps)
        next_t = time.monotonic()
        while True:
            fresh = self._get_session()
            if not bool(fresh.get("running")) or int(fresh.get("episode_index", -1)) != episode_index:
                print(f"[go2-upload-client] stop episode_{episode_index:06d}", flush=True)
                self._clear_episode()
                return
            payload = self._capture_payload(episode_index)
            try:
                resp = requests.post(f"{self.server_url}/api/frame", json=payload, timeout=5.0)
                resp.raise_for_status()
                result = resp.json()
                if not result.get("accepted", False) and result.get("reason") == "not recording":
                    self._clear_episode()
                    return
            except Exception as exc:  # noqa: BLE001
                print(f"[go2-upload-client] upload failed frame={self._frame_index}: {exc}", flush=True)
            self._frame_index += 1
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()

    def _capture_payload(self, episode_index: int) -> dict[str, Any]:
        rgb = self.camera.read(timeout_ms=1000)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("failed to encode jpeg")
        state, rel = self.state_7d()
        px, py, yaw = self.raw_pose()
        return {
            "client_id": self.client_id,
            "episode_index": int(episode_index),
            "frame_index": int(self._frame_index),
            "client_timestamp": time.time(),
            "state": state.astype(float).tolist(),
            "yaw_deg": math.degrees(rel[2]),
            "raw_odom": {
                "x": px,
                "y": py,
                "yaw_rad": yaw,
                "odom_timestamp": float(self._odom[8]),
            },
            "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        }

    def _send_idle_preview(self, *, max_hz: float) -> None:
        now = time.monotonic()
        if now - self._last_preview_t < 1.0 / max(0.1, max_hz):
            return
        self._last_preview_t = now
        try:
            rgb = self.camera.read(timeout_ms=1000)
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            preview = cv2.resize(bgr, (self.preview_width, self.preview_height), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, self.preview_quality])
            if not ok:
                raise RuntimeError("failed to encode preview jpeg")
            x, y, yaw = self.episode_pose()
            payload = {
                "client_id": self.client_id,
                "client_timestamp": time.time(),
                "latest_pose": [round(float(x), 4), round(float(y), 4), round(math.degrees(yaw), 2)],
                "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            }
            resp = requests.post(f"{self.server_url}/api/preview", json=payload, timeout=3.0)
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            print(f"[go2-upload-client] preview upload failed: {exc}", flush=True)

    def raw_pose(self) -> tuple[float, float, float]:
        px, py = float(self._odom[1]), float(self._odom[2])
        qw, qz = float(self._odom[4]), float(self._odom[7])
        yaw = math.atan2(2.0 * qz * qw, 1.0 - 2.0 * qz * qz)
        return px, py, yaw

    def episode_pose(self) -> tuple[float, float, float]:
        px, py, yaw = self.raw_pose()
        if self._origin is None:
            return 0.0, 0.0, 0.0
        ox, oy, oyaw = self._origin
        dx, dy = px - ox, py - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        x_fwd = c * dx - s * dy
        y_left = s * dx + c * dy
        rel_yaw = (yaw - oyaw + math.pi) % (2.0 * math.pi) - math.pi
        return x_fwd, y_left, rel_yaw

    def state_7d(self) -> tuple[np.ndarray, tuple[float, float, float]]:
        x_fwd, y_left, rel_yaw = self.episode_pose()
        qx, qy, qz, qw = yaw_to_quat_z_w(rel_yaw)
        state = np.asarray([x_fwd, y_left, 0.0, qx, qy, qz, qw], dtype=np.float32)
        return state, (x_fwd, y_left, rel_yaw)

    def _clear_episode(self) -> None:
        self._origin = None
        self._episode_index = None
        self._frame_index = 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the Go2-side RGB+odom upload client for the collection server.")
    p.add_argument("--server-url", required=True, help="collection server base URL, e.g. http://172.29.0.6:18181")
    p.add_argument("--go2-iface", default="eth0")
    p.add_argument("--client-id", default="go2")
    p.add_argument("--camera-width", type=int, default=640)
    p.add_argument("--camera-height", type=int, default=480)
    p.add_argument("--camera-fps", type=int, default=30)
    p.add_argument("--camera-serial", default="")
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--preview-width", type=int, default=320)
    p.add_argument("--preview-height", type=int, default=240)
    p.add_argument("--preview-quality", type=int, default=45)
    p.add_argument("--preview-fps", type=float, default=8.0)
    p.add_argument("--poll-s", type=float, default=0.25)
    return p


def main() -> int:
    args = _build_parser().parse_args()
    client = Go2UploadClient(
        server_url=args.server_url,
        iface=args.go2_iface,
        client_id=args.client_id,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        camera_serial=args.camera_serial,
        jpeg_quality=args.jpeg_quality,
        preview_width=args.preview_width,
        preview_height=args.preview_height,
        preview_quality=args.preview_quality,
        preview_fps=args.preview_fps,
        poll_s=args.poll_s,
    )
    client.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
