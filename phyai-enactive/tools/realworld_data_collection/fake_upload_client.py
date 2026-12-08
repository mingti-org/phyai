#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.realworld_data_collection.fake_capture import FakeEpisodeRecorder  # noqa: E402


def wait_ready(base_url: str, timeout_s: float = 10.0) -> dict:
    deadline = time.time() + timeout_s
    last_exc = None
    while time.time() < deadline:
        try:
            resp = requests.get(f"{base_url}/api/state", timeout=1.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(0.2)
    raise RuntimeError(f"collector server not ready: {last_exc}")


def upload_episode(base_url: str, *, episode_index: int, duration_s: float, jpeg_quality: int, client_id: str) -> int:
    recorder = FakeEpisodeRecorder(target_fps=10, camera_width=640, camera_height=480)
    recorder.begin_episode(instruction=f"fake upload episode {episode_index}", episode_index=episode_index)
    deadline = time.monotonic() + duration_s
    sent = 0
    last_uploaded = -1
    while time.monotonic() < deadline:
        session = requests.get(f"{base_url}/api/session", timeout=2.0).json()
        if not session.get("running"):
            break
        status = recorder.status()
        frame_count = int(status.current_frame_count)
        while last_uploaded + 1 < frame_count:
            idx = last_uploaded + 1
            frame = recorder._frames[idx]  # test helper: fake recorder stores complete EpisodeFrame objects.
            bgr = np.ascontiguousarray(frame.rgb[..., ::-1])
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            if not ok:
                raise RuntimeError("failed to encode fake jpeg")
            state = np.asarray(frame.state, dtype=np.float32)
            yaw = math.atan2(2.0 * float(state[5]) * float(state[6]), 1.0 - 2.0 * float(state[5]) * float(state[5]))
            payload = {
                "client_id": client_id,
                "episode_index": int(session["episode_index"]),
                "frame_index": int(idx),
                "client_timestamp": time.time(),
                "state": state.astype(float).tolist(),
                "yaw_deg": math.degrees(yaw),
                "raw_odom": {"fake_index": idx},
                "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            }
            resp = requests.post(f"{base_url}/api/frame", json=payload, timeout=5.0)
            resp.raise_for_status()
            result = resp.json()
            if result.get("accepted"):
                sent += 1
            last_uploaded = idx
        time.sleep(0.02)
    recorder.abort_episode()
    return sent


def main() -> int:
    parser = argparse.ArgumentParser(description="Drive the upload collection server with synthetic Go2 frames.")
    parser.add_argument("--url", default="http://127.0.0.1:18181")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--duration-s", type=float, default=4.0)
    parser.add_argument("--instruction-prefix", default="Fake upload validation")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--client-id", default="fake-go2")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    print(json.dumps({"ready": wait_ready(base)}, ensure_ascii=False))
    saved = []
    for idx in range(int(args.episodes)):
        instruction = f"{args.instruction_prefix} #{idx}: move forward, turn left, stop near the door"
        resp = requests.post(f"{base}/api/start", json={"instruction": instruction}, timeout=5.0)
        resp.raise_for_status()
        started = resp.json()
        print(json.dumps({"start": started}, ensure_ascii=False))
        sent = upload_episode(
            base,
            episode_index=int(started["episode_index"]),
            duration_s=float(args.duration_s),
            jpeg_quality=int(args.jpeg_quality),
            client_id=str(args.client_id),
        )
        resp = requests.post(f"{base}/api/stop", json={}, timeout=30.0)
        resp.raise_for_status()
        stopped = resp.json()
        print(json.dumps({"stop": stopped, "sent": sent}, ensure_ascii=False))
        saved.append(stopped.get("saved", {}))
        time.sleep(0.2)
    print(json.dumps({"saved": saved}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
