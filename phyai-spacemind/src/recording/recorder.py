"""Everything a mission saw and everything it said, kept beside its run file.

A run JSON says what the mission decided. It does not say what the pictures looked like, and
it deliberately drops the prompts (mission.py strips them: they are thousands of characters
each). This module records the rest, so a failed mission can be watched, not only read:

* **video** -- one MP4 per camera. Continuous video follows simulation timestamps;
  ``environment.json`` maps original capture IDs onto the encoded timeline. Observation-only
  video uses nominal :data:`FPS`, with true wall times in ``frames.csv``.
* **calls.jsonl** -- one line per model call of every role, with the whole prompt, the whole
  reply, the tokens, the seconds, and the file names of the DOWNSCALED pictures that call
  actually sent.
* **images/** -- those pictures, named by content, so the same frame sent to three roles is
  stored once.
* **events.jsonl**, **evidence.jsonl**, **notes.json** -- the mission's event stream as the
  page shows it, the EvidenceLog rows nothing else writes out, and the summariser's notes.

Observation-only recording buffers the JPEG the adapter already encoded. Continuous
recording compresses every control tick to JPEG in memory; its measured capture overhead
is reported separately. MP4 encoding runs in :meth:`MissionRecorder.finish`, after the
mission has stopped and its clock has been read.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.contracts.recording import RecordedImage, with_source

#: The MP4's nominal frame rate. The real frames are not evenly spaced -- ``frames.csv`` has
#: the wall time of each one, and is the record to read for timing.
FPS = 4.0


def simulation_frame_indices(times: Sequence[float], fps: float) -> List[int]:
    """Hold captured frames on a uniform video clock without changing simulation speed.

    Times are relative to the first environment observation. Keep source-frame IDs
    independent of encoded frame numbers; the final observation gets one video frame.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video fps must be finite and positive")
    if not times:
        return []
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Video timestamps must be finite and nonnegative")
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("Simulation timestamps must not go backwards")
    indices = []
    source = 0
    # Subtracting/accumulating a large monotonic clock introduces sub-microsecond
    # noise. Use the same one-microsecond tolerance for frame count and selection.
    tolerance_s = 1e-6
    for tick in range(max(0, math.ceil((times[-1] - tolerance_s) * fps)) + 1):
        while source + 1 < len(times) and times[source + 1] <= tick / fps + tolerance_s:
            source += 1
        indices.append(source)
    return indices


#: Where the web server records every mission and subgoal it drives, one directory each,
#: outside the repository: ~/storm-runs unless STORM_RECORD_ROOT moves it ("off" turns it off).
#: At 256 px an observation of three cameras is about 140 KB (colour and 16-bit depth), so a
#: mission comes to about 15-30 MB.
RECORD_ROOT = os.path.join(os.path.expanduser("~"), "storm-runs")


def _complain(recorder: Any, what: str, exc: Exception) -> None:
    """A recording failure logs to stderr and records the problem without killing the mission."""
    message = f"recording: {what} failed: {type(exc).__name__}: {exc}"
    if hasattr(recorder, "problems"):
        recorder.problems.append(message)
    print(message, file=sys.stderr)


def create_session_recorder(kind: str) -> Optional["MissionRecorder"]:
    """Create a session recorder without mutating any VLM global state (inject explicitly)."""
    root = os.environ.get("STORM_RECORD_ROOT", RECORD_ROOT)
    if not root or root.strip().lower() == "off":
        return None
    try:
        return MissionRecorder(
            os.path.join(root, time.strftime("%Y%m%d-%H%M%S-") + kind), video=False
        )
    except OSError:
        return None


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def directory_bytes(directory: str) -> int:
    """How much one recording came to, on disk."""
    total = 0
    for root, _, names in os.walk(directory):
        total += sum(_size(os.path.join(root, name)) for name in names)
    return total


class MissionRecorder:
    """One mission's recording. Not reused: one directory, one mission, one process."""

    def __init__(
        self,
        directory: str,
        fps: float = FPS,
        video: bool = True,
        *,
        live_frame_interval_s: float = 0.5,
        live_status_interval_s: float = 0.5,
    ):
        self.directory = os.path.abspath(directory)
        self.fps = float(fps)
        self.want_video = bool(video)
        os.makedirs(self.directory, exist_ok=True)
        self.images_dir = os.path.join(self.directory, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._finish_lock = threading.Lock()
        self._finish_summary: Optional[Dict[str, Any]] = None
        self._frames: List[Dict[str, Any]] = []  # camera, jpeg, w, h, t, subgoal, cycle
        self._calls = 0
        self._images = 0
        self._events = 0
        self._task = ""
        self._subgoal = ""
        self._cycle: Optional[int] = None
        self._started = time.time()
        self._calls_path = os.path.join(self.directory, "calls.jsonl")
        self._events_path = os.path.join(self.directory, "events.jsonl")
        self.problems: List[str] = []
        self._environment_frames = []
        self._environment_index = []
        self._environment_fps = None
        self._environment_capture_s = 0.0
        self._control_step = None
        self._controls = 0
        self._live_dir = os.path.join(self.directory, "live")
        self._live_frame_interval_s = float(live_frame_interval_s)
        self._live_status_interval_s = float(live_status_interval_s)
        self._last_live_frame_t: Dict[str, float] = {}
        self._last_live_status_t = 0.0
        self._live_cameras: List[str] = []
        self._active_calls: Dict[int, Dict[str, Any]] = {}
        self._call_seq = 0
        self._last_tick: Optional[int] = None
        self._finished = False

    # ------------------------------------------------------------------ where we are

    def set_task(self, task: str) -> None:
        """Record the active mission instruction immediately for live monitors."""
        with self._lock:
            self._task = str(task or "").strip()
        self._flush_live_status(force=True)

    def on_event(self, event: Dict[str, Any]) -> None:
        """The mission's own event stream: filed, and read for which subgoal and cycle the
        frames and calls that follow belong to."""
        name = (event or {}).get("event")
        with self._lock:
            if name == "subgoal_start":
                self._subgoal, self._cycle = event.get("name") or "", None
            elif name == "proposed":
                self._cycle = event.get("cycle")
            elif name == "step_start":
                self._control_step = {
                    key: event.get(key)
                    for key in ("label", "source_call", "delta", "step")
                }
            elif name in ("step_end", "step_error", "subgoal_end", "finished"):
                self._control_step = None
                if name == "finished":
                    self._finished = True
            self._events += 1
        self._append(self._events_path, dict(event or {}, t=time.time()))
        if name in (
            "subgoal_start",
            "proposed",
            "step_start",
            "step_end",
            "step_error",
            "finished",
        ):
            self._flush_live_status(force=True)

    def on_call_start(self, role: str, detail: str = "", thinking: bool = False) -> int:
        """Record an in-flight VLM call so live monitors can show which role is inferring."""
        with self._lock:
            self._call_seq += 1
            token = self._call_seq
            self._active_calls[token] = {
                "role": str(role or "model"),
                "detail": str(detail or ""),
                "thinking": bool(thinking),
                "started_at": time.time(),
            }
        self._flush_live_status(force=True)
        return token

    def on_call_end(self, token: int) -> None:
        with self._lock:
            self._active_calls.pop(token, None)
        self._flush_live_status(force=True)

    def _write_live_frame(self, camera: str, jpeg: bytes) -> None:
        if not jpeg or not camera:
            return
        safe_cam = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(camera)
        )
        if not safe_cam:
            return
        now = time.monotonic()
        with self._lock:
            if (
                now - self._last_live_frame_t.get(safe_cam, 0.0)
            ) < self._live_frame_interval_s:
                return
            self._last_live_frame_t[safe_cam] = now
            if safe_cam not in self._live_cameras:
                self._live_cameras.append(safe_cam)
        try:
            os.makedirs(self._live_dir, exist_ok=True)
            dst = os.path.join(self._live_dir, safe_cam + ".jpg")
            tmp = "{}.{}.tmp".format(dst, threading.get_ident())
            with open(tmp, "wb") as handle:
                handle.write(jpeg)
            os.replace(tmp, dst)
        except OSError:
            pass

    def _flush_live_status(self, force: bool = False) -> None:
        now_mono = time.monotonic()
        now_wall = time.time()
        with self._lock:
            if (
                not force
                and (now_mono - self._last_live_status_t) < self._live_status_interval_s
            ):
                return
            self._last_live_status_t = now_mono
            active = sorted(self._active_calls.values(), key=lambda x: x["started_at"])
            step = (
                dict(self._control_step)
                if isinstance(self._control_step, dict)
                else None
            )
            task = self._task
            subgoal = self._subgoal
            cycle = self._cycle
            tick = self._last_tick
            calls = self._calls
            cameras = list(self._live_cameras)
            started = self._started
            finished = self._finished

        action_label = str((step or {}).get("label") or "").strip()
        primary_roles = [a for a in active if a["role"] in ("planner", "executor")]
        lead = primary_roles[0] if primary_roles else (active[0] if active else None)
        if finished:
            phase, phase_label = "finished", "已完成"
        elif step is not None:
            phase = "executing"
            phase_label = "执行中" + (f" · {action_label}" if action_label else "")
        elif lead is not None:
            phase = "inferring"
            role_txt = lead["role"] + (
                f" ({lead['detail']})" if lead.get("detail") else ""
            )
            phase_label = f"推理中 · {role_txt}"
        else:
            phase, phase_label = "observing", "观测 / 准备中"

        payload = {
            "phase": phase,
            "phase_label": phase_label,
            "active_roles": active,
            "action_label": action_label,
            "task": task,
            "subgoal": subgoal,
            "cycle": cycle,
            "tick": tick,
            "calls": calls,
            "cameras": cameras,
            "started_at": started,
            "updated_at": now_wall,
        }
        try:
            os.makedirs(self._live_dir, exist_ok=True)
            dst = os.path.join(self._live_dir, "status.json")
            tmp = "{}.{}.tmp".format(dst, threading.get_ident())
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            os.replace(tmp, dst)
        except OSError:
            pass

    def on_policy_step(self, request, execution):
        """Persist every requested/applied target in a batch, including its receipt."""
        self._append(
            os.path.join(self.directory, "policy-steps.jsonl"),
            dict(t=time.time(), request=request, execution=execution),
        )

    def on_control(
        self,
        action,
        requested_delta,
        scale,
        before,
        after,
        tick,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """The exact env.step input; frame N is the resulting state of this action."""
        with self._lock:
            self._controls += 1
            if tick is not None:
                self._last_tick = int(tick)
            row = {
                "n": self._controls,
                "t": time.time(),
                "tick": tick,
                "subgoal": self._subgoal,
                "cycle": self._cycle,
                "execution": self._control_step,
                "from_frame": before.get("frame") if before else None,
                "frame": after.get("frame") if after else None,
                "video_time": after.get("video_time") if after else None,
                "action": list(action),
                "requested_delta": list(requested_delta),
                "controller_scale": list(scale),
                "applied_delta": [a * s for a, s in zip(action[:6], scale)],
            }
            if metadata:
                row.update(metadata)
        self._append(os.path.join(self.directory, "controls.jsonl"), row)
        self._flush_live_status(force=False)

    # ------------------------------------------------------------------ pictures

    def on_environment(self, images, capture_t, wall_s, fps):
        """Every simulator control tick, already rendered by env.step; no extra rendering.

        Compress to memory now; encode MP4 after the mission clock has stopped.
        ``fps`` is the video sampling rate, not an estimate from action chunk size.
        The source identity is independent of image contents and model request completion.
        """
        import io
        from PIL import Image

        started = time.monotonic()
        shots = []
        for camera, rgb in images.items():
            buffer = io.BytesIO()
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
                buffer, format="JPEG", quality=85
            )
            jpg = buffer.getvalue()
            shots.append({"camera": "env-" + camera, "jpeg": jpg})
            self._write_live_frame(str(camera), jpg)
        elapsed = time.monotonic() - started
        with self._lock:
            frame = len(self._environment_index)
            origin = self._environment_index[0]["capture_t"] if frame else capture_t
            video_time = round(float(capture_t) - float(origin), 9)
            source = {
                "frame": frame,
                "video_time": video_time,
                "capture_t": capture_t,
                "wall_s": wall_s,
            }
            for shot in shots:
                shot["video_time"] = video_time
            self._environment_frames.extend(shots)
            self._environment_index.append(source)
            self._environment_fps = fps
            self._environment_capture_s += elapsed
        return source

    def on_frame(
        self,
        camera: str,
        jpeg: bytes,
        width: int = 0,
        height: int = 0,
        t: Optional[float] = None,
    ) -> None:
        """One rendered camera frame, as the JPEG the adapter had already made of it."""
        if not jpeg:
            return
        self._write_live_frame(str(camera), bytes(jpeg))
        with self._lock:
            # Two clocks: see ``_write_frames_csv``.
            self._frames.append(
                {
                    "camera": str(camera),
                    "jpeg": bytes(jpeg),
                    "width": int(width),
                    "height": int(height),
                    "wall": time.time(),
                    "t": None if t is None else float(t),
                    "subgoal": self._subgoal,
                    "cycle": self._cycle,
                }
            )

    def on_camera(
        self, camera: str, frame: Dict[str, Any], tool=None, flange=None
    ) -> None:
        """One camera of one observation as the harness measured it: its pictures (colour and
        depth, stored under their digests), the calibration they were measured with and the
        tool and flange poses at that moment (4x4, base frame), one line of ``cameras.jsonl``
        -- enough to redo any back-projection offline."""
        import base64

        import numpy as np

        try:
            row: Dict[str, Any] = {
                "t": time.time(),
                "camera": camera,
                "subgoal": self._subgoal,
                "cycle": self._cycle,
            }
            for key in ("rgb_jpeg", "depth_png16"):
                if frame.get(key):
                    row[key] = self._save_image(
                        base64.b64decode(frame[key]),
                        ".jpg" if key == "rgb_jpeg" else ".png",
                    )
            row.update(
                {
                    key: frame.get(key)
                    for key in (
                        "intrinsic",
                        "cam2base",
                        "width",
                        "height",
                        "timestamp",
                        "depth_scale",
                        "depth_min_range_m",
                        "depth_floor_band_share",
                        "depth_width",
                        "depth_height",
                        "recording_source",
                    )
                    if frame.get(key) is not None
                }
            )
            for key, pose in (("tool", tool), ("flange", flange)):
                if pose is not None:
                    matrix = np.eye(4)
                    matrix[:3, :3], matrix[:3, 3] = pose.rotation, pose.position_m
                    row[key] = matrix.round(6).tolist()
            self._append(os.path.join(self.directory, "cameras.jsonl"), row)
        except Exception as exc:
            _complain(self, "a camera frame", exc)

    # ------------------------------------------------------------------ model calls

    def on_call(
        self,
        role: str,
        url: str,
        prompt: str,
        system: Optional[str],
        images: Sequence[bytes],
        reply: Any,
        latency_s: float = 0.0,
        image_sources=None,
        request_started=None,
    ) -> int:
        """One request and its reply, whole. ``images`` are the DOWNSCALED JPEG bytes the
        call put on the wire -- exactly what the model saw, not what was rendered."""
        names = [self._save_image(blob) for blob in (images or [])]
        row: Dict[str, Any] = {
            "n": 0,
            "t": time.time(),
            "role": role,
            "url": url,
            "subgoal": self._subgoal,
            "cycle": self._cycle,
            "latency_s": round(float(latency_s), 3),
            "prompt": prompt or "",
            "system": system or "",
            "images": names,
            "image_sources": list(image_sources or [None] * len(names)),
            "request_started": request_started,
        }
        for field in (
            "ok",
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "salvaged_from",
            "error",
            "finish_reason",
            "routing",
        ):
            value = getattr(reply, field, None)
            if value is not None:
                row[field] = value
        row["reply_text"] = getattr(reply, "text", "") or ""
        row["reply_json"] = getattr(reply, "data", None)
        with self._lock:
            self._calls += 1
            row["n"] = self._calls
            if isinstance(row.get("routing"), dict):
                row["routing"] = dict(row["routing"], call_id=row["n"])
        self._append(self._calls_path, row)
        return row["n"]

    def _save_image(self, blob: bytes, suffix: str = ".jpg") -> str:
        """Store one JPEG under its own digest, so a frame sent to three roles is one file."""
        if not blob:
            return ""
        name = hashlib.sha1(blob).hexdigest()[:16] + suffix
        path = os.path.join(self.images_dir, name)
        try:
            if not os.path.exists(path):
                with open(path, "wb") as handle:
                    handle.write(blob)
                with self._lock:
                    self._images += 1
        except Exception as exc:
            _complain(self, "an image", exc)
        return name

    # ------------------------------------------------------------------ the rest

    def write_evidence(self, rows: Sequence[Any]) -> None:
        """The EvidenceLog the mission kept: its own record of what happened."""
        path = os.path.join(self.directory, "evidence.jsonl")
        with open(path, "w") as handle:
            for row in rows or []:
                as_dict = row.model_dump() if hasattr(row, "model_dump") else dict(row)
                handle.write(json.dumps(as_dict, default=str) + "\n")

    def write_json(self, name: str, payload: Any) -> None:
        with open(os.path.join(self.directory, name), "w") as handle:
            json.dump(payload, handle, indent=1, default=str)

    def _append(self, path: str, row: Dict[str, Any]) -> None:
        try:
            line = json.dumps(row, default=str)
            with self._lock:
                with open(path, "a") as handle:
                    handle.write(line + "\n")
        except Exception as exc:
            _complain(self, os.path.basename(path), exc)

    # ------------------------------------------------------------------ closing up

    def finish(self) -> Dict[str, Any]:
        """Write the videos and the frame index. Safe to call twice or concurrently; never raises."""
        with self._finish_lock:
            if self._finish_summary is not None:
                return dict(self._finish_summary)
            with self._lock:
                frames, self._frames = self._frames, []
                env_frames, self._environment_frames = self._environment_frames, []
                env_index = list(self._environment_index)
                env_fps = self._environment_fps
                env_capture_s = self._environment_capture_s
                self._finished = True
                self._active_calls.clear()
                self._control_step = None
            self._flush_live_status(force=True)
            summary: Dict[str, Any] = {
                "frames": len(frames),
                "calls": self._calls,
                "controls": self._controls,
                "images": self._images,
                "events": self._events,
                "videos": [],
                "format": "none",
                "fps": self.fps,
            }
            started = time.monotonic()
            if frames:
                try:
                    self._write_frames_csv(frames)
                except OSError as exc:
                    _complain(self, "frames.csv", exc)
                if self.want_video:
                    summary["videos"], summary["format"] = self._write_videos(frames)
            if env_frames:
                try:
                    self.write_json(
                        "environment.json", {"fps": env_fps, "index": env_index}
                    )
                except OSError as exc:
                    _complain(self, "environment.json", exc)
                videos, encoding = self._write_videos(
                    env_frames, env_fps, simulation_time=True
                )
                summary["environment"] = {
                    "fps": env_fps,
                    "timebase": "simulation",
                    "frames": len(env_index),
                    "capture_s": round(env_capture_s, 3),
                    "videos": videos,
                    "format": encoding,
                }
                summary["frames"] += len(env_frames)
            # What the sweep's grace period has to cover before it may kill a mission.
            summary["finish_s"] = round(time.monotonic() - started, 2)
            summary["bytes"] = directory_bytes(self.directory)
            summary["problems"] = list(self.problems)
            try:
                self.write_json("recording.json", summary)
            except OSError as exc:
                _complain(self, "recording.json", exc)
            self._finish_summary = dict(summary)
            return summary

    def _write_frames_csv(self, frames: List[Dict[str, Any]]) -> None:
        """Every frame's true wall time, in the order each camera's video plays."""
        path = os.path.join(self.directory, "frames.csv")
        index: Dict[str, int] = {}
        with open(path, "w") as handle:
            # `wall_s` is the same clock as calls.jsonl's `t`; `capture_t` is the camera's
            # own, which in the sim advances per control step and is not a wall time.
            handle.write(
                "camera,frame,wall_s,since_start_s,capture_t,subgoal,cycle,"
                "width,height\n"
            )
            for frame in frames:
                camera = frame["camera"]
                index[camera] = index.get(camera, -1) + 1
                handle.write(
                    "{},{},{:.3f},{:.3f},{},{},{},{},{}\n".format(
                        camera,
                        index[camera],
                        frame["wall"],
                        frame["wall"] - self._started,
                        "" if frame["t"] is None else "{:.3f}".format(frame["t"]),
                        frame["subgoal"].replace(",", " "),
                        "" if frame["cycle"] is None else frame["cycle"],
                        frame["width"],
                        frame["height"],
                    )
                )

    def _write_videos(
        self, frames: List[Dict[str, Any]], fps=None, *, simulation_time=False
    ):
        """One file per camera. MP4 if this environment can encode one, else a JPEG
        sequence -- which is a recording either way, and says which it is."""
        by_camera: Dict[str, List[Dict[str, Any]]] = {}
        for frame in frames:
            by_camera.setdefault(frame["camera"], []).append(frame)
        writer, how = _encoder()
        if writer is None:
            self.problems.append(
                "no MP4 encoder here ({}): wrote JPEG sequences".format(how)
            )
            return [
                self._write_jpegs(c, f) for c, f in sorted(by_camera.items())
            ], "jpeg"
        made = []
        for camera, shots in sorted(by_camera.items()):
            path = os.path.join(self.directory, "{}.mp4".format(camera))
            try:
                rate = self.fps if fps is None else fps
                encoded = (
                    [
                        shots[i]
                        for i in simulation_frame_indices(
                            [shot["video_time"] for shot in shots], rate
                        )
                    ]
                    if simulation_time
                    else shots
                )
                writer(path, encoded, rate)
                made.append(os.path.basename(path))
            except Exception as exc:
                self.problems.append(
                    "{}: {}: {}".format(camera, type(exc).__name__, str(exc)[:120])
                )
                made.append(self._write_jpegs(camera, shots))
        return made, how

    def _write_jpegs(self, camera: str, shots: List[Dict[str, Any]]) -> str:
        folder = os.path.join(self.directory, camera)
        os.makedirs(folder, exist_ok=True)
        for number, frame in enumerate(shots):
            with open(
                os.path.join(folder, "{:05d}.jpg".format(number)), "wb"
            ) as handle:
                handle.write(frame["jpeg"])
        return camera + "/"


def _decode(jpeg: bytes):
    import numpy as np
    from PIL import Image
    import io

    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def _encoder():
    """``(write(path, frames, fps), name)`` for the best encoder here, or ``(None, why)``."""
    try:
        import imageio.v2 as imageio  # noqa: F401
        import imageio_ffmpeg

        imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        imageio_ready = False
    else:
        imageio_ready = True
    if imageio_ready:

        def write_imageio(path, shots, fps):
            import imageio.v2 as imageio

            first = _decode(shots[0]["jpeg"])
            with imageio.get_writer(
                path,
                fps=fps,
                codec="libx264",
                macro_block_size=1,
                output_params=[
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-movflags",
                    "+faststart",
                ],
            ) as sink:
                for frame in shots:
                    picture = _decode(frame["jpeg"])
                    if picture.shape != first.shape:
                        # Preserve one output frame per CSV row if the camera changes size.
                        from PIL import Image
                        import numpy as np

                        picture = np.asarray(
                            Image.fromarray(picture).resize(
                                (first.shape[1], first.shape[0])
                            )
                        )
                    sink.append_data(picture)

        return write_imageio, "mp4 (imageio/libx264)"
    try:
        import cv2  # noqa: F401
    except (ImportError, OSError) as exc:
        return None, f"neither imageio-ffmpeg nor cv2: {str(exc)[:80]}"

    def write_cv2(path, shots, fps):
        import cv2

        first = _decode(shots[0]["jpeg"])
        height, width = first.shape[:2]
        sink = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        try:
            for frame in shots:
                picture = _decode(frame["jpeg"])
                if picture.shape != first.shape:
                    picture = cv2.resize(picture, (width, height))
                sink.write(picture[:, :, ::-1])
        finally:
            sink.release()

    return write_cv2, "mp4 (cv2/mp4v)"
