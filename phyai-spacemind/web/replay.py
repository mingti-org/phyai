"""Read-only recording browser. No robot, simulator, or model is imported."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.catalog import Catalog, evaluation_context

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response


_COMBINED_CAMERA_ORDER = (
    "scene",
    "capture_wrist",
    "wrist",
    "left_wrist",
    "right_wrist",
    "agentview",
)
_COMBINED_LOCKS_GUARD = threading.Lock()
_COMBINED_LOCKS: dict[str, threading.Lock] = {}


def _camera_sort_key(camera: str):
    try:
        rank = _COMBINED_CAMERA_ORDER.index(camera)
    except ValueError:
        rank = len(_COMBINED_CAMERA_ORDER)
    return (rank, camera)


def _find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except (ImportError, OSError, RuntimeError):
        pass
    return shutil.which("ffmpeg") or ""


def _combined_sources(directory: Path, kind: str = "environment"):
    """Return ordered (cameras, paths, out_name) for on-demand horizontal stitching."""
    meta = read_json(directory / "recording.json")
    candidates = []
    if kind == "environment":
        for filename in meta.get("environment", {}).get("videos", []):
            if not filename.endswith(".mp4") or filename == "env-combined.mp4":
                continue
            p = directory / filename
            if p.is_file():
                cam = Path(filename).stem.removeprefix("env-")
                candidates.append((cam, p))
        out_name = "env-combined.mp4"
    elif kind == "camera":
        for filename in meta.get("videos", []):
            if not filename.endswith(".mp4") or filename == "camera-combined.mp4":
                continue
            p = directory / filename
            if p.is_file():
                cam = Path(filename).stem
                candidates.append((cam, p))
        out_name = "camera-combined.mp4"
    else:
        return [], [], ""
    candidates.sort(key=lambda item: _camera_sort_key(item[0]))
    cameras = [c for c, _ in candidates]
    paths = [p for _, p in candidates]
    return cameras, paths, out_name


def _video_height(path: Path) -> int:
    try:
        import imageio.v2 as imageio

        reader = imageio.get_reader(path)
        try:
            size = reader.get_meta_data().get("size")
            if size and len(size) >= 2 and int(size[1]) > 0:
                h = int(size[1])
                return h if h % 2 == 0 else h - 1
        finally:
            reader.close()
    except (ImportError, OSError, ValueError):
        pass
    return 640


def _ensure_combined_video(directory: Path, sources: list[Path], out_name: str) -> Path:
    """Stitch multiple camera MP4s side-by-side on demand and cache in recording directory."""
    if len(sources) < 2:
        raise HTTPException(404, "Need at least 2 camera videos to stitch")
    out_path = directory / out_name
    latest_src_mtime = max(s.stat().st_mtime for s in sources)
    if (
        out_path.is_file()
        and out_path.stat().st_size > 0
        and out_path.stat().st_mtime >= latest_src_mtime
    ):
        return out_path

    lock_key = str(out_path.resolve())
    with _COMBINED_LOCKS_GUARD:
        lock = _COMBINED_LOCKS.setdefault(lock_key, threading.Lock())

    with lock:
        if (
            out_path.is_file()
            and out_path.stat().st_size > 0
            and out_path.stat().st_mtime >= latest_src_mtime
        ):
            return out_path
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise HTTPException(
                500, "ffmpeg is not available for combined video stitching"
            )
        target_h = max(2, _video_height(sources[0]))
        tmp_path = (
            directory / f".{out_name}.{os.getpid()}.{threading.get_ident()}.tmp.mp4"
        )
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for src in sources:
            cmd += ["-i", str(src)]
        scale_parts = [
            f"[{i}:v]scale=-2:{target_h},setsar=1[v{i}]" for i in range(len(sources))
        ]
        inputs_tag = "".join(f"[v{i}]" for i in range(len(sources)))
        filter_complex = (
            ";".join(scale_parts) + f";{inputs_tag}hstack=inputs={len(sources)}[v]"
        )
        cmd += [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if (
                proc.returncode != 0
                or not tmp_path.is_file()
                or tmp_path.stat().st_size == 0
            ):
                detail = (proc.stderr or proc.stdout or "ffmpeg failed").strip()[:300]
                raise HTTPException(500, f"Failed to stitch combined video: {detail}")
            os.replace(tmp_path, out_path)
            return out_path
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                # Controllers use non-finite sentinels for unavailable readings.
                # Expose those as JSON null without rewriting recorded evidence.
                rows.append(json.loads(line, parse_constant=lambda _: None))
            except json.JSONDecodeError:
                continue  # A live recorder may be midway through its last append.
    return rows


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(), parse_constant=lambda _: None)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {} if default is None else default


def _tail_jsonl(path: Path, max_bytes: int = 32768):
    """Read only the tail of a live JSONL file so polling stays O(1) on long runs."""
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
                handle.readline()  # discard partial leading line
            chunk = handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return []
    rows = []
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line, parse_constant=lambda _: None))
        except json.JSONDecodeError:
            continue
    return rows


def _newest_image(images_dir: Path):
    if not images_dir.is_dir():
        return None, 0.0
    best, best_m = None, 0.0
    try:
        for p in images_dir.iterdir():
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if m > best_m:
                best, best_m = p, m
    except OSError:
        return None, 0.0
    return best, best_m


def _live_cameras(directory: Path):
    live_dir = directory / "live"
    cams = {}
    if live_dir.is_dir():
        try:
            for p in live_dir.iterdir():
                if p.suffix.lower() == ".jpg" and p.is_file():
                    try:
                        cams[p.stem] = p.stat().st_mtime
                    except OSError:
                        pass
        except OSError:
            pass
    ordered = sorted(cams.keys(), key=lambda c: (c != "scene", c))
    return ordered, cams


def _live_status_for(directory: Path):
    """Return real-time phase/role/tick status from live/status.json or live JSONL tail."""
    live_status = read_json(directory / "live" / "status.json")
    cams, cam_mtimes = _live_cameras(directory)
    has_live_frames = bool(cams)
    frame_ts = max(cam_mtimes.values(), default=0.0)
    if not has_live_frames:
        _, fallback_ts = _newest_image(directory / "images")
        frame_ts = fallback_ts

    if live_status and isinstance(live_status, dict) and live_status.get("phase"):
        status = dict(live_status)
        status["cameras"] = cams or status.get("cameras") or []
        status["has_live_frames"] = has_live_frames
        status["frame_ts"] = frame_ts
        return status

    # Graceful fallback for runs started before live/status.json existed.
    events = _tail_jsonl(directory / "events.jsonl")
    controls = _tail_jsonl(directory / "controls.jsonl")
    calls_tail = _tail_jsonl(directory / "calls.jsonl")
    subgoal, cycle, action_label, phase, phase_label = (
        "",
        None,
        "",
        "observing",
        "观测 / 运行中",
    )
    active_roles = []
    started_at = 0.0
    updated_at = frame_ts
    for ev in events:
        if not started_at and ev.get("t"):
            started_at = float(ev["t"])
        if ev.get("t"):
            updated_at = max(updated_at, float(ev["t"]))
        kind = ev.get("event")
        if kind == "subgoal_start":
            subgoal = str(ev.get("name") or "")
            cycle = None
            action_label = ""
            phase, phase_label = "inferring", "推理中 · executor"
            active_roles = [
                {
                    "role": "executor",
                    "detail": "",
                    "thinking": False,
                    "started_at": ev.get("t") or time.time(),
                }
            ]
        elif kind == "step_start":
            action_label = str(ev.get("label") or "")
            phase = "executing"
            phase_label = "执行中" + (f" · {action_label}" if action_label else "")
            active_roles = []
        elif kind in ("step_end", "step_error"):
            action_label = ""
            phase, phase_label = "observing", "观测 / 准备中"
            active_roles = []
        elif kind in ("observed", "reached"):
            cycle = ev.get("cycle", cycle)
            phase, phase_label = "inferring", "推理中 · executor"
            active_roles = [
                {
                    "role": "executor",
                    "detail": "",
                    "thinking": False,
                    "started_at": ev.get("t") or time.time(),
                }
            ]
        elif kind == "proposed":
            cycle = ev.get("cycle", cycle)
            phase, phase_label = "executing", "准备执行动作"
            active_roles = []
        elif kind == "verdict":
            phase, phase_label = "inferring", "推理中 · planner"
            active_roles = [
                {
                    "role": "planner",
                    "detail": "",
                    "thinking": False,
                    "started_at": ev.get("t") or time.time(),
                }
            ]
        elif kind == "finished":
            phase, phase_label = "finished", "已完成"
            active_roles = []

    tick = None
    if controls:
        last_c = controls[-1]
        tick = last_c.get("tick")
        if last_c.get("t"):
            updated_at = max(updated_at, float(last_c["t"]))
    n_calls = int(calls_tail[-1].get("n") or 0) if calls_tail else 0
    if calls_tail and calls_tail[-1].get("t"):
        updated_at = max(updated_at, float(calls_tail[-1]["t"]))

    return {
        "phase": phase,
        "phase_label": phase_label,
        "active_roles": active_roles,
        "action_label": action_label,
        "subgoal": subgoal,
        "cycle": cycle,
        "tick": tick,
        "calls": n_calls,
        "cameras": cams,
        "has_live_frames": has_live_frames,
        "frame_ts": frame_ts,
        "started_at": started_at,
        "updated_at": updated_at,
    }


def inside(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise HTTPException(404, "Outside recording root")
    return target


def mission_for(directory):
    # Native evals/run_mission.py: mission-JOB and recording-JOB are siblings (with or without .json).
    if directory.name.startswith("recording-"):
        base = directory.name.replace("recording-", "mission-", 1)
        for candidate in (
            directory.with_name(base),
            directory.with_name(base + ".json"),
        ):
            if candidate.is_file():
                return read_json(candidate)
        return {}
    return read_json(directory.with_suffix(".json"))


def execution_segments(events, calls):
    """Native execution spans. Older records can associate replies only by logged evidence."""
    segments, proposal, active = [], None, None
    for event in events:
        kind = event.get("event")
        if kind == "subgoal_start":
            proposal = None
        elif kind == "proposed":
            proposal = event
        elif kind == "step_start":
            call_id = event.get("source_call")
            association = "recorded" if "source_call" in event else "unavailable"
            if "source_call" not in event and proposal:
                labels = [d.get("label", "") for d in proposal.get("deltas", [])]
                label = event.get("label", "")
                if any(
                    value and (label == value or label.startswith(value + " ["))
                    for value in labels
                ):
                    attempts = proposal.get("attempts") or []
                    answer = attempts[-1].get("data") if attempts else None
                    matches = [
                        c
                        for c in calls
                        if c.get("role") == "executor"
                        and c.get("reply_json") == answer
                        and answer is not None
                        and c["t"] <= proposal["t"]
                    ]
                    if matches:
                        call_id = max(matches, key=lambda c: c["t"])["n"]
                        association = "event_match"
            active = {
                "start": event["t"],
                "end": None,
                "label": event.get("label", ""),
                "source_call": call_id,
                "association": association,
                "delta": event.get("delta"),
                "step": event.get("step"),
            }
            segments.append(active)
        elif kind in ("step_end", "step_error", "finished") and active:
            active["end"] = event["t"]
            active["outcome"] = event.get("outcome", event.get("error"))
            active = None
    return segments


def summary(root, directory):
    mission = mission_for(directory)
    planned, phase = evaluation_context(root, directory)
    meta = read_json(directory / "recording.json")
    calls = jsonl(directory / "calls.jsonl")
    outcome = mission.get("mission", {})
    truth = mission.get("task_success", {})
    return {
        "id": directory.relative_to(root).as_posix(),
        "name": directory.name,
        "experiment": directory.parent.name,
        "task": mission.get("language")
        or outcome.get("task")
        or planned.get("language")
        or directory.name,
        "suite": mission.get("suite") or planned.get("suite", ""),
        "source_episode_id": mission.get("source_episode_id")
        or planned.get("source_episode_id"),
        "task_number": mission.get("task", planned.get("task_number")),
        "seed": mission.get("seed", planned.get("seed")),
        "status": outcome.get("status") or phase.get("state", "recorded"),
        "passed": truth.get("passed"),
        "calls": len(calls),
        "frames": meta.get("frames", 0),
        "images": meta.get("images", 0),
        "started": min((c["t"] - c.get("latency_s", 0) for c in calls), default=0),
        "elapsed_s": outcome.get("elapsed_s"),
        "has_video": (directory / "replay/index.json").exists()
        or bool(meta.get("videos"))
        or bool(meta.get("environment", {}).get("videos")),
    }


def _discover_live_workers(root: Path) -> dict:
    """Discover all currently running workers across active evaluations with live status."""
    now = time.time()
    workers = []
    seen_runs = set()
    for ev_path in sorted(root.glob("*/*/evaluation.json")):
        eval_dir = ev_path.parent
        if not eval_dir.resolve().is_relative_to(root):
            continue
        status_doc = read_json(eval_dir / "evaluation-status.json")
        ev_state = str(status_doc.get("state") or "")
        config = read_json(ev_path)
        eval_id = eval_dir.relative_to(root).as_posix()

        worker_by_idx = {}
        worker_by_ep = {}
        for raw_entry in status_doc.get("active_episodes") or []:
            parts = str(raw_entry).split(":", 3)
            if len(parts) >= 2:
                w_slot = parts[0].strip()
                idx_tok = (
                    parts[1].strip().zfill(2)
                    if parts[1].strip().isdigit()
                    else parts[1].strip()
                )
                worker_by_idx[idx_tok] = w_slot
                if len(parts) == 4:
                    worker_by_ep[parts[3].strip()] = w_slot

        ep_meta_by_rec = {
            str(item.get("recording") or ""): item
            for item in (config.get("episodes") or [])
            if item.get("recording")
        }
        manifest_task_by_ep = {}
        manifest_path = eval_dir / "episodes.tsv"
        if manifest_path.is_file():
            try:
                for raw_ln in manifest_path.read_text(
                    encoding="utf-8", errors="ignore"
                ).splitlines():
                    ln = raw_ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    cols = ln.split("\t")
                    if len(cols) >= 6 and cols[0] != "idx":
                        manifest_task_by_ep[cols[4].strip()] = cols[5].strip()
            except OSError:
                pass

        for rec_dir in sorted(eval_dir.glob("recording-*")):
            if not rec_dir.is_dir():
                continue
            mission_name = rec_dir.name.replace("recording-", "mission-", 1) + ".json"
            if (eval_dir / mission_name).is_file():
                continue
            latest_m = 0.0
            for probe in (
                rec_dir / "live" / "status.json",
                rec_dir / "events.jsonl",
                rec_dir / "calls.jsonl",
                rec_dir / "controls.jsonl",
            ):
                try:
                    if probe.is_file():
                        latest_m = max(latest_m, probe.stat().st_mtime)
                except OSError:
                    pass
            if latest_m <= 0 or (now - latest_m) > 600:
                continue
            if ev_state not in ("running", "") and (now - latest_m) > 120:
                continue
            run_id = rec_dir.relative_to(root).as_posix()
            if run_id in seen_runs:
                continue
            seen_runs.add(run_id)
            st = _live_status_for(rec_dir)
            if st.get("phase") == "finished":
                continue
            m_idx = re.match(r"recording-(\d+)-(.*)", rec_dir.name)
            idx_tag = ("#" + m_idx.group(1).zfill(2)) if m_idx else rec_dir.name
            idx_key = m_idx.group(1).zfill(2) if m_idx else ""
            src_ep = m_idx.group(2) if m_idx else rec_dir.name
            meta = ep_meta_by_rec.get(rec_dir.name) or {}
            worker_label = worker_by_idx.get(idx_key) or worker_by_ep.get(src_ep) or ""
            workers.append(
                {
                    "run_id": run_id,
                    "recording": rec_dir.name,
                    "evaluation_id": eval_id,
                    "evaluation_name": config.get("name") or eval_dir.name,
                    "model": config.get("model") or eval_dir.parent.name,
                    "worker": worker_label,
                    "idx_tag": idx_tag,
                    "source_episode_id": meta.get("source_episode_id") or src_ep,
                    "task": st.get("task")
                    or meta.get("language")
                    or manifest_task_by_ep.get(src_ep)
                    or "",
                    "has_recording": (rec_dir / "calls.jsonl").is_file(),
                    "status": st,
                }
            )

    workers.sort(key=lambda w: (w["evaluation_id"], w["worker"] or "zz", w["idx_tag"]))
    return {"server_time": now, "workers": workers}


def _build_run_detail(root: Path, directory: Path) -> dict:
    meta = read_json(directory / "recording.json")
    frames = []
    if (directory / "frames.csv").exists():
        with (directory / "frames.csv").open() as handle:
            frames = list(csv.DictReader(handle))
    videos = []
    environment = read_json(directory / "environment.json")
    env_index = environment.get("index") or []
    env_fps = environment.get("fps")
    for filename in meta.get("environment", {}).get("videos", []):
        if (
            not filename.endswith(".mp4")
            or filename == "env-combined.mp4"
            or env_fps is None
        ):
            continue
        camera = Path(filename).stem.removeprefix("env-")
        videos.append(
            {
                "name": camera + " · 连续动作",
                "kind": "environment",
                "camera": camera,
                "fps": env_fps,
                "path": filename,
                "index": [
                    {"time": f["video_time"], "wall": f["wall_s"], "frame": f["frame"]}
                    for f in env_index
                ],
                "description": f"每个控制步均保留 · {env_fps:g} fps 仿真时间。",
            }
        )
    videos.sort(key=lambda v: _camera_sort_key(v["camera"]))
    replay = read_json(directory / "replay/index.json")
    if replay and isinstance(replay.get("index"), list):
        videos.append(
            {
                "name": "模型输入回放",
                "kind": "inputs",
                "path": "replay/inputs.mp4",
                "index": replay["index"],
                "description": "每次调用 1 秒，按回复完成顺序排列；画面是该调用实际输入，不是连续相机录像。",
            }
        )
    cam_videos = []
    for filename in meta.get("videos", []):
        if not filename.endswith(".mp4") or filename == "camera-combined.mp4":
            continue
        camera = Path(filename).stem
        cam_videos.append(
            {
                "name": camera + " · 相机观测",
                "kind": "camera",
                "path": filename,
                "camera": camera,
                "index": [
                    {
                        "time": int(f["frame"]) / meta.get("fps", 4),
                        "wall": float(f["wall_s"]),
                        "frame": int(f["frame"]),
                    }
                    for f in frames
                    if f["camera"] == camera
                ],
                "description": "完整已采样观测；视频时间按帧率播放，采样间隔不均匀。",
            }
        )
    cam_videos.sort(key=lambda v: _camera_sort_key(v["camera"]))
    videos.extend(cam_videos)
    env_cams, env_paths, _ = _combined_sources(directory, "environment")
    cam_cams, cam_paths, _ = _combined_sources(directory, "camera")
    combined_info = None
    if len(env_paths) >= 2:
        combined_info = {
            "kind": "environment",
            "cameras": env_cams,
            "cached": (directory / "env-combined.mp4").is_file(),
        }
    elif len(cam_paths) >= 2:
        combined_info = {
            "kind": "camera",
            "cameras": cam_cams,
            "cached": (directory / "camera-combined.mp4").is_file(),
        }
    calls = jsonl(directory / "calls.jsonl")
    events = jsonl(directory / "events.jsonl")
    return {
        **summary(root, directory),
        "calls": calls,
        "events": events,
        "mission": mission_for(directory),
        "controls": jsonl(directory / "controls.jsonl"),
        "executions": execution_segments(events, calls),
        "recording": meta,
        "videos": videos,
        "combined": combined_info,
    }


def _serve_live_jpeg(path: Path, thumb_cache: dict, no_cache: dict, width: int = 0):
    w = int(width or 0)
    raw = None
    mtime_ns = 0
    for _ in range(3):
        try:
            st = path.stat()
            mtime_ns = st.st_mtime_ns
            if 120 <= w <= 1280:
                cached = thumb_cache.get((str(path), mtime_ns, w))
                if cached is not None:
                    return Response(
                        content=cached, media_type="image/jpeg", headers=no_cache
                    )
            raw = path.read_bytes()
            if raw:
                break
        except OSError:
            time.sleep(0.04)
    if not raw:
        raise HTTPException(404, "Live frame momentarily unavailable")
    if 120 <= w <= 1280:
        try:
            import io
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as img:
                if img.width > w:
                    h = max(1, round(img.height * (w / float(img.width))))
                    img = img.resize((w, h), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=78)
                data = buf.getvalue()
            if len(thumb_cache) >= 256:
                thumb_cache.clear()
            thumb_cache[(str(path), mtime_ns, w)] = data
            return Response(content=data, media_type="image/jpeg", headers=no_cache)
        except (ImportError, OSError, ValueError):
            pass
    return Response(content=raw, media_type="image/jpeg", headers=no_cache)


def create_app(root: Path, *, cache_ttl_s: float = 0.0):
    root = root.resolve()
    app = FastAPI(title="SpaceMind Replay", docs_url=None, redoc_url=None)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    catalog = Catalog(root, cache_ttl_s=cache_ttl_s)
    thumb_cache: dict = {}
    _no_cache = {"Cache-Control": "no-store, must-revalidate"}
    _media_cache = {"Cache-Control": "private, max-age=3600"}

    def recording(run: str) -> Path:
        directory = inside(root, run)
        if not (directory / "calls.jsonl").is_file():
            raise HTTPException(404, "Recording not found")
        return directory

    @app.get("/api/evaluations")
    def evaluations():
        return catalog.all()

    @app.get("/api/live-workers")
    def live_workers():
        return _discover_live_workers(root)

    @app.get("/api/live-frame")
    def live_frame(run: str, camera: str = "scene", w: int = 0):
        directory = inside(root, run)
        if not directory.is_dir():
            raise HTTPException(404, "Recording not found")
        safe_cam = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(camera or "scene")
        )
        live_file = directory / "live" / f"{safe_cam}.jpg"
        if live_file.is_file():
            return _serve_live_jpeg(live_file, thumb_cache, _no_cache, width=w)
        cams, _ = _live_cameras(directory)
        if cams and (directory / "live" / f"{cams[0]}.jpg").is_file():
            return _serve_live_jpeg(
                directory / "live" / f"{cams[0]}.jpg", thumb_cache, _no_cache, width=w
            )
        newest, _ = _newest_image(directory / "images")
        if newest is not None and newest.is_file():
            return _serve_live_jpeg(newest, thumb_cache, _no_cache, width=w)
        raise HTTPException(404, "No live frame yet")

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).with_name("replay.html"), headers=_no_cache)

    @app.get("/catalog.js")
    def catalog_script():
        return FileResponse(Path(__file__).with_name("catalog.js"), headers=_no_cache)

    @app.get("/catalog.css")
    def catalog_style():
        return FileResponse(Path(__file__).with_name("catalog.css"), headers=_no_cache)

    @app.get("/api/runs")
    def runs():
        found = [
            summary(root, p.parent)
            for p in root.rglob("calls.jsonl")
            if p.resolve().is_relative_to(root)
        ]
        return sorted(found, key=lambda r: r["started"], reverse=True)

    @app.get("/api/run")
    def detail(run: str):
        return _build_run_detail(root, recording(run))

    @app.get("/api/media")
    def media(run: str, path: str):
        target = inside(recording(run), path)
        if (
            target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".mp4"}
            or not target.is_file()
        ):
            raise HTTPException(404, "Media not found")
        return FileResponse(target, headers=_media_cache)

    @app.get("/api/combined-video")
    def combined_video(run: str, kind: str = "environment", download: int = 0):
        directory = recording(run)
        if kind not in ("environment", "camera"):
            raise HTTPException(400, "Unsupported combined video kind")
        _, sources, out_name = _combined_sources(directory, kind)
        if len(sources) < 2:
            raise HTTPException(404, "Combined video unavailable for this recording")
        out_path = _ensure_combined_video(directory, sources, out_name)
        headers = dict(_media_cache)
        if download:
            safe_name = (
                re.sub(r"[^A-Za-z0-9._-]+", "_", directory.name).strip("_")
                or "spacemind"
            )
            headers["Content-Disposition"] = (
                f'attachment; filename="{safe_name}-combined.mp4"'
            )
        return FileResponse(out_path, media_type="video/mp4", headers=headers)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=3038)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("--root must be an existing recordings directory")
    import uvicorn

    uvicorn.run(
        create_app(args.root, cache_ttl_s=3.0), host="127.0.0.1", port=args.port
    )
