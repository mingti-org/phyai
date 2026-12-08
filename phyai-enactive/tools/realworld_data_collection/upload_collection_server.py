#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.realworld_data_collection.lerobot_format import (  # noqa: E402
    EpisodeFrame,
    EpisodeRecord,
    LeRobotDatasetWriter,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    sanitize_dataset_name,
)


PAGE = """<!doctype html><html lang=zh><head><meta charset=utf-8>
<title>Enactive Go2 上传式数据采集</title>
<style>
body{margin:0;background:#101010;color:#ddd;font-family:-apple-system,"PingFang SC","Microsoft YaHei",Arial,sans-serif}
.wrap{display:grid;grid-template-columns:minmax(500px,1fr) 430px;gap:14px;padding:14px}
.video{background:#000;border:1px solid #333;border-radius:6px;overflow:hidden}
.vt{padding:8px 10px;background:#181818;color:#9be29b;border-bottom:1px solid #333;font-size:14px}
img{display:block;width:100%;height:auto;min-height:240px;background:#050505}
.panel{font-size:14px;line-height:1.9}
h2{margin:0 0 10px;font-size:18px;color:#7fbfff}
textarea,input{width:100%;box-sizing:border-box;background:#1c1c1c;color:#eee;border:1px solid #444;border-radius:6px;padding:8px;font:inherit}
button{margin:8px 8px 0 0;background:#1f6feb;color:#fff;border:0;border-radius:6px;padding:9px 15px;font-size:14px;cursor:pointer}
button.stop{background:#da3633} button.abort{background:#6e7681} button:disabled{background:#555;color:#aaa;cursor:not-allowed}
.k{color:#888}.v{color:#9be29b;overflow-wrap:anywhere}.err{color:#ff8b8b}.hint{margin-top:14px;color:#777;line-height:1.5}
@media(max-width:980px){.wrap{grid-template-columns:1fr}}
</style></head><body><div class=wrap>
<div class=video><div class=vt>Go2 uploaded RGB live preview</div><img src="/stream.mjpg"></div>
<div class=panel>
<h2>Go2 数据采集 Server · 上传 Client</h2>
<div><span class=k>数据集:</span> <span class=v id=dataset>-</span></div>
<div><span class=k>下一条 episode:</span> <span class=v id=nextEp>-</span></div>
<div><span class=k>状态:</span> <span class=v id=state>-</span></div>
<div><span class=k>当前 episode:</span> <span class=v id=episode>-</span></div>
<div><span class=k>已收帧数:</span> <span class=v id=frames>-</span></div>
<div><span class=k>最近上传:</span> <span class=v id=client>-</span></div>
<div><span class=k>最新位姿 x,y,yaw:</span> <span class=v id=pose>-</span></div>
<div><span class=k>最近保存:</span> <span class=v id=lastSave>-</span></div>
<div><span class=k>错误:</span> <span class=err id=err>-</span></div>
<div><span class=k>Instruction:</span></div>
<textarea id=instruction rows=4 placeholder="在 server 输入指令，Go2 client 会轮询这里的任务；点开始后遥控 Go2，点停止并保存后数据落在 server。"></textarea>
<button id=startBtn onclick="start()">开始采集</button>
<button class=stop id=stopBtn onclick="stop()">停止并保存</button>
<button class=abort id=abortBtn onclick="abortRun()">丢弃当前条</button>
<button onclick="refresh()">刷新状态</button>
<div class=hint>
Go2 只上传 RGB JPEG + odom state，不在本地写训练集。server 以 10FPS 格式写 LeRobot upload 数据集：
meta/、data/chunk-xxx/episode_*.parquet、videos/chunk-xxx/video.front/episode_*.mp4。
</div>
</div></div>
<script>
async function api(path, body){
 const resp=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
 const js=await resp.json(); if(!resp.ok) throw new Error(js.error||resp.statusText); return js;
}
async function start(){
 const t=document.getElementById('instruction').value.trim();
 if(!t){alert('先输入 instruction');return}
 try{await api('/api/start',{instruction:t}); await refresh();}catch(e){alert(e.message)}
}
async function stop(){try{await api('/api/stop',{}); await refresh();}catch(e){alert(e.message)}}
async function abortRun(){try{await api('/api/abort',{}); await refresh();}catch(e){alert(e.message)}}
async function refresh(){
 try{const s=await (await fetch('/api/state')).json();
  const set=(id,v)=>document.getElementById(id).textContent=v;
  set('dataset',s.dataset_root||'-'); set('nextEp',s.next_episode_index);
  set('state',s.accepting_frames?'RECORDING':(s.has_unsaved_episode?'stopped-unsaved':'idle'));
  set('episode',s.current_episode_index ?? '-'); set('frames',s.current_frame_count);
  set('client',s.last_client_id?`${s.last_client_id} @ ${s.seconds_since_client_frame?.toFixed(2)}s ago`:'-');
  set('pose',s.latest_pose?`(${s.latest_pose.join(', ')})`:'-');
  set('lastSave',s.last_saved?JSON.stringify(s.last_saved):'-');
  set('err',s.last_error||'-');
  document.getElementById('startBtn').disabled=!!s.accepting_frames || !!s.has_unsaved_episode;
  document.getElementById('stopBtn').disabled=!s.has_active_episode;
  document.getElementById('abortBtn').disabled=!s.has_active_episode;
 }catch(e){}
 setTimeout(refresh,500);
}
refresh();
</script></body></html>"""

PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
PREVIEW_JPEG_QUALITY = 50
STREAM_INTERVAL_S = 0.10


def default_body_from_camera() -> list[list[float]]:
    return [
        [0.0, -0.5, 0.8660253882408142, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.8660253882408142, -0.5, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def default_camera_k(width: int = 640, height: int = 480) -> list[float]:
    return [
        388.1910400390625,
        388.1910400390625,
        (int(width) - 1) / 2.0,
        (int(height) - 1) / 2.0,
    ]


def _preview_jpeg_from_bgr(bgr: np.ndarray) -> bytes:
    preview = cv2.resize(np.asarray(bgr), (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("failed to encode preview jpeg")
    return buf.tobytes()


@dataclass
class RemoteEpisode:
    episode_index: int
    task_index: int
    instruction: str
    accepting_frames: bool = True
    frames: list[EpisodeFrame] = field(default_factory=list)
    last_frame_index: int = -1
    last_client_id: str = ""
    last_client_timestamp: float = 0.0
    latest_pose: list[float] | None = None
    started_at: float = field(default_factory=time.time)


class UploadCollection:
    def __init__(
        self,
        *,
        dataset_root: Path,
        writer: LeRobotDatasetWriter,
        camera_k: list[float],
        body_from_camera: list[list[float]],
        scene_id: str,
        logger: logging.Logger,
    ):
        self.dataset_root = Path(dataset_root)
        self.writer = writer
        self.camera_k = [float(v) for v in camera_k]
        self.body_from_camera = body_from_camera
        self.scene_id = str(scene_id)
        self.logger = logger
        self._lock = threading.Lock()
        self._active: RemoteEpisode | None = None
        self._last_saved: dict[str, Any] | None = None
        self._last_error = ""
        self._preview_jpeg: bytes | None = None
        self._last_seen_client_id = ""
        self._last_seen_client_timestamp = 0.0

    def next_episode_index(self) -> int:
        return self.writer.next_episode_index()

    def start(self, instruction: str) -> dict[str, Any]:
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("instruction is required before recording")
        with self._lock:
            if self._active is not None:
                raise RuntimeError("an episode is already active; stop/save or abort it first")
            episode_index = self.next_episode_index()
            self._active = RemoteEpisode(
                episode_index=episode_index,
                task_index=episode_index,
                instruction=instruction,
            )
            self._last_error = ""
        self.logger.info("started upload episode_%06d", episode_index)
        return {"ok": True, "episode_index": episode_index}

    def session(self, client_id: str = "") -> dict[str, Any]:
        if client_id:
            with self._lock:
                self._last_seen_client_id = str(client_id)
                self._last_seen_client_timestamp = time.time()
        with self._lock:
            active = self._active
            if active is None or not active.accepting_frames:
                return {
                    "running": False,
                    "episode_index": None,
                    "instruction": "",
                    "target_fps": 10,
                    "server_time": time.time(),
                }
            return {
                "running": True,
                "episode_index": active.episode_index,
                "instruction": active.instruction,
                "target_fps": 10,
                "server_time": time.time(),
            }

    def add_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        episode_index = int(payload.get("episode_index", -1))
        frame_index = int(payload.get("frame_index", -1))
        state = np.asarray(payload.get("state"), dtype=np.float32).reshape(7)
        raw_odom = payload.get("raw_odom") or {}
        client_id = str(payload.get("client_id") or "go2")
        client_timestamp = float(payload.get("client_timestamp") or time.time())
        jpeg_b64 = str(payload.get("jpeg_b64") or "")
        if not jpeg_b64:
            raise ValueError("missing jpeg_b64")
        jpg = base64.b64decode(jpeg_b64)
        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("failed to decode uploaded jpeg")
        if bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
            raise ValueError(
                f"training frame must be {VIDEO_WIDTH}x{VIDEO_HEIGHT}, got {bgr.shape[1]}x{bgr.shape[0]}; "
                "use /api/preview for downsampled frontend images"
            )
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        preview = _preview_jpeg_from_bgr(bgr)
        yaw_deg = float(payload.get("yaw_deg", 0.0))
        pose = [round(float(state[0]), 4), round(float(state[1]), 4), round(yaw_deg, 2)]
        frame = EpisodeFrame(
            rgb=rgb,
            timestamp=client_timestamp,
            state=state,
            raw_odom=raw_odom,
        )
        with self._lock:
            active = self._active
            if active is None or not active.accepting_frames:
                return {"ok": False, "accepted": False, "reason": "not recording"}
            if active.episode_index != episode_index:
                return {
                    "ok": False,
                    "accepted": False,
                    "reason": f"episode mismatch server={active.episode_index} client={episode_index}",
                }
            if frame_index <= active.last_frame_index:
                return {"ok": True, "accepted": False, "reason": "duplicate_or_old_frame"}
            active.frames.append(frame)
            active.last_frame_index = frame_index
            active.last_client_id = client_id
            active.last_client_timestamp = time.time()
            self._last_seen_client_id = client_id
            self._last_seen_client_timestamp = active.last_client_timestamp
            active.latest_pose = pose
            self._preview_jpeg = preview
            self._last_error = ""
            count = len(active.frames)
        return {"ok": True, "accepted": True, "frame_count": count}

    def add_preview(self, payload: dict[str, Any]) -> dict[str, Any]:
        jpeg_b64 = str(payload.get("jpeg_b64") or "")
        if not jpeg_b64:
            raise ValueError("missing jpeg_b64")
        jpg = base64.b64decode(jpeg_b64)
        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("failed to decode uploaded jpeg")
        preview = _preview_jpeg_from_bgr(bgr)
        client_id = str(payload.get("client_id") or "go2")
        latest_pose = payload.get("latest_pose")
        with self._lock:
            self._preview_jpeg = preview
            self._last_seen_client_id = client_id
            self._last_seen_client_timestamp = time.time()
            active = self._active
            if active is not None and latest_pose is not None:
                active.latest_pose = latest_pose
        return {"ok": True}

    def stop_and_save(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
            if active is None:
                raise RuntimeError("no active episode")
            active.accepting_frames = False
            frames = list(active.frames)
            episode_index = active.episode_index
            task_index = active.task_index
            instruction = active.instruction
        if len(frames) < 2:
            raise RuntimeError(f"too few frames to save: {len(frames)}")
        record = EpisodeRecord(
            episode_index=episode_index,
            task_index=task_index,
            instruction=instruction,
            frames=frames,
            camera_k=self.camera_k,
            body_from_camera=self.body_from_camera,
            scene_id=self.scene_id,
        )
        try:
            saved = self.writer.write_episode(record)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._last_error = str(exc)
            raise
        with self._lock:
            if self._active is active:
                self._active = None
            self._last_saved = saved
            self._last_error = ""
        self.logger.info("saved upload episode_%06d frames=%d", episode_index, len(frames))
        return {"ok": True, "saved": saved}

    def abort(self) -> dict[str, Any]:
        with self._lock:
            self._active = None
            self._last_error = ""
        return {"ok": True}

    def state(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
            last_saved = self._last_saved
            last_error = self._last_error
            preview_ready = self._preview_jpeg is not None
            if active is None:
                seconds = None
                if self._last_seen_client_timestamp > 0:
                    seconds = time.time() - self._last_seen_client_timestamp
                return {
                    "dataset_root": str(self.dataset_root),
                    "next_episode_index": self.next_episode_index(),
                    "has_active_episode": False,
                    "has_unsaved_episode": False,
                    "accepting_frames": False,
                    "current_episode_index": None,
                    "current_frame_count": 0,
                    "instruction": "",
                    "last_client_id": self._last_seen_client_id,
                    "seconds_since_client_frame": seconds,
                    "latest_pose": None,
                    "last_saved": last_saved,
                    "last_error": last_error,
                    "preview_ready": preview_ready,
                }
            seconds = None
            if active.last_client_timestamp > 0:
                seconds = time.time() - active.last_client_timestamp
            return {
                "dataset_root": str(self.dataset_root),
                "next_episode_index": self.next_episode_index(),
                "has_active_episode": True,
                "has_unsaved_episode": True,
                "accepting_frames": active.accepting_frames,
                "current_episode_index": active.episode_index,
                "current_frame_count": len(active.frames),
                "instruction": active.instruction,
                "last_client_id": active.last_client_id,
                "seconds_since_client_frame": seconds,
                "latest_pose": active.latest_pose,
                "last_saved": last_saved,
                "last_error": last_error,
                "preview_ready": preview_ready,
            }

    def preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg


def create_fastapi_app(collection: UploadCollection):
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/state")
    def state():
        return JSONResponse(collection.state())

    @app.get("/api/session")
    def session(client_id: str = ""):
        return JSONResponse(collection.session(client_id=client_id))

    @app.post("/api/start")
    async def start(body: dict = Body(...)):
        try:
            return JSONResponse(collection.start(str(body.get("instruction", "")).strip()))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/stop")
    async def stop():
        try:
            return JSONResponse(collection.stop_and_save())
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/abort")
    async def abort():
        try:
            return JSONResponse(collection.abort())
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/frame")
    async def frame(body: dict = Body(...)):
        try:
            return JSONResponse(collection.add_frame(body))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "accepted": False, "error": str(exc)}, status_code=400)

    @app.post("/api/preview")
    async def preview(body: dict = Body(...)):
        try:
            return JSONResponse(collection.add_preview(body))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/stream.mjpg")
    def stream():
        def gen():
            boundary = b"--frame"
            while True:
                jpg = collection.preview_jpeg()
                if jpg is not None:
                    yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(STREAM_INTERVAL_S)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def _parse_camera_k(text: str, *, width: int, height: int) -> list[float]:
    if not text:
        return default_camera_k(width, height)
    values = [float(v.strip()) for v in text.split(",") if v.strip()]
    if len(values) != 4:
        raise ValueError("--camera-k must contain fx,fy,cx,cy")
    return values


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the Go2 upload data-collection server.")
    p.add_argument("--output-root", default="datasets/upload", help="parent directory on this server")
    p.add_argument("--dataset-name", default="go2-realworld", help="dataset directory name under output-root")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18181)
    p.add_argument("--scene-id", default="go2-realworld")
    p.add_argument("--camera-width", type=int, default=640)
    p.add_argument("--camera-height", type=int, default=480)
    p.add_argument("--camera-k", default="", help="optional fx,fy,cx,cy override for meta/episodes_extras.jsonl")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [go2-upload-server] %(message)s")
    logger = logging.getLogger("go2-upload-server")
    dataset_root = Path(args.output_root).resolve() / sanitize_dataset_name(args.dataset_name)
    writer = LeRobotDatasetWriter(dataset_root)
    collection = UploadCollection(
        dataset_root=dataset_root,
        writer=writer,
        camera_k=_parse_camera_k(args.camera_k, width=args.camera_width, height=args.camera_height),
        body_from_camera=default_body_from_camera(),
        scene_id=str(args.scene_id),
        logger=logger,
    )
    app = create_fastapi_app(collection)
    logger.info("dataset_root=%s", dataset_root)
    logger.info("open http://%s:%d/ and start Go2 upload client", args.host, args.port)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
