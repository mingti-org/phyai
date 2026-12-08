#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.realworld_data_collection.go2_capture import Go2EpisodeRecorder  # noqa: E402
from tools.realworld_data_collection.fake_capture import FakeEpisodeRecorder  # noqa: E402
from tools.realworld_data_collection.lerobot_format import (  # noqa: E402
    EpisodeRecord,
    LeRobotDatasetWriter,
    sanitize_dataset_name,
)


PAGE = """<!doctype html><html lang=zh><head><meta charset=utf-8>
<title>Enactive Go2 数据采集</title>
<style>
body{margin:0;background:#101010;color:#ddd;font-family:-apple-system,"PingFang SC","Microsoft YaHei",Arial,sans-serif}
.wrap{display:grid;grid-template-columns:minmax(480px,1fr) 420px;gap:14px;padding:14px}
.video{background:#000;border:1px solid #333;border-radius:6px;overflow:hidden}
.vt{padding:8px 10px;background:#181818;color:#9be29b;border-bottom:1px solid #333;font-size:14px}
img{display:block;width:100%;height:auto}
.panel{font-size:14px;line-height:1.9}
h2{margin:0 0 10px;font-size:18px;color:#7fbfff}
textarea,input{width:100%;box-sizing:border-box;background:#1c1c1c;color:#eee;border:1px solid #444;border-radius:6px;padding:8px;font:inherit}
button{margin:8px 8px 0 0;background:#1f6feb;color:#fff;border:0;border-radius:6px;padding:9px 15px;font-size:14px;cursor:pointer}
button.stop{background:#da3633} button.abort{background:#6e7681} button:disabled{background:#555;color:#aaa;cursor:not-allowed}
.k{color:#888}.v{color:#9be29b;overflow-wrap:anywhere}.err{color:#ff8b8b}.ok{color:#9be29b}
.row{margin:4px 0}.hint{margin-top:14px;color:#777;line-height:1.5}
@media(max-width:980px){.wrap{grid-template-columns:1fr}}
</style></head><body><div class=wrap>
<div class=video><div class=vt>Go2 RealSense RGB live preview</div><img src="/stream.mjpg"></div>
<div class=panel>
<h2>真实世界数据采集 · LeRobot upload 格式</h2>
<div class=row><span class=k>数据集:</span> <span class=v id=dataset>-</span></div>
<div class=row><span class=k>下一条 episode:</span> <span class=v id=nextEp>-</span></div>
<div class=row><span class=k>状态:</span> <span class=v id=state>-</span></div>
<div class=row><span class=k>帧数:</span> <span class=v id=frames>-</span></div>
<div class=row><span class=k>位姿 x,y,yaw:</span> <span class=v id=pose>-</span></div>
<div class=row><span class=k>设备:</span> <span class=v id=devices>-</span></div>
<div class=row><span class=k>最近保存:</span> <span class=v id=lastSave>-</span></div>
<div class=row><span class=k>错误:</span> <span class=err id=err>-</span></div>
<div class=row><span class=k>Instruction:</span></div>
<textarea id=instruction rows=4 placeholder="先输入导航指令，然后点开始；遥控 Go2 走完整条轨迹，最后点停止并保存。"></textarea>
<button id=startBtn onclick="start()">开始采集</button>
<button class=stop id=stopBtn onclick="stop()">停止并保存</button>
<button class=abort id=abortBtn onclick="abortRun()">丢弃当前条</button>
<button onclick="refresh()">刷新状态</button>
<div class=hint>
采集频率固定 10FPS；保存 RGB，不保存深度。输出结构为 meta/、data/chunk-xxx/episode_*.parquet、
    videos/chunk-xxx/video.front/episode_*.mp4，字段对齐仓库内 datasets/upload。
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
 try{await api('/start',{instruction:t}); await refresh();}catch(e){alert(e.message)}
}
async function stop(){try{await api('/stop',{}); await refresh();}catch(e){alert(e.message)}}
async function abortRun(){try{await api('/abort',{}); await refresh();}catch(e){alert(e.message)}}
async function refresh(){
 try{const s=await (await fetch('/state')).json();
  const set=(id,v)=>document.getElementById(id).textContent=v;
  set('dataset',s.dataset_root||'-'); set('nextEp',s.next_episode_index);
  set('state',s.running?'RECORDING':'idle'); set('frames',s.current_frame_count);
  set('pose',s.latest_pose?`(${s.latest_pose.join(', ')})`:'-');
  set('devices',`camera=${s.camera_ready?'ok':'no'} odom=${s.odom_ready?'ok':'no'}`);
  set('lastSave',s.last_saved?JSON.stringify(s.last_saved):'-');
  set('err',s.last_error||'-');
  document.getElementById('startBtn').disabled=!!s.running;
  document.getElementById('stopBtn').disabled=!s.running;
  document.getElementById('abortBtn').disabled=!s.running;
 }catch(e){}
 setTimeout(refresh,500);
}
refresh();
</script></body></html>"""


def _default_body_from_camera() -> list[list[float]]:
    # Same convention as 125cm_30deg upload data: front camera pitched down 30 deg.
    return [
        [0.0, -0.5, 0.8660253882408142, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.8660253882408142, -0.5, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


class CollectionApp:
    def __init__(
        self,
        *,
        dataset_root: Path,
        recorder: Go2EpisodeRecorder,
        writer: LeRobotDatasetWriter,
        camera_k: list[float],
        body_from_camera: list[list[float]],
        scene_id: str,
        logger: logging.Logger,
    ):
        self.dataset_root = Path(dataset_root)
        self.recorder = recorder
        self.writer = writer
        self.camera_k = camera_k
        self.body_from_camera = body_from_camera
        self.scene_id = scene_id
        self.logger = logger
        self._lock = threading.Lock()
        self._last_saved: dict[str, Any] | None = None
        self._preview_jpeg: bytes | None = None
        self._preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self._preview_thread.start()

    def next_episode_index(self) -> int:
        return self.writer.next_episode_index()

    def start(self, instruction: str) -> dict[str, Any]:
        episode_index = self.next_episode_index()
        self.recorder.begin_episode(instruction=instruction, episode_index=episode_index)
        return {"ok": True, "episode_index": episode_index}

    def stop_and_save(self) -> dict[str, Any]:
        pre_status = self.recorder.status()
        if not pre_status.running and pre_status.current_frame_count <= 0:
            raise RuntimeError("no episode is currently recording")
        frames = self.recorder.stop_episode()
        status = self.recorder.status()
        instruction = status.armed_instruction
        episode_index = status.current_episode_index
        if episode_index is None:
            episode_index = self.next_episode_index()
        if len(frames) < 2:
            raise RuntimeError(f"too few frames to save: {len(frames)}")
        record = EpisodeRecord(
            episode_index=int(episode_index),
            task_index=int(episode_index),
            instruction=instruction,
            frames=frames,
            camera_k=self.camera_k,
            body_from_camera=self.body_from_camera,
            scene_id=self.scene_id,
        )
        saved = self.writer.write_episode(record)
        self.recorder.abort_episode()
        with self._lock:
            self._last_saved = saved
        self.logger.info("saved episode_%06d frames=%d", int(episode_index), len(frames))
        return {"ok": True, "saved": saved}

    def abort(self) -> dict[str, Any]:
        self.recorder.abort_episode()
        return {"ok": True}

    def state(self) -> dict[str, Any]:
        status = self.recorder.status()
        with self._lock:
            last_saved = self._last_saved
        return {
            "dataset_root": str(self.dataset_root),
            "next_episode_index": self.next_episode_index(),
            "running": status.running,
            "instruction": status.armed_instruction,
            "current_episode_index": status.current_episode_index,
            "current_frame_count": status.current_frame_count,
            "last_error": status.last_error,
            "odom_ready": status.odom_ready,
            "camera_ready": status.camera_ready,
            "latest_pose": status.latest_pose,
            "last_saved": last_saved,
        }

    def preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg

    def _preview_loop(self) -> None:
        while True:
            rgb = self.recorder.latest_rgb()
            if rgb is not None:
                bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._lock:
                        self._preview_jpeg = buf.tobytes()
            time.sleep(1.0 / 15.0)


def create_fastapi_app(collection: CollectionApp):
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/state")
    def state():
        return JSONResponse(collection.state())

    @app.post("/start")
    async def start(body: dict = Body(...)):
        try:
            return JSONResponse(collection.start(str(body.get("instruction", "")).strip()))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/stop")
    async def stop():
        try:
            return JSONResponse(collection.stop_and_save())
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/abort")
    async def abort():
        try:
            return JSONResponse(collection.abort())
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
                time.sleep(0.07)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collect Go2 real-world RGB+odom episodes in Enactive upload LeRobot format.")
    p.add_argument("--backend", choices=["go2", "fake"], default="go2", help="use fake for end-to-end format tests")
    p.add_argument("--output-root", default="datasets/upload", help="parent directory for the collected dataset")
    p.add_argument("--dataset-name", default="go2-realworld", help="dataset directory name under output-root")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18181)
    p.add_argument("--go2-iface", default="", help="CycloneDDS network interface, e.g. eth0")
    p.add_argument("--camera-width", type=int, default=640)
    p.add_argument("--camera-height", type=int, default=480)
    p.add_argument("--camera-fps", type=int, default=30)
    p.add_argument("--camera-serial", default="")
    p.add_argument("--scene-id", default="go2-realworld")
    p.add_argument("--z-m", type=float, default=0.0)
    p.add_argument("--no-device-startup-check", action="store_true", help="serve web even if camera/odom are not ready yet")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [go2-collect] %(message)s")
    logger = logging.getLogger("go2-collect")
    dataset_root = Path(args.output_root).resolve() / sanitize_dataset_name(args.dataset_name)
    writer = LeRobotDatasetWriter(dataset_root)
    if args.backend == "fake":
        recorder = FakeEpisodeRecorder(
            target_fps=10,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
        )
    else:
        recorder = Go2EpisodeRecorder(
            iface=args.go2_iface,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            camera_fps=args.camera_fps,
            target_fps=10,
            camera_serial=args.camera_serial,
            z_m=args.z_m,
        )
    try:
        recorder.start_devices()
        recorder.wait_until_ready(timeout_s=8.0)
    except Exception as exc:  # noqa: BLE001
        if args.no_device_startup_check:
            logger.warning("device startup check failed; continuing: %s", exc)
        else:
            raise
    camera_k = recorder.camera.intrinsics or [
        388.1910400390625,
        388.1910400390625,
        (args.camera_width - 1) / 2.0,
        (args.camera_height - 1) / 2.0,
    ]
    collection = CollectionApp(
        dataset_root=dataset_root,
        recorder=recorder,
        writer=writer,
        camera_k=[float(v) for v in camera_k],
        body_from_camera=_default_body_from_camera(),
        scene_id=str(args.scene_id),
        logger=logger,
    )
    logger.info("backend=%s dataset_root=%s", args.backend, dataset_root)
    logger.info("web dashboard -> http://%s:%d/", args.host, args.port)
    import uvicorn

    uvicorn.run(create_fastapi_app(collection), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
