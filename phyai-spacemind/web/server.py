"""Live operator console FastAPI server wired cleanly to L0-L5 (replaces 1,048-LOC server.py, L6)."""

from __future__ import annotations

import argparse
import base64
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.registry import build_adapter  # noqa: E402
from src.contracts.actions import ActionError, build_command_schema, parse_command  # noqa: E402
from src.contracts.deliberation import EpisodeExecutionContext, Subgoal  # noqa: E402
from src.contracts.evidence import EvidenceLog  # noqa: E402
from src.contracts.profiles import load_control_profile, load_env_profile  # noqa: E402
from src.contracts.robot import RobotAdapter  # noqa: E402
from src.core.execution.dispatcher import ActionDispatcher  # noqa: E402
from src.core.execution.primitives import PrimitiveExecutor  # noqa: E402
from src.core.execution.proposer import Proposer  # noqa: E402
from src.core.execution.safety_gates import build_safety_gates  # noqa: E402
from src.core.execution.subgoal_runner import SubgoalRunner  # noqa: E402
from src.core.execution.telemetry import TelemetryRenderer, build_observer  # noqa: E402
from src.core.grounding.locator import VisualLocator  # noqa: E402
from src.core.mission.memory import MemorySummarizer  # noqa: E402
from src.core.mission.monitor import SceneMonitor  # noqa: E402
from src.core.mission.planner import Planner  # noqa: E402
from src.core.mission.runner import MISSION_BUDGET_S, MissionRunner  # noqa: E402
from src.core.mission.verifier import Verifier  # noqa: E402
from src.prompts.composer import PromptComposer  # noqa: E402
from src.skills.registry import build_skill_registry  # noqa: E402
from src.vlm.endpoints import client_for  # noqa: E402
from web import overlay as overlay_draw  # noqa: E402

try:
    import cv2
except ImportError:
    cv2 = None

HERE = Path(__file__).resolve().parent

EXAMPLES = [
    {
        "name": "reach out and down",
        "json": {
            "actions": [
                {
                    "type": "move",
                    "direction": "forward",
                    "distance_mm": 80,
                    "speed_mm_s": 10,
                },
                {
                    "type": "move",
                    "direction": "down",
                    "distance_mm": 60,
                    "speed_mm_s": 10,
                },
            ]
        },
    },
    {
        "name": "pick straight down",
        "json": {
            "actions": [
                {"type": "gripper", "state": "open"},
                {
                    "type": "move",
                    "direction": "down",
                    "distance_mm": 40,
                    "speed_mm_s": 8,
                },
                {"type": "gripper", "state": "close"},
                {"type": "wait", "seconds": 1.0},
                {"type": "move", "direction": "up", "distance_mm": 40},
            ]
        },
    },
    {
        "name": "turn the wrist",
        "json": {
            "actions": [{"type": "rotate", "direction": "yaw_left", "angle_deg": 15}]
        },
    },
]


class BackendRequest(BaseModel):
    name: str


class TaskRequest(BaseModel):
    suite: str
    task: int


class SubgoalRequest(BaseModel):
    subgoal: str
    max_cycles: int = 6
    criterion: str = ""


class MissionRequest(BaseModel):
    task: str
    budget: int = 10
    monitor: bool = True


class PlanRequest(BaseModel):
    command: Any
    expect_position_mm: Optional[List[float]] = None


class _ConsoleState:
    """Thread-safe container holding the active adapter, background run thread, and execution logs."""

    def __init__(self, *, env_name: str, adapter: RobotAdapter) -> None:
        self.lock = threading.RLock()
        self.env_profile = load_env_profile(env_name)
        self.control_profile = load_control_profile(
            self.env_profile.default_action_mode
        )
        self.adapter: RobotAdapter = adapter
        self.dir_table = self.env_profile.load_directions()
        self.directions = self.dir_table["directions"]
        self.skills = build_skill_registry(
            self.env_profile.skills, direction_table=self.directions
        )
        self.prompts = PromptComposer().compose(
            self.env_profile,
            self.adapter.capabilities(),
            active_skills=self.skills.specs(),
        )
        self.renderer = TelemetryRenderer(self.directions)
        self.observe = build_observer(self.adapter, self.env_profile)
        self.dispatcher = ActionDispatcher(
            PrimitiveExecutor(self.dir_table), self.skills
        )
        self.running = False
        self.last_run: Dict[str, Any] = {"running": False, "receipts": [], "error": ""}
        self.executor_status: Dict[str, Any] = {
            "running": False,
            "subgoal": "",
            "error": "",
            "receipts": [],
        }
        self.mission_status: Dict[str, Any] = {
            "running": False,
            "task": "",
            "status": "",
            "error": "",
        }
        self.stop_event = threading.Event()

    def switch_adapter(self, env_name: str, **adapter_kwargs: Any) -> None:
        with self.lock:
            self.adapter.close()
            self.env_profile = load_env_profile(env_name)
            self.control_profile = load_control_profile(
                self.env_profile.default_action_mode
            )
            self.adapter = build_adapter(self.env_profile, **adapter_kwargs)
            self.adapter.connect()
            self.dir_table = self.env_profile.load_directions()
            self.directions = self.dir_table["directions"]
            self.skills = build_skill_registry(
                self.env_profile.skills, direction_table=self.directions
            )
            self.prompts = PromptComposer().compose(
                self.env_profile,
                self.adapter.capabilities(),
                active_skills=self.skills.specs(),
            )
            self.renderer = TelemetryRenderer(self.directions)
            self.observe = build_observer(self.adapter, self.env_profile)
            self.dispatcher = ActionDispatcher(
                PrimitiveExecutor(self.dir_table), self.skills
            )

    def stop_all(self) -> None:
        self.stop_event.set()
        self.adapter.stop()


def _encode_jpeg(rgb: np.ndarray) -> str:
    if cv2 is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _status_payload(state: _ConsoleState) -> Dict[str, Any]:
    obs = state.observe()
    caps = state.adapter.capabilities()
    return {
        "backend": state.env_profile.adapter,
        "env": state.env_profile.name,
        "task": state.adapter.task_instruction,
        "frame": obs.telemetry.frame_name,
        "frame_epoch": obs.telemetry.frame_epoch,
        "active_arm": obs.telemetry.active_arm,
        "tcp_position_mm": list(obs.telemetry.tcp_position_mm),
        "jaw_separation_mm": obs.telemetry.jaw_separation_mm,
        "holding_inferred": obs.telemetry.holding_inferred,
        "clearance_mm": obs.telemetry.clearance_mm,
        "episode_over": state.adapter.episode_over(),
        "running": state.running,
        "skills": list(state.skills.names()),
        "supported_frames": [caps.frame_name, "tool"],
    }


def _frames_payload(state: _ConsoleState, show_overlay: bool) -> Dict[str, Any]:
    snap = state.adapter.observe_hardware()
    pose = snap.active_pose()
    out: Dict[str, Any] = {}
    for name, cam in snap.cameras.items():
        jpeg = cam.rgb_jpeg
        if (
            show_overlay
            and cam.rgb_array is not None
            and cam.intrinsic is not None
            and cam.cam2base is not None
        ):
            drawn = overlay_draw.draw(
                cam.rgb_array, cam.intrinsic, cam.cam2base, pose=pose
            )
            jpeg = _encode_jpeg(drawn)
        out[name] = {"width": cam.width, "height": cam.height, "jpeg": jpeg}
    return {"cameras": out, "sim_time_s": snap.sim_time_s}


def _run_subgoal_bg(state: _ConsoleState, req: SubgoalRequest) -> None:
    state.stop_event.clear()
    evidence = EvidenceLog()
    caps = state.adapter.capabilities()
    locator = VisualLocator(
        client_for("executor"), state.prompts.executor.get("locate") or {}
    )
    proposer = Proposer(
        client_for("executor"),
        state.prompts.executor,
        state.renderer,
        build_safety_gates(state.directions),
        allowed_frames=(caps.frame_name, "tool"),
        allowed_skills=state.skills.names(),
        terminating_skills=state.skills.terminating_names(),
    )
    runner = SubgoalRunner(
        adapter=state.adapter,
        observe=state.observe,
        locator=locator,
        proposer=proposer,
        dispatcher=state.dispatcher,
        evidence=evidence,
    )
    sg = Subgoal(
        name="manual_subgoal",
        subgoal=req.subgoal,
        criterion=req.criterion,
        max_cycles=req.max_cycles,
    )
    ctx = EpisodeExecutionContext(
        frame_epoch=state.observe().telemetry.frame_epoch,
        table_z_m=caps.table_z_m,
    )
    try:
        report = runner.run(sg, ctx, stop_event=state.stop_event)
        state.executor_status = {
            "running": False,
            "subgoal": req.subgoal,
            "stop_reason": report.stop_reason,
            "receipts": [r.as_dict() for r in report.receipts],
            "error": "",
        }
    except Exception as exc:
        state.executor_status = {
            "running": False,
            "subgoal": req.subgoal,
            "error": str(exc),
            "receipts": [],
        }
    finally:
        state.running = False


def _run_mission_bg(state: _ConsoleState, req: MissionRequest) -> None:
    state.stop_event.clear()
    evidence = EvidenceLog()
    caps = state.adapter.capabilities()
    planner = Planner(client_for("planner"), state.prompts.planner, state.renderer)
    locator = VisualLocator(
        client_for("executor"), state.prompts.executor.get("locate") or {}
    )
    proposer = Proposer(
        client_for("executor"),
        state.prompts.executor,
        state.renderer,
        build_safety_gates(state.directions),
        allowed_frames=(caps.frame_name, "tool"),
        allowed_skills=state.skills.names(),
        terminating_skills=state.skills.terminating_names(),
    )
    subgoal_runner = SubgoalRunner(
        adapter=state.adapter,
        observe=state.observe,
        locator=locator,
        proposer=proposer,
        dispatcher=state.dispatcher,
        evidence=evidence,
    )
    verifier = Verifier(client_for("planner"), state.prompts.planner, state.renderer)
    monitor = (
        SceneMonitor(
            client_for("monitor"), state.prompts.planner, state.renderer, evidence
        )
        if req.monitor
        else None
    )
    memory = MemorySummarizer(client_for("memory"), state.prompts.memory)
    mission = MissionRunner(
        adapter=state.adapter,
        observe=state.observe,
        planner=planner,
        subgoal_runner=subgoal_runner,
        verifier=verifier,
        evidence=evidence,
        monitor=monitor,
        memory=memory,
        max_mission_s=MISSION_BUDGET_S,
    )
    try:
        res = mission.run(req.task)
        state.mission_status = {
            "running": False,
            "task": req.task,
            "status": res.status,
            "elapsed_s": round(res.elapsed_s, 2),
            "completed_subgoals": list(res.completed_subgoals),
            "verdicts": list(res.verdicts),
            "error": res.error,
        }
    except Exception as exc:
        state.mission_status = {
            "running": False,
            "task": req.task,
            "status": "failed",
            "error": str(exc),
        }
    finally:
        state.running = False


def build_app(
    adapter: RobotAdapter, *, env_name: str = "xarm6", **backend_defaults: Any
) -> FastAPI:
    app = FastAPI(title="SpaceMind Console", docs_url=None, redoc_url=None)
    state = _ConsoleState(env_name=env_name, adapter=adapter)

    @app.get("/")
    def index():
        return FileResponse(HERE / "index.html")

    @app.post("/api/backend")
    def set_backend(req: BackendRequest):
        if state.running:
            return JSONResponse(
                {"error": "Cannot switch backend while running"}, status_code=409
            )
        target_env = (
            "libero"
            if req.name == "libero"
            else ("xarm6" if req.name == "xarm6" else req.name)
        )
        try:
            state.switch_adapter(target_env, **backend_defaults)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return _status_payload(state)

    @app.get("/api/tasks")
    def list_tasks():
        return {
            "env": state.env_profile.name,
            "current_task": state.adapter.task_instruction,
        }

    @app.post("/api/task")
    def set_task(req: TaskRequest):
        if state.running:
            return JSONResponse(
                {"error": "Cannot switch task while running"}, status_code=409
            )
        try:
            state.switch_adapter("libero", suite=req.suite, task_id=req.task)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return _status_payload(state)

    @app.get("/api/config")
    def get_config():
        caps = state.adapter.capabilities()
        dirs_table = state.env_profile.load_directions()
        return {
            "env": state.env_profile.name,
            "examples": EXAMPLES,
            "schema": build_command_schema(
                directions=list(dirs_table["directions"].keys()),
                rotations=list(dirs_table["rotations"].keys()),
                active_skills=state.skills.specs(),
                max_translation_mm=caps.max_command_translation_m * 1000.0,
                max_rotation_deg=float(np.degrees(caps.max_command_rotation_rad)),
            ),
            "skills": list(state.skills.names()),
        }

    @app.get("/api/status")
    def get_status():
        return _status_payload(state)

    @app.get("/api/frames")
    def get_frames(overlay: bool = True):
        return _frames_payload(state, show_overlay=overlay)

    @app.post("/api/plan")
    def preview_plan(req: PlanRequest):
        caps = state.adapter.capabilities()
        try:
            batch = parse_command(
                req.command,
                allowed_frames=(caps.frame_name, "tool"),
                allowed_skills=state.skills.names(),
                terminating_skills=state.skills.terminating_names(),
            )
        except ActionError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return {"ok": True, "actions": [call.describe() for call in batch.actions]}

    @app.post("/api/execute")
    def execute_batch(req: PlanRequest):
        if state.running:
            return JSONResponse({"error": "Busy"}, status_code=409)
        caps = state.adapter.capabilities()
        try:
            batch = parse_command(
                req.command,
                allowed_frames=(caps.frame_name, "tool"),
                allowed_skills=state.skills.names(),
                terminating_skills=state.skills.terminating_names(),
            )
        except ActionError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        state.running = True
        try:
            receipts = state.dispatcher.execute_batch(batch, state.adapter)
            state.last_run = {
                "running": False,
                "receipts": [r.as_dict() for r in receipts],
                "error": "",
            }
            return {"ok": True, "receipts": state.last_run["receipts"]}
        finally:
            state.running = False

    @app.post("/api/reset")
    def reset_robot():
        if state.running:
            return JSONResponse({"error": "Busy"}, status_code=409)
        res = state.adapter.go_home()
        return {"ok": res.outcome == "completed", "outcome": res.outcome}

    @app.get("/api/executor")
    def executor_snapshot():
        return state.executor_status

    @app.post("/api/executor/start")
    def executor_start(req: SubgoalRequest):
        if state.running:
            return JSONResponse({"error": "Busy"}, status_code=409)
        state.running = True
        state.executor_status = {
            "running": True,
            "subgoal": req.subgoal,
            "error": "",
            "receipts": [],
        }
        threading.Thread(target=_run_subgoal_bg, args=(state, req), daemon=True).start()
        return state.executor_status

    @app.get("/api/mission")
    def mission_snapshot():
        return state.mission_status

    @app.post("/api/mission/start")
    def mission_start(req: MissionRequest):
        if state.running:
            return JSONResponse({"error": "Busy"}, status_code=409)
        state.running = True
        state.mission_status = {
            "running": True,
            "task": req.task,
            "status": "running",
            "error": "",
        }
        threading.Thread(target=_run_mission_bg, args=(state, req), daemon=True).start()
        return state.mission_status

    @app.post("/api/mission/stop")
    def mission_stop():
        state.stop_all()
        return {"ok": True}

    @app.get("/api/run")
    def last_run_snapshot():
        return state.last_run

    @app.post("/api/clear_fault")
    def clear_fault():
        fn = getattr(state.adapter, "clear_fault", None)
        if callable(fn):
            fn()
        return {"ok": True}

    @app.post("/api/stop")
    def emergency_stop():
        state.stop_all()
        return {"ok": True}

    return app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceMind live operator web server")
    parser.add_argument(
        "--env", default="xarm6", help="Environment profile (xarm6, libero, spacesim_*)"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3008)
    parser.add_argument("--bridge", default="http://127.0.0.1:18765")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task", type=int, default=0)
    args = parser.parse_args(argv)

    profile = load_env_profile(args.env)
    kwargs: Dict[str, Any] = {}
    if profile.adapter == "xarm6":
        kwargs["url"] = args.bridge
    elif profile.adapter == "libero":
        kwargs.update({"suite": args.suite, "task_id": args.task})
    adapter = build_adapter(profile, **kwargs)
    adapter.connect()
    try:
        import uvicorn

        uvicorn.run(
            build_app(adapter, env_name=args.env, **kwargs),
            host=args.host,
            port=args.port,
        )
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
