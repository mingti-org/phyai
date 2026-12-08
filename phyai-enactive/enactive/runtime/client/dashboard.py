"""客户端实时网页前端(原始多视角 + 轨迹投影 + 指令输入)。

跑在 client 侧(Go2 / Habitat / UE),server 不动。client 主循环每次
/act 后调 ``Dashboard.update(rgb, trajectory, meta)``,前端把模型 waypoint
投影画到第一视角图上,以原子 frame bundle 更新浏览器,并显示实时状态(指令/位姿/动作/
停止)。网页上有**指令输入框**:操作员输入中文/英文指令 → POST /instruction →
作为当前导航指令(Go2 真机会据此切任务)。打开 http://<robot_ip>:<port>/。

uvicorn 在后台线程运行(禁用信号处理),不阻塞控制循环。
"""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import struct
import threading
import time
from typing import Any
import uuid

import numpy as np

from .fpv_overlay import draw_trajectory_on_fpv
from enactive.runtime.client.dashboard_ui import _PAGE

_DASHBOARD_THREE_VENDOR_ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "dataset"
    / "trajectory"
    / "studio"
    / "static"
    / "vendor"
)


class Dashboard:
    def __init__(
        self,
        *,
        port: int = 8080,
        host: str = "0.0.0.0",
        instruction: str = "",
        camera_height: float = 0.88,
        hfov_deg: float = 79.0,
        pitch_deg: float = 0.0,
        jpeg_quality: int = 80,
        autostart: bool = True,
        require_instruction: bool = False,
        server_url: str = "",
        stop_endpoint_threshold_m: float = 0.25,
        observer_mode: bool = False,
        mode: str = "standard",
        human_intervention: bool = False,
    ):
        self.port, self.host = port, host
        self.server_url = str(server_url)
        self.camera_height, self.hfov_deg, self.pitch_deg = camera_height, hfov_deg, pitch_deg
        self.jpeg_quality = jpeg_quality
        self.require_instruction = bool(require_instruction)
        self.observer_mode = bool(observer_mode)
        self.mode = str(mode or "standard").strip().lower()
        self.human_intervention = bool(human_intervention)
        if self.mode not in {"standard", "rollout"}:
            raise ValueError("dashboard mode must be standard or rollout")
        self._stop_endpoint_threshold_m = self._clamp_stop_endpoint_threshold(stop_endpoint_threshold_m)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: bytes | None = None
        self._raw_jpeg: bytes | None = None
        self._raw_jpegs: dict[str, bytes] = {}
        self._raw_frame_seq = 0
        self._frame_stream_id = uuid.uuid4().hex
        self._frame_bundle_seq = 0
        self._frame_bundle_kind = ""
        self._frame_bundle_frames: dict[str, bytes] = {}
        self._latest_trajectory: list[Any] = []
        self._state: dict[str, Any] = {
            "frame_stream_id": self._frame_stream_id,
            "server_url": self.server_url,
            "server_ok": None,
            "server_status": "unknown",
            "run_status": "running" if autostart else "idle",
            "termination_kind": "",
            "termination_reason": "",
            "high_policy_active": None,
            "high_policy_mode": "unknown",
            "high_policy_event_episode_id": "",
            "high_policy_events": [],
            "high_policy_live_output_active": False,
            "high_policy_live_output": "",
            "high_policy_live_output_round": None,
            "execution_phase": "ready" if autostart else "idle",
            "execution_phase_detail": "",
            "execution_phase_started_at": time.time(),
            "stop_endpoint_threshold_m": self._stop_endpoint_threshold_m,
            "available_scenes": [],
            "scene_controls_supported": False,
            "episode_reset_supported": False,
            "robot_enable_supported": False,
            "robot_enabled": False,
            "camera_pitch_control_supported": False,
            "control_pending": False,
            "instruction_revision": 0,
            "topdown_path": [],
            "trajectory_distance_m": 0.0,
            "online_policy_contract": "",
            "manipulation_scene": {},
            "observer_mode": self.observer_mode,
            "dashboard_mode": self.mode,
            "rollout_controls": "rollout" if self.mode == "rollout" else "standard",
            "rollout_capture_status": "disabled" if self.mode != "rollout" else "idle",
            "rollout_label": "",
        }
        self._available_scenes: list[dict[str, str]] = []
        self._scene_controls_supported = False
        self._episode_reset_supported = False
        self._robot_enable_supported = False
        self._robot_enabled = False
        self._camera_pitch_control_supported = False
        self._instruction = instruction
        self._instr_rev = 0
        self._topdown_path: list[list[float]] = []
        self._trajectory_distance_m = 0.0
        self._manipulation_scene: dict[str, Any] = {}
        self._manipulation_episode_id = ""
        self._manipulation_eef_history: dict[str, list[list[float]]] = {}
        self._manipulation_eef_labels: dict[str, str] = {}
        self._manipulation_eef_distance_m: dict[str, float] = {}
        self._pending_control: str | None = None
        self._active_control: str | None = None
        self._control_rev = 0
        self._running = bool(autostart)
        self._finished = False
        self._operator_control_handler = None
        self._rlt_executor = None
        self._waiting_for_operator = False
        self._server = None
        self._server_thread: threading.Thread | None = None
        self._server_socket = None

    @staticmethod
    def _encode_frame_bundle(
        sequence: int,
        kind: str,
        frames: dict[str, bytes],
        stream_id: str,
    ) -> bytes:
        ordered_names = [name for name in ("overlay", "front", "left", "right", "rear", "overhead") if name in frames]
        chunks: list[bytes] = []
        frame_headers: list[dict[str, Any]] = []
        offset = 0
        for name in ordered_names:
            chunk = bytes(frames[name])
            chunks.append(chunk)
            frame_headers.append(
                {
                    "name": name,
                    "offset": offset,
                    "length": len(chunk),
                    "mime": "image/jpeg",
                }
            )
            offset += len(chunk)
        header = json.dumps(
            {"sequence": int(sequence), "stream_id": stream_id, "kind": str(kind), "frames": frame_headers},
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return struct.pack("<I", len(header)) + header + b"".join(chunks)

    def _publish_frame_bundle_locked(self, kind: str, frames: dict[str, bytes]) -> None:
        """Publish an immutable latest-wins frame set while ``self._cond`` is held."""
        self._frame_bundle_seq += 1
        self._frame_bundle_kind = str(kind)
        self._frame_bundle_frames = {name: bytes(value) for name, value in frames.items()}
        self._state["frame_bundle_seq"] = self._frame_bundle_seq
        self._cond.notify_all()

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "instruction": self._state.get("instruction", self._instruction)}

    def set_intervention_state(self, phase: str, *, control_epoch: int, reason: str = "", budget_exhausted: bool = False) -> None:
        with self._cond:
            self._state.update({"intervention_enabled": self.human_intervention, "intervention_phase": phase,
                                "intervention_active": phase not in {"IDLE", "ENDED"},
                                "control_epoch": int(control_epoch), "intervention_reason": str(reason),
                                "intervention_budget_exhausted": bool(budget_exhausted)})
            self._running = phase in {"POLICY", "TO_POLICY"}
            self._state["running"] = self._running
            self._cond.notify_all()

    def set_rollout_capture_status(self, status: str) -> None:
        with self._cond:
            self._state["rollout_capture_status"] = str(status)
            self._cond.notify_all()

    def mark_rollout_awaiting_label(self) -> None:
        with self._cond:
            self._running = False
            self._finished = False
            self._state.update({
                "running": False,
                "finished": False,
                "run_status": "awaiting_label",
                "execution_phase": "awaiting_label",
                "execution_phase_detail": "等待成功/失败标注",
                "rollout_capture_status": "awaiting_label",
            })
            self._cond.notify_all()

    def mark_rollout_resetting(self) -> None:
        with self._cond:
            self._state["run_status"] = "resetting"
            self._state["execution_phase"] = "resetting"
            self._state["execution_phase_detail"] = "自动复位中"
            self._state["rollout_capture_status"] = "resetting"
            self._cond.notify_all()

    def mark_rollout_labeled(self, outcome: str) -> None:
        with self._cond:
            self._state["rollout_label"] = str(outcome)
            self._state["rollout_capture_status"] = str(outcome)
            self._state["run_status"] = str(outcome)
            self._state["execution_phase"] = "labeled"
            self._state["execution_phase_detail"] = str(outcome)
            self._cond.notify_all()

    def wait_for_rollout_label(self, timeout: float | None = None) -> str | None:
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                pending = self._pending_control or ""
                if pending.startswith("rollout_label:"):
                    self._pending_control = None
                    self._state["control_pending"] = False
                    return pending.split(":", 1)[1]
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(timeout=min(0.5, remaining))
                else:
                    self._cond.wait(timeout=0.5)

    def wait_for_frame_bundle(
        self, after: int = 0, timeout: float = 15.0, stream_id: str = "",
    ) -> bytes | None:
        """Deliver the latest frame, resetting cursors from a previous server."""
        with self._cond:
            if stream_id != self._frame_stream_id:
                after = 0
            self._cond.wait_for(
                lambda: self._frame_bundle_seq > int(after),
                timeout=max(0.0, float(timeout)),
            )
            if self._frame_bundle_seq <= int(after) or not self._frame_bundle_frames:
                return None
            sequence = self._frame_bundle_seq
            kind = self._frame_bundle_kind
            frames = dict(self._frame_bundle_frames)
        return self._encode_frame_bundle(sequence, kind, frames, self._frame_stream_id)

    def set_server_status(self, ok: bool | None, message: str = "") -> None:
        with self._cond:
            self._state["server_url"] = self.server_url
            self._state["server_ok"] = ok
            if ok is True:
                self._state["server_status"] = "connected"
            elif ok is False:
                self._state["server_status"] = f"disconnected: {message}" if message else "disconnected"
            else:
                self._state["server_status"] = message or "unknown"
            self._state["server_checked_at"] = time.time()
            self._cond.notify_all()

    def set_server_runtime(self, runtime: dict[str, Any]) -> None:
        with self._cond:
            manipulation_mode = str(runtime.get("manipulation_high_policy", "")).strip()
            if manipulation_mode:
                self._state["high_policy_active"] = manipulation_mode != "off"
                self._state["high_policy_mode"] = manipulation_mode
            for key in (
                "online_policy_contract",
                "high_policy_active",
                "high_policy_mode",
                "high_policy_scheduler",
                "high_policy_output_enabled",
                "high_policy_instruction",
                "low_policy_instruction",
            ):
                if key in runtime:
                    self._state[key] = runtime[key]
            self._cond.notify_all()

    def set_execution_phase(self, phase: str, detail: str = "") -> None:
        """Publish client-owned execution lifecycle without replacing camera state."""

        with self._cond:
            self._state["execution_phase"] = str(phase)
            self._state["execution_phase_detail"] = str(detail)
            self._state["execution_phase_started_at"] = time.time()
            self._clear_high_policy_live_output_locked()
            self._cond.notify_all()

    def set_high_policy_events(
        self,
        events: list[dict[str, Any]],
        *,
        episode_id: str = "",
        live_output_active: bool = False,
        live_output: str = "",
        live_output_round: Any = None,
    ) -> None:
        """Publish bounded server-owned planner progress without changing execution state."""

        source = events if isinstance(events, list) else []
        normalized = [dict(event) for event in source if isinstance(event, dict)][-80:]
        normalized_live_output = str(live_output or "")[-4000:]
        try:
            normalized_live_round = int(live_output_round) if live_output_round is not None else None
        except (TypeError, ValueError):
            normalized_live_round = None
        with self._cond:
            self._state["high_policy_event_episode_id"] = str(episode_id)
            self._state["high_policy_events"] = normalized
            self._state["high_policy_live_output_active"] = bool(live_output_active)
            self._state["high_policy_live_output"] = normalized_live_output
            self._state["high_policy_live_output_round"] = normalized_live_round
            self._cond.notify_all()

    def _clear_high_policy_live_output_locked(self) -> None:
        self._state["high_policy_live_output_active"] = False
        self._state["high_policy_live_output"] = ""
        self._state["high_policy_live_output_round"] = None

    def set_scene_controls(
        self,
        scenes: list[dict[str, str]],
        *,
        episode_reset_supported: bool = False,
        camera_pitch_control_supported: bool = False,
        robot_enable_supported: bool = False,
    ) -> None:
        normalized = []
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            task_id = str(scene.get("task_id", "")).strip()
            if not task_id:
                continue
            normalized.append(
                {
                    "task_id": task_id,
                    "scene_id": str(scene.get("scene_id", "")).strip(),
                    "scene_ref": str(scene.get("scene_ref", "")).strip(),
                }
            )
        with self._cond:
            self._available_scenes = normalized
            self._scene_controls_supported = bool(normalized) and not self.observer_mode
            self._episode_reset_supported = bool(episode_reset_supported) and not self.observer_mode
            self._robot_enable_supported = bool(robot_enable_supported) and not self.observer_mode
            self._camera_pitch_control_supported = bool(camera_pitch_control_supported) and not self.observer_mode
            self._state["available_scenes"] = [dict(scene) for scene in normalized]
            self._state["scene_controls_supported"] = self._scene_controls_supported
            self._state["episode_reset_supported"] = self._episode_reset_supported
            self._state["robot_enable_supported"] = self._robot_enable_supported
            self._state["robot_enabled"] = self._robot_enabled
            self._state["camera_pitch_control_supported"] = self._camera_pitch_control_supported
            self._cond.notify_all()

    def set_robot_enabled(self, enabled: bool) -> None:
        with self._cond:
            self._robot_enabled = bool(enabled)
            self._state["robot_enabled"] = self._robot_enabled
            self._cond.notify_all()

    # --- live instruction (set from the web UI, read by a live backend) -------
    def _require_robot_enabled_locked(self) -> None:
        if self._robot_enable_supported and (not self._robot_enabled or self._state.get("control_pending")):
            raise RuntimeError("请先点击机械臂使能，完成后再开始推理")

    def set_instruction(self, text: str) -> None:
        with self._cond:
            if self.human_intervention and self._state.get("intervention_active"):
                self._state["message"] = "请先成功/失败结束当前 episode，再发送新指令"
                return
            self._require_robot_enabled_locked()
            self._instruction = str(text)
            self._instr_rev += 1
            self._topdown_path = []
            self._trajectory_distance_m = 0.0
            self._reset_manipulation_scene_locked()
            self._running = True
            self._finished = False
            self._state["instruction"] = self._instruction
            self._state["instruction_revision"] = self._instr_rev
            self._state["topdown_path"] = []
            self._state["trajectory_distance_m"] = 0.0
            self._state["running"] = True
            self._state["finished"] = False
            self._state["run_status"] = "running"
            self._state["termination_kind"] = ""
            self._state["termination_reason"] = ""
            self._state["stop"] = False
            self._state["execution_phase"] = "queued"
            self._state["execution_phase_detail"] = "等待下一次 policy 请求"
            self._state["execution_phase_started_at"] = time.time()
            for key in (
                "high_policy_instruction",
                "low_policy_instruction",
                "high_policy_action",
                "high_policy_arguments",
                "high_policy_confidence",
                "high_policy_summary",
                "high_policy_debug",
                "high_policy_events",
                "high_policy_event_episode_id",
                "high_policy_live_output_active",
                "high_policy_live_output",
                "high_policy_live_output_round",
                "action_horizon",
                "chunk_execute_horizon",
                "rtc_action_chunks",
                "last_primitive_result",
                "server_e2e_ms",
                "act_latency_ms",
            ):
                self._state.pop(key, None)
            self._state.pop("server_error", None)
            self._state.pop("message", None)
            self._pending_control = None
            self._cond.notify_all()

    def get_instruction(self) -> tuple[str, int]:
        """Return (current instruction, revision). A live backend re-reads this and
        bumps its episode_id when the revision changes (= a new task)."""
        with self._lock:
            return self._instruction, self._instr_rev

    def set_running(self, running: bool) -> None:
        if self.human_intervention and self.state_snapshot().get("intervention_active"):
            self.request_control("intervention:policy" if running else "intervention:hold")
            return
        with self._cond:
            if running:
                self._require_robot_enabled_locked()
            if running and self._finished:
                self._state["message"] = "send a new instruction to start the next run"
                self._cond.notify_all()
                return
            if running and self.require_instruction and not self._instruction.strip():
                self._state["message"] = "send an instruction first"
                self._cond.notify_all()
                return
            self._running = bool(running)
            self._state["running"] = bool(self._running)
            if self._running:
                self._state["finished"] = False
                self._state["run_status"] = "running"
                self._state["termination_kind"] = ""
                self._state["termination_reason"] = ""
                self._state["stop"] = False
                self._state.pop("server_error", None)
                self._state.pop("message", None)
                self._state["execution_phase"] = "ready"
                self._state["execution_phase_detail"] = "准备下一次 policy 请求"
                self._state["execution_phase_started_at"] = time.time()
            elif not self._finished:
                self._state["run_status"] = "paused"
                self._state["execution_phase"] = "paused"
                self._state["execution_phase_detail"] = "操作员暂停"
                self._state["execution_phase_started_at"] = time.time()
            self._cond.notify_all()

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._running)

    def wait_until_running(self) -> None:
        if self._rlt_executor is not None:
            # The deployment thread services the lease only after all ordinary
            # action and inference requests at this boundary have returned.
            with self._cond:
                self._waiting_for_operator = True
            try:
                while self.rlt_executor_idle():
                    self._rlt_executor.tick()
                    with self._cond:
                        if not self._running and self._pending_control is None:
                            self._cond.wait(timeout=0.02)
            finally:
                with self._cond:
                    self._waiting_for_operator = False
            return
        with self._cond:
            while not self._running and self._pending_control is None:
                self._cond.wait(timeout=0.5)

    def rlt_executor_idle(self) -> bool:
        with self._lock:
            return self._waiting_for_operator and not (
                self._running or self._pending_control is not None or self._active_control is not None
            )

    def request_control(self, action: str) -> None:
        with self._cond:
            if self.human_intervention and self._state.get("intervention_active"):
                phase = self._state.get("intervention_phase")
                terminal_pending = any(str(c or "").startswith("rollout_label:") for c in (self._pending_control, self._active_control))
                if not action.startswith(("rollout_label:", "intervention:")) or (action.startswith("intervention:") and (
                    terminal_pending or phase in {"TO_HUMAN", "TO_POLICY", "ENDING", "ENDED"} or
                    (action == "intervention:policy" and self._state.get("intervention_budget_exhausted"))
                )):
                    self._state["message"] = "当前控制状态不允许此操作；可标注结束当前 episode"
                    return
            if action.startswith("intervention:") and (not self.human_intervention or not self._state.get("intervention_active")):
                return
            # The first outcome owns this capture until finalization. A second
            # click must not replace it or leak into the following episode.
            if action.startswith("rollout_label:") and any(
                str(control or "").startswith("rollout_label:")
                for control in (self._pending_control, self._active_control)
            ):
                return
            robot_action = action == "robot_enable"
            scene_action = action in {"scene_reset", "episode_reset"} or action.startswith("switch_scene:")
            active_scene_control = (
                self._pending_control in {"scene_reset", "episode_reset"}
                or str(self._pending_control or "").startswith("switch_scene:")
                or self._active_control in {"scene_reset", "episode_reset"}
                or str(self._active_control or "").startswith("switch_scene:")
            )
            if (
                self._pending_control == action
                or self._active_control == action
                or (scene_action and active_scene_control)
            ):
                self._state["message"] = (
                    "正在发送机械臂使能位姿" if robot_action
                    else "scene control already running" if scene_action
                    else "camera pitch already running"
                )
                self._cond.notify_all()
                return
            if action.startswith("rollout_label:"):
                self._pending_control = str(action)
                self._control_rev += 1
                self._running = False
                self._state["running"] = False
                self._state["run_status"] = "label_pending"
                self._state["execution_phase"] = "label_pending"
                self._state["execution_phase_detail"] = str(action).split(":", 1)[1]
                self._state["control_pending"] = True
                self._cond.notify_all()
                return
            if scene_action:
                self._instruction = ""
                self._topdown_path = []
                self._trajectory_distance_m = 0.0
                self._reset_manipulation_scene_locked()
                self._state.pop("rtc_action_chunks", None)
            if robot_action:
                self._robot_enabled = False
                self._state["robot_enabled"] = False
                self._state.pop("rtc_action_chunks", None)
            self._pending_control = str(action)
            self._control_rev += 1
            self._running = False
            self._finished = False
            if scene_action:
                self._state["instruction"] = ""
                self._state["topdown_path"] = []
                self._state["trajectory_distance_m"] = 0.0
            self._state["running"] = False
            self._state["finished"] = False
            self._state["run_status"] = "paused"
            self._state["termination_kind"] = ""
            self._state["termination_reason"] = ""
            self._state["stop"] = False
            self._state.pop("server_error", None)
            if robot_action:
                message = "正在发送机械臂使能位姿"
            elif action == "episode_reset":
                message = "episode reset requested"
            elif action.startswith("switch_scene:"):
                message = "scene switch requested"
            elif action == "scene_reset":
                message = "scene reset requested"
            else:
                message = "camera pitch requested"
            self._state["message"] = message
            self._state["execution_phase"] = "control"
            self._state["execution_phase_detail"] = message
            self._state["execution_phase_started_at"] = time.time()
            self._state["control_pending"] = True
            self._cond.notify_all()

    def pop_control(self) -> str | None:
        with self._cond:
            action = self._pending_control
            self._pending_control = None
            if action is not None:
                self._active_control = action
            return action

    def finish_control(self, action: str) -> None:
        with self._cond:
            if self._active_control == action:
                self._active_control = None
            control_pending = bool(self._pending_control or self._active_control)
            self._state["control_pending"] = control_pending
            if not control_pending and self._state.get("execution_phase") == "control":
                self._state["execution_phase"] = "paused"
                self._state["execution_phase_detail"] = str(
                    self._state.get("message") or "场景控制完成"
                )
                self._state["execution_phase_started_at"] = time.time()
            self._cond.notify_all()

    def set_message(self, message: str) -> None:
        with self._cond:
            self._state["message"] = str(message)
            self._cond.notify_all()

    def mark_interrupted(self, reason: str, message: str) -> None:
        with self._cond:
            normalized = str(reason or "interrupted")
            self._running = False
            self._finished = False
            self._state["running"] = False
            self._state["finished"] = False
            self._state["run_status"] = normalized
            self._state["termination_kind"] = normalized
            self._state["termination_reason"] = normalized
            self._state["stop"] = False
            if normalized == "server_error":
                self._state["server_error"] = str(message)
            self._state["message"] = str(message)
            self._state["execution_phase"] = "error"
            self._state["execution_phase_detail"] = str(message)
            self._state["execution_phase_started_at"] = time.time()
            self._cond.notify_all()

    def mark_finished(self, *, reason: str = "", stopped_by_model: bool = False) -> None:
        with self._cond:
            normalized = "model_stop" if stopped_by_model else str(reason or "finished")
            self._running = False
            self._finished = True
            self._state["running"] = False
            self._state["finished"] = True
            self._state["run_status"] = normalized
            self._state["termination_kind"] = normalized
            self._state["termination_reason"] = normalized
            self._state["stop"] = bool(stopped_by_model)
            self._state.pop("server_error", None)
            if stopped_by_model:
                self._state["message"] = "模型 STOP，当前指令已完成"
            self._state["execution_phase"] = "finished"
            self._state["execution_phase_detail"] = normalized
            self._state["execution_phase_started_at"] = time.time()
            self._cond.notify_all()

    def _reset_manipulation_scene_locked(self) -> None:
        self._manipulation_scene = {}
        self._manipulation_episode_id = ""
        self._manipulation_eef_history = {}
        self._manipulation_eef_labels = {}
        self._manipulation_eef_distance_m = {}
        self._state["manipulation_scene"] = {}

    @staticmethod
    def _finite_xyz(value: Any) -> list[float] | None:
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) < 3:
            return None
        try:
            point = [float(value[index]) for index in range(3)]
        except (TypeError, ValueError):
            return None
        return point if all(np.isfinite(item) for item in point) else None

    def _record_manipulation_scene_locked(self, raw_scene: Any, episode_id: str) -> None:
        if not isinstance(raw_scene, dict) or raw_scene.get("schema_version") != "enactive_live_articulation_v1":
            return
        normalized_episode = str(episode_id or "")
        if self._manipulation_episode_id and normalized_episode != self._manipulation_episode_id:
            self._reset_manipulation_scene_locked()
        self._manipulation_episode_id = normalized_episode

        raw_points = raw_scene.get("articulation_points")
        if not isinstance(raw_points, list) or len(raw_points) > 512:
            return
        points = [self._finite_xyz(value) for value in raw_points]
        if any(point is None for point in points):
            return
        raw_edges = raw_scene.get("articulation_edges")
        if not isinstance(raw_edges, list) or len(raw_edges) > 1024:
            return
        edges: list[list[int]] = []
        for edge in raw_edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                return
            try:
                start, end = int(edge[0]), int(edge[1])
            except (TypeError, ValueError):
                return
            if not (0 <= start < len(points) and 0 <= end < len(points)):
                return
            edges.append([start, end])

        end_effectors = raw_scene.get("end_effectors")
        if not isinstance(end_effectors, list) or len(end_effectors) > 16:
            return
        normalized_end_effectors: list[dict[str, Any]] = []
        for index, item in enumerate(end_effectors):
            if not isinstance(item, dict):
                return
            position = self._finite_xyz(item.get("position"))
            if position is None:
                return
            identifier = str(item.get("id") or f"eef_{index}")
            label = str(item.get("label") or identifier)
            history = self._manipulation_eef_history.setdefault(identifier, [])
            if not history or float(np.linalg.norm(np.asarray(position) - np.asarray(history[-1]))) >= 1e-5:
                if history:
                    self._manipulation_eef_distance_m[identifier] = (
                        self._manipulation_eef_distance_m.get(identifier, 0.0)
                        + float(np.linalg.norm(np.asarray(position) - np.asarray(history[-1])))
                    )
                history.append(position)
                del history[:-4000]
            self._manipulation_eef_labels[identifier] = label
            normalized_end_effectors.append({"id": identifier, "label": label, "position": position})

        labels = [str(value) for value in raw_scene.get("articulation_labels", [])]
        if len(labels) != len(points):
            labels = [f"joint_{index}" for index in range(len(points))]
        raw_joint_indices = raw_scene.get("articulation_joint_indices")
        articulation_joint_indices: list[int | None] = [None] * len(points)
        if isinstance(raw_joint_indices, list) and len(raw_joint_indices) == len(points):
            normalized_joint_indices: list[int | None] = []
            for value in raw_joint_indices:
                if value is None:
                    normalized_joint_indices.append(None)
                    continue
                try:
                    joint_index = int(value)
                except (TypeError, ValueError):
                    normalized_joint_indices = []
                    break
                if joint_index < 0 or joint_index > 4095:
                    normalized_joint_indices = []
                    break
                normalized_joint_indices.append(joint_index)
            if len(normalized_joint_indices) == len(points):
                articulation_joint_indices = normalized_joint_indices
        valid_joint_indices = {value for value in articulation_joint_indices if value is not None}
        joint_issues: list[dict[str, Any]] = []
        raw_joint_issues = raw_scene.get("joint_issues", [])
        if isinstance(raw_joint_issues, list):
            for item in raw_joint_issues[:512]:
                if not isinstance(item, dict):
                    continue
                try:
                    joint_index = int(item.get("joint_index"))
                except (TypeError, ValueError):
                    continue
                if joint_index not in valid_joint_indices:
                    continue
                joint_issues.append(
                    {
                        "joint_index": joint_index,
                        "joint_label": str(item.get("joint_label") or f"joint_{joint_index}"),
                        "reason": str(item.get("reason") or "safety"),
                    }
                )
        histories = [
            {
                "id": identifier,
                "label": self._manipulation_eef_labels.get(identifier, identifier),
                "positions": [list(point) for point in history],
            }
            for identifier, history in self._manipulation_eef_history.items()
        ]
        self._manipulation_scene = {
            "schema_version": "enactive_live_articulation_v1",
            "support_frame": dict(raw_scene.get("support_frame") or {}),
            "articulation_points": points,
            "articulation_edges": edges,
            "articulation_labels": labels,
            "articulation_joint_indices": articulation_joint_indices,
            "joint_issues": joint_issues,
            "end_effectors": normalized_end_effectors,
            "end_effector_history": histories,
            "end_effector_distance_m": round(sum(self._manipulation_eef_distance_m.values()), 6),
        }

    def _record_topdown_pose_locked(self, pose: Any, instruction: str) -> None:
        current_instruction = self._instruction.strip()
        if (
            not current_instruction
            or (instruction and instruction != current_instruction)
            or not isinstance(pose, (list, tuple, np.ndarray))
            or len(pose) < 3
        ):
            return
        try:
            point = [float(pose[0]), float(pose[1]), float(pose[2])]
        except (TypeError, ValueError):
            return
        if not all(np.isfinite(value) for value in point):
            return
        if not self._topdown_path:
            self._topdown_path.append(point)
            return
        previous = self._topdown_path[-1]
        distance = float(np.hypot(point[0] - previous[0], point[1] - previous[1]))
        if distance >= 0.01:
            self._topdown_path.append(point)
            self._trajectory_distance_m += distance
        else:
            previous[2] = point[2]

    def _encode_view_bundle(
        self,
        raw_views: dict[str, np.ndarray],
        trajectory: list[Any],
        *,
        pitch_deg: float,
    ) -> tuple[dict[str, bytes], bytes] | None:
        """Encode synchronized raw views and the front-view trajectory overlay once."""
        import cv2

        front = raw_views.get("front")
        if front is None:
            return None
        raw_jpegs: dict[str, bytes] = {}
        front_bgr: np.ndarray | None = None
        for name in ("front", "left", "right", "rear", "overhead"):
            view = raw_views.get(name)
            if view is None:
                continue
            view_bgr = np.ascontiguousarray(np.asarray(view)[..., ::-1])
            if name == "front":
                front_bgr = view_bgr
            ok, buffer = cv2.imencode(
                ".jpg",
                view_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
            if ok:
                raw_jpegs[name] = buffer.tobytes()
        if front_bgr is None or "front" not in raw_jpegs:
            return None
        annotated = draw_trajectory_on_fpv(
            front_bgr,
            trajectory,
            camera_height=self.camera_height,
            hfov_deg=self.hfov_deg,
            pitch_deg=pitch_deg,
        )
        ok, overlay = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            return None
        return raw_jpegs, overlay.tobytes()

    def update(
        self, rgb: np.ndarray, trajectory, meta: dict[str, Any], *, raw_views: dict[str, np.ndarray] | None = None
    ) -> None:
        """Publish raw camera views, projected front-view trajectory, and state."""
        render_trajectory = list(trajectory) if trajectory is not None else []
        pitch_deg = float(meta.get("camera_pitch_deg", self.pitch_deg))
        source_views = dict(raw_views or {})
        source_views["front"] = rgb
        encoded = self._encode_view_bundle(
            source_views,
            render_trajectory,
            pitch_deg=pitch_deg,
        )
        if encoded is None:
            return
        raw_jpegs, overlay_jpeg = encoded
        with self._cond:
            self._raw_jpegs = raw_jpegs
            self._raw_jpeg = raw_jpegs["front"]
            self._jpeg = overlay_jpeg
            self._latest_trajectory = render_trajectory
            self._raw_frame_seq += 1
            pose = meta.get("pose")
            meta_instruction = str(meta.get("instruction", "")).strip()
            if not meta_instruction:
                meta_instruction = self._instruction.strip()
            self._record_topdown_pose_locked(pose, meta_instruction)
            self._record_manipulation_scene_locked(
                meta.get("manipulation_scene"),
                str(meta.get("episode_id", "")),
            )
            server_fields = {
                key: self._state.get(key)
                for key in (
                    "server_url",
                    "server_ok",
                    "server_status",
                    "server_checked_at",
                    "run_status",
                    "termination_kind",
                    "termination_reason",
                    "server_error",
                    "online_policy_contract",
                    "high_policy_active",
                    "high_policy_mode",
                    "high_policy_scheduler",
                    "high_policy_output_enabled",
                    "high_policy_instruction",
                    "low_policy_instruction",
                    "high_policy_events",
                    "high_policy_event_episode_id",
                    "high_policy_live_output_active",
                    "high_policy_live_output",
                    "high_policy_live_output_round",
                    "execution_phase",
                    "execution_phase_detail",
                    "execution_phase_started_at",
                )
            }
            state = dict(meta)
            if "instruction" in state and "episode_instruction" not in state:
                state["episode_instruction"] = state.get("instruction")
            state["instruction"] = self._instruction
            for key, value in server_fields.items():
                if value is not None:
                    state.setdefault(key, value)
            state.setdefault("server_url", self.server_url)
            previous_state = self._state
            self._state = state
            # update() rebuilds the state from episode metadata on every frame.
            # Dashboard-mode and rollout fields are client-owned rather than
            # episode metadata, so they must be carried across the rebuild;
            # losing them makes the browser fall back to "standard" mode and
            # hide the RECAP success/failure controls entirely.
            self._state["dashboard_mode"] = self.mode
            self._state["intervention_enabled"] = self.human_intervention
            for key in ("intervention_phase", "intervention_active", "intervention_reason", "intervention_budget_exhausted", "control_epoch"):
                if key in previous_state:
                    self._state[key] = previous_state[key]
            self._state["rollout_controls"] = (
                "rollout" if self.mode == "rollout" else "standard"
            )
            for key, default in (("rollout_capture_status", "idle"), ("rollout_label", "")):
                self._state.setdefault(key, previous_state.get(key, default))
            self._state["camera_pitch_deg"] = round(pitch_deg, 3)
            self._state["n_waypoints"] = len([w for w in render_trajectory if w is not None])
            self._state["raw_frame_seq"] = self._raw_frame_seq
            self._state["raw_view_names"] = list(raw_jpegs)
            self._state["running"] = bool(self._running)
            self._state["finished"] = bool(self._finished)
            self._state["stop_endpoint_threshold_m"] = float(self._stop_endpoint_threshold_m)
            self._state["available_scenes"] = [dict(scene) for scene in self._available_scenes]
            self._state["scene_controls_supported"] = self._scene_controls_supported
            self._state["episode_reset_supported"] = self._episode_reset_supported
            self._state["robot_enable_supported"] = self._robot_enable_supported
            self._state["robot_enabled"] = self._robot_enabled
            self._state["camera_pitch_control_supported"] = self._camera_pitch_control_supported
            self._state["control_pending"] = bool(self._pending_control or self._active_control)
            self._state["instruction_revision"] = self._instr_rev
            self._state["topdown_path"] = [list(point) for point in self._topdown_path]
            self._state["trajectory_distance_m"] = round(self._trajectory_distance_m, 4)
            self._state["manipulation_scene"] = dict(self._manipulation_scene)
            self._state["observer_mode"] = self.observer_mode
            self._publish_frame_bundle_locked(
                "full",
                {"overlay": self._jpeg, **raw_jpegs},
            )

    def update_live_views(
        self,
        raw_views: dict[str, np.ndarray],
        pose: Any,
        instruction: str | None = None,
        trajectory: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Refresh synchronized preview frames and pose without replacing run state."""
        with self._lock:
            pitch_deg = float(self._state.get("camera_pitch_deg", self.pitch_deg))
            render_trajectory = list(self._latest_trajectory) if trajectory is None else list(trajectory)
        encoded = self._encode_view_bundle(
            raw_views,
            render_trajectory,
            pitch_deg=pitch_deg,
        )
        if encoded is None:
            return
        raw_jpegs, overlay_jpeg = encoded
        normalized_instruction = self._instruction.strip() if instruction is None else str(instruction).strip()
        with self._cond:
            if meta:
                live_meta = dict(meta)
                self._record_manipulation_scene_locked(
                    live_meta.pop("manipulation_scene", None),
                    str(live_meta.get("episode_id", self._state.get("episode_id", ""))),
                )
                self._state.update(live_meta)
            self._latest_trajectory = render_trajectory
            self._raw_jpegs = raw_jpegs
            self._raw_jpeg = raw_jpegs["front"]
            self._jpeg = overlay_jpeg
            self._raw_frame_seq += 1
            self._record_topdown_pose_locked(pose, normalized_instruction)
            if isinstance(pose, (list, tuple, np.ndarray)) and len(pose) >= 3:
                try:
                    normalized_pose = [float(pose[0]), float(pose[1]), float(pose[2])]
                except (TypeError, ValueError):
                    normalized_pose = []
                if normalized_pose and all(np.isfinite(value) for value in normalized_pose):
                    self._state["pose"] = normalized_pose
            self._state["raw_frame_seq"] = self._raw_frame_seq
            self._state["raw_view_names"] = list(raw_jpegs)
            self._state["n_waypoints"] = len([waypoint for waypoint in render_trajectory if waypoint is not None])
            self._state["topdown_path"] = [list(point) for point in self._topdown_path]
            self._state["trajectory_distance_m"] = round(self._trajectory_distance_m, 4)
            self._state["manipulation_scene"] = dict(self._manipulation_scene)
            self._state["observer_mode"] = self.observer_mode
            self._publish_frame_bundle_locked(
                "preview",
                {"overlay": self._jpeg, **raw_jpegs},
            )

    @staticmethod
    def _clamp_stop_endpoint_threshold(value: float) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = 0.25
        if not np.isfinite(v):
            v = 0.25
        return float(min(1.0, max(0.05, v)))

    def set_stop_endpoint_threshold_m(self, value: float) -> float:
        with self._cond:
            self._stop_endpoint_threshold_m = self._clamp_stop_endpoint_threshold(value)
            self._state["stop_endpoint_threshold_m"] = float(self._stop_endpoint_threshold_m)
            self._cond.notify_all()
            return float(self._stop_endpoint_threshold_m)

    def get_stop_endpoint_threshold_m(self) -> float:
        with self._lock:
            return float(self._stop_endpoint_threshold_m)

    def update_raw(self, rgb: np.ndarray) -> None:
        """Publish an unannotated live frame without touching overlay state."""
        import cv2

        bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
        ok, raw_buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._cond:
            self._raw_jpeg = raw_buf.tobytes()
            self._raw_jpegs = {"front": self._raw_jpeg}
            self._raw_frame_seq += 1
            self._state["raw_frame_seq"] = self._raw_frame_seq
            self._state["raw_view_names"] = ["front"]
            self._publish_frame_bundle_locked("raw", {"front": self._raw_jpeg})

    def set_operator_control_handler(self, handler) -> None:
        """Delegate controls to the session that owns robot authorization."""
        self._operator_control_handler = handler

    def set_rlt_executor(self, executor) -> None:
        if self.host not in {"127.0.0.1", "::1"} or self.observer_mode or self.mode != "standard":
            raise ValueError("The RLT executor requires an operator Dashboard on a loopback address")
        self._rlt_executor = executor

    def set_training_status(self, status: dict[str, Any]) -> None:
        with self._lock:
            self._state["rl_training"] = dict(status)
            self._state["episode_id"] = str(status.get("episode_id", ""))
            self._state["running"] = bool(status.get("running", False))
            self._state["run_status"] = "running" if self._state["running"] else "paused"
            self._state["online_policy_contract"] = "manipulation"
            self._state["episode_reset_supported"] = False

    def _app(self):
        from fastapi import Body, FastAPI
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

        app = FastAPI()
        if self._rlt_executor is not None:
            app.include_router(self._rlt_executor.rpc_router())

        def operator_action(action):
            return self._rlt_executor.operator_action(action) if self._rlt_executor is not None else nullcontext()

        @app.get("/", response_class=HTMLResponse)
        def index():
            return _PAGE

        @app.get("/favicon.ico", include_in_schema=False)
        def favicon():
            return Response(status_code=204)

        @app.get("/dashboard-trajectory.js", include_in_schema=False)
        def dashboard_trajectory():
            return FileResponse(
                Path(__file__).with_name("dashboard_trajectory.js"),
                media_type="text/javascript",
                headers={"Cache-Control": "no-cache"},
            )

        @app.get("/dashboard-assets/{asset_name}", include_in_schema=False)
        def dashboard_asset(asset_name: str):
            if asset_name not in {"three.core.min.js", "three.module.min.js", "OrbitControls.js"}:
                return Response(status_code=404)
            return FileResponse(
                _DASHBOARD_THREE_VENDOR_ROOT / asset_name,
                media_type="text/javascript",
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )

        @app.get("/state")
        def state():
            with self._lock:
                st = dict(self._state)
                st.setdefault("instruction", self._instruction)
            return JSONResponse(st)

        @app.get("/frame_bundle")
        def frame_bundle(after: int = 0, stream_id: str = ""):
            payload = self.wait_for_frame_bundle(after=after, timeout=15.0, stream_id=stream_id)
            if payload is None:
                return Response(status_code=204, headers={"Cache-Control": "no-store"})
            header_length = struct.unpack("<I", payload[:4])[0]
            sequence = json.loads(payload[4 : 4 + header_length])["sequence"]
            return Response(
                payload,
                media_type="application/octet-stream",
                headers={
                    "Cache-Control": "no-store",
                    "X-Frame-Sequence": str(sequence),
                },
            )

        @app.post("/instruction")
        async def set_instr(body: dict = Body(...)):
            if self._operator_control_handler is not None:
                return JSONResponse({"ok": False, "error": "训练任务指令由配置固定"}, status_code=409)
            if self.observer_mode:
                return JSONResponse(
                    {"ok": False, "error": "dashboard is in observer mode"},
                    status_code=403,
                )
            try:
                with operator_action("instruction"):
                    self.set_instruction(str(body.get("instruction", "")).strip())
            except RuntimeError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
            return JSONResponse({"ok": True, "instruction": self.get_instruction()[0]})

        @app.post("/control")
        def control(body: dict = Body(...)):
            if self.observer_mode:
                return JSONResponse({"ok": False, "error": "dashboard is in observer mode"}, status_code=403)
            action = str(body.get("action", "")).strip().lower()
            try:
                with operator_action(action):
                    return dispatch_control(action, body)
            except RuntimeError as error:
                return JSONResponse({"ok": False, "error": str(error)}, status_code=409)

        def dispatch_control(action, body):
            if self._operator_control_handler is not None:
                try:
                    result = self._operator_control_handler(body)
                    return JSONResponse(result)
                except (ValueError, RuntimeError) as error:
                    return JSONResponse({"ok": False, "error": str(error)}, status_code=409)
            if action in {"rollout_label:success", "rollout_label:failure"}:
                if self.mode != "rollout":
                    return JSONResponse({"ok": False, "error": "rollout controls are disabled"}, status_code=403)
                self.request_control(action)
            elif action in {"intervention:human", "intervention:policy", "intervention:hold"}:
                if not self.human_intervention:
                    return JSONResponse({"ok": False, "error": "human intervention is disabled"}, status_code=403)
                self.request_control(action)
            elif action in {"pause", "stop"}:
                self.set_running(False)
            elif action in {"resume", "start", "run"}:
                try:
                    self.set_running(True)
                except RuntimeError as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
            elif action == "robot_enable":
                if not self._robot_enable_supported:
                    return JSONResponse({"ok": False, "error": "robot enable is unsupported"}, status_code=400)
                self.request_control("robot_enable")
            elif action in {"scene_reset", "reset_scene", "next_scene"}:
                self.request_control("scene_reset")
            elif action in {"switch_scene", "set_scene"}:
                target_task_id = str(body.get("target_task_id", "")).strip()
                known_task_ids = {scene["task_id"] for scene in self._available_scenes}
                if not target_task_id or target_task_id not in known_task_ids:
                    return JSONResponse({"ok": False, "error": "unknown target_task_id"}, status_code=400)
                self.request_control(f"switch_scene:{target_task_id}")
            elif action in {"episode_reset", "reset_episode"}:
                if not self._episode_reset_supported:
                    return JSONResponse({"ok": False, "error": "episode reset is unsupported"}, status_code=400)
                self.request_control("episode_reset")
            elif action in {"camera_pitch", "set_camera_pitch"}:
                if not self._camera_pitch_control_supported:
                    return JSONResponse({"ok": False, "error": "camera pitch control is unsupported"}, status_code=400)
                self.request_control(f"camera_pitch:{float(body.get('camera_pitch_deg', 0.0)):.3f}")
            return JSONResponse({"ok": True, "running": self.is_running(), "action": action})

        @app.post("/settings")
        async def settings(body: dict = Body(...)):
            if self.observer_mode:
                return JSONResponse(
                    {"ok": False, "error": "dashboard is in observer mode"},
                    status_code=403,
                )
            threshold = body.get("stop_endpoint_threshold_m", None)
            if threshold is not None:
                self.set_stop_endpoint_threshold_m(float(threshold))
            return JSONResponse(
                {
                    "ok": True,
                    "stop_endpoint_threshold_m": self.get_stop_endpoint_threshold_m(),
                }
            )

        return app

    def start(self) -> "Dashboard":
        import socket
        import uvicorn

        if self._server_thread is not None:
            raise RuntimeError("dashboard is already running")
        config = uvicorn.Config(self._app(), host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # we run off the main thread
        # Bind on the caller thread so a busy operator port cannot fail silently.
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        self._server_socket = socket.create_server((self.host, self.port), family=family)
        self.port = self._server_socket.getsockname()[1]
        self._server_thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [self._server_socket]},
            name="enactive-dashboard",
            daemon=True,
        )
        self._server_thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        thread = self._server_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._server_thread = None
        self._server = None
        if self._server_socket is not None:
            self._server_socket.close()
            self._server_socket = None
