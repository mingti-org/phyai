"""Authoritative shared session core for all SpaceSim adapters (L5)."""

from __future__ import annotations

import base64
import io
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.contracts.pose import CameraFrame, CaptureJawState, WrenchSample, WrenchWindow
from src.contracts.recording import RecorderSink
from src.contracts.robot import EvaluationReport

from .client import SpaceSimClient, SpaceSimError


@dataclass
class SessionState:
    """Atomically replaced on every connect() to eliminate stale-field leaks (P1-3)."""

    session_id: Optional[str] = None
    raw_obs: Optional[Dict[str, Any]] = None
    driven_steps: int = 0
    max_steps: Optional[int] = None
    episode_over: bool = False
    episode_end_reason: str = ""
    closed: bool = False
    evaluation: EvaluationReport = field(
        default_factory=lambda: EvaluationReport(available=False, passed=None)
    )


class FrameHistoryBuffer:
    """Bounded ring buffer of timestamped multi-camera RGB frames for monitor/replay sampling."""

    def __init__(self, max_entries: int = 60) -> None:
        self._buf: Deque[Tuple[float, Dict[str, np.ndarray]]] = deque(
            maxlen=max(1, int(max_entries))
        )

    def append(self, sim_time_s: float, frames: Mapping[str, np.ndarray]) -> None:
        if frames:
            self._buf.append((float(sim_time_s), {k: v for k, v in frames.items()}))

    def clear(self) -> None:
        self._buf.clear()

    def sample(
        self, window_s: float = 5.0, step_s: float = 1.0, min_gap_s: float = 0.6
    ) -> List[Tuple[float, Dict[str, np.ndarray]]]:
        if not self._buf:
            return []
        latest_t = self._buf[-1][0]
        cutoff = latest_t - max(0.0, float(window_s))
        selected: List[Tuple[float, Dict[str, np.ndarray]]] = []
        last_kept: Optional[float] = None
        for ts, imgs in self._buf:
            if ts < cutoff:
                continue
            if last_kept is None or (ts - last_kept) >= max(
                float(step_s), float(min_gap_s)
            ):
                selected.append((ts, dict(imgs)))
                last_kept = ts
        return selected


def extract_wrist_to_tcp_offset_m(
    chain_decl: Optional[Mapping[str, Any]],
) -> Optional[np.ndarray]:
    """Compose trailing fixed tool segments after the last joint (wrist_ft_site -> TCP) in wrist frame."""
    if not isinstance(chain_decl, Mapping):
        return None
    segments = chain_decl.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    last_joint_idx = -1
    for i, seg in enumerate(segments):
        if isinstance(seg, Mapping) and seg.get("joint_index") is not None:
            last_joint_idx = i
    if last_joint_idx < 0 or last_joint_idx >= len(segments) - 1:
        return None
    pos = np.zeros(3, dtype=float)
    rot = np.eye(3, dtype=float)
    for seg in segments[last_joint_idx + 1 :]:
        if not isinstance(seg, Mapping):
            continue
        p = np.asarray(seg.get("position") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
        r = np.asarray(seg.get("rotation") or np.eye(3), dtype=float).reshape(3, 3)
        pos = pos + rot @ p
        rot = rot @ r
    return pos if float(np.linalg.norm(pos)) > 1e-6 else None


def _rotate_sensor_vector(
    vec: Sequence[float],
    sensor_rot: Optional[np.ndarray],
    sample_frame: Optional[str],
    sign_convention: Optional[str] = None,
) -> Tuple[float, float, float]:
    arr = np.asarray(vec, dtype=float).reshape(3)
    # MuJoCo force/torque sensors report parent-on-child interaction wrench (= -F_env_on_robot).
    # Normalize to canonical environment_on_robot reaction wrench expected by all admittance/insertion skills.
    if str(sign_convention or "").strip().lower() == "mujoco_force_torque":
        arr = -arr
    if sensor_rot is not None and (
        sample_frame is None or sample_frame in ("", "sensor_site")
    ):
        arr = np.asarray(sensor_rot, dtype=float).reshape(3, 3) @ arr
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _transport_torque_to_tcp(
    force_frame: Tuple[float, float, float],
    torque_frame: Tuple[float, float, float],
    sensor_rot: Optional[np.ndarray],
    sensor_to_tcp_m: Optional[Sequence[float]],
    sample_frame: Optional[str],
) -> Tuple[float, float, float]:
    """Shift reaction torque from wrist sensor site to TCP: T_tcp = T_sensor - r_sensor_to_tcp x F."""
    if sensor_to_tcp_m is None or sensor_rot is None:
        return torque_frame
    if sample_frame not in (None, "", "sensor_site"):
        return torque_frame
    r_local = np.asarray(sensor_to_tcp_m, dtype=float).reshape(3)
    if float(np.linalg.norm(r_local)) <= 1e-6:
        return torque_frame
    r_frame = np.asarray(sensor_rot, dtype=float).reshape(3, 3) @ r_local
    t_tcp = np.asarray(torque_frame, dtype=float) - np.cross(
        r_frame, np.asarray(force_frame, dtype=float)
    )
    return (float(t_tcp[0]), float(t_tcp[1]), float(t_tcp[2]))


def _extract_sample_time_ns(
    entry: Mapping[str, Any], raw_obs: Mapping[str, Any]
) -> int:
    for field_name in (
        "sample_time_ns",
        "interval_end_time_ns",
        "sim_time_ns",
        "timestamp_ns",
    ):
        val = entry.get(field_name)
        if val is not None and val != "":
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return int(raw_obs.get("sim_time_ns") or 0)


def decode_wrench_window(
    raw_obs: Mapping[str, Any],
    *,
    key: str = "wrist_wrench_samples",
    frame_name: str = "cubesat_bus",
    sensor_rotation_in_frame: Optional[np.ndarray] = None,
    sensor_to_tcp_m: Optional[Sequence[float]] = None,
) -> Optional[WrenchWindow]:
    """Decode 200 Hz wrist wrench samples, rotate into frame_name, and transport torque to TCP."""
    raw_samples = raw_obs.get(key)
    if not raw_samples and isinstance(raw_obs.get("wrist_wrench"), Mapping):
        raw_samples = raw_obs["wrist_wrench"].get("samples")
    if isinstance(raw_samples, list) and raw_samples:
        samples: List[WrenchSample] = []
        for entry in raw_samples:
            if not isinstance(entry, Mapping):
                continue
            f = entry.get("force_n") or entry.get("force") or (0.0, 0.0, 0.0)
            t = entry.get("torque_nm") or entry.get("torque") or (0.0, 0.0, 0.0)
            s_frame = entry.get("frame")
            sign_conv = entry.get("sign_convention")
            ts = _extract_sample_time_ns(entry, raw_obs)
            f_rot = _rotate_sensor_vector(
                f, sensor_rotation_in_frame, s_frame, sign_conv
            )
            t_rot = _rotate_sensor_vector(
                t, sensor_rotation_in_frame, s_frame, sign_conv
            )
            t_tcp = _transport_torque_to_tcp(
                f_rot, t_rot, sensor_rotation_in_frame, sensor_to_tcp_m, s_frame
            )
            samples.append(
                WrenchSample(timestamp_ns=ts, force_n=f_rot, torque_nm=t_tcp)
            )
        if samples:
            return WrenchWindow.from_samples(frame_name=frame_name, samples=samples)
    single = (
        raw_obs.get("wrist_wrench")
        if key == "wrist_wrench_samples"
        else raw_obs.get("capture_wrist_wrench")
    )
    if isinstance(single, Mapping) and ("force_n" in single or "force" in single):
        f = single.get("force_n") or single.get("force") or (0.0, 0.0, 0.0)
        t = single.get("torque_nm") or single.get("torque") or (0.0, 0.0, 0.0)
        s_frame = single.get("frame")
        sign_conv = single.get("sign_convention")
        ts = _extract_sample_time_ns(single, raw_obs)
        f_rot = _rotate_sensor_vector(f, sensor_rotation_in_frame, s_frame, sign_conv)
        t_rot = _rotate_sensor_vector(t, sensor_rotation_in_frame, s_frame, sign_conv)
        t_tcp = _transport_torque_to_tcp(
            f_rot, t_rot, sensor_rotation_in_frame, sensor_to_tcp_m, s_frame
        )
        return WrenchWindow.from_samples(
            frame_name=frame_name,
            samples=(WrenchSample(timestamp_ns=ts, force_n=f_rot, torque_nm=t_tcp),),
        )
    return None


def decode_capture_jaws(raw_obs: Mapping[str, Any]) -> Optional[CaptureJawState]:
    """Decode SpaceSim capture_jaws payload using boolean jaw_contact list."""
    raw = raw_obs.get("capture_jaws")
    if not isinstance(raw, Mapping):
        return None
    jc = raw.get("jaw_contact")
    if isinstance(jc, (list, tuple)):
        contacts = tuple(bool(v) for v in jc)
    else:
        n_contact = int(raw.get("jaws_in_contact", 0))
        contacts = tuple(i < n_contact for i in range(4))
    jf_raw = raw.get("jaw_forces_n")
    jaw_forces = (
        tuple(float(v) for v in jf_raw) if isinstance(jf_raw, (list, tuple)) else ()
    )
    return CaptureJawState(
        jaw_contact=contacts,
        jaw_forces_n=jaw_forces,
        pad_force_n=float(raw.get("pad_force_n", 0.0)),
        opening_norm=None
        if raw.get("opening_norm") is None
        else float(raw["opening_norm"]),
        stage=str(raw.get("stage") or ""),
        latch_equipped=bool(raw.get("latch_equipped", False)),
        latch_locked=bool(raw.get("latch_locked", False)),
    )


def decode_camera_frame(
    canonical_name: str,
    entry: Mapping[str, Any],
    *,
    timestamp_ns: Optional[int] = None,
    cam2base_override: Optional[Sequence[Sequence[float]]] = None,
) -> CameraFrame:
    """Decode one SpaceSim camera payload into a calibrated L0 CameraFrame."""
    b64 = entry.get("rgb_jpeg") or entry.get("data") or entry.get("image_b64")
    rgb_arr: Optional[np.ndarray] = None
    width = int(entry.get("width") or 0)
    height = int(entry.get("height") or 0)
    if isinstance(b64, str) and b64:
        raw_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb_arr = np.asarray(img, dtype=np.uint8)
        height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    k_raw = entry.get("intrinsic")
    c2b_raw = (
        cam2base_override if cam2base_override is not None else entry.get("cam2base")
    )
    intrinsic = (
        None if k_raw is None else tuple(tuple(float(v) for v in row) for row in k_raw)
    )
    cam2base = (
        None
        if c2b_raw is None
        else tuple(tuple(float(v) for v in row) for row in c2b_raw)
    )
    return CameraFrame(
        name=canonical_name,
        width=width,
        height=height,
        rgb_jpeg=b64 if isinstance(b64, str) else None,
        rgb_array=rgb_arr,
        depth_png16=entry.get("depth_png16")
        if isinstance(entry.get("depth_png16"), str)
        else None,
        depth_scale=float(entry.get("depth_scale", 0.001)),
        depth_min_range_m=None
        if entry.get("depth_min_range_m") is None
        else float(entry["depth_min_range_m"]),
        depth_floor_band_share=float(entry.get("depth_floor_band_share", 0.0)),
        intrinsic=intrinsic,
        cam2base=cam2base,
        timestamp_ns=timestamp_ns,
    )


def _normalize_named_dict(raw: Any, prefix: str) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, (list, tuple)):
        out: Dict[str, Any] = {}
        for idx, item in enumerate(raw):
            if isinstance(item, Mapping):
                key = str(
                    item.get("label")
                    or item.get("name")
                    or item.get("id")
                    or f"{prefix}_{idx}"
                )
                out[key] = dict(item)
            else:
                out[f"{prefix}_{idx}"] = item
        return out
    return {}


def parse_evaluation_payload(payload: Optional[Mapping[str, Any]]) -> EvaluationReport:
    """Parse SpaceSim post-episode ``evaluation`` block returned ONLY after session close."""
    if not isinstance(payload, Mapping) or not payload:
        return EvaluationReport(available=False, passed=None)
    eval_block = (
        payload.get("evaluation")
        if isinstance(payload.get("evaluation"), Mapping)
        else payload
    )
    if not isinstance(eval_block, Mapping) or not eval_block:
        return EvaluationReport(available=False, passed=None)
    available = bool(
        eval_block.get(
            "success_available", eval_block.get("available", "success" in eval_block)
        )
    )
    passed = None if not available else bool(eval_block.get("success"))
    bench = (
        eval_block.get("benchmark")
        if isinstance(eval_block.get("benchmark"), Mapping)
        else {}
    )
    score = bench.get("score", eval_block.get("score"))
    status = str(bench.get("status") or eval_block.get("status") or "")
    milestones = _normalize_named_dict(
        bench.get("milestones") or eval_block.get("milestones"), "milestone"
    )
    stages = _normalize_named_dict(
        bench.get("stage_results") or eval_block.get("stage_results"), "stage"
    )
    return EvaluationReport(
        available=available,
        passed=passed,
        score=None if score is None else float(score),
        status=status,
        milestones=milestones,
        stage_results=stages,
        raw_ground_truth=dict(eval_block),
    )


class SpaceSimSessionCore:
    """Single source of truth for SpaceSim session lifecycle, clock, steps, and post-close eval."""

    def __init__(
        self,
        client: SpaceSimClient,
        *,
        owns_client: bool = False,
        ignored_cameras: Sequence[str] = (),
    ) -> None:
        self.client = client
        self.owns_client = owns_client
        self._ignored_cameras = frozenset(str(c) for c in ignored_cameras)
        self.state = SessionState()
        self.history = FrameHistoryBuffer()
        self._recorder: Optional[RecorderSink] = None

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None:
        self._recorder = recorder

    @property
    def sim_time_s(self) -> float:
        obs = self.state.raw_obs or {}
        return int(obs.get("sim_time_ns") or 0) * 1e-9

    @property
    def raw_obs(self) -> Dict[str, Any]:
        if self.state.raw_obs is None:
            raise SpaceSimError("SpaceSimSessionCore is not connected")
        return self.state.raw_obs

    def expected_observation(self) -> Dict[str, str]:
        obs = self.raw_obs
        return {
            "render_session_id": str(obs["render_session_id"]),
            "render_frame_id": str(obs["render_frame_id"]),
            "sim_time_ns": str(obs["sim_time_ns"]),
        }

    def start_session(
        self,
        *,
        instruction: str,
        task_name: str,
        max_steps: int,
        idle_timeout_s: float,
        record: bool = False,
        reset: bool = False,
        gripper_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically reset all session state and open a fresh SpaceSim policy session."""
        self.state = SessionState(max_steps=int(max_steps))
        self.history.clear()
        resp = self.client.start_policy_session(
            instruction=instruction,
            task_name=task_name,
            reset=reset,
            record=record,
            max_steps=max_steps,
            idle_timeout_s=idle_timeout_s,
            gripper_mode=gripper_mode,
        )
        self.state.session_id = str(resp["session_id"])
        self._ingest_response(resp, executed_fallback=0)
        return resp

    def step_actions(
        self,
        actions: List[List[float]],
        *,
        action_space: str,
        kinematics: Optional[Dict[str, Any]] = None,
        gripper_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Single authoritative stepping entry: enforces done-lock and accumulates driven_steps (P0-2/P0-3)."""
        if self.state.session_id is None:
            raise SpaceSimError("Cannot step before start_session()")
        if self.state.episode_over:
            raise SpaceSimError(
                f"Cannot step SpaceSim session {self.state.session_id}: episode already terminated "
                f"({self.state.episode_end_reason or 'done'})"
            )
        eff_actions = actions
        if self.state.max_steps is not None:
            remaining = int(self.state.max_steps) - int(self.state.driven_steps)
            if remaining <= 0:
                self.state.episode_over = True
                self.state.episode_end_reason = (
                    self.state.episode_end_reason or "budget_exhausted"
                )
                return {
                    "done": True,
                    "observation": self.state.raw_obs,
                    "executed_steps": 0,
                }
            if len(eff_actions) > remaining:
                eff_actions = eff_actions[:remaining]
        eff_kinematics = kinematics
        if action_space == "eef_pose_absolute" and eff_kinematics is None:
            raw_kin = self.raw_obs.get("kinematics")
            if isinstance(raw_kin, Mapping):
                eff_kinematics = dict(raw_kin)
        try:
            resp = self.client.step_policy(
                self.state.session_id,
                expected_observation=self.expected_observation(),
                actions=eff_actions,
                action_space=action_space,
                kinematics=eff_kinematics,
                gripper_mode=gripper_mode,
            )
        except SpaceSimError as exc:
            msg = str(exc).lower()
            if "http 409" in msg and (
                "budget exceeded" in msg
                or "already completed" in msg
                or "already ended" in msg
            ):
                self.state.episode_over = True
                self.state.episode_end_reason = "budget_exhausted_409"
                return {
                    "done": True,
                    "observation": self.state.raw_obs,
                    "executed_steps": 0,
                }
            raise
        self._ingest_response(resp, executed_fallback=len(eff_actions))
        if self.state.max_steps is not None and self.state.driven_steps >= int(
            self.state.max_steps
        ):
            self.state.episode_over = True
            self.state.episode_end_reason = (
                self.state.episode_end_reason or "budget_exhausted"
            )
        return resp

    def save_checkpoint(self) -> Dict[str, Any]:
        if self.state.session_id is None:
            raise SpaceSimError("Cannot save checkpoint without active session")
        return self.client.save_policy_checkpoint(self.state.session_id, self.raw_obs)

    def restore_checkpoint(self, checkpoint_id: str) -> Dict[str, Any]:
        if self.state.session_id is None:
            raise SpaceSimError("Cannot restore checkpoint without active session")
        resp = self.client.restore_policy_checkpoint(
            self.state.session_id, checkpoint_id, self.raw_obs
        )
        if resp.get("session_id"):
            self.state.session_id = str(resp["session_id"])
        self.state.episode_over = bool(resp.get("done", False))
        self.state.episode_end_reason = ""
        if resp.get("steps") is not None:
            self.state.driven_steps = int(resp["steps"])
        self._ingest_response(resp, executed_fallback=0)
        return resp

    def step_counters(self) -> Dict[str, Any]:
        return {
            "driven_steps": int(self.state.driven_steps),
            "max_steps": self.state.max_steps,
            "sim_time_s": round(self.sim_time_s, 4),
            "episode_over": bool(self.state.episode_over),
        }

    def close(self, *, stop_scene: bool = False) -> EvaluationReport:
        """Close the policy session and capture post-episode authoritative evaluation once."""
        try:
            if self.state.session_id is not None and not self.state.closed:
                sid = self.state.session_id
                try:
                    close_resp = self.client.close_policy_session(sid)
                    report = parse_evaluation_payload(close_resp)
                    if not report.available:
                        try:
                            eval_resp = self.client.get_session_evaluation(sid)
                            report = parse_evaluation_payload(eval_resp)
                        except SpaceSimError:
                            pass
                    self.state.evaluation = report
                finally:
                    self.state.closed = True
                    self.state.episode_over = True
        finally:
            if stop_scene:
                try:
                    self.client.stop_scene()
                except SpaceSimError:
                    pass
            if self.owns_client:
                self.client.close()
        return self.state.evaluation

    def collect_evaluation(self) -> EvaluationReport:
        """Return cached post-episode evaluation; queries GET .../evaluation only after session close."""
        if self.state.evaluation.available:
            return self.state.evaluation
        if self.state.closed and self.state.session_id is not None:
            try:
                self.state.evaluation = parse_evaluation_payload(
                    self.client.get_session_evaluation(self.state.session_id)
                )
            except SpaceSimError:
                return self.state.evaluation
        return self.state.evaluation

    def _ingest_response(
        self, resp: Mapping[str, Any], *, executed_fallback: int
    ) -> None:
        obs = resp.get("observation")
        if isinstance(obs, Mapping):
            self.state.raw_obs = dict(obs)
        execution = (
            resp.get("execution") if isinstance(resp.get("execution"), Mapping) else {}
        )
        steps = int(execution.get("executed_steps", executed_fallback))
        self.state.driven_steps += max(0, steps)
        if bool(resp.get("done", False)):
            self.state.episode_over = True
            self.state.episode_end_reason = str(
                resp.get("done_reason") or execution.get("reason") or "done"
            )
        self._record_frames_from_obs()

    def _record_frames_from_obs(self) -> None:
        obs = self.state.raw_obs or {}
        images = obs.get("images")
        if not isinstance(images, Mapping):
            return
        rgb_map: Dict[str, np.ndarray] = {}
        ts = self.sim_time_s
        for cam_name, entry in images.items():
            if str(cam_name) in self._ignored_cameras:
                continue
            if not isinstance(entry, Mapping):
                continue
            b64 = entry.get("rgb_jpeg") or entry.get("data") or entry.get("image_b64")
            if not isinstance(b64, str) or not b64:
                continue
            raw_bytes = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
            rgb_map[str(cam_name)] = arr
            if self._recorder is not None:
                self._recorder.on_frame(
                    str(cam_name), raw_bytes, int(arr.shape[1]), int(arr.shape[0]), ts
                )
        if rgb_map:
            self.history.append(ts, rgb_map)
