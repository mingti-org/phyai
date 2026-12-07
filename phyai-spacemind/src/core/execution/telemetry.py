"""Objective Observation builder and whitelist-enforced TelemetryRenderer (L4b)."""

from __future__ import annotations

import math
import re
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.contracts.actions import ExecutionReceipt
from src.contracts.observation import Observation, TelemetrySnapshot, WrenchSummary
from src.contracts.pose import Pose
from src.contracts.profiles import EnvProfile
from src.contracts.robot import Capabilities, HardwareSnapshot, LowLevelControlPort
from src.core.grounding.locator import LocatedTarget
from src.core.grounding.workspace_tracker import ClearanceTracker
from src.kinematics.clearance import grasp_from_reading
from src.kinematics.transforms import approach_axis

ALLOWED_TELEMETRY_FIELDS = frozenset(
    {
        "sim_time_s",
        "frame_name",
        "frame_epoch",
        "active_arm",
        "tcp_position_mm",
        "tool_approach_dir",
        "jaw_opening_axis_desc",
        "gripper_commanded",
        "jaw_separation_mm",
        "holding_inferred",
        "clearance_mm",
        "clearance_measured_live",
        "wrist_wrench",
        "capture_jaws",
        "inactive_arms",
        "landmarks_mm",
        "panel_frame_source",
    }
)

FORBIDDEN_PROMPT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpolicy_task_state\b", re.I),
    re.compile(r"\bbenchmark_score\b", re.I),
    re.compile(r"\bscore\s*=", re.I),
    re.compile(r"\bat_work_pose\b", re.I),
    re.compile(r"\bat_work\s*=", re.I),
    re.compile(r"\binterface_center_target_m\b", re.I),
    re.compile(r"\bjaw_contact_counts\b", re.I),
    re.compile(r"\bCAPTURE_ALIGNED\b"),
    re.compile(r"\bCAPTURE_LOCKED\b"),
    re.compile(r"\bTARGET_HANDOFF_READY\b"),
    re.compile(r"\bLOCKING ROD SURVEY COMPLETE\b"),
    re.compile(r"\bFASTENER_LOOSENED\b"),
    re.compile(r"\bROD_FOLDED_IN_CLIP\b"),
    re.compile(r"\bROD_AT_HOOK\b"),
    re.compile(r"\bROD_LOCKED\b"),
    re.compile(r"\bNEXT:\s*issue\b", re.I),
    re.compile(r"\bset\s+done\s*=\s*true\b", re.I),
    re.compile(r"\bLEFT toward locking rod\b", re.I),
    re.compile(r"\bRIGHT toward.*plug plates\b", re.I),
)


def assert_clean_prompt_text(text: str) -> None:
    """Guardrail ensuring zero privileged fields, milestone codes, or puppet directives reach a VLM."""
    for pat in FORBIDDEN_PROMPT_PATTERNS:
        match = pat.search(text)
        if match is not None:
            raise ValueError(
                f"Forbidden privileged/steering token detected in VLM prompt text: {match.group(0)!r}"
            )


def _describe_direction(vec: np.ndarray, directions: Mapping[str, Any]) -> str:
    v = np.asarray(vec, dtype=float).reshape(3)
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        return "UNKNOWN"
    u = v / norm
    scored: List[Tuple[float, str]] = []
    for name, raw in directions.items():
        ax = np.asarray(
            raw["axis"] if isinstance(raw, Mapping) else raw, dtype=float
        ).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if ax_n > 1e-9:
            dot = float(np.dot(u, ax / ax_n))
            if dot > 0.35:
                scored.append((dot, str(name).upper()))
    scored.sort(reverse=True)
    if not scored:
        return f"[{u[0]:.2f}, {u[1]:.2f}, {u[2]:.2f}]"
    return " / ".join(name for _, name in scored[:2])


def _describe_jaw_axis(
    pose: Pose, local_jaw_axis: Sequence[float], directions: Mapping[str, Any]
) -> str:
    world_axis = pose.rotation @ np.asarray(local_jaw_axis, dtype=float).reshape(3)
    horiz = float(np.hypot(world_axis[0], world_axis[1]))
    tilt_deg = abs(math.degrees(math.atan2(float(world_axis[2]), max(horiz, 1e-9))))
    label = _describe_direction(world_axis, directions)
    return f"{label} ({tilt_deg:.0f} deg from horizontal)"


def build_observer(
    port: LowLevelControlPort,
    env_profile: EnvProfile,
) -> Callable[[], Observation]:
    """Return a thread-safe objective observer callable that also publishes a read-only ``.latest()`` snapshot."""
    dir_table = env_profile.load_directions()["directions"]
    clearance_trackers: Dict[Tuple[str, int], ClearanceTracker] = {}
    lock = threading.Lock()
    latest_box: List[Optional[Observation]] = [None]

    def observe() -> Observation:
        with lock:
            caps: Capabilities = port.capabilities()
            snap: HardwareSnapshot = port.observe_hardware()
            pose = snap.active_pose()
            spec = caps.arm_spec(snap.active_arm)
            grip = snap.active_gripper()
            grasp = grasp_from_reading(grip, capabilities=caps)

            tracker_key = (snap.active_arm, int(snap.frame_epoch))
            tracker = clearance_trackers.get(tracker_key)
            if tracker is None:
                tracker = ClearanceTracker(
                    control_offset_m=caps.control_point_offset_m,
                    table_z_m=caps.table_z_m,
                )
                clearance_trackers[tracker_key] = tracker
            tracker.table_z_m = caps.table_z_m
            wrist_cam = snap.cameras.get(spec.wrist_camera or "wrist")
            clr_mm, clr_live = tracker.measure(wrist_cam, pose)

            wrench_summary = (
                None
                if snap.wrist_wrench is None
                else WrenchSummary.from_window(snap.wrist_wrench)
            )
            inactive: Dict[str, Dict[str, Any]] = {}
            for arm_id, arm_pose in snap.arm_poses.items():
                if arm_id == snap.active_arm:
                    continue
                g_other = snap.grippers.get(arm_id)
                inactive[arm_id] = {
                    "tcp_mm": [
                        round(float(v) * 1000.0, 1) for v in arm_pose.position_m
                    ],
                    "jaw_mm": None
                    if (g_other is None or g_other.opening_m is None)
                    else round(g_other.opening_m * 1000.0, 1),
                }

            landmarks: Dict[str, Dict[str, Any]] = {}
            for lm_name, lm_xyz in env_profile.landmarks.items():
                delta = np.asarray(lm_xyz, dtype=float) - pose.position_m
                landmarks[lm_name] = {
                    "offset_mm": [round(float(v) * 1000.0, 1) for v in delta],
                    "distance_mm": round(float(np.linalg.norm(delta)) * 1000.0, 1),
                }

            app_vec = approach_axis(
                pose,
                snap_down=caps.has_table and caps.gravity,
                local_axis=spec.tool_approach_axis_local,
            )
            telemetry = TelemetrySnapshot(
                sim_time_s=snap.sim_time_s,
                frame_name=snap.frame_name,
                frame_epoch=snap.frame_epoch,
                active_arm=snap.active_arm,
                tcp_position_mm=(
                    float(pose.position_m[0] * 1000.0),
                    float(pose.position_m[1] * 1000.0),
                    float(pose.position_m[2] * 1000.0),
                ),
                tool_approach_dir=_describe_direction(app_vec, dir_table),
                jaw_opening_axis_desc=_describe_jaw_axis(
                    pose, spec.tool_jaw_axis_local, dir_table
                ),
                gripper_commanded=grip.commanded,
                jaw_separation_mm=None
                if grip.opening_m is None
                else float(grip.opening_m * 1000.0),
                holding_inferred=grasp.holding,
                clearance_mm=clr_mm,
                clearance_measured_live=clr_live,
                wrist_wrench=wrench_summary,
                capture_jaws=snap.capture_jaws,
                inactive_arms=inactive,
                landmarks_mm=landmarks,
                panel_frame_source=caps.panel_frame_source,
            )

            cam_names: List[str] = []
            images: List[np.ndarray] = []
            for cname, frame in snap.cameras.items():
                if frame.rgb_array is not None:
                    cam_names.append(cname)
                    images.append(frame.rgb_array)
            obs = Observation(
                capture_time=snap.sim_time_s,
                images=tuple(images),
                camera_names=tuple(cam_names),
                raw_cameras=snap.cameras,
                pose=pose,
                telemetry=telemetry,
                camera_legend=caps.camera_legend or env_profile.camera_legend,
            )
            latest_box[0] = obs
            return obs

    def latest() -> Optional[Observation]:
        return latest_box[0]

    setattr(observe, "latest", latest)
    return observe


class TelemetryRenderer:
    """Renders strictly objective sensor measurements, 3D grounding offsets, and ExecutionReceipts."""

    def __init__(self, directions: Mapping[str, Any]) -> None:
        self._directions = dict(directions)

    @staticmethod
    def render_live_capabilities(caps: Capabilities, fallback_block: str = "") -> str:
        """Render live frame/arm/limit summary so epoch transitions never serve stale startup capabilities."""
        arm_list = ", ".join(f"{a.arm_id}({a.actuator_kind})" for a in caps.arms)
        lines = [
            f"backend: {caps.backend_name} | active_frame: {caps.frame_name} (frame_epoch={caps.frame_epoch})",
            f"active_arm: {caps.active_arm} | arms: [{arm_list}] | control_hz: {caps.control_hz:.1f}",
            f"limits: max_move={caps.max_command_translation_m * 1000.0:.0f} mm, "
            f"max_rotate={math.degrees(caps.max_command_rotation_rad):.0f} deg, "
            f"wrist_wrench={caps.has_wrist_wrench}, joint_servo={caps.supports_joint_servo}",
        ]
        if caps.panel_frame_source:
            lines.append(f"panel_frame_source: {caps.panel_frame_source}")
        if caps.available_worksurfaces:
            lines.append(
                f"available_worksurfaces: [{', '.join(caps.available_worksurfaces)}]"
            )
        if fallback_block:
            for ln in fallback_block.splitlines():
                if ln.startswith("enabled_skills:") or ln.startswith("notes:"):
                    lines.append(ln)
        return "\n".join(lines)

    def render_telemetry(self, t: TelemetrySnapshot) -> str:
        frame_tag = (
            t.frame_name
            if not t.panel_frame_source
            else f"{t.frame_name} [source: {t.panel_frame_source}]"
        )
        lines = [
            f"TELEMETRY (t = {t.sim_time_s:.2f} s, frame = {frame_tag}, epoch = {t.frame_epoch}, active_arm = {t.active_arm}):",
            f"- tcp_pose_mm: [{t.tcp_position_mm[0]:.1f}, {t.tcp_position_mm[1]:.1f}, {t.tcp_position_mm[2]:.1f}]; "
            f"approach_axis: {t.tool_approach_dir}; jaw_axis: {t.jaw_opening_axis_desc}",
        ]
        jaw_txt = (
            "unavailable"
            if t.jaw_separation_mm is None
            else f"{t.jaw_separation_mm:.1f} mm"
        )
        hold_txt = (
            "unknown" if t.holding_inferred is None else str(t.holding_inferred).lower()
        )
        if not (t.active_arm == "capture" and t.capture_jaws is not None):
            lines.append(
                f"- gripper[{t.active_arm}]: commanded={t.gripper_commanded or 'none'}; jaw_separation={jaw_txt}; "
                f"holding_inferred={hold_txt} (source: jaw_encoder)"
            )
        if t.clearance_mm is not None:
            lines.append(
                f"- clearance_along_approach: {t.clearance_mm:.1f} mm (live_depth={str(t.clearance_measured_live).lower()})"
            )
        if t.wrist_wrench is not None:
            w = t.wrist_wrench
            lines.append(
                f"- wrist_wrench_200hz: force=[{w.force_xyz_n[0]:.2f}, {w.force_xyz_n[1]:.2f}, {w.force_xyz_n[2]:.2f}] N "
                f"(|F|={w.force_norm_n:.2f} N, peak={w.window_peak_force_n:.2f} N); "
                f"torque=[{w.torque_xyz_nm[0]:.3f}, {w.torque_xyz_nm[1]:.3f}, {w.torque_xyz_nm[2]:.3f}] Nm "
                f"(|M|={w.torque_norm_nm:.3f} Nm)"
            )
        if t.capture_jaws is not None:
            j = t.capture_jaws
            clamped_txt = str(
                bool(j.latch_locked or (j.all_in_contact and j.pad_force_n >= 4.0))
            ).lower()
            latch_suffix = (
                f"; mechanical_latch={str(j.latch_locked).lower()}"
                if j.latch_equipped
                else ""
            )
            lines.append(
                f"- capture_jaws[capture]: jaw_contact={list(j.jaw_contact)} ({j.jaws_in_contact}/{len(j.jaw_contact)}); "
                f"pad_force={j.pad_force_n:.2f} N; clamped={clamped_txt}{latch_suffix}"
            )
        for arm_id, info in sorted(t.inactive_arms.items()):
            lines.append(
                f"- inactive_arm[{arm_id}]: tcp_mm={info['tcp_mm']}, jaw_mm={info['jaw_mm']}"
            )
        for lm_name, info in sorted(t.landmarks_mm.items()):
            lines.append(
                f"- landmark[{lm_name}]: offset_mm={info['offset_mm']} (dist={info['distance_mm']} mm)"
            )
        text = "\n".join(lines)
        assert_clean_prompt_text(text)
        return text

    def render_grounding(self, located: Optional[LocatedTarget], tcp_pose: Pose) -> str:
        if located is None:
            return "(no 3D target localization available)"
        offset_m = located.point_m - tcp_pose.position_m
        parts: List[str] = []
        used_axes: set[Tuple[int, int, int]] = set()
        for word, raw in self._directions.items():
            ax = np.asarray(
                raw["axis"] if isinstance(raw, Mapping) else raw, dtype=float
            ).reshape(3)
            norm = float(np.linalg.norm(ax))
            if norm < 1e-9:
                continue
            u = ax / norm
            proj_mm = float(np.dot(offset_m, u)) * 1000.0
            key = tuple(int(round(abs(v) * 100)) for v in u)
            if proj_mm >= 2.0 and key not in used_axes:
                parts.append(f"{proj_mm:.1f} mm {word.upper()}")
                used_axes.add(key)
        p_mm = located.point_m * 1000.0
        extra = []
        if located.skew_mm is not None:
            extra.append(f"skew={located.skew_mm:.1f} mm")
        if located.cluster_span_mm is not None:
            extra.append(f"cluster_span_mm={list(located.cluster_span_mm)}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        text = (
            f"target={located.target!r} via {located.source}: "
            f"point_mm=[{p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}], "
            f"offset_from_tcp={', '.join(parts) or 'aligned (<2 mm)'}, "
            f"est_error_mm={located.error_mm:.1f}{suffix}"
        )
        assert_clean_prompt_text(text)
        return text

    def render_receipts(self, receipts: Sequence[ExecutionReceipt]) -> str:
        if not receipts:
            return "(none yet)"
        lines: List[str] = []
        for idx, r in enumerate(receipts, 1):
            parts = [
                f"{idx}. {r.action_type} ({r.label}) -> outcome={r.outcome}, stop_reason={r.stop_reason}",
                f"along={r.along_axis_mm:.1f} mm, lateral={r.lateral_drift_mm:.1f} mm, turned={r.turned_deg:.1f} deg, dt={r.elapsed_s:.2f} s",
            ]
            if r.peak_force_n is not None:
                parts.append(f"peak_force={r.peak_force_n:.2f} N")
            if r.peak_torque_nm is not None:
                parts.append(f"peak_torque={r.peak_torque_nm:.3f} Nm")
            if r.final_jaw_separation_mm is not None:
                parts.append(f"jaw_mm={r.final_jaw_separation_mm:.1f}")
            if r.metrics:
                kv = ", ".join(f"{k}={v}" for k, v in sorted(r.metrics.items()))
                parts.append(f"metrics=({kv})")
            lines.append("; ".join(parts))
        text = "\n".join(lines)
        assert_clean_prompt_text(text)
        return text
