"""Video rendering, frame capture, and dashboard display helpers for deploy_client."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from enactive.runtime.client import policy
from enactive.core.common.artifacts import episode_artifact_relative_path
from enactive.core.common.json_utils import atomic_write_text
from enactive.core.common.wire_io import decode_image, parse_numpy_field
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClient
from enactive.core.common.video_codec import write_h264_video


logger = logging.getLogger(__name__)


def _policy_request_operator_message(error_message: str, *, server_healthy: bool) -> str:
    text = str(error_message)
    planning_timeout = "504 Server Error" in text and any(
        marker in text
        for marker in (
            "planner-turn budget",
            "Responses SSE exceeded",
            "without a function call",
            "no semantic or function-call progress",
            "no typed-event progress",
        )
    )
    if planning_timeout:
        if server_healthy:
            return f"High Policy 规划超时，当前指令已暂停；策略服务仍在线，点击继续可重新规划：{text}"
        return f"High Policy 规划超时，当前指令已暂停；确认策略服务可用后点击继续：{text}"
    if server_healthy:
        return f"策略请求失败，当前指令已暂停；策略服务仍在线，点击继续可重试：{text}"
    return f"策略服务器异常，当前指令已暂停；恢复服务器后点击继续：{text}"


def _episode_folder(spec: EpisodeSpec, ei: int) -> Path:
    """Canonical group/episode directory shared with the policy server."""

    extra = spec.extra if isinstance(spec.extra, dict) else {}
    relative = episode_artifact_relative_path(
        task_type=extra.get("task_type"),
        split=extra.get("split"),
        episode_id=spec.episode_id,
        instruction=spec.instruction,
        backend=extra.get("backend"),
        artifact_id=extra.get("artifact_id"),
    )
    return relative or Path("unscoped") / f"ep_{ei:03d}"


def _save_frame(out_dir: Path, step: int, rgb: np.ndarray) -> bool:
    import cv2

    path = out_dir / f"frame_{step:04d}.png"
    temporary = path.with_name(f".{path.stem}.tmp.png")
    try:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(temporary), bgr):
            raise OSError("OpenCV failed to write PNG")
        temporary.replace(path)
    except (cv2.error, OSError, ValueError) as exc:
        logger.warning("Failed to save client frame %s: %s", path, exc)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            logger.debug("Failed to remove incomplete frame %s", temporary, exc_info=True)
        return False
    return True


def _display_rgb(field: Any) -> np.ndarray:
    """Decode and normalize one display image from a wire observation."""

    if isinstance(field, str):
        arr = decode_image(field)
    elif isinstance(field, dict) and "__numpy__" in field:
        arr = parse_numpy_field(field, default=None)
    else:
        arr = np.asarray(field) if field is not None else None
    if arr is None:
        raise ValueError("display image field is empty")
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3:
        raise ValueError(f"display rgb must be HxWxC, got shape={arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size and float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def _observation_rgb(obs: dict[str, Any]) -> np.ndarray:
    """Extract the primary display RGB from a simulator wire observation."""

    field = obs.get("rgb")
    if field is None:
        field = obs.get("image")
    if field is None:
        field = obs.get("rgb_front")
    if field is None:
        raise KeyError("observation must contain rgb, image, or rgb_front for client-side display")
    return _display_rgb(field)


def _observation_rgb_views(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract model camera views plus dashboard-only UE views."""

    views: dict[str, np.ndarray] = {}
    model_views = obs.get("rgb_views")
    if isinstance(model_views, dict):
        for source, target in (
            ("base", "front"),
            ("left_wrist", "left"),
            ("right_wrist", "right"),
        ):
            field = model_views.get(source)
            if field is not None:
                views[target] = _display_rgb(field)
    for name in ("front", "left", "right", "rear"):
        field = obs.get(f"rgb_{name}")
        if field is not None:
            views[name] = _display_rgb(field)
    if "front" not in views:
        views["front"] = _observation_rgb(obs)
    overhead = obs.get("dashboard_rgb_overhead")
    if overhead is not None:
        views["overhead"] = _display_rgb(overhead)
    return views


def _update_dashboard(dashboard, obs: dict[str, Any], trajectory, meta: dict[str, Any]) -> None:
    views = _observation_rgb_views(obs)
    published_meta = dict(meta)
    for key in (
        "benchmark_instruction",
        "benchmark_task_id",
        "benchmark_trial_index",
        "interactive_instruction",
        "task_success",
        "task_type",
        "split",
        "step_id",
        "max_steps",
        "max_act_calls",
        "last_primitive_result",
        "manipulation_scene",
    ):
        if key in obs:
            published_meta.setdefault(key, obs[key])
    dashboard.update(views["front"], trajectory, published_meta, raw_views=views)


_HIGH_POLICY_RESULT_FIELDS = (
    "high_policy_active",
    "high_policy_mode",
    "high_policy_scheduler",
    "high_policy_output_enabled",
    "high_policy_instruction",
    "low_policy_instruction",
    "high_policy_segment_id",
    "high_policy_segment_action_call",
    "high_policy_plan_id",
    "high_policy_action",
    "high_policy_arguments",
    "high_policy_confidence",
    "high_policy_summary",
    "high_policy_debug",
    "high_policy_events",
)


def _copy_high_policy_result_fields(target: dict[str, Any], result: dict[str, Any]) -> None:
    for key in _HIGH_POLICY_RESULT_FIELDS:
        if key in result:
            target[key] = result[key]


def _result_execution_phase(result: dict[str, Any]) -> tuple[str, str]:
    if bool(result.get("stop", False)):
        return "finished", "High Policy 请求结束任务"
    event = result.get("control_event")
    if isinstance(event, dict) and event.get("type") == "manipulation_primitive":
        name = str(event.get("name") or result.get("high_policy_action") or "primitive")
        return "analytic_primitive", f"执行 {name}"
    if result.get("continuous_action") is not None:
        action = str(result.get("high_policy_action") or "model action")
        horizon = result.get("chunk_execute_horizon")
        detail = f"执行 {action}"
        if horizon is not None:
            detail += f" · {int(horizon)} simulator steps"
        return "low_policy", detail
    return "observing", "等待新的环境观测"


def _refresh_dashboard_server_status(dashboard, client: policy.EnactiveServerClient) -> None:
    ok, status = client.health_status()
    dashboard.set_server_status(ok, status)
    if hasattr(dashboard, "set_server_runtime"):
        dashboard.set_server_runtime(client.runtime_status())


def _observation_camera_pitch_deg(obs: dict[str, Any]) -> float | None:
    value = obs.get("camera_pitch_deg", obs.get("camera_pitch"))
    if value is None:
        return None
    try:
        return float(np.asarray(value).reshape(-1)[0])
    except Exception:
        return None


def _parse_camera_pitch_control(action: str | None) -> float | None:
    if not action or not str(action).startswith("camera_pitch:"):
        return None
    try:
        return float(str(action).split(":", 1)[1])
    except (TypeError, ValueError):
        return None


def _is_environment_control(action: str | None) -> bool:
    normalized = str(action or "")
    return normalized in {"scene_reset", "episode_reset", "robot_enable"} or normalized.startswith("switch_scene:")


def _switch_scene_target(action: str | None) -> str:
    normalized = str(action or "")
    if not normalized.startswith("switch_scene:"):
        return ""
    return normalized.split(":", 1)[1].strip()


_VIDEO_FONT = 0
_VIDEO_FONT_SCALE = 0.5
_VIDEO_TEXT_THICKNESS = 1
_VIDEO_LINE_HEIGHT = 19
_VIDEO_FOOTER_TOP = 8
_VIDEO_FOOTER_BOTTOM = 10


def _wrap_video_text(text: Any, max_width: int) -> list[str]:
    """Wrap overlay text by rendered pixel width, including long path tokens."""

    import cv2

    available = max(1, int(max_width))
    paragraphs = str(text or "").splitlines() or [""]
    lines: list[str] = []
    for paragraph in paragraphs:
        remaining = paragraph.strip()
        if not remaining:
            lines.append("")
            continue
        while remaining:
            end = 1
            last_fit = 0
            last_break = 0
            while end <= len(remaining):
                candidate = remaining[:end]
                width = cv2.getTextSize(
                    candidate,
                    _VIDEO_FONT,
                    _VIDEO_FONT_SCALE,
                    _VIDEO_TEXT_THICKNESS,
                )[0][0]
                if width > available:
                    break
                last_fit = end
                if candidate[-1].isspace() or candidate[-1] in "/_-,;:":
                    last_break = end
                end += 1
            if last_fit >= len(remaining):
                lines.append(remaining.rstrip())
                break
            split_at = last_break or last_fit or 1
            lines.append(remaining[:split_at].rstrip())
            remaining = remaining[split_at:].lstrip()
    return lines


def _video_footer_rows(
    meta: dict[str, Any],
    step: dict[str, Any],
    call_idx: int,
    width: int,
    *,
    run_level: bool,
) -> list[tuple[str, tuple[int, int, int]]]:
    pose = step.get("pose_xyyaw", [0.0, 0.0, 0.0])
    actions = step.get("actions", [])
    server_e2e_ms = step.get("server_e2e_ms", step.get("act_latency_ms"))
    latency = f"  server_e2e={float(server_e2e_ms):.0f}ms" if server_e2e_ms is not None else ""
    status = f"call {call_idx}  pose=({pose[0]:.1f},{pose[1]:.1f},{pose[2]:.0f}deg)  actions={actions}{latency}"
    if run_level:
        fields = (
            (f"run ep{meta.get('episode_index')}: {meta.get('folder', '')}", (255, 255, 255)),
            (str(meta.get("instruction", "")), (220, 220, 220)),
            (status, (0, 255, 0)),
        )
    else:
        fields = (
            (f"ep{meta.get('episode_index')}: {meta.get('instruction', '')}", (255, 255, 255)),
            (status, (0, 255, 0)),
        )
    rows: list[tuple[str, tuple[int, int, int]]] = []
    for text, color in fields:
        rows.extend((line, color) for line in _wrap_video_text(text, width - 12))
    return rows


def _video_footer_height(row_count: int) -> int:
    height = _VIDEO_FOOTER_TOP + max(1, int(row_count)) * _VIDEO_LINE_HEIGHT + _VIDEO_FOOTER_BOTTOM
    return height + height % 2


def _draw_video_footer(canvas: np.ndarray, image_height: int, rows: list[tuple[str, tuple[int, int, int]]]) -> None:
    import cv2

    for index, (text, color) in enumerate(rows):
        y = image_height + _VIDEO_FOOTER_TOP + 14 + index * _VIDEO_LINE_HEIGHT
        cv2.putText(
            canvas,
            text,
            (6, y),
            _VIDEO_FONT,
            _VIDEO_FONT_SCALE,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (6, y),
            _VIDEO_FONT,
            _VIDEO_FONT_SCALE,
            color,
            _VIDEO_TEXT_THICKNESS,
            cv2.LINE_AA,
        )


_VideoFrameRecord = tuple[Path, dict[str, Any], dict[str, Any], int]


def _episode_video_records(ep_dir: Path) -> list[_VideoFrameRecord]:
    frames_dir = ep_dir / "client_frames"
    result = ep_dir / "client_result.json"
    frame_files = sorted(frames_dir.glob("frame_*.png"))
    if not frame_files or not result.is_file():
        return []
    meta = json.loads(result.read_text(encoding="utf-8"))
    steps = {int(step.get("call", index)): step for index, step in enumerate(meta.get("steps", []))}
    frame_call_indices = meta.get("frame_call_indices", [])
    records = []
    for index, frame in enumerate(frame_files):
        call = int(frame_call_indices[index]) if index < len(frame_call_indices) else index
        records.append((frame, meta, steps.get(call, {}), call))
    return records


def _render_client_video(
    path: Path,
    records: list[_VideoFrameRecord],
    *,
    fps: float,
    run_level: bool,
) -> Path | None:
    import cv2

    if not records:
        return None
    first = cv2.imread(str(records[0][0]))
    if first is None:
        return None
    height, width = first.shape[:2]
    footers = [
        _video_footer_rows(meta, step, call, width, run_level=run_level)
        for _, meta, step, call in records
    ]
    padding = _video_footer_height(max(map(len, footers)))

    def frames() -> Iterator[np.ndarray]:
        for index, (record, rows) in enumerate(zip(records, footers, strict=True)):
            frame_path, meta, _, _ = record
            image = first if index == 0 else cv2.imread(str(frame_path))
            if image is None:
                continue
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((height + padding, width, 3), np.uint8)
            canvas[:height] = image
            _draw_video_footer(canvas, height, rows)
            yield canvas
            if not run_level and index == len(records) - 1 and meta.get("stopped_by_model"):
                canvas[height:] = 0
                _draw_video_footer(canvas, height, [*rows[:-1], ("STOP (model)", (0, 200, 255))])
                for _ in range(int(fps)):
                    yield canvas

    write_h264_video(path, frames(), fps=fps, pixel_format="bgr24")
    return path


def render_episode_video(ep_dir: Path, fps: float = 2.0) -> Path | None:
    """Render the policy call overlays for one episode as ``client_video.mp4``."""

    return _render_client_video(
        ep_dir / "client_video.mp4", _episode_video_records(ep_dir), fps=fps, run_level=False
    )


def _render_episode_video_in_background(ep_dir: Path, *, fps: float, logger=None) -> threading.Thread:
    """Encode an interactive episode without blocking dashboard controls."""

    def _render() -> None:
        try:
            import sys

            deploy_mod = sys.modules.get("enactive.runtime.client.deploy")
            render_fn = getattr(deploy_mod, "render_episode_video", render_episode_video)
            video = render_fn(ep_dir, fps=fps)
            if video and logger:
                logger.info("  video -> %s", video)
        except Exception as exc:  # noqa: BLE001 - artifact encoding must not stop the live client
            if logger:
                logger.warning("episode video encoding failed for %s: %s", ep_dir, exc)

    thread = threading.Thread(
        target=_render,
        name=f"episode-video-{ep_dir.name}",
        daemon=True,
    )
    thread.start()
    return thread


def render_run_video(out_dir: Path, episodes: list[dict[str, Any]], fps: float = 2.0) -> Path | None:
    """Stitch all completed client episodes into ``client_run_video.mp4``."""

    frame_records: list[_VideoFrameRecord] = []
    for ep in episodes:
        folder = str(ep.get("folder", "")).strip()
        if not folder:
            continue
        try:
            frame_records.extend(_episode_video_records(out_dir / folder))
        except (OSError, json.JSONDecodeError):
            continue
    return _render_client_video(out_dir / "client_run_video.mp4", frame_records, fps=fps, run_level=True)


def _unique_episode_dir(base_dir: Path) -> Path:
    if not base_dir.exists():
        return base_dir
    for idx in range(1, 1000):
        candidate = base_dir.with_name(f"{base_dir.name}_run{idx:03d}")
        if not candidate.exists():
            return candidate
    return base_dir.with_name(f"{base_dir.name}_{int(time.time())}")


def _write_summary(
    out_dir: Path,
    *,
    backend: SimulatorClient,
    client: policy.EnactiveServerClient,
    run_summary: list[dict[str, Any]],
    run_video: Path | None = None,
) -> dict[str, Any]:
    from enactive.core.common.navigation_normalization import normalization_usage
    scored_episodes = [episode for episode in run_summary if isinstance(episode.get("success"), bool)]
    successes = sum(1 for episode in scored_episodes if episode["success"])
    summary = {
        "backend": backend.name,
        "server_url": client.url,
        "num_episodes": len(run_summary),
        "episodes": run_summary,
        "normalization_usage": normalization_usage(run_summary),
    }
    if scored_episodes:
        summary.update(
            {
                "num_scored_episodes": len(scored_episodes),
                "num_successes": successes,
                "success_rate": successes / len(scored_episodes),
            }
        )
    if run_video is not None and run_video.is_file():
        summary["run_video"] = str(run_video)
    atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


