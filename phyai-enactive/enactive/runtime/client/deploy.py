"""Interactive simulator deployment and artifact lifecycle.

HTTP transport and session release are owned by ``enactive.runtime.client.policy``.
``run_episodes`` drives registered simulator clients and their live UI/video.
"""

from __future__ import annotations

import json
import itertools
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from enactive.core.common.json_utils import atomic_write_text, require_positive_int
from enactive.core.common.policy_protocol import resource_error_kind
from enactive.core.common.profiling import PROFILE_VERSION, enabled
from enactive.runtime.client import policy
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClient
from enactive.runtime.simulator.control import ControlCancelled


from enactive.runtime.client.deploy_media import (  # noqa: F401
    _HIGH_POLICY_RESULT_FIELDS,
    _VIDEO_FONT,
    _VIDEO_FONT_SCALE,
    _VIDEO_FOOTER_BOTTOM,
    _VIDEO_FOOTER_TOP,
    _VIDEO_LINE_HEIGHT,
    _VIDEO_TEXT_THICKNESS,
    _copy_high_policy_result_fields,
    _display_rgb,
    _draw_video_footer,
    _episode_folder,
    _is_environment_control,
    _observation_camera_pitch_deg,
    _observation_rgb,
    _observation_rgb_views,
    _parse_camera_pitch_control,
    _policy_request_operator_message,
    _refresh_dashboard_server_status,
    _render_episode_video_in_background,
    _result_execution_phase,
    _save_frame,
    _switch_scene_target,
    _unique_episode_dir,
    _update_dashboard,
    _video_footer_height,
    _video_footer_rows,
    _wrap_video_text,
    _write_summary,
    render_episode_video,
    render_run_video,
)

DEPLOYMENT_FAILURE_REASONS = frozenset({"server_error", "execution_error"})


def run_one_episode(
    backend: SimulatorClient,
    client: policy.EnactiveServerClient,
    out_dir: Path,
    *,
    spec: EpisodeSpec,
    episode_index: int,
    max_act_calls: int | None = None,
    save_snapshots: bool = False,
    video_fps: float = 2.0,
    dashboard=None,
    intervention=None,
    defer_episode_end: bool = False,
    finalize_on_failure: bool = False,
    logger=None,
) -> dict[str, Any]:
    native_budget = spec.extra.get("max_act_calls", getattr(backend, "max_act_calls", None))
    limits = [
        require_positive_int(budget, field="episode max_act_calls")
        for budget in (native_budget, max_act_calls)
        if budget is not None
    ]
    episode_max_act_calls = min(limits, default=60)
    capabilities = backend.capabilities
    reset_action_chunking = getattr(client, "reset_action_overlap", None)
    # Interactive runs own reset/resume above this loop so a recoverable
    # transport error can keep the current overlap and simulator session.
    if dashboard is None and callable(reset_action_chunking):
        reset_action_chunking()
    ep_dir: Path | None = None
    frames_dir: Path | None = None
    episode_instruction = spec.instruction
    episode_id = spec.episode_id
    scene_id = spec.scene_id
    steps: list[dict[str, Any]] = []
    diagnostics_fn = getattr(backend, "deployment_diagnostics", None)
    diagnostics = diagnostics_fn() if callable(diagnostics_fn) else {}
    action_dimensions = diagnostics.get("action_dimensions", [])
    previous_rtc_step: dict[str, Any] | None = None
    rtc_action_chunks: dict[str, Any] | None = None
    if (
        dashboard is not None
        and hasattr(dashboard, "set_high_policy_events")
        and hasattr(client, "set_progress_callback")
    ):
        client.set_progress_callback(
            lambda progress: dashboard.set_high_policy_events(
                progress.get("high_policy_events", []),
                episode_id=str(progress.get("high_policy_event_episode_id", "")),
                live_output_active=bool(progress.get("high_policy_live_output_active", False)),
                live_output=str(progress.get("high_policy_live_output", "")),
                live_output_round=progress.get("high_policy_live_output_round"),
            )
        )
    stopped = False
    end_reason = "max_calls"
    terminal_info: dict[str, Any] = {}
    frame_call_indices: list[int] = []
    dashboard_control: str | None = None
    latest_observation: dict[str, Any] | None = None
    episode_normalization = None
    t0 = time.time()
    execution_error = None
    policy_calls = 0
    profiling = enabled()

    def record_frame(directory: Path, rgb: np.ndarray, call: int) -> None:
        if _save_frame(directory, len(frame_call_indices), rgb):
            frame_call_indices.append(call)

    def _record_execution_error(
        exc: Exception,
        *,
        call: int,
        obs: dict[str, Any],
        result: dict[str, Any],
        actions: list[int],
        step_record: dict[str, Any],
        server_e2e_ms: float,
        camera_pitch_deg: float | None,
        pose: tuple[float, float, float],
    ) -> None:
        nonlocal execution_error
        execution_error = exc
        cancelled = isinstance(exc, ControlCancelled)
        error_kind = "control_cancelled" if cancelled else "execution_error"
        if cancelled and callable(reset_action_chunking):
            reset_action_chunking()
        error_message = str(exc)
        operator_message = f"动作执行失败：{error_message}"
        if logger:
            logger.error(
                "ep %d call %d backend action execution failed: %s",
                episode_index,
                call,
                error_message,
            )
        try:
            backend.handle_policy_error()
        except Exception as hold_exc:  # noqa: BLE001 - preserve the original execution error
            step_record["hold_error"] = str(hold_exc)
            operator_message += f"；保持位置请求失败：{hold_exc}"
            if logger:
                logger.warning(
                    "ep %d call %d execution-error hold failed: %s",
                    episode_index,
                    call,
                    hold_exc,
                )
        step_record.update(
            {
                "error": error_message,
                "operator_message": operator_message,
                "error_kind": error_kind,
                "stop": False,
            }
        )
        if step_record.get("action_execution_status") == "not_started":
            step_record["action_execution_status"] = "cancelled" if cancelled else "failed"
        if rtc_action_chunks is not None:
            rtc_action_chunks["current"] = dict(step_record)
        if dashboard is None:
            return
        px, py, pyaw = pose
        error_meta = {
            "backend": backend.name,
            "instruction": episode_instruction,
            "episode_id": episode_id,
            "scene_id": scene_id,
            "episode": episode_index,
            "call": call,
            "pose": [round(px, 3), round(py, 3), round(pyaw, 2)],
            "actions": actions,
            "stop": False,
            "server_e2e_ms": round(server_e2e_ms, 1),
            "act_latency_ms": round(server_e2e_ms, 1),
            "termination_kind": error_kind,
            "termination_reason": error_kind,
            "execution_error": error_message,
            "message": operator_message,
            "execution_phase": "error",
            "execution_phase_detail": error_message,
            "execution_phase_started_at": time.time(),
            "action_horizon": result.get("action_horizon"),
            "chunk_execute_horizon": result.get("chunk_execute_horizon"),
            "rtc_action_chunks": rtc_action_chunks,
        }
        if camera_pitch_deg is not None:
            error_meta["camera_pitch_deg"] = round(camera_pitch_deg, 3)
        _copy_high_policy_result_fields(error_meta, result)
        _update_dashboard(
            dashboard,
            obs,
            result.get("trajectory", []),
            error_meta,
        )

    def pop_control():
        if intervention is None:
            return dashboard.pop_control()
        intervention.pump()
        return intervention.terminal_control if intervention.finished and not intervention.terminal_error else None

    calls = itertools.count() if intervention is not None else range(episode_max_act_calls)
    for call in calls:
        if intervention is not None:
            if intervention.act_calls >= episode_max_act_calls or not intervention.wait_policy():
                break
        if call == 0 and backend.is_done():
            latest_observation = backend.get_observation()
            terminal_info = backend.termination_info()
            end_reason = str(terminal_info.get("reason") or "backend_done")
            break
        if dashboard is not None and hasattr(dashboard, "pop_control"):
            dashboard_control = pop_control()
            if dashboard_control:
                end_reason = f"dashboard_{dashboard_control}"
                break
        observation_token = None
        step_profile = {"schema_version": PROFILE_VERSION} if profiling else None
        observation_started = time.perf_counter() if profiling else 0.0
        if intervention is not None:
            observed = intervention.observe()
            if observed is None:
                continue
            obs, observation_token = observed
        else:
            obs = backend.get_observation()
        if step_profile is not None:
            step_profile["observation_ms"] = (time.perf_counter() - observation_started) * 1000.0
        latest_observation = obs
        if intervention is None and dashboard is not None and hasattr(dashboard, "wait_until_running") and not dashboard.is_running():
            if hasattr(dashboard, "set_server_status"):
                _refresh_dashboard_server_status(dashboard, client)
            camera_pitch_deg = _observation_camera_pitch_deg(obs)
            x, y, yaw = backend.pose_xyyaw()
            meta = {
                "backend": backend.name,
                "instruction": obs.get("instruction", episode_instruction),
                "episode_id": obs.get("episode_id", episode_id),
                "scene_id": obs.get("scene_id", scene_id),
                "episode": episode_index,
                "call": call,
                "pose": [round(x, 3), round(y, 3), round(yaw, 2)],
                "actions": [],
                "stop": False,
            }
            if hasattr(dashboard, "get_stop_endpoint_threshold_m"):
                meta["stop_endpoint_threshold_m"] = dashboard.get_stop_endpoint_threshold_m()
            if camera_pitch_deg is not None:
                meta["camera_pitch_deg"] = round(camera_pitch_deg, 3)
            _update_dashboard(dashboard, obs, [], meta)
            dashboard.wait_until_running()
            if hasattr(dashboard, "pop_control"):
                dashboard_control = pop_control()
                if dashboard_control:
                    end_reason = f"dashboard_{dashboard_control}"
                    break
            obs = backend.get_observation()
            latest_observation = obs
        episode_instruction = str(obs.get("instruction", episode_instruction) or episode_instruction)
        episode_id = str(obs.get("episode_id", episode_id) or episode_id)
        scene_id = str(obs.get("scene_id", scene_id) or scene_id)
        if ep_dir is None:
            live_spec = EpisodeSpec(episode_id, episode_instruction, scene_id, spec.extra)
            ep_dir = _unique_episode_dir(out_dir / _episode_folder(live_spec, episode_index))
            frames_dir = ep_dir / "client_frames"
            if save_snapshots:
                frames_dir.mkdir(parents=True, exist_ok=True)
        try:
            if call == 0 and hasattr(backend, "prepare_episode") and backend.prepare_episode():
                obs = backend.get_observation()
                latest_observation = obs
        except Exception as exc:  # noqa: BLE001 - preparation uses the shared execution-error lifecycle
            step_record = {"call": call, "action_execution_status": "not_started"}
            _record_execution_error(
                exc, call=call, obs=obs, result={}, actions=[], step_record=step_record,
                server_e2e_ms=0.0, camera_pitch_deg=_observation_camera_pitch_deg(obs),
                pose=backend.pose_xyyaw(),
            )
            steps.append(step_record)
            end_reason = "execution_error"
            break
        if save_snapshots and frames_dir is not None and not capabilities.action_step_frames:
            record_frame(frames_dir, _observation_rgb(obs), call)
        rtc_action_prefix_record = None
        try:
            act_t0 = time.perf_counter()
            act_obs = backend.prepare_observation_for_act(obs)
            if step_profile is not None:
                step_profile["prepare_observation_ms"] = (time.perf_counter() - act_t0) * 1000.0
            stop_endpoint_threshold_m = None
            if dashboard is not None and hasattr(dashboard, "get_stop_endpoint_threshold_m"):
                stop_endpoint_threshold_m = dashboard.get_stop_endpoint_threshold_m()
                act_obs["stop_endpoint_threshold_m"] = float(stop_endpoint_threshold_m)
            if dashboard is not None and hasattr(dashboard, "set_execution_phase"):
                dashboard.set_execution_phase(
                    "policy_request",
                    "等待策略响应",
                )
            overlap_builder = getattr(client, "rtc_overlap_slice", None)
            overlap = overlap_builder() if callable(overlap_builder) else None
            if overlap is not None and not capabilities.temporal_action_chunks:
                raise RuntimeError(
                    f"backend {backend.name!r} does not support temporal action chunks required by RTC"
                )
            if overlap is None:
                policy_t0 = time.perf_counter()
                policy_calls += 1
                if intervention is None:
                    result = client.act(act_obs)
                else:
                    result = intervention.infer(act_obs, token=observation_token)
                    if result is None:
                        continue
                policy_ms = (time.perf_counter() - policy_t0) * 1000.0
            else:
                if intervention is not None:
                    raise ValueError("Human intervention requires synchronous action chunks")
                previous_result, overlap_start, overlap_count = overlap
                committed_result, committed_prefix = backend.commit_action_slice(
                    previous_result,
                    start=overlap_start,
                    count=overlap_count,
                    policy_call_complete=False,
                )
                act_obs["rtc_action_prefix"] = np.ascontiguousarray(
                    committed_prefix,
                    dtype=np.float32,
                )
                rtc_action_prefix_record = act_obs["rtc_action_prefix"].tolist()
                with ThreadPoolExecutor(max_workers=1) as executor:
                    execution = executor.submit(
                        backend.execute_committed_action_slice,
                        committed_result,
                    )
                    try:
                        policy_t0 = time.perf_counter()
                        policy_calls += 1
                        result = client.act(act_obs)
                        policy_ms = (time.perf_counter() - policy_t0) * 1000.0
                    finally:
                        execution.result()
                if capabilities.post_action_observation:
                    latest_observation = backend.get_observation()
            if step_profile is not None:
                step_profile.update(result.get("_profile", {}))
                step_profile["policy_call_ms"] = policy_ms
                if isinstance(result.get("policy_timing"), dict):
                    step_profile["policy_timing"] = result["policy_timing"]
            selection = result.get("normalization")
            if selection is not None:
                if episode_normalization is not None and episode_normalization != selection:
                    raise policy.PolicyServerProtocolError("normalization changed within an episode")
                episode_normalization = selection
            server_e2e_ms = (time.perf_counter() - act_t0) * 1000.0
            if (
                callable(getattr(client, "record_rtc_latency", None))
                and client.resolved_action_chunking() == "rtc"
            ):
                model_hz = float(getattr(getattr(backend, "config", None), "model_hz", 30.0))
                client.record_rtc_latency(
                    result,
                    measured_ms=policy_ms,
                    model_hz=model_hz,
                )
            if dashboard is not None and hasattr(dashboard, "set_server_status"):
                dashboard.set_server_status(True, f"/act {server_e2e_ms:.0f} ms")
        except Exception as exc:  # noqa: BLE001
            execution_error = exc
            if step_profile is not None:
                step_profile["client_request_failed_ms"] = (time.perf_counter() - act_t0) * 1000.0
                attempt_records = getattr(exc, "_enactive_profile", None)
                if attempt_records is not None:
                    step_profile["http_attempts"] = attempt_records
            error_kind = "control_cancelled" if isinstance(exc, ControlCancelled) else "server_error"
            if error_kind == "control_cancelled" and callable(reset_action_chunking):
                reset_action_chunking()
            error_message = str(exc)
            server_healthy = False
            server_health_status = error_message
            if hasattr(client, "health_status"):
                try:
                    server_healthy, server_health_status = client.health_status()
                except Exception:  # noqa: BLE001
                    pass
            operator_message = _policy_request_operator_message(
                error_message,
                server_healthy=bool(server_healthy),
            )
            if logger:
                logger.error("ep %d call %d /act failed: %s", episode_index, call, error_message)
            if dashboard is not None and hasattr(dashboard, "set_server_status"):
                dashboard.set_server_status(
                    bool(server_healthy),
                    str(server_health_status) if server_healthy else error_message,
                )
            steps.append(
                {
                    "call": call,
                    "error": error_message,
                    "operator_message": operator_message,
                    "error_kind": error_kind,
                    "action_execution_status": "cancelled" if error_kind == "control_cancelled" else "not_started",
                    "stop": False,
                }
            )
            if step_profile is not None:
                steps[-1]["profile"] = step_profile
            end_reason = error_kind
            if (
                save_snapshots
                and frames_dir is not None
                and capabilities.action_step_frames
                and not frame_call_indices
            ):
                record_frame(frames_dir, _observation_rgb(obs), call)
            try:
                backend.handle_policy_error()
            except Exception as hold_exc:  # noqa: BLE001
                if logger:
                    logger.warning(
                        "ep %d call %d policy-error hold failed: %s",
                        episode_index,
                        call,
                        hold_exc,
                    )
            if dashboard is not None:
                camera_pitch_deg = _observation_camera_pitch_deg(obs)
                x, y, yaw = backend.pose_xyyaw()
                error_meta = {
                    "backend": backend.name,
                    "instruction": episode_instruction,
                    "episode_id": episode_id,
                    "scene_id": scene_id,
                    "episode": episode_index,
                    "call": call,
                    "pose": [round(x, 3), round(y, 3), round(yaw, 2)],
                    "actions": [],
                    "stop": False,
                    "termination_kind": error_kind,
                    "termination_reason": error_kind,
                    "server_error": error_message,
                    "message": operator_message,
                    "execution_phase": "error",
                    "execution_phase_detail": error_message,
                    "execution_phase_started_at": time.time(),
                }
                if camera_pitch_deg is not None:
                    error_meta["camera_pitch_deg"] = round(camera_pitch_deg, 3)
                _update_dashboard(dashboard, obs, [], error_meta)
            break
        raw_actions = result.get("actions")
        actions = list(raw_actions) if raw_actions is not None else []
        camera_pitch_deg = _observation_camera_pitch_deg(obs)
        x, y, yaw = backend.pose_xyyaw()
        recorded_trajectory = result.get("trajectory")
        if isinstance(recorded_trajectory, np.ndarray):
            recorded_trajectory = recorded_trajectory.tolist()
        recorded_continuous_action = result.get("continuous_action")
        if isinstance(recorded_continuous_action, np.ndarray):
            recorded_continuous_action = recorded_continuous_action.tolist()
        action_chunking_fn = getattr(client, "resolved_action_chunking", None)
        rtc_strategy_fn = getattr(client, "resolved_rtc_strategy", None)
        recorded_action_chunking = (
            action_chunking_fn() if callable(action_chunking_fn) else None
        )
        recorded_rtc_strategy = (
            rtc_strategy_fn() if callable(rtc_strategy_fn) else None
        )
        this_stop = policy.policy_response_is_stop(result)
        step_record = {
            "call": call,
            "step_id": int(obs.get("step_id", call)),
            "pose_xyyaw": [round(x, 4), round(y, 4), round(yaw, 2)],
            "actions": actions,
            "trajectory": recorded_trajectory,
            "continuous_action": recorded_continuous_action,
            "action_horizon": result.get("action_horizon"),
            "chunk_execute_horizon": result.get("chunk_execute_horizon"),
            "replan_rounds": int(result.get("replan_rounds", 0) or 0),
            "high_policy_segment_id": result.get("high_policy_segment_id"),
            "high_policy_segment_action_call": result.get("high_policy_segment_action_call"),
            "high_policy_plan_id": result.get("high_policy_plan_id"),
            "raw_text": result.get("raw_text"),
            "server_e2e_ms": round(server_e2e_ms, 1),
            "act_latency_ms": round(server_e2e_ms, 1),
            "rtc_inference_ms": result.get("rtc_inference_ms"),
            "rtc_model_hz": result.get("rtc_model_hz"),
            "rtc_measured_delay_steps": result.get("rtc_measured_delay_steps"),
            "rtc_scheduled_delay_steps": result.get("rtc_scheduled_delay_steps"),
            "rtc_requested_delay_steps": result.get("rtc_delay"),
            "action_chunking": recorded_action_chunking,
            "rtc_strategy": recorded_rtc_strategy,
            "rtc_prefix_length": int(result.get("rtc_prefix_length", 0) or 0),
            "rtc_action_prefix": rtc_action_prefix_record,
            "action_execution_status": "not_requested" if this_stop else "not_started",
        }
        if step_profile is not None:
            step_record["profile"] = step_profile
        _copy_high_policy_result_fields(step_record, result)
        if stop_endpoint_threshold_m is not None:
            step_record["stop_endpoint_threshold_m"] = round(float(stop_endpoint_threshold_m), 3)
        if result.get("stop_endpoint_threshold_m") is not None:
            step_record["server_stop_endpoint_threshold_m"] = round(float(result["stop_endpoint_threshold_m"]), 3)
        if camera_pitch_deg is not None:
            step_record["camera_pitch_deg"] = round(camera_pitch_deg, 3)
        steps.append(step_record)
        rtc_action_chunks = None
        if recorded_action_chunking == "rtc" and recorded_continuous_action is not None:
            try:
                diagnostic_chunk = np.asarray(recorded_continuous_action, dtype=np.float64)
            except (TypeError, ValueError):
                diagnostic_chunk = np.empty(0)
            if diagnostic_chunk.ndim == 2 and diagnostic_chunk.size and np.isfinite(diagnostic_chunk).all():
                rtc_action_chunks = {
                    "previous": previous_rtc_step,
                    "current": dict(step_record),
                    "dimensions": action_dimensions,
                }
        if dashboard is not None:
            execution_phase, execution_detail = _result_execution_phase(result)
            meta = {
                "backend": backend.name,
                "instruction": episode_instruction,
                "episode_id": episode_id,
                "scene_id": scene_id,
                "episode": episode_index,
                "call": call,
                "pose": [round(x, 3), round(y, 3), round(yaw, 2)],
                "actions": actions,
                "stop": bool(this_stop),
                "server_e2e_ms": round(server_e2e_ms, 1),
                "act_latency_ms": round(server_e2e_ms, 1),
                "execution_phase": execution_phase,
                "execution_phase_detail": execution_detail,
                "execution_phase_started_at": time.time(),
                "action_horizon": result.get("action_horizon"),
                "chunk_execute_horizon": result.get("chunk_execute_horizon"),
                "rtc_action_chunks": rtc_action_chunks,
            }
            if stop_endpoint_threshold_m is not None:
                meta["stop_endpoint_threshold_m"] = round(float(stop_endpoint_threshold_m), 3)
            if result.get("stop_endpoint_threshold_m") is not None:
                meta["server_stop_endpoint_threshold_m"] = round(float(result["stop_endpoint_threshold_m"]), 3)
            if camera_pitch_deg is not None:
                meta["camera_pitch_deg"] = round(camera_pitch_deg, 3)
            _copy_high_policy_result_fields(meta, result)
            _update_dashboard(dashboard, obs, result.get("trajectory", []), meta)
        if dashboard is not None and hasattr(dashboard, "pop_control"):
            dashboard_control = pop_control()
            if dashboard_control:
                end_reason = f"dashboard_{dashboard_control}"
                break
        execution_started = time.perf_counter() if profiling else 0.0
        try:
            if this_stop:
                if intervention is not None:
                    intervention.wait_terminal(reason="model_stop")
                    end_reason = "model_stop"
                    break
                if not getattr(backend, "deliver_stop_response", False):
                    stopped = True
                    end_reason = "model_stop"
                    break
                backend.apply_actions(result)
                step_record["action_execution_status"] = "completed"
                if getattr(backend, "terminates_on_policy_stop", True):
                    terminal_info = backend.termination_info()
                    if capabilities.post_action_observation:
                        latest_observation = backend.get_observation()
                    stopped = True
                    end_reason = "model_stop"
                    break
            else:
                rtc_prefix_length = int(result.get("rtc_prefix_length", 0) or 0)
                if rtc_prefix_length > 0:
                    execute_horizon = int(result.get("chunk_execute_horizon", 0) or 0)
                    postfix_count = execute_horizon - rtc_prefix_length
                    if postfix_count <= 0:
                        raise RuntimeError(
                            "RTC response must leave a non-empty postfix execution range: "
                            f"execute={execute_horizon}, prefix={rtc_prefix_length}"
                        )
                    backend.apply_action_slice(
                        result,
                        start=rtc_prefix_length,
                        count=postfix_count,
                        policy_call_complete=True,
                    )
                else:
                    executed = intervention.execute(result) if intervention is not None else backend.apply_actions(result)
                    if executed is False:
                        if intervention is not None:
                            step_record["action_execution_status"] = "cancelled"
                            continue
                        raise ControlCancelled("robot control changed before the action chunk completed")
                step_record["action_execution_status"] = "completed"
            if rtc_action_chunks is not None:
                rtc_action_chunks["current"] = dict(step_record)
                previous_rtc_step = dict(step_record)
        except Exception as exc:  # noqa: BLE001 - backend failures must leave live clients recoverable
            execution_error = exc
            _record_execution_error(
                exc,
                call=call,
                obs=obs,
                result=result,
                actions=actions,
                step_record=step_record,
                server_e2e_ms=server_e2e_ms,
                camera_pitch_deg=camera_pitch_deg,
                pose=(x, y, yaw),
            )
            end_reason = "control_cancelled" if isinstance(exc, ControlCancelled) else "execution_error"
            break
        finally:
            if step_profile is not None:
                step_profile["execution_dispatch_ms"] = (time.perf_counter() - execution_started) * 1000.0
        snapshot_started = time.perf_counter() if profiling else 0.0
        try:
            if save_snapshots and frames_dir is not None and capabilities.action_step_frames:
                for frame in backend.drain_render_frames():
                    record_frame(frames_dir, frame, call)
            post_action_obs = None
            if dashboard is not None and capabilities.post_action_observation:
                if intervention is None:
                    post_action_obs = backend.get_observation()
                else:
                    observed = intervention.observe()
                    post_action_obs = observed[0] if observed is not None else None
        except Exception as exc:  # noqa: BLE001 - observation failures must pause physical execution
            execution_error = exc
            _record_execution_error(
                exc,
                call=call,
                obs=obs,
                result=result,
                actions=actions,
                step_record=step_record,
                server_e2e_ms=server_e2e_ms,
                camera_pitch_deg=camera_pitch_deg,
                pose=backend.pose_xyyaw(),
            )
            end_reason = "execution_error"
            break
        finally:
            if step_profile is not None:
                step_profile["post_action_snapshot_observation_ms"] = (time.perf_counter() - snapshot_started) * 1000.0
        if isinstance(post_action_obs, dict):
            latest_observation = post_action_obs
        execution_event = post_action_obs.get("execution_event") if isinstance(post_action_obs, dict) else None
        collision_message = ""
        if isinstance(execution_event, dict) and str(execution_event.get("type", "")) == "collision_blocked":
            source = execution_event.get("source")
            if str(execution_event.get("motion_resolution", "")) == "slide":
                collision_message = (
                    "Collision detected; blocked component removed, continuing tangential motion and instruction"
                )
            else:
                collision_message = "Collision detected; current movement stopped, continuing instruction"
            if source:
                collision_message += f" ({source})"
        if dashboard is not None and isinstance(post_action_obs, dict):
            post_camera_pitch_deg = _observation_camera_pitch_deg(post_action_obs)
            x, y, yaw = backend.pose_xyyaw()
            post_meta = {
                "backend": backend.name,
                "instruction": episode_instruction,
                "episode_id": episode_id,
                "scene_id": scene_id,
                "episode": episode_index,
                "call": call,
                "pose": [round(x, 3), round(y, 3), round(yaw, 2)],
                "actions": [],
                "stop": False,
                "server_e2e_ms": round(server_e2e_ms, 1),
                "act_latency_ms": round(server_e2e_ms, 1),
                "execution_phase": "observing",
                "execution_phase_detail": "动作完成，刷新环境状态",
                "execution_phase_started_at": time.time(),
                "action_horizon": result.get("action_horizon"),
                "chunk_execute_horizon": result.get("chunk_execute_horizon"),
                "rtc_action_chunks": rtc_action_chunks,
            }
            if isinstance(execution_event, dict):
                post_meta["execution_event"] = execution_event
            if collision_message:
                post_meta["message"] = collision_message
            if stop_endpoint_threshold_m is not None:
                post_meta["stop_endpoint_threshold_m"] = round(float(stop_endpoint_threshold_m), 3)
            if result.get("stop_endpoint_threshold_m") is not None:
                post_meta["server_stop_endpoint_threshold_m"] = round(float(result["stop_endpoint_threshold_m"]), 3)
            if post_camera_pitch_deg is not None:
                post_meta["camera_pitch_deg"] = round(post_camera_pitch_deg, 3)
            _copy_high_policy_result_fields(post_meta, result)
            _update_dashboard(dashboard, post_action_obs, [], post_meta)
        if collision_message:
            if hasattr(dashboard, "set_message"):
                dashboard.set_message(collision_message)
        if backend.is_done():
            terminal_info = backend.termination_info()
            end_reason = str(terminal_info.get("reason") or "backend_done")
            if dashboard is not None:
                event = terminal_info.get("event")
                source = event.get("source") if isinstance(event, dict) else None
                if end_reason == "collision":
                    message = "Collision detected; current action stopped"
                    if source:
                        message += f" ({source})"
                else:
                    message = end_reason if not source else f"{end_reason}: {source}"
                if hasattr(dashboard, "set_message"):
                    dashboard.set_message(message)
                terminal_obs = backend.get_observation()
                latest_observation = terminal_obs
                terminal_meta = {
                    "backend": backend.name,
                    "instruction": episode_instruction,
                    "episode_id": episode_id,
                    "scene_id": scene_id,
                    "episode": episode_index,
                    "call": call,
                    "pose": [round(v, 3) for v in backend.pose_xyyaw()],
                    "actions": [],
                    "stop": False,
                    "termination_reason": end_reason,
                    "execution_event": event,
                    "message": message,
                    "execution_phase": "finished",
                    "execution_phase_detail": end_reason,
                    "execution_phase_started_at": time.time(),
                }
                _update_dashboard(dashboard, terminal_obs, [], terminal_meta)
            break

    if intervention is not None:
        if not intervention.finished:
            intervention.wait_terminal(budget=intervention.act_calls >= episode_max_act_calls, reason=end_reason)
        dashboard_control = intervention.terminal_control if not intervention.terminal_error else None
        end_reason = f"dashboard_{dashboard_control}" if dashboard_control else "intervention_error"

    termination_info_error = None
    if not terminal_info:
        try:
            terminal_info = backend.termination_info()
        except Exception as exc:  # noqa: BLE001 - diagnostics must not replace the execution failure
            termination_info_error = f"{type(exc).__name__}: {exc}"
            if logger:
                logger.warning("episode termination metadata failed: %s", termination_info_error)
    x, y, yaw = backend.pose_xyyaw()
    ep_result = {
        "episode_index": episode_index,
        "episode_id": episode_id,
        "instruction": episode_instruction,
        "scene_id": scene_id,
        "num_act_calls": policy_calls,
        "stopped_by_model": stopped,
        "end_reason": end_reason,
        "termination_kind": (
            "model_stop" if stopped else "server_error" if end_reason == "server_error" else end_reason
        ),
        "final_pose_xyyaw": [round(x, 4), round(y, 4), round(yaw, 2)],
        "wall_time_s": round(time.time() - t0, 2),
        "steps": steps,
        "frame_call_indices": frame_call_indices,
        "action_dimensions": action_dimensions,
    }
    if episode_normalization is not None:
        ep_result["normalization"] = episode_normalization
    if execution_error is not None:
        ep_result["execution_error"] = f"{type(execution_error).__name__}: {execution_error}"
        ep_result["resource_error_kind"] = resource_error_kind(execution_error)
    if termination_info_error is not None:
        ep_result["termination_info_error"] = termination_info_error
    rtc_feedback_trace_fn = getattr(backend, "rtc_feedback_trace", None)
    if callable(rtc_feedback_trace_fn):
        rtc_feedback_trace = rtc_feedback_trace_fn()
        if rtc_feedback_trace:
            ep_result["rtc_feedback_trace"] = rtc_feedback_trace
    if terminal_info:
        ep_result["termination_info"] = terminal_info
        if isinstance(terminal_info.get("success"), (bool, np.bool_)):
            ep_result["success"] = bool(terminal_info["success"])
    if dashboard_control:
        ep_result["dashboard_control"] = dashboard_control
    failed = end_reason in DEPLOYMENT_FAILURE_REASONS
    should_finalize_server = (
        not defer_episode_end and intervention is None
        and (finalize_on_failure or not failed)
        and _parse_camera_pitch_control(dashboard_control) is None
    )
    if not policy_calls and (end_reason == "invalid_benchmark_episode" or (should_finalize_server and failed)):
        ep_result["server_episode_end_skipped"] = "policy_not_started"
    elif should_finalize_server:
        try:
            end_observation = dict(latest_observation or {})
            if not failed and isinstance(ep_result.get("success"), bool):
                end_observation["task_success"] = ep_result["success"]
            episode_end = client.end_episode(
                termination_kind=str(ep_result["termination_kind"]),
                observation=end_observation,
            )
            if episode_end is not None:
                ep_result["server_episode_end"] = episode_end
            elif failed:
                ep_result["server_episode_end_skipped"] = "policy_not_started"
            else:
                ep_result["server_episode_end_error"] = "Missing episode_end confirmation"
        except Exception as exc:  # noqa: BLE001
            ep_result["server_episode_end_error"] = f"{type(exc).__name__}: {exc}"
            if logger:
                logger.warning(
                    "policy server /episode_end failed for %s: %s",
                    episode_id,
                    exc,
                )
    if ep_dir is None:
        live_spec = EpisodeSpec(episode_id, episode_instruction, scene_id, spec.extra)
        ep_dir = _unique_episode_dir(out_dir / _episode_folder(live_spec, episode_index))
    ep_dir.mkdir(parents=True, exist_ok=True)
    try:
        ep_result["folder"] = ep_dir.relative_to(out_dir).as_posix()
    except ValueError:
        ep_result["folder"] = str(ep_dir)
    atomic_write_text(ep_dir / "client_result.json", json.dumps(ep_result, indent=2, ensure_ascii=False))
    if save_snapshots:
        if dashboard is not None:
            _render_episode_video_in_background(ep_dir, fps=video_fps, logger=logger)
        else:
            vid = render_episode_video(ep_dir, fps=video_fps)
            if vid and logger:
                logger.info("  video -> %s", vid)
    return ep_result


def run_episodes(
    backend: SimulatorClient,
    client: policy.EnactiveServerClient,
    out_dir: Path,
    *,
    max_act_calls: int | None = None,
    save_snapshots: bool = False,
    video_fps: float = 2.0,
    dashboard=None,
    rollout_capture=None,
    human_intervention: bool = False,
    episode_ids: list[str] | None = None,
    scheduled_runner: Callable[..., dict[str, Any]] | None = None,
    logger=None,
) -> dict[str, Any]:
    """Drive simulator episodes through the online policy server and save artifacts."""
    if rollout_capture is not None and (dashboard is None or not backend.capabilities.rollout_capture):
        raise ValueError("Rollout capture requires an interactive dashboard and capture-capable backend")
    if human_intervention:
        if (rollout_capture is None or dashboard is None or not backend.capabilities.human_intervention
                or not backend.capabilities.interruptible_execution or not dashboard.human_intervention):
            raise ValueError("Human intervention requires capture, dashboard controls, and interruptible execution")
        chunking = getattr(client, "resolved_action_chunking", lambda: "sync")()
        if chunking == "rtc":
            raise ValueError("Human intervention requires synchronous action chunks")
    from enactive.core.common.episode_scheduler_protocol import SchedulerClient
    scheduler = SchedulerClient.from_environment()
    if episode_ids is not None and (dashboard is not None or scheduler is not None):
        raise ValueError("Explicit episode_ids require finite evaluation without a dashboard or scheduler")
    if scheduler is not None:
        if rollout_capture is not None or human_intervention:
            raise ValueError("Interactive capture cannot run under the benchmark episode scheduler")
        if scheduled_runner is None:
            raise ValueError("Scheduled episode evaluation requires passing scheduled_runner explicitly")
        return scheduled_runner(backend, client, out_dir, scheduler,
                                run_one_episode=_run_one_episode, dashboard=dashboard,
                                max_act_calls=max_act_calls, save_snapshots=save_snapshots,
                                video_fps=video_fps, logger=logger)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: list[EpisodeSpec] = backend.episodes()
    if episode_ids is not None:
        available = {spec.episode_id: spec for spec in specs}
        if (not episode_ids or len(set(episode_ids)) != len(episode_ids)
                or len(available) != len(specs) or set(episode_ids) - available.keys()):
            backend.close()
            raise ValueError("episode_ids must select unique known episodes from an unambiguous catalogue")
        specs = [available[identity] for identity in episode_ids]
    run_summary: list[dict[str, Any]] = []

    def _record(ep_result: dict[str, Any]) -> None:
        record = {
            k: ep_result[k]
            for k in (
                "episode_index",
                "folder",
                "episode_id",
                "instruction",
                "num_act_calls",
                "stopped_by_model",
                "end_reason",
                "termination_kind",
                "final_pose_xyyaw",
                "wall_time_s",
            )
        }
        if "termination_info" in ep_result:
            record["termination_info"] = ep_result["termination_info"]
        if "normalization" in ep_result:
            record["normalization"] = ep_result["normalization"]
        if "success" in ep_result and record["end_reason"] not in DEPLOYMENT_FAILURE_REASONS:
            record["success"] = bool(ep_result["success"])
        for key in ("rollout_outcome", "raw_episode_index", "rollout_capture_error", "control_release_error"):
            if key in ep_result:
                record[key] = ep_result[key]
        run_summary.append(record)
        # Interactive sessions remain live after an episode. Re-encoding every
        # prior frame here blocks dashboard controls for minutes as runs grow.
        # Per-episode videos are already finalized by _run_one_episode; the
        # aggregate video is produced once by finite batch runs below.
        _write_summary(out_dir, backend=backend, client=client, run_summary=run_summary)

    if dashboard is not None and hasattr(dashboard, "wait_until_running"):
        spec = specs[0]
        episode_index = 0
        preview_ready = False
        simulator_ready = False
        resume_interrupted_episode = False
        intervention_session = None
        if hasattr(backend, "set_live_preview_callback") and hasattr(dashboard, "update_live_views"):

            def _on_live_preview(preview_obs: dict[str, Any]) -> None:
                try:
                    views = _observation_rgb_views(preview_obs)
                    pose = preview_obs.get("_dashboard_pose", [0.0, 0.0, 0.0])
                    dashboard.update_live_views(
                        views,
                        pose,
                        instruction=str(preview_obs.get("instruction", "")),
                        meta={
                            key: preview_obs[key]
                            for key in ("episode_id", "step_id", "manipulation_scene")
                            if key in preview_obs
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    if logger:
                        logger.debug("live preview update failed: %s", exc)

            backend.set_live_preview_callback(_on_live_preview)
        elif hasattr(backend, "set_preview_callback") and hasattr(dashboard, "update_raw"):
            backend.set_preview_callback(dashboard.update_raw)

        def _publish_preview(message: str = "") -> None:
            if hasattr(dashboard, "set_server_status"):
                _refresh_dashboard_server_status(dashboard, client)
            obs = backend.get_observation()
            camera_pitch_deg = _observation_camera_pitch_deg(obs)
            x, y, yaw = backend.pose_xyyaw()
            meta = {
                "backend": backend.name,
                "instruction": obs.get("instruction", spec.instruction),
                "episode_id": obs.get("episode_id", spec.episode_id),
                "scene_id": obs.get("scene_id", spec.scene_id),
                "episode": episode_index,
                "call": 0,
                "pose": [round(x, 3), round(y, 3), round(yaw, 2)],
                "actions": [],
                "stop": False,
                "message": message,
            }
            if camera_pitch_deg is not None:
                meta["camera_pitch_deg"] = round(camera_pitch_deg, 3)
            _update_dashboard(dashboard, obs, [], meta)

        def _handle_environment_control(action: str) -> None:
            nonlocal preview_ready, resume_interrupted_episode, simulator_ready
            try:
                try:
                    target_task_id = _switch_scene_target(action)
                    if action == "robot_enable":
                        if not simulator_ready:
                            backend.reset(spec)
                            simulator_ready = True
                        info = backend.enable_robot()
                    elif action == "episode_reset":
                        info = backend.reset_episode(spec)
                    elif target_task_id:
                        info = backend.switch_scene(spec, target_task_id)
                    else:
                        info = backend.scene_reset(spec)
                except Exception as exc:  # noqa: BLE001 - operator controls must not terminate the client
                    info = {"ok": False, "recovered": simulator_ready, "error": str(exc)}
                    if action == "robot_enable":
                        try:
                            backend.handle_policy_error()
                        except Exception as hold_exc:  # noqa: BLE001 - preserve the control failure
                            info["hold_error"] = str(hold_exc)
                succeeded = bool(info.get("ok", False))
                if action == "robot_enable" and hasattr(dashboard, "set_robot_enabled"):
                    dashboard.set_robot_enabled(succeeded and bool(info.get("robot_enabled", True)))
                recovered = bool(info.get("recovered", False))
                simulator_ready = bool(succeeded or recovered)
                if succeeded:
                    message = str(info.get("message") or action.replace("_", " "))
                else:
                    detail = str(info.get("error") or info.get("message") or "未知错误")
                    message = f"{'机械臂使能' if action == 'robot_enable' else '场景控制'}失败：{detail}"
                    if info.get("hold_error"):
                        message += f"；保持位置请求失败：{info['hold_error']}"
                    if recovered and action != "robot_enable":
                        message += "；已恢复原场景"
                if action == "episode_reset" and info.get("initial_point_xyz_cm"):
                    point = info["initial_point_xyz_cm"]
                    message = f"{message}; initial point=({point[0]}, {point[1]}, {point[2]}) cm"
                if hasattr(dashboard, "set_message"):
                    dashboard.set_message(message)
                if simulator_ready:
                    client.reset_action_overlap()
                    resume_interrupted_episode = False
                    _publish_preview(message)
                    preview_ready = True
                else:
                    preview_ready = False
                if logger:
                    log = logger.info if succeeded else logger.error
                    log("dashboard %s: %s", action, info)
            finally:
                if hasattr(dashboard, "finish_control"):
                    dashboard.finish_control(action)

        def _handle_camera_pitch(pitch_deg: float) -> None:
            nonlocal preview_ready, simulator_ready
            action = f"camera_pitch:{pitch_deg:.3f}"
            try:
                if not simulator_ready and not preview_ready:
                    backend.reset(spec)
                    simulator_ready = True
                info = backend.set_camera_pitch(pitch_deg)
                message = str(info.get("message") or "camera pitch updated")
                if hasattr(dashboard, "set_message"):
                    dashboard.set_message(message)
                _publish_preview(message)
                preview_ready = True
                if logger:
                    logger.info("dashboard camera pitch: %s", info)
            finally:
                if hasattr(dashboard, "finish_control"):
                    dashboard.finish_control(action)

        def finish_capture(ep_result):
            stop_ok = rollout_capture.stop()
            control = str(ep_result.get("dashboard_control") or "")
            label = control.removeprefix("rollout_label:") if control.startswith("rollout_label:") else None
            if label is None and ep_result.get("end_reason") == "model_stop":
                dashboard.mark_rollout_awaiting_label()
                label = dashboard.wait_for_rollout_label()
            failed = ep_result.get("end_reason") in DEPLOYMENT_FAILURE_REASONS
            outcome = label or ("failure" if failed else "invalid")
            reason = str(rollout_capture.coverage_error or ep_result.get("control_release_error") or "")
            if not stop_ok or reason:
                outcome = "invalid"
                reason = reason or "capture_stop_failed"
            termination = f"operator_{outcome}" if label and outcome != "invalid" else str(ep_result["end_reason"])
            if not rollout_capture.write_outcome(outcome=outcome, termination_kind=termination,
                                                 termination_reason=reason, capture_stop_ok=stop_ok):
                outcome = "invalid"
                reason = reason or "outcome_write_failed"
            ep_result.update(rollout_outcome=outcome, raw_episode_index=rollout_capture.episode.raw_episode_index,
                             termination_kind=termination)
            if reason:
                ep_result["rollout_capture_error"] = reason
            if outcome in {"success", "failure"}:
                ep_result["success"] = outcome == "success"
            dashboard.mark_rollout_labeled(outcome)
            dashboard.mark_finished(reason="operator_end" if outcome != "invalid" else reason or "unlabeled")
            if control.startswith("rollout_label:"):
                dashboard.finish_control(control)
            try:
                observation = {"episode_id": ep_result["episode_id"], "instruction": ep_result["instruction"],
                               "task_success": ep_result.get("success")}
                ended = client.end_episode(termination_kind=termination, observation=observation)
                if ended is None:
                    raise RuntimeError("Missing episode_end confirmation")
                ep_result["server_episode_end"] = ended
            except Exception as exc:
                ep_result["server_episode_end_error"] = str(exc)
            result_path = out_dir / ep_result["folder"] / "client_result.json"
            atomic_write_text(result_path, json.dumps(ep_result, indent=2, ensure_ascii=False))
            rollout_capture.finish()

        try:
            while True:
                if not dashboard.is_running():
                    pending_control = dashboard.pop_control() if hasattr(dashboard, "pop_control") else None
                    if _is_environment_control(pending_control):
                        _handle_environment_control(str(pending_control))
                        continue
                    camera_pitch = _parse_camera_pitch_control(pending_control)
                    if camera_pitch is not None:
                        _handle_camera_pitch(camera_pitch)
                        continue
                    if not simulator_ready and not preview_ready:
                        backend.reset(spec)
                        simulator_ready = True
                        _publish_preview()
                        preview_ready = True
                    dashboard.wait_until_running()
                    pending_control = dashboard.pop_control() if hasattr(dashboard, "pop_control") else None
                    if _is_environment_control(pending_control):
                        _handle_environment_control(str(pending_control))
                        continue
                    camera_pitch = _parse_camera_pitch_control(pending_control)
                    if camera_pitch is not None:
                        _handle_camera_pitch(camera_pitch)
                        continue
                if not simulator_ready:
                    backend.reset(spec)
                    simulator_ready = True
                preview_ready = False
                if not resume_interrupted_episode:
                    backend.reset_episode_history()
                    client.reset_action_overlap()
                resume_interrupted_episode = False
                obs = backend.get_observation()
                live_spec = EpisodeSpec(
                    episode_id=str(obs.get("episode_id", spec.episode_id) or spec.episode_id),
                    instruction=str(obs.get("instruction", spec.instruction) or spec.instruction),
                    scene_id=str(obs.get("scene_id", spec.scene_id) or spec.scene_id),
                    extra=spec.extra,
                )
                if rollout_capture is not None:
                    capture_episode = rollout_capture.start(episode_index=episode_index, episode_id=live_spec.episode_id,
                                                            instruction=live_spec.instruction, scene_id=live_spec.scene_id)
                    dashboard.set_rollout_capture_status(f"recording:episode{capture_episode.raw_episode_index}")
                if human_intervention:
                    from enactive.runtime.client.intervention import InterventionSession
                    intervention_session = InterventionSession(backend, client, dashboard, live_spec.episode_id,
                                                               rollout_capture.episode.directory)
                ep_result = _run_one_episode(
                    backend,
                    client,
                    out_dir,
                    spec=live_spec,
                    episode_index=episode_index,
                    max_act_calls=max_act_calls,
                    save_snapshots=save_snapshots,
                    video_fps=video_fps,
                    dashboard=dashboard,
                    intervention=intervention_session,
                    defer_episode_end=rollout_capture is not None,
                    logger=logger,
                )
                if intervention_session is not None:
                    try:
                        intervention_session.close()
                    except Exception as exc:
                        ep_result.update(control_release_error=str(exc), end_reason="intervention_error", dashboard_control=None)
                    intervention_session = None
                if rollout_capture is not None:
                    finish_capture(ep_result)
                if _is_environment_control(ep_result.get("dashboard_control")):
                    _record(ep_result)
                    _handle_environment_control(str(ep_result["dashboard_control"]))
                    continue
                camera_pitch = _parse_camera_pitch_control(ep_result.get("dashboard_control"))
                if camera_pitch is not None:
                    _record(ep_result)
                    _handle_camera_pitch(camera_pitch)
                    continue
                _record(ep_result)
                if ep_result.get("end_reason") == "backend_done":
                    simulator_ready = False
                if rollout_capture is None and ep_result.get("end_reason") in DEPLOYMENT_FAILURE_REASONS:
                    resume_interrupted_episode = True
                    last_step = ep_result.get("steps", [])[-1] if ep_result.get("steps") else {}
                    interruption_kind = str(ep_result.get("end_reason"))
                    error_message = str(
                        last_step.get("error")
                        or (
                            "policy server request failed"
                            if interruption_kind == "server_error"
                            else "backend action execution failed"
                        )
                    )
                    operator_message = str(last_step.get("operator_message") or error_message)
                    if hasattr(dashboard, "mark_interrupted"):
                        dashboard.mark_interrupted(
                            interruption_kind,
                            operator_message,
                        )
                    elif hasattr(dashboard, "set_running"):
                        dashboard.set_running(False)
                elif hasattr(dashboard, "mark_finished"):
                    dashboard.mark_finished(
                        reason=str(ep_result.get("end_reason", "")),
                        stopped_by_model=bool(ep_result.get("stopped_by_model", False)),
                    )
                if logger:
                    logger.info(
                        "dashboard run %d done: %d calls, stop=%s, instr=%r",
                        episode_index,
                        ep_result["num_act_calls"],
                        ep_result["stopped_by_model"],
                        str(ep_result["instruction"])[:50],
                    )
                episode_index += 1
        finally:
            try:
                if intervention_session is not None:
                    intervention_session.close()
            finally:
                try:
                    if rollout_capture is not None and rollout_capture.episode is not None:
                        rollout_capture.close_invalid(reason="client_close")
                finally:
                    try:
                        client.end_episode(termination_kind="client_close")
                    except Exception as exc:  # noqa: BLE001
                        if logger:
                            logger.warning("policy server /episode_end on client close failed: %s", exc)
                    finally:
                        backend.close()

    try:
        for episode_index, spec in enumerate(specs):
            backend.reset(spec)
            backend.reset_episode_history()
            ep_result = _run_one_episode(
                backend,
                client,
                out_dir,
                spec=spec,
                episode_index=episode_index,
                max_act_calls=max_act_calls,
                save_snapshots=save_snapshots,
                video_fps=video_fps,
                dashboard=dashboard,
                finalize_on_failure=True,
                logger=logger,
            )
            _record(ep_result)
            if logger:
                logger.info(
                    "episode %d/%d done: %d calls, stop=%s, instr=%r",
                    episode_index + 1,
                    len(specs),
                    ep_result["num_act_calls"],
                    ep_result["stopped_by_model"],
                    str(ep_result["instruction"])[:50],
                )
            if ep_result["end_reason"] in DEPLOYMENT_FAILURE_REASONS and ep_result.get("server_episode_end_error"):
                break
    finally:
        try:
            client.end_episode(termination_kind="client_close")
        except Exception as exc:  # noqa: BLE001
            if logger:
                logger.warning("policy server /episode_end on client close failed: %s", exc)
        backend.close()
    run_video = render_run_video(out_dir, run_summary, fps=video_fps) if save_snapshots else None
    if run_video and logger:
        logger.info("run video -> %s", run_video)
    return _write_summary(out_dir, backend=backend, client=client, run_summary=run_summary, run_video=run_video)

_run_one_episode = run_one_episode
