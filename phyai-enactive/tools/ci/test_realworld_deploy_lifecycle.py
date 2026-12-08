"""Realworld deployment lifecycle contracts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import requests

from enactive.runtime.client.dashboard import Dashboard, _PAGE
from enactive.runtime.client.deploy import (
    _observation_rgb_views,
    _render_episode_video_in_background,
    _run_one_episode,
    _video_footer_height,
    _video_footer_rows,
    run_episodes,
)
from enactive.runtime.simulator import create_simulator_client
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClientCapabilities
from enactive.runtime.simulator.ue import UESimulatorClient
from enactive.runtime.simulator.ue_bridge import UEBridgeState


def _decode_frame_bundle(payload: bytes) -> tuple[dict, dict[str, bytes]]:
    header_length = struct.unpack("<I", payload[:4])[0]
    header = json.loads(payload[4 : 4 + header_length])
    data = payload[4 + header_length :]
    frames = {frame["name"]: data[frame["offset"] : frame["offset"] + frame["length"]] for frame in header["frames"]}
    return header, frames


class _Backend:
    name = "test"
    deliver_stop_response = False
    capabilities = SimulatorClientCapabilities(post_action_observation=True)

    def __init__(self) -> None:
        self.applied: list[dict] = []
        self.policy_error_holds = 0
        self.observation = {
            "rgb": np.zeros((8, 12, 3), dtype=np.uint8),
            "instruction": "go forward",
            "episode_id": "live-1",
            "scene_id": "scene-1",
            "step_id": 0,
        }

    def get_observation(self) -> dict:
        return dict(self.observation)

    def prepare_observation_for_act(self, obs: dict) -> dict:
        return dict(obs)

    def pose_xyyaw(self) -> tuple[float, float, float]:
        return (1.0, 2.0, 30.0)

    def apply_actions(self, result: dict) -> None:
        self.applied.append(dict(result))

    def is_done(self) -> bool:
        return False

    def termination_info(self) -> dict:
        return {}

    def handle_policy_error(self) -> None:
        self.policy_error_holds += 1


class _RecordingDashboard:
    def __init__(self) -> None:
        self.server_status: list[tuple[bool, str]] = []
        self.updates: list[dict] = []
        self.execution_phases: list[tuple[str, str]] = []

    def set_server_status(self, ok: bool, message: str) -> None:
        self.server_status.append((ok, message))

    def update(self, rgb, trajectory, meta, *, raw_views=None) -> None:
        del rgb, trajectory, raw_views
        self.updates.append(dict(meta))

    def set_execution_phase(self, phase: str, detail: str = "") -> None:
        self.execution_phases.append((phase, detail))


@pytest.mark.parametrize(
    "backend_name, default_budget",
    [("habitat", 200), ("ue", 300), ("go2", 200), ("arx", 60), ("agx_cobot", 60)],
)
def test_client_factory_uses_backend_budget_when_unspecified(
    backend_name, default_budget, ue_follower_yaw_tolerance,
) -> None:
    options = {"instruction": "Test instruction.", "robot_motion_enabled": False}
    assert create_simulator_client(backend_name, max_act_calls=None, **options).max_act_calls == default_budget
    assert create_simulator_client(backend_name, max_act_calls=3, **options).max_act_calls == 3
    with pytest.raises(ValueError, match="--max-act-calls must be a positive integer"):
        create_simulator_client(backend_name, max_act_calls=0)


@pytest.mark.parametrize(
    "backend_budget, spec_budget, override, expected",
    [(63, None, None, 63), (None, None, None, 60), (None, 5, 2, 2), (None, 3, 8, 3)],
)
def test_episode_loop_honors_policy_call_limits(
    tmp_path, backend_budget, spec_budget, override, expected,
) -> None:
    class MovingClient:
        def act(self, observation):
            return {"actions": [1], "stop": False}

        def end_episode(self, **kwargs):
            return {"ok": True}

    backend = _Backend()
    backend.max_act_calls = backend_budget
    extra = {"max_act_calls": spec_budget} if spec_budget is not None else {}
    result = _run_one_episode(
        backend, MovingClient(), tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1", extra),
        episode_index=0, max_act_calls=override,
    )

    assert result["end_reason"] == "max_calls"
    assert result["num_act_calls"] == len(backend.applied) == expected


def test_server_failure_pauses_without_becoming_model_stop(tmp_path) -> None:
    class _FailingClient:
        def act(self, obs):
            del obs
            raise requests.HTTPError("500 Server Error")

    backend = _Backend()
    dashboard = _RecordingDashboard()

    result = _run_one_episode(
        backend,
        _FailingClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
        dashboard=dashboard,
    )

    assert result["end_reason"] == "server_error"
    assert result["termination_kind"] == "server_error"
    assert result["stopped_by_model"] is False
    assert result["steps"][-1]["stop"] is False
    assert result["folder"].startswith("unscoped/")
    assert backend.applied == []
    assert backend.policy_error_holds == 1
    assert dashboard.server_status[-1] == (False, "500 Server Error")
    assert dashboard.execution_phases[0] == ("policy_request", "等待策略响应")
    assert dashboard.updates[-1]["stop"] is False
    assert dashboard.updates[-1]["execution_phase"] == "error"
    assert dashboard.updates[-1]["termination_kind"] == "server_error"


@pytest.mark.parametrize("failure", [None, "server_error", "execution_error"])
def test_batch_client_excludes_execution_failures_from_scoring(tmp_path, monkeypatch, failure) -> None:
    from scripts.entrypoints.realworld import deploy_client

    class FiniteBackend(_Backend):
        def episodes(self):
            return [EpisodeSpec("live-1", "go forward", "scene-1")]

        def reset(self, spec):
            self.applied.clear()

        def reset_episode_history(self):
            pass

        def deployment_diagnostics(self):
            return {}

        def is_done(self):
            return bool(self.applied)

        def apply_actions(self, result):
            if failure == "execution_error":
                raise RuntimeError("controller unavailable")
            super().apply_actions(result)

        def termination_info(self):
            return {"reason": "max_steps", "success": False, "action_steps": len(self.applied)}

        def close(self):
            pass

    class Server:
        def __init__(self, url, **options):
            self.url = url

        def health_status(self):
            return True, "HTTP 200"

        def runtime_status(self):
            return {}

        def configure_action_chunking_backend(self, **options):
            return "sync"

        def resolved_rtc_strategy(self):
            return None

        def act(self, observation, **options):
            if failure == "server_error":
                raise requests.HTTPError("422 Unprocessable Entity")
            return {"actions": [1], "stop": False, "replan_rounds": 0}

        def end_episode(self, **options):
            return {"ok": True}

    monkeypatch.delenv("ENACTIVE_SCHEDULER_ADDRESS", raising=False)
    monkeypatch.setattr(deploy_client, "EnactiveServerClient", Server)
    monkeypatch.setattr(deploy_client, "create_simulator_client", lambda *args, **options: FiniteBackend())
    args = deploy_client._build_parser().parse_args([
        "--backend", "mujoco", "--output", str(tmp_path), "--max-act-calls", "1",
    ])

    status = deploy_client._run_client(args, logging.getLogger(__name__))

    summary = json.loads((tmp_path / "summary.json").read_text())
    record, = summary["episodes"]
    detail = json.loads((tmp_path / record["folder"] / "client_result.json").read_text())
    assert status == int(failure is not None)
    assert summary.get("num_scored_episodes", 0) == int(failure is None)
    if failure is not None:
        assert record["end_reason"] == failure
        expected_error = "422 Unprocessable Entity" if failure == "server_error" else "controller unavailable"
        assert expected_error in detail["execution_error"]
        assert "success" not in record
        assert detail["termination_info"]["action_steps"] == 0
        assert detail["success"] is False
    else:
        assert record["end_reason"] == "max_steps"
        assert detail["termination_info"]["action_steps"] == 1
        assert record["success"] is False


def test_episode_start_discards_a_pending_rtc_overlap(tmp_path) -> None:
    class _StoppingClient:
        def __init__(self) -> None:
            self.pending_overlap = True
            self.reset_calls = 0

        def reset_action_overlap(self) -> None:
            self.pending_overlap = False
            self.reset_calls += 1

        def rtc_overlap_slice(self):
            if self.pending_overlap:
                raise AssertionError("stale RTC overlap reached a new episode")
            return None

        def act(self, obs):
            del obs
            return {"actions": [], "stop": True, "replan_rounds": 0}

    client = _StoppingClient()
    result = _run_one_episode(
        _Backend(),
        client,
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
    )

    assert result["end_reason"] == "model_stop"
    assert client.reset_calls == 1


@pytest.mark.parametrize("hold_fails", [False, True])
@pytest.mark.parametrize("metadata_fails", [False, True])
def test_backend_execution_failure_holds_and_remains_resumable(tmp_path, hold_fails, metadata_fails) -> None:
    class _MovingClient:
        def act(self, obs):
            del obs
            return {
                "actions": [1],
                "trajectory": [[0.0, 0.0], [0.5, 0.0]],
                "stop": False,
                "replan_rounds": 0,
            }

    class _FailingBackend(_Backend):
        def apply_actions(self, result: dict) -> None:
            del result
            raise RuntimeError("joint tracking error")

        def handle_policy_error(self) -> None:
            super().handle_policy_error()
            if hold_fails:
                raise RuntimeError("hold transport unavailable")

        def termination_info(self) -> dict:
            if metadata_fails:
                raise RuntimeError("termination metadata unavailable")
            return {"reason": "execution_error", "success": False}

    backend = _FailingBackend()
    dashboard = _RecordingDashboard()

    result = _run_one_episode(
        backend,
        _MovingClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=2,
        save_snapshots=False,
        dashboard=dashboard,
    )

    assert result["end_reason"] == "execution_error"
    assert result["termination_kind"] == "execution_error"
    assert result["stopped_by_model"] is False
    assert result["num_act_calls"] == 1
    assert result["steps"][-1]["error_kind"] == "execution_error"
    assert result["steps"][-1]["error"] == "joint tracking error"
    if metadata_fails:
        assert result["termination_info_error"] == "RuntimeError: termination metadata unavailable"
        assert "success" not in result
    else:
        assert result["success"] is False
    assert backend.policy_error_holds == 1
    assert dashboard.updates[-1]["execution_phase"] == "error"
    assert dashboard.updates[-1]["termination_kind"] == "execution_error"
    assert "joint tracking error" in dashboard.updates[-1]["message"]
    assert "已保持当前位置" not in dashboard.updates[-1]["message"]
    if hold_fails:
        assert result["steps"][-1]["hold_error"] == "hold transport unavailable"
        assert "hold transport unavailable" in dashboard.updates[-1]["message"]


@pytest.mark.parametrize("with_dashboard", [False, True])
@pytest.mark.parametrize("failure_stage", ["preparation", "observation"])
def test_preparation_failure_records_execution_error_before_inference(
    tmp_path, failure_stage, with_dashboard,
) -> None:
    class _PreparingBackend(_Backend):
        prepared = False

        def prepare_episode(self) -> bool:
            self.prepared = True
            if failure_stage == "preparation":
                raise RuntimeError("preparation worker failed")
            return True

        def get_observation(self) -> dict:
            if self.prepared:
                raise RuntimeError("prepared observation failed")
            return super().get_observation()

    class _Client:
        calls = 0

        def act(self, obs):
            self.calls += 1
            raise AssertionError("inference must not run after failed preparation")

    backend = _PreparingBackend()
    client = _Client()
    dashboard = _RecordingDashboard() if with_dashboard else None
    threads_before = set(threading.enumerate())
    result = _run_one_episode(
        backend, client, tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0, max_act_calls=2, dashboard=dashboard,
    )

    assert result["end_reason"] == "execution_error"
    assert result["steps"][-1]["error_kind"] == "execution_error"
    assert result["steps"][-1]["action_execution_status"] == "failed"
    assert client.calls == 0
    assert result["num_act_calls"] == 0
    assert backend.applied == []
    assert backend.policy_error_holds == 1
    assert set(threading.enumerate()) <= threads_before
    saved = json.loads((tmp_path / result["folder"] / "client_result.json").read_text())
    assert saved["execution_error"] == result["execution_error"]
    if dashboard is not None:
        assert dashboard.updates[-1]["termination_kind"] == "execution_error"
        assert not dashboard.server_status


def test_post_action_observation_failure_holds_and_remains_resumable(tmp_path) -> None:
    class _MovingClient:
        def act(self, obs):
            del obs
            return {"actions": [1], "stop": False, "replan_rounds": 0}

    class _FailingBackend(_Backend):
        def __init__(self) -> None:
            super().__init__()
            self.observations = 0

        def get_observation(self) -> dict:
            self.observations += 1
            if self.observations > 1:
                raise RuntimeError("sensor synchronization timeout")
            return super().get_observation()

    backend = _FailingBackend()
    result = _run_one_episode(
        backend,
        _MovingClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=2,
        save_snapshots=False,
        dashboard=_RecordingDashboard(),
    )

    assert result["end_reason"] == "execution_error"
    assert result["steps"][-1]["error"] == "sensor synchronization timeout"
    assert backend.policy_error_holds == 1


def test_high_policy_timeout_keeps_healthy_server_status_and_uses_planning_message(tmp_path) -> None:
    class _TimeoutClient:
        def act(self, obs):
            del obs
            raise requests.HTTPError(
                "504 Server Error: Gateway Timeout; "
                "server response: Responses made no semantic or function-call progress for 300.0s"
            )

        def health_status(self) -> tuple[bool, str]:
            return True, "HTTP 200"

    dashboard = _RecordingDashboard()
    result = _run_one_episode(
        _Backend(),
        _TimeoutClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
        dashboard=dashboard,
    )

    assert result["end_reason"] == "server_error"
    assert dashboard.server_status[-1] == (True, "HTTP 200")
    assert dashboard.updates[-1]["message"].startswith("High Policy 规划超时")
    assert "策略服务仍在线" in result["steps"][-1]["operator_message"]


def test_explicit_model_stop_remains_a_finished_model_outcome(tmp_path) -> None:
    class _StoppingClient:
        def act(self, obs):
            del obs
            return {"actions": [], "stop": True, "replan_rounds": 0}

    result = _run_one_episode(
        _Backend(),
        _StoppingClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
    )

    assert result["end_reason"] == "model_stop"
    assert result["termination_kind"] == "model_stop"
    assert result["stopped_by_model"] is True
    assert result["folder"].startswith("unscoped/")


def test_backend_can_execute_policy_stop_without_ending_episode(tmp_path) -> None:
    class _ContinuingBackend(_Backend):
        deliver_stop_response = True
        terminates_on_policy_stop = False

        def apply_actions(self, result: dict) -> None:
            super().apply_actions(result)
            self.observation["step_id"] += 1

        def is_done(self) -> bool:
            return len(self.applied) == 2

        def termination_info(self) -> dict:
            return {"reason": "episode_over", "success": True}

    class _StopThenMoveClient:
        def __init__(self) -> None:
            self.calls = 0

        def act(self, obs):
            del obs
            self.calls += 1
            return {"actions": [], "stop": self.calls == 1, "replan_rounds": 0}

    backend = _ContinuingBackend()
    result = _run_one_episode(
        backend,
        _StopThenMoveClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "track the person", "scene-1"),
        episode_index=0,
        max_act_calls=3,
        save_snapshots=False,
    )

    assert len(backend.applied) == 2
    assert backend.applied[0]["stop"] is True
    assert result["end_reason"] == "episode_over"
    assert result["stopped_by_model"] is False
    assert result["success"] is True


def test_normal_ue_chunk_publishes_fresh_post_action_frame(tmp_path) -> None:
    class _MovingBackend(_Backend):
        def apply_actions(self, result: dict) -> None:
            super().apply_actions(result)
            self.observation = {
                **self.observation,
                "rgb": np.full((8, 12, 3), 120, dtype=np.uint8),
                "step_id": 1,
            }

        def pose_xyyaw(self) -> tuple[float, float, float]:
            return (2.0, 2.0, 30.0) if self.observation["step_id"] else (1.0, 2.0, 30.0)

    class _MovingClient:
        def act(self, obs):
            del obs
            return {
                "actions": [1],
                "trajectory": [[0.0, 0.0], [0.5, 0.0]],
                "stop": False,
                "replan_rounds": 0,
            }

    backend = _MovingBackend()
    dashboard = _RecordingDashboard()

    _run_one_episode(
        backend,
        _MovingClient(),
        tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
        dashboard=dashboard,
    )

    assert len(dashboard.updates) == 2
    assert dashboard.updates[0]["actions"] == [1]
    assert dashboard.updates[1]["actions"] == []
    assert dashboard.updates[1]["pose"] == [2.0, 2.0, 30.0]


def test_ue_preview_does_not_advance_or_release_formal_observation() -> None:
    state = UEBridgeState(action_wait_timeout=2, observation_wait_timeout=1)
    ue_result: dict = {}

    def submit_observation() -> None:
        ue_result.update(state.submit_observation({"observation": {"image": "inference", "step_id": 4}}))

    ue_thread = threading.Thread(target=submit_observation)
    ue_thread.start()
    observation = state.wait_for_observation()
    assert observation["_bridge_sequence"] == 1

    preview_sequence = state.submit_preview(
        {
            "preview": {
                "rgb_front": "preview",
                "pos_xyz_cm": [100.0, 200.0, 300.0],
                "yaw_deg": 15.0,
            }
        }
    )
    preview = state.wait_for_preview()

    assert preview_sequence == 1
    assert preview["_bridge_preview_sequence"] == 1
    assert state.status()["observation_sequence"] == 1
    assert ue_thread.is_alive()

    state.submit_action({"stop": False})
    ue_thread.join(timeout=2)
    assert not ue_thread.is_alive()
    assert ue_result["stop"] is False


def test_dashboard_server_error_is_resumable_but_model_stop_is_finished() -> None:
    dashboard = Dashboard(autostart=False, require_instruction=True)
    dashboard.set_instruction("go forward")

    dashboard.mark_interrupted("server_error", "policy unavailable")

    assert dashboard._state["run_status"] == "server_error"
    assert dashboard._state["stop"] is False
    assert dashboard._state["finished"] is False
    assert dashboard.get_instruction()[0] == "go forward"

    dashboard.set_running(True)
    assert dashboard.is_running()
    assert dashboard._state["run_status"] == "running"
    assert "server_error" not in dashboard._state

    dashboard.mark_finished(reason="model_stop", stopped_by_model=True)
    assert dashboard._state["run_status"] == "model_stop"
    assert dashboard._state["stop"] is True
    assert dashboard._state["finished"] is True
    assert dashboard.is_running() is False


def test_dashboard_execution_error_is_resumable() -> None:
    dashboard = Dashboard(autostart=False, require_instruction=True)
    dashboard.set_instruction("place cube")

    dashboard.mark_interrupted("execution_error", "joint tracking error")

    assert dashboard._state["run_status"] == "execution_error"
    assert dashboard._state["stop"] is False
    assert dashboard._state["finished"] is False
    assert dashboard._state["message"] == "joint tracking error"
    dashboard.set_running(True)
    assert dashboard.is_running()
    assert dashboard._state["run_status"] == "running"


def test_dashboard_scene_control_replaces_stale_server_error_state() -> None:
    dashboard = Dashboard(autostart=False, require_instruction=True)
    dashboard.set_instruction("go forward")
    dashboard.mark_interrupted("server_error", "policy unavailable")

    dashboard.request_control("switch_scene:1")

    assert dashboard._state["run_status"] == "paused"
    assert dashboard._state["termination_kind"] == ""
    assert dashboard._state["termination_reason"] == ""
    assert dashboard._state["stop"] is False
    assert "server_error" not in dashboard._state
    assert dashboard._state["execution_phase"] == "control"
    assert dashboard._state["execution_phase_detail"] == "scene switch requested"
    assert dashboard._state["message"] == "scene switch requested"
    assert dashboard._state["control_pending"] is True
    assert dashboard.pop_control() == "switch_scene:1"
    dashboard.set_message("selected scene 1")
    dashboard.finish_control("switch_scene:1")
    assert dashboard._state["control_pending"] is False
    assert dashboard._state["execution_phase"] == "paused"
    assert dashboard._state["execution_phase_detail"] == "selected scene 1"

    control_branch = "if(phase==='control')return {state:'tool',label:'场景控制中',detail};"
    error_branch = "if(phase==='error'||s.run_status==='server_error')"
    assert _PAGE.index(control_branch) < _PAGE.index(error_branch)


def test_dashboard_scene_control_failure_does_not_exit_shared_client_loop(tmp_path) -> None:
    class StopLoop(RuntimeError):
        pass

    class Backend:
        name = "test"
        capabilities = SimulatorClientCapabilities()

        def __init__(self) -> None:
            self.closed = False

        def episodes(self):
            return [EpisodeSpec("episode-0", "instruction", "scene-0")]

        def switch_scene(self, _spec, _target_task_id):
            raise RuntimeError("invalid scene asset")

        def close(self) -> None:
            self.closed = True

    class Client:
        url = "http://127.0.0.1:9998/act"

        def end_episode(self, **_kwargs):
            return None

    class ControlDashboard:
        def __init__(self) -> None:
            self.polls = 0
            self.messages = []
            self.finished_controls = []

        def wait_until_running(self) -> None:
            raise AssertionError("scene control should be consumed before waiting")

        def is_running(self) -> bool:
            self.polls += 1
            if self.polls > 1:
                raise StopLoop("test completed")
            return False

        def pop_control(self):
            return "switch_scene:2"

        def set_message(self, message: str) -> None:
            self.messages.append(message)

        def finish_control(self, action: str) -> None:
            self.finished_controls.append(action)

    backend = Backend()
    dashboard = ControlDashboard()

    with pytest.raises(StopLoop, match="test completed"):
        run_episodes(
            backend,
            Client(),
            tmp_path,
            save_snapshots=False,
            dashboard=dashboard,
        )

    assert dashboard.messages == ["场景控制失败：invalid scene asset"]
    assert dashboard.finished_controls == ["switch_scene:2"]
    assert backend.closed is True


def test_dashboard_episode_completion_does_not_encode_aggregate_video(monkeypatch, tmp_path) -> None:
    class StopLoop(RuntimeError):
        pass

    class Backend(_Backend):
        capabilities = SimulatorClientCapabilities()

        def __init__(self) -> None:
            super().__init__()
            self.done = False
            self.closed = False

        def episodes(self):
            return [EpisodeSpec("live-1", "go forward", "scene-1")]

        def reset(self, _spec) -> None:
            self.done = False

        def reset_episode_history(self) -> None:
            pass

        def apply_actions(self, result: dict) -> None:
            super().apply_actions(result)
            self.done = True

        def is_done(self) -> bool:
            return self.done

        def termination_info(self) -> dict:
            return {"reason": "max_steps", "success": False}

        def close(self) -> None:
            self.closed = True

    class Client:
        url = "http://127.0.0.1:9998/act"

        def health_status(self):
            return True, "HTTP 200"

        def runtime_status(self):
            return {}

        def reset_action_overlap(self):
            return None

        def act(self, _obs):
            return {"actions": [], "stop": False, "replan_rounds": 0}

        def end_episode(self, **_kwargs):
            return None

    class LiveDashboard(_RecordingDashboard):
        def __init__(self) -> None:
            super().__init__()
            self.finished = False

        def is_running(self) -> bool:
            if self.finished:
                raise StopLoop("test completed")
            return True

        def wait_until_running(self) -> None:
            pass

        def pop_control(self):
            return None

        def mark_finished(self, **_kwargs) -> None:
            self.finished = True

    aggregate_renders: list[int] = []
    monkeypatch.setattr("enactive.runtime.client.deploy.render_episode_video", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "enactive.runtime.client.deploy.render_run_video",
        lambda _out, episodes, **_kwargs: aggregate_renders.append(len(episodes)),
    )
    backend = Backend()

    with pytest.raises(StopLoop, match="test completed"):
        run_episodes(
            backend,
            Client(),
            tmp_path,
            max_act_calls=1,
            save_snapshots=True,
            dashboard=LiveDashboard(),
        )

    assert aggregate_renders == []
    assert backend.closed is True


def test_interactive_episode_video_encoding_runs_off_the_control_thread(monkeypatch, tmp_path) -> None:
    started = threading.Event()
    finish = threading.Event()

    def render(_ep_dir, *, fps):
        del fps
        started.set()
        finish.wait(timeout=5)
        return None

    monkeypatch.setattr("enactive.runtime.client.deploy.render_episode_video", render)
    before = time.monotonic()

    thread = _render_episode_video_in_background(tmp_path, fps=2.0)

    assert time.monotonic() - before < 1.0
    assert started.wait(timeout=1)
    assert thread.is_alive()
    finish.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_dashboard_server_error_resume_preserves_policy_and_simulator_session(tmp_path) -> None:
    class StopLoop(RuntimeError):
        pass

    class Backend(_Backend):
        capabilities = SimulatorClientCapabilities()

        def __init__(self) -> None:
            super().__init__()
            self.done = False
            self.reset_history_calls = 0
            self.closed = False

        def episodes(self):
            return [EpisodeSpec("live-1", "go forward", "scene-1")]

        def reset(self, _spec) -> None:
            self.done = False

        def reset_episode_history(self) -> None:
            self.reset_history_calls += 1

        def apply_actions(self, result: dict) -> None:
            super().apply_actions(result)
            self.done = True

        def is_done(self) -> bool:
            return self.done

        def termination_info(self) -> dict:
            return {"reason": "success", "success": True}

        def close(self) -> None:
            self.closed = True

    class Client:
        url = "http://127.0.0.1:9998/act"

        def __init__(self) -> None:
            self.act_calls = 0
            self.reset_calls = 0

        def health_status(self):
            return True, "HTTP 200"

        def runtime_status(self):
            return {}

        def reset_action_overlap(self):
            self.reset_calls += 1

        def act(self, _obs):
            self.act_calls += 1
            if self.act_calls == 1:
                raise requests.HTTPError("504 transient planner failure")
            return {"actions": [], "stop": False, "replan_rounds": 0}

        def end_episode(self, **_kwargs):
            return None

    class ResumingDashboard(_RecordingDashboard):
        def __init__(self) -> None:
            super().__init__()
            self.running = True
            self.finished = False

        def is_running(self) -> bool:
            if self.finished:
                raise StopLoop("test completed")
            return self.running

        def wait_until_running(self) -> None:
            self.running = True

        def pop_control(self):
            return None

        def mark_interrupted(self, _reason, _message) -> None:
            self.running = False

        def mark_finished(self, **_kwargs) -> None:
            self.running = False
            self.finished = True

    backend = Backend()
    client = Client()

    with pytest.raises(StopLoop, match="test completed"):
        run_episodes(
            backend,
            client,
            tmp_path,
            max_act_calls=1,
            save_snapshots=False,
            dashboard=ResumingDashboard(),
        )

    assert client.act_calls == 2
    assert client.reset_calls == 1
    assert backend.reset_history_calls == 1
    assert backend.closed is True


def test_dashboard_stop_threshold_remains_configurable_for_server_requests() -> None:
    dashboard = Dashboard(stop_endpoint_threshold_m=0.25)

    assert dashboard.get_stop_endpoint_threshold_m() == 0.25
    assert dashboard.set_stop_endpoint_threshold_m(0.4) == 0.4
    assert dashboard._state["stop_endpoint_threshold_m"] == 0.4
    assert "id=stopThreshold" in _PAGE
    assert "fetch('/settings'" in _PAGE


def test_dashboard_controls_are_capability_driven() -> None:
    dashboard = Dashboard(autostart=False)
    dashboard.set_scene_controls(
        [],
        episode_reset_supported=True,
        camera_pitch_control_supported=True,
    )

    assert dashboard._state["episode_reset_supported"] is True
    assert dashboard._state["camera_pitch_control_supported"] is True
    assert "s.backend==='go2'" not in _PAGE
    assert ">重置回合</button>" in _PAGE
    assert "重置回合并换起点" not in _PAGE


@pytest.mark.parametrize("reset", ["instruction", "episode_reset", "scene_reset", "switch_scene:1", "robot_enable"])
def test_dashboard_rtc_predictions_follow_live_state_and_clear_on_reset(reset: str) -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    payload = {
        "previous": None,
        "current": {"action_chunking": "rtc", "continuous_action": [[0.1], [0.2]], "chunk_execute_horizon": 1},
        "dimensions": [{"index": 0, "name": "joint", "unit": "rad"}],
    }
    dashboard.set_instruction("place cube")
    dashboard.update(rgb, [], {"rtc_action_chunks": payload})
    dashboard.update_live_views({"front": rgb}, None)
    assert dashboard._state["rtc_action_chunks"] == payload
    if reset == "instruction":
        dashboard.set_instruction("new task")
    else:
        dashboard.request_control(reset)
    assert dashboard._state.get("rtc_action_chunks") is None
    dashboard.update(rgb, [], {"rtc_action_chunks": payload})
    dashboard.update(rgb, [], {"rtc_action_chunks": None})
    assert dashboard._state.get("rtc_action_chunks") is None
    dashboard.update(rgb, [], {})
    assert dashboard._state.get("rtc_action_chunks") is None


def test_dashboard_training_controls_follow_reported_capabilities() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the training Dashboard contract")
    script = _PAGE[_PAGE.index("let rlEpisodeId"): _PAGE.index("async function tick()")]
    harness = r"""
const assert = require('node:assert/strict');
const elements = new Map();
const document = {body:{classList:{toggle(){}}}, getElementById(id){
  if(!elements.has(id))elements.set(id,{style:{},dataset:{}});
  return elements.get(id);
}};
const element = id => document.getElementById(id);
const setText = (id,text) => {element(id).textContent=text};
const panel = {phase:'running',running:true,stage2_active:true,insertion_can_end:true,phase_rtc_supported:true,
  control_actions:['actor','stop'],warmup_min_replay_records:17,replay_size:0,
  actor_control:{gate:{allowed:false,reason:'waiting_replay_seed'},critic_updates:0,required_critic_updates:23}};
const render = (overrides={}) => renderTraining({rl_training:{...panel,...overrides}});
render();
assert.equal(element('rlResetButton').hidden,true);
assert.equal(element('rlHumanButton').hidden,true);
assert.equal(element('rlActorButton').disabled,true);
assert.match(element('rlWarmupStatus').textContent,/等待回放预热.*0 \/ 17.*0 \/ 23/);
assert.match(element('rlInsertionStatus').textContent,/插入中/);
render({phase_rtc_supported:false});
assert.equal(element('rlActorButton').disabled,true);
render({human_control:true,control_actions:['takeover','resume','stop'],human_recording:{state:'failed',error:'recorder offline'}});
assert.equal(element('rlHumanButton').dataset.action,'resume');
assert.equal(element('rlHumanButton').disabled,false);
assert.equal(element('rlActorButton').hidden,true);
assert.match(element('rlRecordingStatus').textContent,/录制失败.*recorder offline/);
render({stage2_active:false,stage2_outcome:'success',control_actions:['success','failure','discard','stop']});
assert.match(element('rlInsertionStatus').textContent,/成功.*封存/);
assert.equal(element('rlSuccessButton').disabled,true);
assert.equal(element('rlStopButton').disabled,false);
renderTraining({observer_mode:true,rl_training:panel});
assert.equal(element('rlStopButton').disabled,true);
renderTraining({rl_training:{phase:'ready'}});
assert.equal(element('rlResetButton').hidden,false);
assert.equal(element('rlResetButton').disabled,false);
assert.equal(element('rlRecordingRow').hidden,true);
"""
    subprocess.run([node, "-e", script + harness], check=True, capture_output=True, text=True)


def test_dashboard_rtc_plot_aligns_model_steps_and_clears_invalid_state() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the dashboard canvas contract")
    javascript = "function rtcChunkMatrix" + _PAGE.split("function rtcChunkMatrix", 1)[1].split(
        "new ResizeObserver(()=>drawRtcActionChunks", 1
    )[0]
    harness = r"""
const assert=require('node:assert/strict');
let latestRtcActionState=null;
const strokes=[];const labels=[];
const ctx={setTransform(){},fillRect(){},setLineDash(){},arc(){},fill(){},
 beginPath(){this.points=[];},moveTo(x,y){this.points.push([x,y]);},lineTo(x,y){this.points.push([x,y]);},
 stroke(){strokes.push({color:this.strokeStyle,points:this.points});},fillText(text){labels.push(text);}};
const elements={rtcActionPanel:{hidden:true},rtcActionCanvas:{style:{},getContext:()=>ctx},
 rtcActionStatus:{textContent:''},rtcActionCanvasWrap:{clientWidth:900}};
const document={getElementById:id=>elements[id]};const window={devicePixelRatio:1};
const state={rtc_action_chunks:{
 previous:{continuous_action:[[0,10],[1,11],[2,12],[3,13],[4,14]],chunk_execute_horizon:2},
 current:{action_chunking:'rtc',continuous_action:[[2,12],[3,13],[4,14]],chunk_execute_horizon:1,
  rtc_action_prefix:[[2.5,12.5]],rtc_prefix_length:1,rtc_inference_ms:0,rtc_measured_delay_steps:0,
  rtc_scheduled_delay_steps:0,action_execution_status:'failed',call:1},
 dimensions:[{index:1,name:'wrist',unit:'rad'}]}};
const data=rtcPlotData(state.rtc_action_chunks);
assert.equal(data.minStep,-2);assert.equal(data.maxStep,2);
assert.deepEqual(data.dimensions,[{name:'action_0',unit:'action units'},{name:'wrist',unit:'rad'}]);
drawRtcActionChunks(state);
assert.equal(elements.rtcActionPanel.hidden,false);
const previous=strokes.find(line=>line.color==='#68b5f4'&&line.points.length===5);
const current=strokes.find(line=>line.color==='#f0b849'&&line.points.length===3);
assert.deepEqual(previous.points[2],current.points[0]);
assert.deepEqual(previous.points[4],current.points[2]);
assert.ok(labels.includes('已提交前缀边界 (1)'));
assert.ok(labels.includes('请求执行窗口边界 (1)'));
assert.ok(labels.includes('相对当前请求的模型步'));
assert.match(elements.rtcActionStatus.textContent,/推理 0 ms/);
assert.match(elements.rtcActionStatus.textContent,/测得 \/ 调度延迟 0 \/ 0 步/);
assert.match(elements.rtcActionStatus.textContent,/执行调用 失败/);
elements.rtcActionCanvasWrap.clientWidth=1000;drawRtcActionChunks(latestRtcActionState);
assert.equal(elements.rtcActionCanvas.width,1000);
state.rtc_action_chunks.current.rtc_action_prefix=[[null,1]];
assert.equal(rtcPlotData(state.rtc_action_chunks).prefixLength,null);
state.rtc_action_chunks.current.rtc_action_prefix=[];
state.rtc_action_chunks.current.chunk_execute_horizon=3;
assert.equal(rtcPlotData(state.rtc_action_chunks).maxStep,3);
state.rtc_action_chunks.previous.continuous_action=[[1]];
assert.equal(rtcPlotData(state.rtc_action_chunks).previous.length,0);
state.rtc_action_chunks.previous=null;
assert.equal(rtcPlotData(state.rtc_action_chunks).minStep,0);
for(const bad of [null,[],[[0],[1,2]],[[NaN]],[[Infinity]],[[null]],[['']],[[true]]]){
 state.rtc_action_chunks.current.continuous_action=bad;drawRtcActionChunks(state);
 assert.equal(elements.rtcActionPanel.hidden,true);assert.equal(latestRtcActionState,null);
 assert.equal(elements.rtcActionCanvas.width,0);assert.equal(elements.rtcActionStatus.textContent,'');
 drawRtcActionChunks(latestRtcActionState);assert.equal(elements.rtcActionPanel.hidden,true);
}
state.rtc_action_chunks.current.continuous_action=[[1]];
state.rtc_action_chunks.current.action_chunking='sync';drawRtcActionChunks(state);
assert.equal(elements.rtcActionPanel.hidden,true);
state.rtc_action_chunks.current.action_chunking='rtc';drawRtcActionChunks(state);
assert.equal(elements.rtcActionPanel.hidden,false);
drawRtcActionChunks({rtc_action_chunks:null});assert.equal(elements.rtcActionPanel.hidden,true);
"""
    subprocess.run([node, "-e", javascript + harness], check=True, capture_output=True, text=True)


def test_dashboard_timeline_uses_only_semantic_events_and_groups_program_execution() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the dashboard timeline contract")
    javascript = "function completedTimelineEvents(events){" + _PAGE.split(
        "function completedTimelineEvents(events){", 1,
    )[1].split("function semanticActionName", 1)[0]
    harness = r"""
const assert=require('node:assert/strict');
const diagnostic={sequence:1,kind:'planner',name:'plan',status:'ok'};
const retired={sequence:2,kind:'tool_call',name:'read_text_file',status:'ok'};
assert.deepEqual(completedTimelineEvents([diagnostic,retired]),[]);
for(const step of [null,undefined,'',0,-1,1.5,'1',true]){
 assert.deepEqual(completedTimelineEvents([{...retired,semantic_step:step}]),[]);
}
const programRead={sequence:3,semantic_step:1,kind:'tool_call',name:'back_project',status:'ok',
 result:{world_xyz:[1,2,3]}};
const decision={sequence:4,semantic_step:1,kind:'decision',name:'move_to',status:'running',
 arguments:{xyz:[1,2,3],arm:'left'}};
assert.deepEqual(completedTimelineEvents([diagnostic,programRead,decision]),[]);
const execution={sequence:5,semantic_step:1,kind:'execution_result',name:'move_to',status:'ok',
 result:{final_dist_m:.01}};
const finish={sequence:6,semantic_step:2,kind:'decision',name:'finish',status:'ok',
 arguments:{status:'failure',summary:'fixture'}};
const completed=completedTimelineEvents([diagnostic,programRead,{...decision,status:'ok'},execution,finish]);
assert.equal(completed.length,2);
assert.deepEqual(completed.map(event=>[event.semantic_step,event.name]),[[1,'move_to'],[2,'finish']]);
assert.deepEqual(completed[0].result,{final_dist_m:.01});
assert.deepEqual(completed[0].arguments,{xyz:[1,2,3],arm:'left'});
assert.equal(completedTimelineEvents(Array.from({length:45},(_,i)=>({
 semantic_step:i+1,kind:'tool_call',name:'view_camera_meta',status:'ok'})))[0].semantic_step,6);
"""
    subprocess.run([node, "-e", javascript + harness], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("enable_supported", [False, True])
def test_dashboard_enable_control_waits_for_completion_before_run(enable_supported) -> None:
    import asyncio
    import httpx

    dashboard = Dashboard(autostart=False, instruction="existing prompt")
    dashboard.set_scene_controls([], robot_enable_supported=enable_supported)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=dashboard._app()), base_url="http://test",
        ) as client:
            if enable_supported:
                assert (await client.post("/instruction", json={"instruction": "new prompt"})).status_code == 409
                assert (await client.post("/control", json={"action": "run"})).status_code == 409
                result = await client.post("/control", json={"action": "robot_enable"})
                assert result.status_code == 200
                assert result.json()["running"] is False
                assert dashboard.get_instruction()[0] == "existing prompt"
                assert dashboard.pop_control() == "robot_enable"
                # Completion of the motion and completion of the control are both reflected in the UI.
                dashboard.set_robot_enabled(True)
                assert (await client.post("/instruction", json={"instruction": "new prompt"})).status_code == 409
                dashboard.finish_control("robot_enable")
                assert not dashboard.is_running()
            else:
                assert (await client.post("/control", json={"action": "robot_enable"})).status_code == 400

            assert (await client.post("/instruction", json={"instruction": "new prompt"})).status_code == 200
            assert dashboard.is_running()
            assert dashboard.get_instruction()[0] == "new prompt"
            await client.post("/control", json={"action": "pause"})
            assert not dashboard.is_running()
            assert (await client.post("/control", json={"action": "resume"})).status_code == 200
            assert dashboard.is_running()
            if enable_supported:
                await client.post("/control", json={"action": "robot_enable"})
                assert not dashboard.is_running()
                assert dashboard._state["robot_enabled"] is False

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "path,payload,method_name",
    [
        ("/instruction", {"instruction": "new prompt"}, "set_instruction"),
        ("/control", {"action": "run"}, "set_running"),
        ("/control", {"action": "resume"}, "set_running"),
    ],
)
def test_dashboard_run_cannot_overtake_a_pending_enable(
    monkeypatch, path: str, payload: dict, method_name: str,
) -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    dashboard = Dashboard(autostart=False, instruction="existing prompt")
    dashboard.set_scene_controls([], robot_enable_supported=True)
    dashboard.set_robot_enabled(True)
    entered = threading.Event()
    proceed = threading.Event()
    original = getattr(dashboard, method_name)

    def interleaved(value):
        entered.set()
        assert proceed.wait(timeout=5), "enable request did not complete"
        return original(value)

    monkeypatch.setattr(dashboard, method_name, interleaved)

    async def post(route: str, body: dict):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=dashboard._app()), base_url="http://test",
        ) as client:
            return await client.post(route, json=body)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: asyncio.run(post(path, payload)))
        try:
            assert entered.wait(timeout=5), "run request did not reach its state update"
            # Another operator requests enable after HTTP routing but before the
            # instruction/run update acquires the Dashboard state lock.
            enabled = asyncio.run(post("/control", {"action": "robot_enable"}))
            assert enabled.status_code == 200
        finally:
            proceed.set()
        response = future.result(timeout=5)

    assert response.status_code == 409
    assert not dashboard.is_running()
    assert dashboard.get_instruction()[0] == "existing prompt"
    assert dashboard._state["robot_enabled"] is False
    assert dashboard.pop_control() == "robot_enable"


def test_dashboard_maps_manipulation_server_runtime_to_high_policy_status() -> None:
    dashboard = Dashboard(autostart=False)

    dashboard.set_server_runtime(
        {
            "online_policy_contract": "manipulation",
            "manipulation_high_policy": "codex_harness",
        }
    )

    assert dashboard._state["online_policy_contract"] == "manipulation"
    assert dashboard._state["high_policy_active"] is True
    assert dashboard._state["high_policy_mode"] == "codex_harness"
    assert "id=highPolicyModule" in _PAGE
    assert "高层策略 / 交接" in _PAGE
    assert "控制 / 遥测" in _PAGE
    assert _PAGE.count(" id=highPolicyStatus ") == 1
    assert _PAGE.count("id=highPolicyEnabledDot") == 1
    assert _PAGE.count("id=highPolicyStatusText") == 1
    assert "dataset.active=hpActive===true?'on':(hpActive===false?'off':'unknown')" in _PAGE
    assert "panel.scrollTop=0" in _PAGE
    assert "let commandInstructionRevision=null" in _PAGE
    assert "syncCommandInput(s);" in _PAGE


def test_dashboard_accumulates_live_eef_history_without_crossing_episode_boundary() -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)

    def scene(x: float) -> dict:
        return {
            "schema_version": "enactive_live_articulation_v1",
            "support_frame": {
                "label": "fixture world",
                "convention": "x_forward_y_left_z_up",
                "unit": "m",
            },
            "articulation_points": [[0.0, 0.0, 0.0], [x, 0.0, 0.5]],
            "articulation_edges": [[0, 1]],
            "articulation_labels": ["base", "hand"],
            "end_effectors": [{"id": "eef", "label": "EEF", "position": [x, 0.0, 0.5]}],
        }

    dashboard.update(
        rgb,
        [],
        {"episode_id": "episode-a", "task_type": "libero", "manipulation_scene": scene(0.1)},
    )
    dashboard.update(
        rgb,
        [],
        {"episode_id": "episode-a", "task_type": "libero", "manipulation_scene": scene(0.3)},
    )

    live = dashboard._state["manipulation_scene"]
    assert live["end_effector_history"][0]["positions"] == [[0.1, 0.0, 0.5], [0.3, 0.0, 0.5]]
    assert live["end_effector_distance_m"] == pytest.approx(0.2)

    dashboard.update(
        rgb,
        [],
        {"episode_id": "episode-b", "task_type": "libero", "manipulation_scene": scene(0.7)},
    )

    live = dashboard._state["manipulation_scene"]
    assert live["end_effector_history"][0]["positions"] == [[0.7, 0.0, 0.5]]
    assert live["end_effector_distance_m"] == 0.0
    assert "id=manipulationScene" in _PAGE
    assert "s?.online_policy_contract==='manipulation'" in _PAGE
    assert "三维骨架 / 末端历史" in _PAGE


def test_dashboard_preserves_joint_safety_issues_for_vertex_coloring() -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    scene = {
        "schema_version": "enactive_live_articulation_v1",
        "support_frame": {},
        "articulation_points": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.5]],
        "articulation_edges": [[0, 1]],
        "articulation_labels": ["base", "left_joint2"],
        "articulation_joint_indices": [None, 1],
        "joint_issues": [
            {
                "joint_index": 1,
                "joint_label": "left/joint2",
                "reason": "tracking_error",
            }
        ],
        "end_effectors": [],
    }

    dashboard.update(
        rgb,
        [],
        {"episode_id": "episode-a", "task_type": "manipulation", "manipulation_scene": scene},
    )
    live = dashboard._state["manipulation_scene"]
    assert live["articulation_joint_indices"] == [None, 1]
    assert live["joint_issues"] == scene["joint_issues"]

    scene["joint_issues"] = []
    dashboard.update(
        rgb,
        [],
        {"episode_id": "episode-a", "task_type": "manipulation", "manipulation_scene": scene},
    )
    assert dashboard._state["manipulation_scene"]["joint_issues"] == []

    trajectory_source = (Path(__file__).resolve().parents[2] / "enactive/runtime/client/dashboard_trajectory.js").read_text(
        encoding="utf-8"
    )
    assert "issueJointIndices" in trajectory_source
    assert "new THREE.BufferGeometry().setFromPoints(issuePoints)" in trajectory_source
    assert "depthTest: false" in trajectory_source
    assert "issueMarkers.renderOrder = 10" in trajectory_source


def test_dashboard_preserves_execution_phase_and_step_budget_across_frame_updates() -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    dashboard.set_execution_phase("policy_request", "waiting for High Policy")

    dashboard.update(
        rgb,
        [],
        {
            "step_id": 125,
            "max_steps": 520,
            "max_act_calls": 104,
            "call": 24,
            "last_primitive_result": {"action": "move_to", "final_dist_m": 0.008},
        },
    )

    assert dashboard._state["execution_phase"] == "policy_request"
    assert dashboard._state["execution_phase_detail"] == "waiting for High Policy"
    assert dashboard._state["step_id"] == 125
    assert dashboard._state["max_steps"] == 520
    assert "id=stepProgress" in _PAGE
    assert "id=activityPanel" in _PAGE
    assert _PAGE.count("id=activityLamp") == 1
    assert "id=executionPhase" in _PAGE
    assert "id=highPolicyAction" not in _PAGE
    assert "<span class=telemetryValue id=act>" not in _PAGE
    assert "id=macroProgress" not in _PAGE
    assert "id=lastPrimitiveResult" not in _PAGE
    assert "id=highPolicyTimeline" in _PAGE
    assert _PAGE.count(" id=agentLiveOutput hidden") == 1
    assert _PAGE.count("id=agentLiveOutputText") == 1
    assert "function renderHighPolicyLiveOutput(s,phase)" in _PAGE
    assert "等待模型可见输出..." in _PAGE
    assert "font:10px/1.5" in _PAGE
    assert "Agent 规划中" in _PAGE
    assert "Agent 继续规划" in _PAGE
    assert "已完成，等待下一次工具调用" in _PAGE
    assert "正在生成第 ${Math.round(liveRound)} 轮工具调用" in _PAGE
    assert "工具执行中" in _PAGE
    assert "VLA 执行中" in _PAGE
    assert "function completedTimelineEvents(events)" in _PAGE
    assert "semantic_step" in _PAGE
    assert "function semanticActionName(event)" in _PAGE
    assert "function semanticResultText(event)" in _PAGE
    assert "back_project:'像素反投影',segment:'目标分割'" in _PAGE
    assert "进度 ${event.progress.current} / ${event.progress.total} chunk" in _PAGE
    assert "当前步骤执行中" in _PAGE
    assert _PAGE.count("id=workspaceSplitter") == 1
    assert _PAGE.count('role=separator aria-label="按固定宽高比调整相机集合"') == 2
    assert "cameraCollectionLayoutStorageKey='enactive.dashboard.cameraCollectionLayout'" in _PAGE
    assert "function ensureCameraPaneAspectRatio()" in _PAGE
    assert "function applyCameraCollectionShare(value,{persist=false,couple=true}={})" in _PAGE
    assert "function applyCameraCollectionHeight(value,{persist=false}={})" in _PAGE
    assert "function resetCameraCollectionLayout()" in _PAGE
    assert ".workspaceSplitter,.visualRowSplitter{display:none}" in _PAGE
    assert _PAGE.count("id=visualRowSplitter") == 1
    assert "Number(value)*ensureCameraPaneAspectRatio()/dimensions.available" in _PAGE
    assert "cameraWidth/ensureCameraPaneAspectRatio()" in _PAGE
    assert "body.resizingWorkspace{cursor:col-resize}" in _PAGE
    assert "body.resizingVisualRows{cursor:row-resize}" in _PAGE
    assert "user-select:none" not in _PAGE
    assert _PAGE.count("lostpointercapture") == 2
    assert "addEventListener('blur',()=>{finishWorkspaceResize();finishVisualRowResize();})" in _PAGE
    assert "function setText(id,value)" in _PAGE
    assert "function hasTextSelectionWithin(element)" in _PAGE
    assert "element.textContent!==text&&!hasTextSelectionWithin(element)" in _PAGE
    assert _PAGE.count("if(hasTextSelectionWithin(") == 2

    dashboard._state["high_policy_action"] = "move_to"
    dashboard._state["last_primitive_result"] = {"action": "vla_act"}
    dashboard.set_high_policy_events(
        [{"sequence": 1, "semantic_step": 1, "kind": "tool_call", "name": "back_project"}],
        episode_id="live-1",
        live_output_active=True,
        live_output="摘要：正在定位",
        live_output_round=2,
    )
    assert dashboard._state["high_policy_events"][0]["name"] == "back_project"
    assert dashboard._state["high_policy_live_output_active"] is True
    assert dashboard._state["high_policy_live_output"] == "摘要：正在定位"
    assert dashboard._state["high_policy_live_output_round"] == 2
    dashboard.set_execution_phase("low_policy", "执行所选动作")
    assert dashboard._state["high_policy_live_output_active"] is False
    assert dashboard._state["high_policy_live_output"] == ""
    assert dashboard._state["high_policy_live_output_round"] is None
    dashboard.set_instruction("start a new task")
    assert "high_policy_action" not in dashboard._state
    assert "last_primitive_result" not in dashboard._state
    assert "high_policy_events" not in dashboard._state
    assert "high_policy_live_output" not in dashboard._state


def test_ue_policy_error_uses_non_terminal_idle_hold(monkeypatch) -> None:
    posted: list[dict] = []

    class _Response:
        def raise_for_status(self) -> None:
            return None

    def fake_post(url, *, json, timeout):
        del url, timeout
        posted.append(dict(json))
        return _Response()

    client = object.__new__(UESimulatorClient)
    client.bridge = "http://ue-bridge"
    client.timeout = 3.0
    client._calls = 7
    client._last = {"step_id": 3}
    client._fetch = lambda *, wait_for_new: {"step_id": 4, "fresh": wait_for_new}
    monkeypatch.setattr("enactive.runtime.simulator.ue.requests.post", fake_post)

    client.handle_policy_error()

    assert client._calls == 7
    assert client._last == {"step_id": 4, "fresh": True}
    assert posted[0]["stop"] is False
    assert posted[0]["idle_hold"] is True
    assert posted[0]["chunk_execute_horizon"] == 1
    assert all(row == [0.0, 0.0, 0.0, 0.0] for row in posted[0]["continuous_action"])


def test_ue_dashboard_overhead_is_displayed_but_not_sent_to_policy() -> None:
    front = np.full((8, 12, 3), 10, dtype=np.uint8)
    overhead = np.full((8, 12, 3), 240, dtype=np.uint8)
    obs = {
        "rgb_front": front,
        "dashboard_rgb_overhead": overhead,
        "episode_id": "live-1",
    }

    views = _observation_rgb_views(obs)
    client = object.__new__(UESimulatorClient)
    prepared = client.prepare_observation_for_act(obs)

    dashboard = Dashboard()
    dashboard.update(front, [], {}, raw_views=views)

    assert list(views) == ["front", "overhead"]
    np.testing.assert_array_equal(views["overhead"], overhead)
    assert dashboard._state["raw_view_names"] == ["front", "overhead"]
    assert "dashboard_rgb_overhead" not in prepared
    assert "client_capabilities" in prepared
    assert "/frame_bundle?after=" in _PAGE
    assert 'src="/raw_stream' not in _PAGE
    assert "id=overlayVideo" in _PAGE
    assert 'src="/stream.mjpg"' not in _PAGE
    assert "id=topdownOverhead" in _PAGE


def test_dashboard_maps_manipulation_base_and_wrist_model_views() -> None:
    base = np.full((8, 12, 3), 10, dtype=np.uint8)
    wrist = np.full((8, 12, 3), 200, dtype=np.uint8)

    views = _observation_rgb_views(
        {
            "rgb": base,
            "rgb_views": {"base": base, "left_wrist": wrist},
        }
    )

    assert list(views) == ["front", "left"]
    np.testing.assert_array_equal(views["front"], base)
    np.testing.assert_array_equal(views["left"], wrist)
    assert "id=benchmarkInstruction" in _PAGE
    assert "id=benchmarkTask" in _PAGE
    assert "id=taskSuccess" in _PAGE
    assert "benchmark_task_id" in _PAGE


def test_client_video_footer_wraps_long_text_with_bottom_margin() -> None:
    import cv2

    width = 256
    folder = "libero_spatial/libero_spatial_task-00_trial-00_pick_up_the_black_bowl_between_the_plate"
    instruction = "pick up the black bowl between the white plate and the silver ramekin"
    rows = _video_footer_rows(
        {"episode_index": 0, "folder": folder, "instruction": instruction},
        {
            "pose_xyyaw": [0.0, 0.0, 0.0],
            "actions": [],
            "server_e2e_ms": 12610.6,
        },
        27,
        width,
        run_level=True,
    )

    assert len(rows) > 3
    assert "libero_spatial_task-00" in "".join(text for text, _ in rows)
    assert "silver ramekin" in " ".join(text for text, _ in rows)
    assert all(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] <= width - 12 for text, _ in rows)
    footer_height = _video_footer_height(len(rows))
    last_baseline = 8 + 14 + (len(rows) - 1) * 19
    assert footer_height - last_baseline >= 15


def test_client_video_maps_only_published_frames_to_policy_calls(tmp_path, monkeypatch) -> None:
    import cv2

    from enactive.core.common.video_codec import probe_video

    class StoppingClient:
        def __init__(self) -> None:
            self.calls = 0

        def act(self, observation: dict) -> dict:
            self.calls += 1
            stop = self.calls == 2
            return {"actions": [] if stop else [1], "stop": stop}

        def end_episode(self, **options) -> dict:
            return {"ok": True}

    write_png = cv2.imwrite
    write_attempts = 0

    def fail_first_png(path: str, bgr: np.ndarray) -> bool:
        nonlocal write_attempts
        write_attempts += 1
        if write_attempts == 1:
            Path(path).write_bytes(b"incomplete")
            return False
        return write_png(path, bgr)

    monkeypatch.setattr(cv2, "imwrite", fail_first_png)
    backend = _Backend()
    rgb = np.full((64, 128, 3), (210, 90, 30), dtype=np.uint8)
    backend.observation["rgb"] = rgb

    result = _run_one_episode(
        backend, StoppingClient(), tmp_path,
        spec=EpisodeSpec("live-1", "go forward", "scene-1"),
        episode_index=0, max_act_calls=2, save_snapshots=True,
    )

    episode_dir = tmp_path / result["folder"]
    frame, = (episode_dir / "client_frames").iterdir()
    np.testing.assert_array_equal(cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB), rgb)
    assert result["frame_call_indices"] == [1]
    assert probe_video(episode_dir / "client_video.mp4").browser_compatible


@pytest.mark.parametrize("run_video", [False, True])
def test_client_video_keeps_odd_border_and_renders_changed_resolution(tmp_path, run_video) -> None:
    import av
    import cv2

    from enactive.runtime.client.deploy_media import render_episode_video, render_run_video

    episode_dir = tmp_path / "episode"
    frames_dir = episode_dir / "client_frames"
    frames_dir.mkdir(parents=True)
    first = np.full((65, 129, 3), 150, dtype=np.uint8)
    assert cv2.imwrite(str(frames_dir / "frame_0000.png"), first)
    assert cv2.imwrite(str(frames_dir / "frame_0001.png"), np.full((45, 97, 3), 215, dtype=np.uint8))
    (episode_dir / "client_result.json").write_text(
        json.dumps({"steps": [{"call": 20}, {"call": 22}], "frame_call_indices": [20, 22]})
    )

    fps = 2.5
    if run_video:
        result = render_run_video(tmp_path, [{"folder": "episode"}], fps=fps)
    else:
        result = render_episode_video(episode_dir, fps=fps)
    assert result is not None

    with av.open(result) as video:
        assert float(video.streams.video[0].average_rate) == pytest.approx(fps)
        decoded = [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]

    assert len(decoded) == 2
    assert decoded[0].shape[1] == 130
    np.testing.assert_allclose(decoded[0][32, 128], 150, atol=8)
    np.testing.assert_allclose(decoded[1][32, 64], 215, atol=8)


@pytest.mark.parametrize("with_summary", [False, True])
def test_online_render_videos_reads_grouped_episode_folders(tmp_path, with_summary) -> None:
    import av
    import cv2

    folders = ("vln_seen/episode", "vln_unseen/previous")
    for folder in folders:
        episode = tmp_path / folder
        frames = episode / "client_frames"
        frames.mkdir(parents=True)
        assert cv2.imwrite(str(frames / "frame_0000.png"), np.zeros((64, 128, 3), dtype=np.uint8))
        (episode / "client_result.json").write_text('{"steps":[{"call":0}]}', encoding="utf-8")
    if with_summary:
        (tmp_path / "summary.json").write_text(
            json.dumps({"episodes": [{"folder": folders[0]}]}), encoding="utf-8"
        )

    result = subprocess.run(
        [sys.executable, "-m", "cli", "online", "render-videos", "--output", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / folders[0] / "client_video.mp4").is_file()
    assert (tmp_path / folders[1] / "client_video.mp4").is_file() == (not with_summary)
    with av.open(tmp_path / "client_run_video.mp4") as video:
        assert sum(1 for _ in video.decode(video=0)) == (1 if with_summary else 2)


@pytest.mark.parametrize("reset_status", [200, 503])
def test_ue_client_rejects_unacknowledged_bridge_reset(monkeypatch, reset_status) -> None:
    monkeypatch.setattr("enactive.runtime.simulator.ue._load_standard_follower_yaw_tolerance_deg", lambda: 3.0)
    bridge_url = "http://127.0.0.1:8900"
    backend = UESimulatorClient(instruction="go forward", ue_bridge_url=bridge_url)
    response = requests.Response()
    response.status_code = reset_status
    response.url = f"{bridge_url}/reset"
    response._content = b'{"ok":false}'
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)

    previous_observation = {"pos_xyz_cm": [5.0, 0.0, 0.0], "yaw_deg": 0.0}
    backend._last = previous_observation
    fetched_observations = []

    def fetch() -> dict:
        fetched_observations.append({"pos_xyz_cm": [6.0, 0.0, 0.0], "yaw_deg": 0.0})
        return fetched_observations[-1]

    monkeypatch.setattr(backend, "_fetch", fetch)

    with pytest.raises((requests.HTTPError, RuntimeError), match="reset"):
        backend.reset(EpisodeSpec("episode-2", "go forward", "ue"))

    assert not fetched_observations
    assert backend._last is previous_observation


def test_dashboard_frame_bundle_is_atomic_and_live_update_is_sparse() -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    views = {
        name: np.full_like(rgb, index * 20)
        for index, name in enumerate(("front", "left", "right", "rear", "overhead"), start=1)
    }
    trajectory = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.1]]
    dashboard.set_instruction("go forward")
    dashboard.update(
        rgb,
        trajectory,
        {
            "instruction": "go forward",
            "pose": [0.0, 0.0, 0.0],
            "actions": [[0.5, 0.0]],
            "message": "executing",
        },
    )

    dashboard.update_live_views(views, [0.5, 0.0, 0.0], instruction="go forward")

    assert dashboard._state["actions"] == [[0.5, 0.0]]
    assert dashboard._state["message"] == "executing"
    assert dashboard._state["pose"] == [0.5, 0.0, 0.0]
    assert dashboard._latest_trajectory == trajectory
    payload = dashboard.wait_for_frame_bundle(after=1, timeout=0, stream_id=dashboard._frame_stream_id)
    assert payload is not None
    header, frames = _decode_frame_bundle(payload)
    assert header["kind"] == "preview"
    assert list(frames) == ["overlay", "front", "left", "right", "rear", "overhead"]
    assert all(frame.startswith(b"\xff\xd8") for frame in frames.values())

    dashboard.update_live_views(
        views,
        [0.75, 0.0, 0.0],
        instruction="go forward",
        trajectory=[],
    )
    assert dashboard._latest_trajectory == []


def test_dashboard_exposes_one_frame_transport() -> None:
    dashboard = Dashboard(autostart=False)
    paths = {route.path for route in dashboard._app().routes}

    assert "/favicon.ico" in paths
    assert "/frame_bundle" in paths
    assert "/dashboard-trajectory.js" in paths
    assert "/dashboard-assets/{asset_name}" in paths
    assert paths.isdisjoint(
        {
            "/stream.mjpg",
            "/frame.jpg",
            "/raw_stream.mjpg",
            "/raw_stream/{view_name}.mjpg",
            "/raw_frame/{view_name}.jpg",
        }
    )


def test_dashboard_frame_bundle_long_poll_wakes_on_raw_update() -> None:
    dashboard = Dashboard(autostart=False)
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    dashboard.update(rgb, [[0.0, 0.0]], {})
    after = dashboard._frame_bundle_seq
    ready = threading.Event()
    received: list[bytes | None] = []

    def wait_for_next() -> None:
        ready.set()
        received.append(dashboard.wait_for_frame_bundle(after=after, timeout=1.0, stream_id=dashboard._frame_stream_id))

    thread = threading.Thread(target=wait_for_next)
    thread.start()
    assert ready.wait(timeout=1.0)
    dashboard.update_raw(np.full_like(rgb, 80))
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert received[0] is not None
    header, frames = _decode_frame_bundle(received[0] or b"")
    assert header["sequence"] > after
    assert header["kind"] == "raw"
    assert list(frames) == ["front"]


def test_new_instruction_resets_live_overhead_before_motion(monkeypatch) -> None:
    posted: list[dict] = []

    class _Response:
        def raise_for_status(self) -> None:
            return None

    def fake_post(url, *, json, timeout):
        del url, timeout
        posted.append(dict(json))
        return _Response()

    client = object.__new__(UESimulatorClient)
    client.bridge = "http://ue-bridge"
    client.timeout = 3.0
    client._calls = 0
    client.max_act_calls = 10
    client._done = False
    client._termination = {}
    client._dashboard_overhead_reset_pending = True
    client._fetch = lambda *, wait_for_new: {"step_id": 1, "fresh": wait_for_new}
    monkeypatch.setattr("enactive.runtime.simulator.ue.requests.post", fake_post)

    client.apply_actions({"stop": False, "continuous_action": [[0.1, 0.0, 0.0, 0.0]]})

    assert posted[0]["dashboard_overhead_reset"] is True
    assert client._dashboard_overhead_reset_pending is False
