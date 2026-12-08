"""Finite deployment faults through the canonical navigation ASGI service."""

import json
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import json_numpy
import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

from enactive.runtime.client.deploy import run_episodes
from enactive.runtime.client.policy import EnactiveServerClient, episode_end_event_id
from enactive.runtime.inference.service import create_policy_app
from enactive.runtime.protocol import SimulatorActionPlan
from enactive.runtime.simulator.habitat import HabitatSimulatorClient
from tools.ci.test_navigation_handler_ownership import _handler


class _HabitatEnvironment:
    def __init__(self, events, *, execution_fails, second_episode_id):
        instruction = SimpleNamespace(instruction_text="Move")
        self.episodes = [
            SimpleNamespace(scene_id=scene, episode_id=episode_id, instruction=instruction)
            for scene, episode_id in (("scene-a", "0"), ("scene-b", second_episode_id))
        ]
        self.current_episode = None
        self.episode_over = False
        self.events = events
        self.resets = []
        self.executed = []
        self.execution_fails = execution_fails

    def reset(self):
        scene = self.current_episode.scene_id
        self.events.append(("reset", scene))
        self.resets.append(scene)
        self.episode_over = False
        rgb = np.full((4, 4, 3), len(self.resets), dtype=np.uint8)
        return dict.fromkeys(("rgb", "rgb_left", "rgb_right", "rgb_rear"), rgb)

    def step(self, action):
        scene = self.current_episode.scene_id
        if self.execution_fails and scene == "scene-a":
            raise RuntimeError("fixture action failed")
        self.executed.append((scene, action))
        self.episode_over = True
        return {}

    def get_metrics(self):
        return {"success": int(self.episode_over)}

    def close(self):
        pass


@pytest.fixture
def batch_replay(tmp_path, monkeypatch):
    handler = _handler(tmp_path)
    handler.request_recorder = SimpleNamespace(record=lambda *args, **kwargs: None)
    events, attempted, delivered = [], [], []
    faults = defaultdict(deque)

    async def infer(runtime, request):
        payload = await request.json()
        observation = runtime.simulator.parse_request(payload)
        await handler._maybe_reset_episode(runtime, observation, tmp_path)
        plan = SimulatorActionPlan(
            wants_stop=False, action_chunk=np.tile([0.25, 0, 0, 0], (16, 1)).astype(np.float32),
            trajectory_representation="step_delta", execute_horizon=1, action_transport="chunk",
        )
        return handler._finalize_action_response(runtime, payload, plan, actions=[], record_label="fixed_input")

    handler._act_impl = infer
    app = create_policy_app(
        status=handler.session_registry.metrics, act=handler.act, episode_end=handler.episode_end,
        close=handler.session_registry.close,
    )
    monkeypatch.delenv("ENACTIVE_SCHEDULER_ADDRESS", raising=False)
    with TestClient(app) as http:
        def post(url, *, data, headers, timeout):
            route = url.rsplit("/", 1)[-1]
            assert url == f"http://testserver/{route}" and route in {"act", "episode_end"}
            payload = json_numpy.loads(data)
            fields = payload.get("observation", payload)
            attempted.append((route, fields))
            fault = faults[route].popleft() if faults[route] else None
            if isinstance(fault, requests.RequestException):
                raise fault
            wire = http.post(url, content=data, headers=headers)
            events.append((route, fields.get("scene_id") if route == "act" else fields["termination_kind"]))
            delivered.append((route, fields, wire))
            if fault == "lost_response":
                assert wire.status_code == 200 and not wire.json().get("error")
                raise requests.ReadTimeout("fixture lost committed response")
            response = requests.Response()
            response.status_code, response._content, response.url = wire.status_code, wire.content, str(wire.url)
            return response

        monkeypatch.setattr(requests, "post", post)
        client = EnactiveServerClient("http://testserver/act", timeout=1)
        yield SimpleNamespace(http=http, client=client, events=events, attempted=attempted,
                              delivered=delivered, faults=faults)


def _backend(replay, monkeypatch, *, execution_fails=False, second_episode_id="0"):
    native = _HabitatEnvironment(replay.events, execution_fails=execution_fails, second_episode_id=second_episode_id)
    config_path = Path(__file__).resolve().parents[2] / "AGENTS.md"
    backend = HabitatSimulatorClient(config_path=str(config_path), habitat_root="", num_episodes=2)
    backend.init_look_down_steps = 0
    monkeypatch.setattr(backend, "_import_habitat", lambda: (
        SimpleNamespace(Env=lambda **kwargs: native), lambda path: object(),
    ))
    monkeypatch.setattr(backend, "_configure_habitat_config", lambda *args: None)
    return backend, native


def _run_batch(backend, client, out_dir):
    summary = run_episodes(backend, client, out_dir, max_act_calls=1)
    details = [json.loads((out_dir / row["folder"] / "client_result.json").read_text()) for row in summary["episodes"]]
    return summary, details


@pytest.mark.parametrize(("fault", "reason", "second_episode_id"), [
    ("lost_response", "server_error", "0"), ("execution", "execution_error", "0"),
    ("connect", "server_error", "0"), ("connect", "server_error", "1"),
])
def test_finite_batch_starts_fresh_episode(batch_replay, monkeypatch, tmp_path, fault, reason, second_episode_id):
    replay = batch_replay
    backend, native = _backend(replay, monkeypatch, execution_fails=fault == "execution",
                               second_episode_id=second_episode_id)
    if fault == "lost_response":
        replay.faults["act"].append("lost_response")
    if fault == "connect":
        replay.faults["act"].append(requests.ConnectTimeout("fixture connection timed out before sending /act"))

    summary, details = _run_batch(backend, replay.client, tmp_path / "client")

    assert [row["end_reason"] for row in details] == [reason, "backend_done"]
    assert summary["num_scored_episodes"] == summary["num_successes"] == 1
    assert native.executed == [("scene-b", 1)]
    assert details[1]["server_episode_end"]["status"] == "success"
    acts = [fields for route, fields in replay.attempted if route == "act"]
    assert [fields["episode_id"] for fields in acts] == ["0", second_episode_id]
    assert all(fields["request_sequence"] == 0 and fields["reset"] for fields in acts)
    assert len({fields["assignment_id"] for fields in acts}) == 2
    if fault == "connect":
        assert details[0]["server_episode_end_skipped"] == "policy_not_started"
        assert "server_episode_end" not in details[0] and "server_episode_end_error" not in details[0]
        assert replay.events == [
            ("reset", "scene-a"), ("reset", "scene-b"), ("act", "scene-b"), ("episode_end", "backend_done"),
        ]
    else:
        receipt = details[0]["server_episode_end"]
        assert receipt["status"] == "success" and receipt["event_id"] == episode_end_event_id(acts[0])
        assert replay.events == [
            ("reset", "scene-a"), ("act", "scene-a"), ("episode_end", reason),
            ("reset", "scene-b"), ("act", "scene-b"), ("episode_end", "backend_done"),
        ]
    state = replay.http.get("/").json()
    assert state["active_sessions"] == state["closing_sessions"] == 0


@pytest.mark.parametrize("end_failure", ["unknown_identity", "unreachable"])
def test_finite_batch_stops_before_next_reset_if_release_unconfirmed(
    batch_replay, monkeypatch, tmp_path, end_failure,
):
    replay = batch_replay
    backend, native = _backend(replay, monkeypatch)
    if end_failure == "unknown_identity":
        replay.faults["act"].append(requests.ReadTimeout("fixture delivery is uncertain"))
    else:
        replay.faults["act"].append("lost_response")
        replay.faults["episode_end"].extend(requests.ReadTimeout("fixture End unreachable") for _ in range(6))

    _, details = _run_batch(backend, replay.client, tmp_path / "client")

    assert native.resets == ["scene-a"] and not native.executed
    failed, = details
    assert failed["end_reason"] == "server_error" and failed["server_episode_end_error"]
    assert "server_episode_end" not in failed and "server_episode_end_skipped" not in failed
    ends = [fields for route, fields in replay.attempted if route == "episode_end"]
    assert len({fields["event_id"] for fields in ends}) == 1
    state = replay.http.get("/").json()
    if end_failure == "unknown_identity":
        assert [wire.status_code for _, _, wire in replay.delivered] == [409, 409]
        assert all(wire.json() == {"detail": "unknown episode identity"} for _, _, wire in replay.delivered)
        assert state["active_sessions"] == 0
    else:
        assert [route for route, _, _ in replay.delivered] == ["act"]
        assert not replay.faults["episode_end"] and state["active_sessions"] == 1


def test_connect_timeout_keeps_earlier_unconfirmed_act(batch_replay):
    replay = batch_replay
    observation = {
        "episode_id": "episode", "step_id": 0, "instruction": "Move",
        "state_xyzyaw": [0.0] * 4, "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
    }
    replay.faults["act"].extend([
        "lost_response", requests.ConnectTimeout("fixture retry timed out before connecting"),
    ])

    with pytest.raises(requests.ReadTimeout):
        replay.client.act(observation)
    with pytest.raises(requests.ConnectTimeout):
        replay.client.act(observation)
    receipt = replay.client.end_episode(termination_kind="server_error")

    (_, attempted, _), (_, ended, _) = replay.delivered
    assert receipt["event_id"] == ended["event_id"] == episode_end_event_id(attempted)
    assert replay.http.get("/").json()["active_sessions"] == 0
