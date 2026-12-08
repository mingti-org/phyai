"""Timeout replay through the canonical navigation service and deployment client."""

from types import SimpleNamespace

from fastapi.testclient import TestClient
import json_numpy
import numpy as np
import pytest
import requests

from enactive.runtime.client.policy import EnactiveServerClient, PolicyServerProtocolError
from enactive.runtime.inference.service import create_policy_app
from enactive.runtime.protocol import SimulatorActionPlan
from tools.ci.test_navigation_handler_ownership import _handler


@pytest.fixture
def navigation_replay(tmp_path, monkeypatch):
    handler = _handler(tmp_path)
    handler.request_recorder = SimpleNamespace(record=lambda *args, **kwargs: None)
    runtimes, planner_calls, finalized, posted = {}, [], [], []
    drops, repeat_handoff = {}, set()
    finalize = handler._episode_end_impl

    async def fixed_action(runtime, request):
        runtimes[runtime.identity[0]] = runtime
        payload = await request.json()
        observation = runtime.simulator.parse_request(payload)
        await handler._maybe_reset_episode(runtime, observation, tmp_path)
        segment = runtime.episode_state.high_policy_segment
        ledger = runtime.episode_state.high_policy_replan
        control = handler._handle_replan_control(runtime, payload, observation, action_transport="chunk")
        if control.early_response is not None:
            return control.early_response
        step = observation.step_id
        if step == 0 and not control.ack_token:
            segment.begin(1, step_id=step)
            segment.mark_outcome(status="completed", reason="low_policy_stop", source="low_policy", step_id=step)
            plan = handler._segment_replan_action_plan(segment, action_transport="chunk")
        else:
            plan = SimulatorActionPlan(
                wants_stop=False,
                action_chunk=np.full((16, 4), step + 1, dtype=np.float32),
                trajectory_representation="step_delta",
                execute_horizon=1,
                action_transport="chunk",
            )
            if control.ack_token:
                planner_calls.append(control.ack_token)
                ledger.begin(control.ack_token)
                segment.begin(segment.active_segment_id + 1, step_id=step)
                if runtime.identity[0] in repeat_handoff:
                    repeat_handoff.remove(runtime.identity[0])
                    segment.mark_outcome(status="completed", reason="low_policy_stop", source="low_policy", step_id=step)
                    plan = handler._segment_replan_action_plan(segment, action_transport="chunk")
                    ledger.prepare(control.ack_token, plan)
                else:
                    ledger.prepare(control.ack_token, plan, segment_commit="motion", step_id=step)
                return handler._retry_prepared_replan_response(runtime, payload, control.ack_token)
        return handler._finalize_action_response(runtime, payload, plan, actions=[], record_label="fixed_input")

    async def finalize_once(runtime, payload, *, event_id):
        finalized.append(event_id)
        return await finalize(runtime, payload, event_id=event_id)

    handler._act_impl = fixed_action
    handler._episode_end_impl = finalize_once
    app = create_policy_app(
        status=handler.session_registry.metrics,
        act=handler.act,
        episode_end=handler.episode_end,
        close=handler.session_registry.close,
    )
    with TestClient(app) as http:
        def post(url, *, data, headers, timeout):
            wire = http.post(url, content=data, headers=headers)
            posted.append((data, wire))
            kind = "end" if url.endswith("/episode_end") else json_numpy.loads(data)["observation"].get(
                "control_event", {}
            ).get("type")
            if drops.get(kind, 0):
                assert wire.status_code == 200 and "error" not in wire.json()
                drops[kind] -= 1
                raise requests.ReadTimeout("response lost after commit")
            response = requests.Response()
            response.status_code, response._content, response.url = wire.status_code, wire.content, str(wire.url)
            return response

        monkeypatch.setattr(requests, "post", post)
        client = EnactiveServerClient("http://testserver/act", timeout=1)
        yield SimpleNamespace(client=client, http=http, runtimes=runtimes, planned=planner_calls,
                              finalized=finalized, posted=posted, drops=drops, repeat_handoff=repeat_handoff)


def _observation(assignment="run", step=0):
    return {
        "assignment_id": assignment, "env_id": "env", "episode_id": "episode", "step_id": step,
        "instruction": "Find the door.", "state_xyzyaw": [0.0] * 4, "rgb": np.zeros((2, 2, 3), np.uint8),
    }


@pytest.mark.parametrize("repeat_handoff", [False, True])
def test_committed_ack_replays_only_until_next_physical_observation(navigation_replay, repeat_handoff):
    replay = navigation_replay
    if repeat_handoff:
        replay.repeat_handoff.add("run")
    replay.drops["high_policy_replan_ack"] = 1
    result = replay.client.act(_observation())
    reset, ack, retry, *remaining = replay.posted
    assert ack[0] == retry[0] and ack[1].content == retry[1].content
    observations = [json_numpy.loads(body)["observation"] for body, _ in (reset, ack, retry)]
    assert [obs["request_sequence"] for obs in observations] == [0, 1, 1]
    assert [obs["step_id"] for obs in observations] == [0, 0, 0]
    rounds = 2 if repeat_handoff else 1
    assert result["replan_rounds"] == len(replay.planned) == rounds
    if repeat_handoff:
        assert ack[1].json()["replan_required"] is True
        assert replay.http.post("/act", content=ack[0]).status_code == 409
        [ack] = remaining

    advanced = replay.client.act(_observation(step=1))
    assert advanced["continuous_action"] != result["continuous_action"]
    runtime = replay.runtimes["run"]
    assert runtime.episode_state.high_policy_replan.cached_response(replay.planned[-1]) is None
    assert replay.http.post("/act", content=ack[0]).status_code == 409
    assert runtime.next_request_sequence == replay.client._next_request_sequence == rounds + 2
    assert len(replay.planned) == rounds

    replay.drops["end"] = 1
    receipt = replay.client.end_episode(termination_kind="done")
    lost_end, retry_end = replay.posted[-2:]
    assert lost_end[0] == retry_end[0] and lost_end[1].json() == retry_end[1].json() == receipt
    assert replay.finalized == [receipt["event_id"]]
    assert runtime.closed
    state = replay.http.get("/").json()
    assert state["active_sessions"] == state["closing_sessions"] == 0
    assert replay.http.post("/act", content=ack[0]).status_code == 409
    replay.client.act(_observation(assignment="replacement"))
    assert replay.runtimes["replacement"].next_request_sequence == 2
    replay.client.end_episode(termination_kind="done")


def test_exhausted_ack_retries_resume_same_logical_request(navigation_replay):
    replay = navigation_replay
    replay.drops["high_policy_replan_ack"] = 3
    observation = _observation()
    with pytest.raises(requests.ReadTimeout):
        replay.client.act(observation)
    _, *acks = replay.posted
    assert len(acks) == 3 and all(ack[0] == acks[0][0] for ack in acks)
    assert len(replay.planned) == 1
    assert replay.runtimes["run"].next_request_sequence == 2 and replay.client._next_request_sequence == 1

    with pytest.raises(PolicyServerProtocolError, match="same observation"):
        replay.client.act({**observation, "rgb": np.ones((2, 2, 3), np.uint8)})
    assert len(replay.posted) == 4
    result = replay.client.act(dict(reversed(list(observation.items()))))
    assert len(replay.posted) == 5 and replay.posted[-1][0] == acks[0][0]
    assert result["replan_rounds"] == 1 and len(replay.planned) == 1
    assert replay.runtimes["run"].next_request_sequence == replay.client._next_request_sequence == 2
    replay.client.end_episode(termination_kind="done")
