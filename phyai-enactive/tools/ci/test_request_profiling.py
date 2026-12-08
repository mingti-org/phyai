"""Timing contracts at the canonical policy transport and service boundary."""

import asyncio
import json
from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
import pytest
import requests

from enactive.core.common.profiling import PROFILE_HEADER, PROFILE_ID_HEADER, span
from enactive.runtime.client.deploy import run_one_episode
from enactive.runtime.client.policy import EnactiveServerClient
from enactive.runtime.inference.service import create_policy_app
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClientCapabilities


def _policy_client(monkeypatch, app):
    http = TestClient(app)
    sent = []

    def post(url, *, data, headers, timeout):
        wire = http.post(url, content=data, headers=headers)
        sent.append((data, headers, wire))
        response = requests.Response()
        response.status_code = wire.status_code
        response.headers.update(wire.headers)
        response._content = wire.content
        response.url = url
        return response

    monkeypatch.setattr(requests, "post", post)
    return EnactiveServerClient("http://testserver/act"), sent


@pytest.mark.parametrize("client_enabled, server_enabled", [(False, False), (True, False), (False, True), (True, True)])
def test_timing_is_opt_in_on_each_side(monkeypatch, client_enabled, server_enabled):
    async def act(request):
        await request.body()
        return {"stop": True}

    monkeypatch.setenv("ENACTIVE_PROFILE", str(int(server_enabled)))
    app = create_policy_app(status=dict, act=act)
    monkeypatch.setenv("ENACTIVE_PROFILE", str(int(client_enabled)))
    client, sent = _policy_client(monkeypatch, app)
    result = client.act({"request_scope": "stateless", "request_id": "original"})
    [(body, headers, wire)] = sent
    assert (PROFILE_ID_HEADER in headers) is client_enabled
    assert (PROFILE_HEADER in wire.headers) is server_enabled
    assert ("_profile" in result) is client_enabled
    assert result["stop"] is True
    if client_enabled:
        [attempt] = result["_profile"]["http_attempts"]
        assert attempt["logical_request_id"] == "original"
        assert attempt["request_bytes"] == len(body.encode("utf-8"))
        assert attempt["response_bytes"] == len(wire.content)
        assert ("server" in attempt) is server_enabled
        if server_enabled:
            server = attempt["server"]
            assert server["request_bytes_received"] == attempt["request_bytes"]
            assert attempt["non_server_residual_ms"] == attempt["http_wall_ms"] - server["server_to_headers_ms"]
            assert attempt["server_processing_ms"] == server["server_to_headers_ms"] - server["server_body_receive_ms"]


@pytest.mark.parametrize("final_error", [False, True])
def test_ack_retries_keep_body_and_logical_identity(monkeypatch, caplog, final_error):
    monkeypatch.setenv("ENACTIVE_PROFILE", "1")
    ack_attempts = 0

    async def act(request):
        nonlocal ack_attempts
        observation = (await request.json())["observation"]
        if "control_event" not in observation:
            return {"stop": False, "replan_required": True,
                    "control_event": {"type": "high_policy_replan", "token": "planner-token"}}
        ack_attempts += 1
        with span("test.ack"):
            if ack_attempts == 1 or final_error:
                raise HTTPException(status_code=503, detail="private error detail")
        return {"stop": True}

    client, sent = _policy_client(monkeypatch, create_policy_app(status=dict, act=act))
    observation = {"assignment_id": "assignment", "env_id": "env", "episode_id": "episode", "step_id": 0}
    with caplog.at_level("INFO", logger="enactive.runtime.inference.service"):
        if final_error:
            with pytest.raises(requests.HTTPError) as failure:
                client.act(observation)
            attempts = failure.value._enactive_profile
        else:
            attempts = client.act(observation)["_profile"]["http_attempts"]

    assert len(attempts) == len(sent) == (4 if final_error else 3)
    assert len({attempt["request_id"] for attempt in attempts}) == len(attempts)
    assert len({attempt["client_session_id"] for attempt in attempts}) == 1
    for attempt, (_, headers, _) in zip(attempts, sent, strict=True):
        assert attempt["request_id"] == headers[PROFILE_ID_HEADER] == attempt["server"]["request_id"]
        assert attempt["assignment_id"] == "assignment"
    original, failed_ack, *retries = attempts
    assert [attempt["request_sequence"] for attempt in attempts] == [0] + [1] * (len(attempts) - 1)
    assert failed_ack["logical_request_id"] == f'{original["logical_request_id"]}:replan-1'
    assert all(attempt["logical_request_id"] == failed_ack["logical_request_id"] for attempt in retries)
    assert all(attempt["serialize_ms"] == 0 for attempt in retries)
    assert all(body == sent[1][0] for body, _, _ in sent[2:])
    assert failed_ack["status_code"] == 503
    assert "error_type" in failed_ack
    assert failed_ack["request_id"] in caplog.text
    assert "private error detail" not in caplog.text
    if not final_error:
        assert [event["name"] for event in retries[-1]["server_events"]] == ["test.ack"]


def test_concurrent_requests_collect_only_their_own_worker_spans(monkeypatch):
    monkeypatch.setenv("ENACTIVE_PROFILE", "1")

    def timed_work(name):
        with span(name):
            pass

    async def exercise():
        entered = 0
        ready = asyncio.Event()
        cached = {"stop": True}

        async def act(request):
            nonlocal entered
            name = (await request.json())["name"]
            entered += 1
            if entered == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=2)
            await asyncio.to_thread(timed_work, name)
            return cached

        app = create_policy_app(status=dict, act=act)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            responses = await asyncio.gather(
                http.post("/act", json={"name": "worker.first"}, headers={PROFILE_ID_HEADER: "a" * 32}),
                http.post("/act", json={"name": "worker.second"}, headers={PROFILE_ID_HEADER: "b" * 32}),
            )
            assert PROFILE_HEADER not in (await http.get("/health")).headers
        for response, expected_id, expected_span in zip(
            responses, ["a" * 32, "b" * 32], ["worker.first", "worker.second"], strict=True,
        ):
            assert json.loads(response.headers[PROFILE_HEADER])["request_id"] == expected_id
            profile = response.json()["_profile"]
            assert profile["request_id"] == expected_id
            assert [event["name"] for event in profile["server_events"]] == [expected_span]
        assert cached == {"stop": True}

    asyncio.run(exercise())


@pytest.mark.parametrize("fail", [False, True])
def test_episode_persists_successful_and_failed_attempts(monkeypatch, tmp_path, fail):
    monkeypatch.setenv("ENACTIVE_PROFILE", "1")

    async def act(request):
        await request.body()
        if fail:
            raise HTTPException(status_code=422, detail="test rejection")
        return {"stop": False, "actions": [1]}

    client, _ = _policy_client(monkeypatch, create_policy_app(status=dict, act=act))
    applied = []
    backend = SimpleNamespace(
        name="test",
        capabilities=SimulatorClientCapabilities(),
        get_observation=lambda: {"episode_id": "episode", "step_id": 0},
        prepare_observation_for_act=dict,
        pose_xyyaw=lambda: (0.0, 0.0, 0.0),
        apply_actions=lambda result: applied.extend(result["actions"]),
        is_done=lambda: False,
        termination_info=dict,
        handle_policy_error=lambda: None,
    )
    episode = run_one_episode(
        backend, client, tmp_path, spec=EpisodeSpec("episode", "test", "scene"), episode_index=0,
        max_act_calls=1, defer_episode_end=True,
    )
    saved = json.loads((tmp_path / episode["folder"] / "client_result.json").read_text())
    [step] = saved["steps"]
    [attempt] = step["profile"]["http_attempts"]
    assert attempt["request_id"] == attempt["server"]["request_id"]
    assert attempt["status_code"] == (422 if fail else 200)
    assert applied == ([] if fail else [1])
