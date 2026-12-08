"""Exercise scheduler cleanup against the actual canonical session lifecycle."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import json_numpy
import pytest
import requests

from enactive.core.common.policy_protocol import validate_episode_end
from enactive.runtime.client.policy import EnactiveServerClient, PolicyServerProtocolError
from enactive.runtime.client.policy import episode_end_event_id
from enactive.evaluation.online.dynamic_pool import PoolSupervisor, ProcessSpec
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler
from enactive.core.common.episode_scheduler_protocol import SCHEMA, atomic_json
from enactive.runtime.inference.navigation.session_runtime import (
    PolicySessionRuntime, SessionRuntimeError, SessionRuntimeRegistry,
)
from tools.ci.habitat_test_support import HABITAT_HTTP_CLIENT, habitat_client_method


ROOT = Path(__file__).resolve().parents[2]


def native_end_payload(backend, identity, monkeypatch, overrides=None):
    captured = []
    def post(_url, *, data, **_kwargs):
        captured.append(json.loads(data))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "success", "event_id": captured[-1]["event_id"], **(overrides or {})})
    monkeypatch.setattr(requests, "post", post)
    if backend == "habitat":
        # Execute the real HTTP method without importing Habitat's renderer.
        tree = ast.parse(HABITAT_HTTP_CLIENT.read_text(encoding="utf-8"))
        method = habitat_client_method(tree, "end_episode")
        scope = {"hashlib": hashlib, "requests": requests, "json_numpy": json_numpy,
                 "_MAX_EPISODE_END_POST_ATTEMPTS": 3, "validate_episode_end": validate_episode_end}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(HABITAT_HTTP_CLIENT), "exec"), scope)
        client = SimpleNamespace(_active_identity=identity, url="http://127.0.0.1/act", timeout=1)
        scope["end_episode"](client, {"termination_kind": "environment_done"})
    else:
        client = EnactiveServerClient("http://127.0.0.1/act", timeout=1)
        client._active_identity = identity
        client._active_observation = dict(zip(("assignment_id", "env_id", "episode_id"), identity))
        client._client_session_id = "fixture"
        client.end_episode(termination_kind="environment_done")
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("backend", ["habitat", "evtbench", "insight", "hm3d"])
@pytest.mark.parametrize("case", ["completed", "published", "end_ack_lost", "active", "history_then_active"])
def test_cleanup_preserves_sibling_and_native_end_id(tmp_path, monkeypatch, backend, case):
    if backend == "habitat" and not HABITAT_HTTP_CLIENT.is_file():
        pytest.skip("Habitat checkout is not available")
    async def exercise():
        registry = SessionRuntimeRegistry(PolicySessionRuntime, session_capacity=3, failure_factory=lambda *_: {})
        tasks = [{"key": key, "payload": {}, "seed": 1} for key in ("current", "next", "sibling")]
        scheduler = EpisodeScheduler(tmp_path, tasks, {}, lambda *_: None)
        for worker in ("0", "1"):
            scheduler.state["processes"]["worker:" + worker] = {"generation": 1, "closed": False}
        def event(operation, lease=None, *, worker="0", **kwargs):
            return scheduler.dispatch({"operation": operation, "token": scheduler.token, "worker": worker,
                "generation": 1, **({"key": lease["key"], "lease_id": lease["lease_id"]} if lease else {}), **kwargs})
        async def claim(worker="0"):
            lease = event("claim", worker=worker)["task"]
            event("start", lease, worker=worker)
            identity = ("assignment", "env", lease["key"])
            mapping = dict(zip(("assignment_id", "env_id", "episode_id"), identity))
            event("session", lease, worker=worker, identity=mapping)
            await registry.handle(identity=identity, request_id=lease["key"], request_sequence=0, reset=True,
                                  payload_hash="0" * 64, payload={}, mutate=lambda *_: {"ok": True})
            return lease, identity
        def publish(lease):
            path = Path(lease["result_path"])
            atomic_json(path, {})
            atomic_json(path.parent / "completion.json", {"schema": SCHEMA, "lease_id": lease["lease_id"],
                        "key": lease["key"], "result_path": str(path)})
        lease, identity = await claim()
        native = native_end_payload(backend, identity, monkeypatch)
        if case not in {"active", "history_then_active"}:
            await registry.end(identity=identity, event_id=native["event_id"], payload=native)
        if case in {"completed", "published", "history_then_active"}:
            if case == "history_then_active":
                await registry.end(identity=identity, event_id=native["event_id"], payload=native)
            publish(lease)
            if case != "published":
                event("complete", lease)
        if case == "history_then_active":
            lease, identity = await claim()
            native = native_end_payload(backend, identity, monkeypatch)
        sibling, _ = await claim("1")
        callback = partial(episode_end_event_id, prefix="habitat-episode-end" if backend == "habitat" else "deploy-episode-end")
        specs = [ProcessSpec("server:0", "server", 0, [], ROOT, {}, port=12345),
                 ProcessSpec("worker:0", "worker", 0, [], ROOT, {}, server_key="server:0", session_end_event_id=callback),
                 ProcessSpec("worker:1", "worker", 0, [], ROOT, {}, server_key="server:0", session_end_event_id=callback)]
        manager = PoolSupervisor(scheduler, specs)
        manager.ready.add("server:0")
        server, sibling_process = object(), object()
        manager.processes.update({"server:0": server, "worker:1": sibling_process})
        requests_seen = []
        loop = asyncio.get_running_loop()
        def post_end(request, **_kwargs):
            payload = json.loads(request.data)
            requests_seen.append(payload)
            assert payload["event_id"] == native["event_id"]
            # _close runs in a thread while the actual session registry stays on
            # its owning event loop, as it would in the HTTP policy server.
            try:
                result = asyncio.run_coroutine_threadsafe(
                    registry.end(identity=identity, event_id=payload["event_id"], payload=payload), loop,
                ).result(timeout=3)
            except SessionRuntimeError as exc:
                raise HTTPError(request.full_url, 409, str(exc), {}, None) from exc
            return _Response(result)
        monkeypatch.setattr("urllib.request.urlopen", post_end)
        def unexpected_restart(*_args):
            pytest.fail("healthy shared policy server must not restart during session cleanup")
        monkeypatch.setattr(manager, "_server_failure", unexpected_restart)
        try:
            await asyncio.to_thread(manager._close, "worker:0", reason="worker exited")
            assert len(requests_seen) == (1 if case in {"end_ack_lost", "active", "history_then_active"} else 0)
            assert manager.processes == {"server:0": server, "worker:1": sibling_process}
            assert scheduler.state["episodes"][sibling["key"]]["status"] == "running"
            assert scheduler.state["episodes"][sibling["key"]]["attempts"] == 1
            assert (await registry.metrics())["active_sessions"] == 1
        finally:
            manager.server.close()
            scheduler.close()
            await registry.close()
    asyncio.run(exercise())


class _Response:
    def __init__(self, result):
        self.result = result
    def __enter__(self):
        return self
    def __exit__(self, *_args):
        pass
    def read(self):
        return json.dumps(self.result).encode()


@pytest.mark.parametrize("ack", ["success", "negative", "ignored", "wrong_event", "malformed"])
def test_retry_is_hidden_until_policy_release_or_server_exit(tmp_path, monkeypatch, ack):
    now = [1.0]
    scheduler = EpisodeScheduler(tmp_path, [{"key": k} for k in ("failed", "fresh")], {}, lambda *_: None,
                                 clock=lambda: now[0])
    for key in ("worker:0", "worker:1", "server:0"):
        scheduler.state["processes"][key] = {"generation": 1, "closed": False}
    def event(operation, task=None, worker="0"):
        return scheduler.dispatch({"token": scheduler.token, "worker": worker, "generation": 1,
            "operation": operation, **({"key": task["key"], "lease_id": task["lease_id"]} if task else {})})
    lease = event("claim")["task"]
    event("start", lease)
    row = scheduler.state["episodes"]["failed"]
    row["session"] = {"assignment_id": "a", "env_id": "e", "episode_id": "failed"}
    specs = [ProcessSpec("server:0", "server", 0, [], ROOT, {}, port=12345),
             ProcessSpec("worker:0", "worker", 0, [], ROOT, {}, server_key="server:0",
                         session_end_event_id=lambda _: "native-end")]
    manager = PoolSupervisor(scheduler, specs)
    manager.ready.add("server:0")
    manager.processes["server:0"] = SimpleNamespace(poll=lambda: 0, returncode=0)
    def slow_release(_request, **_kwargs):
        now[0] += 6
        # Even after the old retry delay, the failed task stays leased until ACK.
        assert row["status"] == "running"
        fresh = event("claim", worker="1")["task"]
        assert fresh["key"] == "fresh"
        if ack == "malformed":
            return SimpleResponse(b"not json")
        result = {"status": "success", "event_id": "native-end"}
        if ack == "negative":
            result = {"ok": False, "event_id": "native-end", "error": "close failed"}
        elif ack == "ignored":
            result["status"] = "ignored"
        elif ack == "wrong_event":
            result["event_id"] = "foreign"
        return _Response(result)
    monkeypatch.setattr("urllib.request.urlopen", slow_release)
    try:
        manager._close("worker:0")
        assert row["status"] == "retry_wait" and row["retry_at"] == now[0] + 5
        assert ("server:0" in manager.processes) == (ack == "success")
        assert scheduler.state["episodes"]["fresh"]["status"] == "leased"
    finally:
        manager.server.close()
        scheduler.close()


class SimpleResponse(_Response):
    def read(self):
        return self.result


@pytest.mark.parametrize("backend", ["habitat", "evtbench", "hm3d"])
@pytest.mark.parametrize("overrides", [{"ok": False}, {"status": "ignored"}, {"event_id": "foreign"}])
def test_native_clients_reject_negative_or_foreign_ack(monkeypatch, backend, overrides):
    if backend == "habitat" and not HABITAT_HTTP_CLIENT.is_file():
        pytest.skip("Habitat checkout is not available")
    with pytest.raises(ValueError, match="not acknowledged"):
        native_end_payload(backend, ("assignment", "env", "episode"), monkeypatch, overrides)
def test_first_act_timeout_can_release_the_explicit_identity(monkeypatch):
    observation = dict(assignment_id="lease", env_id="worker:1", episode_id="episode", step_id=0,
                       client_trajectory_xyyaw_m=[[0, 0, 0]])
    posted = []

    def post(url, **kwargs):
        if url.endswith("/act"):
            raise requests.Timeout("reply lost after the server acquired the session")
        payload = json_numpy.loads(kwargs["data"])
        posted.append(payload)
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"ok": True, "event_id": payload["event_id"]})

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", post)
    client = EnactiveServerClient("http://policy/act")
    with pytest.raises(requests.Timeout):
        client.act(observation)
    assert client._active_identity is None
    assert client.end_episode(termination_kind="error", observation=observation)["ok"]
    assert posted[0]["event_id"] == episode_end_event_id(observation)
    assert posted[0]["client_trajectory_xyyaw_m"] == [[0, 0, 0]]


def test_explicit_episode_end_never_closes_a_conflicting_active_identity(monkeypatch):
    client = EnactiveServerClient("http://policy/act")
    client._active_identity = ("own", "env", "episode")
    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", lambda *_a, **_k: pytest.fail("no HTTP expected"))
    with pytest.raises(PolicyServerProtocolError, match="conflicts"):
        client.end_episode(termination_kind="error", observation={
            "assignment_id": "another", "env_id": "env", "episode_id": "episode",
        })
    assert client._active_identity == ("own", "env", "episode")
