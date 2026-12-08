"""Canonical request scopes share inference while preserving lifecycle boundaries."""

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch

from enactive.runtime.inference.manipulation.handler import ManipulationPolicyHandler, ManipulationSessionConflict
from enactive.runtime.inference.common.precision import InferencePrecision
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
from enactive.runtime.simulator.canonical import CanonicalAdapter


JOINT_CAPABILITIES = {"action_transports": ["chunk"], "execution_semantics": ["joint_action_v1"]}


class Model:
    def __init__(self):
        self.calls = 0
        self.capabilities = EnactiveStreamCapabilities()

    def get_stream_capabilities(self):
        return self.capabilities

    def build_policy_inputs(self, **kwargs):
        return kwargs

    def infer_policy(self, inputs):
        self.calls += 1
        return torch.rand(2, 3)

    def decode_policy_actions(self, output, **kwargs):
        return output.numpy()


@pytest.fixture
def handler(tmp_path):
    value = ManipulationPolicyHandler.__new__(ManipulationPolicyHandler)
    value.simulator = CanonicalAdapter(debug_dir_fallback=tmp_path)
    value.model = Model()
    value.high_policy = None
    value.model_runtime_metadata = {"visual_memory": {"type": "none"}}
    value.metadata = {"action_chunking_modes": ["auto", "sync", "rtc"], "rtc_strategies": ["training-free"]}
    value.runtime = SimpleNamespace(precision=InferencePrecision(compute_precision="fp32"))
    value.device = torch.device("cpu")
    value._expected_action_shape = (2, 3)
    value._visual_memory_history_config = None
    value._visual_history = []
    value._visual_history_clock = None
    value._request_lock = threading.RLock()
    value._lifecycle_lock = threading.Lock()
    value._close_lock = threading.Lock()
    value._closed = False
    value._request_generation = 0
    value._active_cancel_event = None
    value._response_cache = OrderedDict()
    value._active_client_session_id = ""
    value._active_episode_id = ""
    value._active_identity = None
    value._episode_end_pending = False
    value._next_request_sequence = 0
    value._ended_sessions = {}
    value._seed = 20261020
    return value


@pytest.fixture
def policy_client(handler, monkeypatch):
    from fastapi.testclient import TestClient
    import json_numpy
    import requests
    from enactive.runtime.client.policy import EnactiveServerClient
    from enactive.runtime.inference.manipulation.handler import create_manipulation_policy_app

    handler._seed = 0
    posted = []
    with TestClient(create_manipulation_policy_app(handler)) as http:

        def post(url, *, data, headers, timeout):
            posted.append((url, json_numpy.loads(data)))
            result = http.post(url, content=data, headers=headers)
            response = requests.Response()
            response.status_code, response._content, response.url = result.status_code, result.content, str(result.url)
            return response

        monkeypatch.setattr("enactive.runtime.client.policy.requests.post", post)
        monkeypatch.setattr("enactive.runtime.client.policy.requests.get", lambda url, **kwargs: http.get(url))
        yield EnactiveServerClient("http://testserver/act", action_chunking="sync"), posted


def test_standalone_policy_client_sequences_and_releases_repeated_episode_labels(handler, policy_client):
    client, posted = policy_client
    for episode_id in ("first", "second", "first"):
        for step in range(2):
            observation = {
                "client_capabilities": JOINT_CAPABILITIES,
                "rgb": np.zeros((2, 2, 3), np.uint8),
                "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
                "proprio_state": [0.0, 0.0, 0.0],
                "instruction": "Move",
                "episode_id": episode_id,
                "step_id": step,
            }
            result = client.act(observation)
            assert client.act(observation) == result
    client.end_episode(termination_kind="done", observation=observation)
    assert handler.model.calls == 6
    sent = [body["observation"] for url, body in posted if url.endswith("/act")]
    assert [item["request_sequence"] for item in sent] == [0, 0, 1, 1] * 3
    assert len({item["assignment_id"] for item in sent}) == 3
    assert all(len({item["assignment_id"] for item in sent[index : index + 4]}) == 1 for index in (0, 4, 8))
    assert len(handler._ended_sessions) == 3
    assert handler._active_identity is None


def test_policy_client_preserves_explicit_identity_and_rejects_foreign_release(policy_client):
    from enactive.runtime.client.policy import PolicyServerProtocolError

    client, posted = policy_client
    observation = _episode_request(0)["observation"]
    client.act(observation)
    sent = posted[-1][1]["observation"]
    assert (sent["assignment_id"], sent["env_id"], sent["episode_id"]) == ("run", "env", "episode")
    requests_before = len(posted)
    with pytest.raises(PolicyServerProtocolError, match="client_session_id conflicts"):
        client.act({**observation, "client_session_id": "foreign"})
    assert len(posted) == requests_before
    for foreign in ({"env_id": "foreign"}, {"client_session_id": "foreign"}, {"episode_id": "foreign"}):
        with pytest.raises(PolicyServerProtocolError, match="identity conflicts"):
            client.end_episode(termination_kind="done", observation=foreign)
    client.end_episode(termination_kind="done", observation={"episode_id": "episode", "task_success": True})
    assert posted[-1][1]["client_session_id"] == observation["client_session_id"]
    assert posted[-1][1]["task_success"] is True


@pytest.mark.parametrize("retry", [False, True])
def test_standalone_first_response_loss_can_retry_or_release_actual_session(handler, policy_client, monkeypatch, retry):
    import requests

    client, posted = policy_client
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "rgb": np.zeros((2, 2, 3), np.uint8),
        "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
        "proprio_state": [0.0, 0.0, 0.0],
        "instruction": "Move",
        "episode_id": "episode",
        "step_id": 0,
    }
    assert client.end_episode(termination_kind="not_started", observation=observation) is None
    assert posted == []
    post = requests.post

    def lose_response(url, **kwargs):
        post(url, **kwargs)
        monkeypatch.setattr(requests, "post", post)
        raise requests.Timeout("response lost after server committed the request")

    monkeypatch.setattr(requests, "post", lose_response)
    with pytest.raises(requests.Timeout):
        client.act(observation)
    assert client._active_identity is None
    identity = handler._active_identity
    assert identity is not None and handler.model.calls == 1
    if retry:
        client.act(observation)
        assert handler.model.calls == 1
        assert posted[0][1]["observation"]["request_id"] == posted[1][1]["observation"]["request_id"]
    client.end_episode(termination_kind="interrupted", observation=observation)
    assert handler._active_identity is None
    assert identity in handler._ended_sessions
    client.act(observation)
    assert handler._active_identity != identity and handler.model.calls == 2
    client.end_episode(termination_kind="done")


@pytest.mark.parametrize("failure", ["preclaim_rejection", "connection_refused"])
def test_unstarted_attempt_can_release_without_blocking_next_episode(handler, policy_client, monkeypatch, failure):
    import json_numpy
    import requests

    client, _ = policy_client
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "rgb": np.zeros((2, 2, 3), np.uint8),
        "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
        "proprio_state": [0.0, 0.0, 0.0],
        "instruction": "Move",
        "episode_id": "first",
        "step_id": 0,
    }
    post = requests.post
    failed_observation = {**observation, "rgb": "invalid-image"} if failure == "preclaim_rejection" else observation
    if failure == "connection_refused":

        def refused(*args, **kwargs):
            raise requests.ConnectionError("connection refused before request delivery")

        monkeypatch.setattr(requests, "post", refused)
    with pytest.raises(requests.RequestException):
        client.act(failed_observation)
    attempted = dict(client._active_observation)
    identity = client._observation_identity(attempted)
    assert handler._active_identity is None and handler.model.calls == 0
    monkeypatch.setattr(requests, "post", post)
    client.act({**observation, "episode_id": "second"})
    current = handler._active_identity
    assert identity in handler._ended_sessions and current != identity
    late = requests.post(
        client.url,
        data=json_numpy.dumps({"observation": {**attempted, "rgb": observation["rgb"]}}),
        headers={"Content-Type": "application/json"},
        timeout=1,
    )
    assert late.status_code == 409 and "identity has ended" in late.text
    foreign = requests.post(
        client.url.replace("/act", "/episode_end"),
        data=json_numpy.dumps(
            {
                "assignment_id": "foreign",
                "env_id": "env",
                "episode_id": "third",
                "client_session_id": client._active_observation["client_session_id"],
                "event_id": "foreign-end",
            }
        ),
        headers={"Content-Type": "application/json"},
        timeout=1,
    )
    assert foreign.status_code == 409
    assert handler._active_identity == current and handler.model.calls == 1
    client.end_episode(termination_kind="done")


def test_idle_unstarted_release_preserves_stateless_retry_cache(handler, policy_client):
    client, _ = policy_client
    observation = request()["observation"]
    result = client.act(observation)
    ack = client.end_episode(
        termination_kind="not_started",
        observation={
            "assignment_id": "unstarted",
            "env_id": "env",
            "episode_id": "episode",
        },
    )
    assert ack["status"] == "success" and "task_success" not in ack
    assert client.act(observation) == result and handler.model.calls == 1


@pytest.mark.parametrize("identity", [{"assignment_id": "run"}, {"env_id": "env"}])
def test_policy_client_does_not_complete_partial_explicit_identity(policy_client, identity):
    import requests

    client, posted = policy_client
    observation = request(request_scope="episode", episode_id="episode", **identity)["observation"]
    with pytest.raises(requests.HTTPError, match="requires assignment_id, env_id, and episode_id"):
        client.act(observation)
    sent = posted[-1][1]["observation"]
    assert {key: sent[key] for key in ("assignment_id", "env_id") if key in sent} == identity


def test_shared_policy_client_keeps_stateless_requests_identity_free(policy_client):
    client, posted = policy_client
    client.act(request()["observation"])
    sent = posted[-1][1]["observation"]
    assert not {"assignment_id", "env_id", "episode_id", "request_sequence", "reset"}.intersection(sent)


def test_ready_act_response_does_not_wait_for_disconnect_poll(handler, policy_client, monkeypatch):
    import asyncio

    from fastapi import Request

    async def run_ready(function, *args, **kwargs):
        return function(*args, **kwargs)

    async def unexpected_poll(_request):
        pytest.fail("ready /act response waited for a disconnect poll")

    monkeypatch.setattr(asyncio, "to_thread", run_ready)
    monkeypatch.setattr(Request, "is_disconnected", unexpected_poll)
    client, _ = policy_client

    assert client.act(request()["observation"])["stop"] is False
    assert handler.model.calls == 1


def request(request_id="one", client="client-one", **fields):
    return {
        "observation": {
            "request_scope": "stateless",
            "client_capabilities": JOINT_CAPABILITIES,
            "client_session_id": client,
            "request_id": request_id,
            "rgb": np.zeros((2, 2, 3), np.uint8),
            "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
            "proprio_state": [0.0, 0.0, 0.0],
            "instruction": "same task across trials",
            **fields,
        }
    }


@pytest.mark.parametrize("scope", ["episode", "stateless"])
@pytest.mark.parametrize("changes,fields,error", [
    (None, {}, "client_capabilities"),
    ({"action_transports": ["discrete"]}, {}, "action_transports"),
    ({"execution_semantics": ["canonical_relative_v1"]}, {}, "execution_semantics"),
    ({"execution_semantics": {}}, {}, "execution_semantics"),
    ({"chunk_execute_horizon": 3}, {}, "chunk_execute_horizon"),
    ({}, {"action_chunking": "rtc"}, "temporal_action_chunks"),
    ({"temporal_action_chunks": "false"}, {"action_chunking": "rtc"}, "temporal_action_chunks"),
    ({"temporal_action_chunks": True}, {"action_chunking": "rtc", "rtc_action_prefix": 1}, "rtc_action_prefix"),
    ({"temporal_action_chunks": True}, {"action_chunking": "rtc", "rtc_action_prefix": [[0.0]]}, "action_dim=3"),
    ({"temporal_action_chunks": True}, {"action_chunking": "rtc", "rtc_action_prefix": [[0.0] * 3]}, "RTC horizons"),
])
def test_incompatible_capabilities_return_422_before_policy_or_session(handler, scope, changes, fields, error):
    from fastapi.testclient import TestClient
    import json_numpy
    from enactive.runtime.inference.manipulation.handler import create_manipulation_policy_app

    payload = _episode_request(0) if scope == "episode" else request()
    observation = payload["observation"]
    capabilities = observation.pop("client_capabilities")
    if changes is not None:
        observation["client_capabilities"] = {**capabilities, **changes}
    rejected_payload = {"observation": {**observation, **fields}}
    with TestClient(create_manipulation_policy_app(handler)) as http:
        before = torch.get_rng_state().clone()
        rejected = http.post("/act", content=json_numpy.dumps(rejected_payload))
        assert rejected.status_code == 422 and error in rejected.json()["detail"]
        assert handler._active_identity is None and handler._next_request_sequence == 0
        assert not handler._response_cache and handler.model.calls == 0
        assert torch.equal(before, torch.get_rng_state())
        observation["client_capabilities"] = capabilities
        accepted = http.post("/act", content=json_numpy.dumps(payload))
        assert accepted.status_code == 200 and accepted.json()["execution_semantics"] == "joint_action_v1"
        assert handler.model.calls == 1


def test_admitted_rtc_prefix_reaches_policy_and_returns_full_chunk(handler, monkeypatch):
    from fastapi.testclient import TestClient
    import json_numpy
    from enactive.runtime.inference.manipulation.handler import create_manipulation_policy_app

    handler._expected_action_shape = (4, 3)
    actions = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    seen = []

    def infer(inputs):
        seen.append(inputs)
        return actions

    monkeypatch.setattr(handler.model, "infer_policy", infer)
    monkeypatch.setattr(handler.model, "encode_policy_action_prefix", lambda prefix, **_: prefix, raising=False)
    fields = {"client_capabilities": {**JOINT_CAPABILITIES, "temporal_action_chunks": True, "chunk_execute_horizon": 2},
              "action_chunking": "rtc", "rtc_strategy": "training-free"}
    with TestClient(create_manipulation_policy_app(handler)) as http:
        first = http.post("/act", content=json_numpy.dumps(_episode_request(0, **fields)))
        assert first.status_code == 200
        prefix = first.json()["continuous_action"][2:3]
        response = http.post("/act", content=json_numpy.dumps(_episode_request(1, rtc_action_prefix=prefix, **fields)))
        assert response.status_code == 200
        result = response.json()
        assert (result["action_horizon"], result["chunk_execute_horizon"], result["rtc_prefix_length"]) == (4, 2, 1)
        assert result["continuous_action"] == actions.tolist()
        assert "action_prefix" not in seen[0]
        np.testing.assert_array_equal(seen[1]["action_prefix"], prefix)


def test_stateless_requests_share_action_path_without_episode_or_rng_reset(handler, monkeypatch):
    def forbidden_reset(**kwargs):
        raise AssertionError("stateless inference must not reset policy or random state")

    monkeypatch.setattr(handler, "_reset_locked", forbidden_reset)
    first = handler.infer(request())
    second = handler.infer(request("two"))
    assert handler.model.calls == 2
    assert not np.array_equal(first["continuous_action"], second["continuous_action"])
    assert first["execution_semantics"] == second["execution_semantics"] == "joint_action_v1"
    random_state = torch.get_rng_state().clone()
    assert handler.infer(request()) == first
    torch.testing.assert_close(torch.get_rng_state(), random_state, rtol=0, atol=0)
    assert handler.model.calls == 2
    assert handler._active_identity is None
    assert handler._active_client_session_id == handler._active_episode_id == ""
    assert handler._visual_history == []
    assert handler._ended_sessions == {}


def test_stateless_clients_and_retries_are_isolated(handler):
    first = handler.infer(request(client="one"))
    second = handler.infer(request(client="two"))
    assert handler.model.calls == 2
    assert handler.infer(request(client="one")) == first
    assert handler.infer(request(client="two")) == second
    with pytest.raises(ManipulationSessionConflict, match="different manipulation payload"):
        handler.infer(request(client="one", instruction="changed"))
    assert handler.model.calls == 2


@pytest.mark.parametrize("feature", ["high_policy", "history", "memory"])
def test_stateless_scope_rejects_episode_dependent_policy_features(handler, feature):
    if feature == "high_policy":
        handler.high_policy = object()
    elif feature == "history":
        handler.model_runtime_metadata["visual_memory"]["history"] = {"num_frames": 2}
    else:
        handler.model.capabilities = replace(handler.model.capabilities, supports_stateful_policy=True)
    with pytest.raises(ValueError, match="stateless requests require a policy without"):
        handler.infer(request())
    assert handler.model.calls == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("episode_id", "episode"),
        ("assignment_id", "run"),
        ("env_id", "env"),
        ("request_sequence", 0),
        ("reset", True),
        ("history_samples", []),
        ("control_event", {}),
        ("last_primitive_result", {}),
    ],
)
def test_stateless_scope_rejects_episode_fields(handler, field, value):
    with pytest.raises(ValueError, match="cannot carry episode"):
        handler.infer(request(**{field: value}))
    assert handler.model.calls == 0


def test_stateless_scope_rejects_rtc(handler):
    with pytest.raises(ValueError, match="stateless requests require synchronous"):
        handler.infer(
            request(
                action_chunking="rtc",
                rtc_strategy="training-free",
                client_capabilities={**JOINT_CAPABILITIES, "temporal_action_chunks": True},
            )
        )
    assert handler.model.calls == 0


def test_stateless_requests_cannot_interrupt_claimed_episode(handler):
    handler._active_identity = ("run", "env", "episode")
    with pytest.raises(ManipulationSessionConflict, match="cannot interrupt"):
        handler.infer(request())
    assert handler._active_identity == ("run", "env", "episode")


@pytest.mark.parametrize("scope", [None, "legacy", "unknown", "episode"])
def test_identity_free_requests_require_explicit_stateless_scope(handler, scope):
    payload = request()
    if scope is None:
        del payload["observation"]["request_scope"]
    else:
        payload["observation"]["request_scope"] = scope
    with pytest.raises((ValueError, ManipulationSessionConflict)):
        handler.infer(payload)
    assert handler.model.calls == 0


def test_stateless_request_cannot_end_an_episode(handler):
    handler.infer(request())
    with pytest.raises(ManipulationSessionConflict, match="assignment_id"):
        handler.release_session(client_session_id="client-one")
    assert handler._ended_sessions == {}


def test_openpi_uses_shared_http_scope_without_fabricated_episodes(handler, monkeypatch):
    from fastapi.testclient import TestClient
    from enactive.runtime.client.openpi import HttpPolicyClient
    from enactive.runtime.inference.manipulation.handler import create_manipulation_policy_app
    import json_numpy

    def forbidden_reset(**kwargs):
        raise AssertionError("OpenPI stateless requests must not reset the server")

    monkeypatch.setattr(handler, "_reset_locked", forbidden_reset)
    http = TestClient(create_manipulation_policy_app(handler))
    posted = []

    def post(url, *, data, headers, timeout):
        posted.append(json_numpy.loads(data)["observation"])
        return http.post("/act", content=data, headers=headers)

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", post)
    official = {
        "observation/image": np.zeros((2, 2, 3), np.uint8),
        "observation/wrist_image": np.zeros((2, 2, 3), np.uint8),
        "observation/state": np.zeros(8),
        "prompt": "same task",
    }
    one, two = HttpPolicyClient("http://policy/act"), HttpPolicyClient("http://policy/act")
    results = [one.infer(official), one.infer(official), two.infer(official)]
    assert handler.model.calls == 3
    assert all(result["actions"].shape == (2, 3) for result in results)
    assert len({item["request_id"] for item in posted}) == 3
    assert posted[0]["client_session_id"] == posted[1]["client_session_id"]
    assert posted[0]["client_session_id"] != posted[2]["client_session_id"]
    assert all(item["request_scope"] == "stateless" for item in posted)
    assert all(not {"episode_id", "request_sequence", "reset"}.intersection(item) for item in posted)
    assert handler._active_identity is None
    assert handler._ended_sessions == {}


def test_cancelled_stateless_request_does_not_reseed_or_publish_cache(handler, monkeypatch):
    from enactive.runtime.inference.manipulation.handler import ManipulationRequestCancelled

    cancel = threading.Event()
    infer = handler.model.infer_policy

    def cancel_during_inference(inputs):
        output = infer(inputs)
        cancel.set()
        return output

    def forbidden_reset(**kwargs):
        raise AssertionError("stateless cancellation must not reset random state")

    monkeypatch.setattr(handler, "_reset_locked", forbidden_reset)
    monkeypatch.setattr(handler.model, "infer_policy", cancel_during_inference)
    with pytest.raises(ManipulationRequestCancelled):
        handler.infer(request(), cancel_event=cancel)
    assert handler._response_cache == {}
    assert handler._active_cancel_event is None
    monkeypatch.setattr(handler.model, "infer_policy", infer)
    assert handler.infer(request("after"))["stop"] is False


def test_cancelling_one_stateless_client_does_not_cancel_another_queued_client(handler):
    from enactive.runtime.inference.manipulation.handler import ManipulationRequestCancelled

    started = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    cancel = threading.Event()
    infer = handler.model.infer_policy
    results, failures = {}, {}
    request_lock = handler._request_lock

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == "scope-second":
                second_entered.set()
            return request_lock.__enter__()

        def __exit__(self, *args):
            return request_lock.__exit__(*args)

    handler._request_lock = ObservedLock()

    def blocking_infer(inputs):
        if inputs["instruction"] == "first":
            started.set()
            assert release.wait(2)
        return infer(inputs)

    handler.model.infer_policy = blocking_infer

    def run(name, event):
        try:
            results[name] = handler.infer(request(client=name, instruction=name), cancel_event=event)
        except Exception as exc:
            failures[name] = exc

    first = threading.Thread(target=run, args=("first", cancel))
    second = threading.Thread(target=run, args=("second", threading.Event()), name="scope-second")
    first.start()
    assert started.wait(2)
    second.start()
    assert second_entered.wait(2)
    handler.cancel_request(cancel)
    release.set()
    first.join(2)
    second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert isinstance(failures.get("first"), ManipulationRequestCancelled)
    assert "second" not in failures
    assert results["second"]["stop"] is False


def _stateful_handler(handler, *, sampling_mode="timestamp"):
    from enactive.core.config.visual_memory import normalize_visual_memory_config

    handler._seed = 0
    handler.policy_state = None
    memory = normalize_visual_memory_config(
        {
            "type": "video_vit",
            "history": {
                "num_frames": 2,
                "interval_seconds": 1.0,
                "sampling": {"mode": sampling_mode},
            },
        }
    )
    handler._visual_memory_history_config = memory["history"]
    handler.model_runtime_metadata.update(visual_memory=memory, policy_image_views=["base"])
    handler.model.capabilities = replace(
        handler.model.capabilities,
        supports_stateful_policy=True,
        supports_observation_history=True,
    )
    handler.model.initial_policy_state = lambda batch_size, device: SimpleNamespace(step=0)
    handler.model.received_states = []

    def infer(inputs):
        state = inputs["policy_state"]
        assert not inputs["memory_bypass"]
        handler.model.received_states.append(state)
        handler.model.calls += 1
        return {
            "action_pred": np.full((2, 3), state.step + 1, np.float32),
            "policy_state": SimpleNamespace(step=state.step + 1),
        }

    handler.model.infer_policy = infer
    handler.model.decode_policy_actions = lambda output, **kwargs: output["action_pred"]
    return handler


def _episode_request(sequence, *, request_id=None, **fields):
    return request(
        request_id or f"step-{sequence}",
        request_scope="episode",
        assignment_id="run",
        env_id="env",
        episode_id="episode",
        request_sequence=sequence,
        reset=sequence == 0,
        **fields,
    )


@pytest.mark.parametrize("stateless_first", [False, True])
def test_first_episode_reset_reseeds_after_prior_randomness(handler, stateless_first):
    handler.reset()
    expected = torch.rand(2, 3).numpy().tolist()
    handler.reset()
    if stateless_first:
        handler.infer(request())
    else:
        torch.rand(17)
    result = handler.infer(_episode_request(0))
    assert result["continuous_action"] == expected
    assert handler.infer(_episode_request(0)) == result
    assert handler.model.calls == (2 if stateless_first else 1)


def test_episode_continuation_preserves_rng_and_explicit_restart_reseeds(handler):
    handler.reset()
    first = handler.infer(_episode_request(0))
    second = handler.infer(_episode_request(1))
    assert second["continuous_action"] != first["continuous_action"]
    restarted = handler.infer(_episode_request(0, request_id="restart"))
    assert restarted["continuous_action"] == first["continuous_action"]


def test_new_episode_without_reset_rejects_without_consuming_rng(handler):
    handler.reset()
    before = torch.get_rng_state().clone()
    payload = _episode_request(0)
    payload["observation"]["reset"] = False
    with pytest.raises(ManipulationSessionConflict, match="new identity requires reset=true"):
        handler.infer(payload)
    assert torch.equal(before, torch.get_rng_state())
    assert handler._active_identity is None


@pytest.mark.parametrize("sampling_mode", ["timestamp", "random_global"])
def test_stateful_manipulation_commits_once_replays_and_resets(handler, sampling_mode):
    handler = _stateful_handler(handler, sampling_mode=sampling_mode)
    first = handler.infer(_episode_request(0))
    state_one = handler.policy_state
    history_one = handler._visual_history
    assert state_one.step == 1
    assert handler.infer(_episode_request(0)) == first
    assert handler.policy_state is state_one and handler.model.calls == 1
    assert handler._visual_history is history_one
    handler.infer(_episode_request(1))
    assert handler.model.received_states[-1] is state_one and handler.policy_state.step == 2
    handler.infer(_episode_request(0, request_id="reset-episode"))
    assert handler.model.received_states[-1].step == 0 and handler.policy_state.step == 1
    handler.release_session(
        client_session_id="client-one", assignment_id="run", env_id="env", episode_id="episode", event_id="ended"
    )
    assert handler.policy_state is None
    assert handler._visual_history == []


@pytest.mark.parametrize("sampling_mode", ["timestamp", "random_global"])
def test_failed_stateful_manipulation_response_keeps_committed_state(handler, monkeypatch, sampling_mode):
    handler = _stateful_handler(handler, sampling_mode=sampling_mode)
    handler.infer(_episode_request(0))
    previous = handler.policy_state
    previous_history = handler._visual_history
    decode = handler.model.decode_policy_actions

    def invalid_actions(output, **kwargs):
        return np.zeros((1, 3), np.float32)

    monkeypatch.setattr(handler.model, "decode_policy_actions", invalid_actions)
    with pytest.raises(ValueError, match="Policy action shape"):
        handler.infer(_episode_request(1))
    assert handler.policy_state is previous and handler._next_request_sequence == 1
    assert handler._visual_history is previous_history
    assert len(handler._response_cache) == 1
    monkeypatch.setattr(handler.model, "decode_policy_actions", decode)
    handler.infer(_episode_request(1))
    assert handler.model.received_states[-1] is previous and handler.policy_state.step == 2


@pytest.mark.parametrize("sampling_mode", ["timestamp", "random_global"])
def test_cancelled_stateful_manipulation_discards_candidate_and_releases_episode(handler, monkeypatch, sampling_mode):
    from enactive.runtime.inference.manipulation.handler import ManipulationRequestCancelled

    handler = _stateful_handler(handler, sampling_mode=sampling_mode)
    handler.infer(_episode_request(0))
    cancel = threading.Event()
    infer = handler.model.infer_policy

    def cancel_after_model(inputs):
        result = infer(inputs)
        cancel.set()
        return result

    monkeypatch.setattr(handler.model, "infer_policy", cancel_after_model)
    with pytest.raises(ManipulationRequestCancelled):
        handler.infer(_episode_request(1), cancel_event=cancel)
    assert handler.policy_state is None and handler._active_identity is None
    assert handler._response_cache == {}
    monkeypatch.setattr(handler.model, "infer_policy", infer)
    handler.infer(_episode_request(0, request_id="restart"))
    assert handler.policy_state.step == 1 and handler.model.received_states[-1].step == 0


@pytest.mark.parametrize("sampling_mode", ["timestamp", "random_global"])
def test_stateful_manipulation_serialization_failure_does_not_commit(handler, monkeypatch, sampling_mode):
    handler = _stateful_handler(handler, sampling_mode=sampling_mode)
    handler.infer(_episode_request(0))
    previous = handler.policy_state
    previous_history = handler._visual_history
    respond = handler.simulator.action_response

    def invalid_json(plan):
        return {**respond(plan), "invalid_debug": float("nan")}

    monkeypatch.setattr(handler.simulator, "action_response", invalid_json)
    with pytest.raises(ValueError, match="not valid JSON"):
        handler.infer(_episode_request(1))
    assert handler.policy_state is previous and handler._next_request_sequence == 1
    assert handler._visual_history is previous_history
    assert len(handler._response_cache) == 1
    monkeypatch.setattr(handler.simulator, "action_response", respond)
    handler.infer(_episode_request(1))
    assert handler.model.received_states[-1] is previous and handler.policy_state.step == 2


@pytest.mark.parametrize(
    "sampling,memory_options,supports_history,valid",
    [
        ({"mode": "latest"}, {}, True, True),
        ({"mode": "frame_ebbinghaus", "k": 0}, {}, True, True),
        ({"mode": "arc_ebbinghaus"}, {}, True, False),
        ({"mode": "latest", "include_current": False}, {}, True, False),
        ({"mode": "latest"}, {"type": "native"}, True, False),
        ({"mode": "latest"}, {"output_mode": "full_tokens"}, True, False),
        ({"mode": "latest"}, {}, False, False),
    ],
)
def test_manipulation_initialization_checks_physical_sampler(
    tmp_path,
    monkeypatch,
    sampling,
    memory_options,
    supports_history,
    valid,
):
    from enactive.core.config.visual_memory import normalize_visual_memory_config
    from enactive.runtime.inference.manipulation import handler as handler_module
    from enactive.runtime.inference.common.precision import InferenceRuntime

    memory = normalize_visual_memory_config({"type": "video_vit", "history": {"num_frames": 3}})
    memory["history"]["sampling"] = sampling
    memory.update(memory_options)

    class LoadedModel(Model, torch.nn.Module):
        def __init__(self):
            torch.nn.Module.__init__(self)
            Model.__init__(self)
            self.config = SimpleNamespace(visual_memory=memory)
            self.capabilities = replace(self.capabilities, supports_observation_history=supports_history)

        def configure_policy_input_runtime(self, **kwargs):
            return {
                "policy_action_horizon": 2,
                "policy_action_dim": 3,
                "policy_image_views": ["base"],
                "visual_memory": memory,
            }

    model = LoadedModel()
    monkeypatch.setattr(handler_module, "validate_loadable_policy_checkpoint", lambda *a: {"model_family": "layerwise"})
    monkeypatch.setattr(handler_module, "resolve_visual_memory_config", lambda *a, **k: memory)
    monkeypatch.setattr(handler_module, "load_enactive_model", lambda *a, **k: model)
    options = {"runtime": InferenceRuntime(InferencePrecision("fp32")), "device": "cpu"}
    if valid:
        initialized = ManipulationPolicyHandler(tmp_path, **options)
        assert initialized._visual_memory_history_config == memory["history"]
    else:
        with pytest.raises(ValueError):
            ManipulationPolicyHandler(tmp_path, **options)
    assert model.calls == 0
