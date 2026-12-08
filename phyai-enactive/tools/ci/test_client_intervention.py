"""Intervention epochs across the shared client, policy handler and operator session."""
from concurrent.futures import ThreadPoolExecutor
import time

import json_numpy
import numpy as np
import pytest
import requests

from enactive.runtime.client.policy import EnactiveServerClient
from enactive.runtime.inference.manipulation.handler import ManipulationSessionConflict
from enactive.runtime.simulator.control import ControlArbiter
from tools.ci.test_manipulation_request_scope import handler as handler
from tools.ci.test_manipulation_request_scope import JOINT_CAPABILITIES, _episode_request, _stateful_handler


class FakeBackend:
    def __init__(self):
        self.actions, self.events = [], []
        self.frame = 0

    def begin_intervention_episode(self, episode_id):
        self.gate = ControlArbiter(episode_id)
        return self.gate.snapshot()

    def request_control_source(self, source, *, episode_id, reason):
        assert self.gate.episode_id == episode_id
        epoch = self.gate.begin(source, reason=reason)
        if source != "policy":
            self.gate.confirm(epoch, source)
        self.events.append(source)
        return completed({**self.gate.snapshot(), "stopped": True})

    def control_state(self):
        return completed(self.gate.snapshot())

    def get_observation(self):
        self.frame += 1
        return dict(rgb=np.zeros((8, 8, 3), dtype=np.uint8), episode_id="e",
                    instruction="place cube", frame=self.frame)

    def apply_actions(self, response):
        epoch = response["control_epoch"]
        self.gate.check(epoch)
        if self.gate.phase == "TO_POLICY":
            self.gate.confirm(epoch, "policy")
        self.gate.publish(epoch, "policy", lambda: self.actions.append(response))


def completed(value):
    from concurrent.futures import Future

    f = Future()
    f.set_result(value)
    return f

class FakeClient:
    url = "offline://no-server"

    def __init__(self):
        self.observations = []
        self.contexts = []

    def policy_context(self, **payload):
        self.contexts.append(payload)
        return dict(ok=True, **payload)

    def act(self, obs):
        self.observations.append(obs)
        return dict(
            stop=False,
            control_epoch=obs["control_epoch"],
            continuous_action=[[0.0] * 14] * 50,
            action_horizon=50,
            chunk_execute_horizon=25,
        )

    def reset(self):
        pass

    def end_episode(self, **kwargs):
        pass

    def health_status(self):
        return True, "offline"

    def runtime_status(self):
        return dict(human_intervention_context=True)

@pytest.fixture
def fake_session(tmp_path, monkeypatch):
    from enactive.runtime.client import intervention
    from enactive.runtime.client.dashboard import Dashboard

    def immediate(function):
        from concurrent.futures import Future

        f = Future()
        try:
            f.set_result(function())
        except BaseException as exc:
            f.set_exception(exc)
        return f

    monkeypatch.setattr(intervention, "_background", immediate)
    backend, client = FakeBackend(), FakeClient()
    dashboard = Dashboard(autostart=True, mode="rollout", instruction="place cube", human_intervention=True)
    dashboard.set_rollout_capture_status("recording:episode0")
    session = intervention.InterventionSession(backend, client, dashboard, "e", tmp_path)
    for _ in range(3):
        session.pump()
    yield session, backend, client, dashboard
    session.close()

def test_pending_takeover_prevents_inference_from_old_observation(fake_session):
    session, backend, client, dashboard = fake_session
    result = session.infer(backend.get_observation())
    assert session.execute(result)
    session._accept(backend.gate.snapshot())
    old = backend.get_observation()
    dashboard.request_control("intervention:human")
    calls = len(client.observations)
    assert session.infer(old) is None
    assert len(client.observations) == calls
    assert backend.gate.phase == "HUMAN"

def test_worker_epoch_change_rejects_old_inference_even_without_ui_revision(fake_session):
    session, backend, client, _ = fake_session
    original = client.act

    def act(obs):
        result = original(obs)
        backend.gate.fault("master stale")
        session._accept(backend.gate.snapshot())
        return result

    client.act = act
    assert session.infer(backend.get_observation()) is None
    assert not backend.actions

def test_session_multiple_corrections_and_terminal_priority(fake_session):
    session, backend, client, dashboard = fake_session
    for _ in range(2):
        assert session.wait_policy()
        result = session.infer(backend.get_observation())
        assert session.execute(result)
        session._accept(backend.gate.snapshot())
        dashboard.request_control("intervention:human")
        session.pump()
        assert session.state["phase"] == "HUMAN"
        dashboard.request_control("intervention:policy")
        session.pump()
        session.pump()
    dashboard.request_control("rollout_label:success")
    dashboard.request_control("intervention:human")
    session.pump()
    assert session.finished and not session.terminal_error
    assert session.terminal_control == "rollout_label:success"
    assert backend.events == ["policy", "human", "policy", "human", "policy", "end"]
    resets = [c for c in client.contexts if c["operation"] == "reset_for_resume"]
    assert len(resets) == 3
    assert len({c["control_epoch"] for c in resets}) == 3

def test_stale_observation_token_is_rejected_after_resume(fake_session):
    session, backend, client, _ = fake_session
    token = session.observation_token
    obs = backend.get_observation()
    session.request("human")
    session.pump()
    session.request("policy")
    session.pump()
    session.pump()
    assert session.infer(obs, token=token) is None
    assert not client.observations

def test_observation_acquisition_pumps_end_and_discards_sensor_result(fake_session):
    session, backend, _, dashboard = fake_session
    original = backend.get_observation

    def observe():
        dashboard.request_control("rollout_label:failure")
        return original()

    backend.get_observation = observe
    assert session.observe() is None
    assert session.finished
    assert not backend.actions

def test_human_takeover_invalidates_inflight_server_context(fake_session):
    session, _, client, _ = fake_session
    session.request("human")
    session.pump()
    session.pump()
    assert client.contexts[-1]["operation"] == "invalidate"
    assert client.contexts[-1]["control_epoch"] == session.epoch

def test_same_epoch_stale_poll_cannot_regress_confirmed_policy(fake_session):
    session, backend, _, _ = fake_session
    stale = dict(session.state)
    result = session.infer(backend.get_observation())
    session.execute(result)
    assert session.state["phase"] == "POLICY"
    session._accept(stale)
    assert session.state["phase"] == "POLICY"

def test_close_rejects_unconfirmed_release(fake_session):
    session, backend, _, _ = fake_session
    backend.request_control_source = lambda *a, **k: completed(dict(cancelled=True))
    with pytest.raises(RuntimeError, match="release"):
        session.close()

def test_budget_keeps_human_control_and_refuses_more_policy(fake_session, monkeypatch):
    session, backend, _, dashboard = fake_session
    session.request("human")
    session.pump()
    original_pump = session.pump

    def end_after_check():
        assert backend.gate.phase == "HUMAN", "budget must not interrupt a completed human takeover"
        assert backend.events == ["policy", "human"]
        session.request("policy")
        assert backend.gate.phase == "HUMAN"
        dashboard.request_control("rollout_label:failure")
        original_pump()

    monkeypatch.setattr(session, "pump", end_after_check)
    session.wait_terminal(budget=True)
    assert session.finished

def test_context_background_call_binds_epoch_before_other_requests(fake_session, monkeypatch):
    from concurrent.futures import Future
    from enactive.runtime.client import intervention

    session, _, client, _ = fake_session
    callbacks = []
    futures = []

    def delayed(function):
        callbacks.append(function)
        future = Future()
        futures.append(future)
        return future

    monkeypatch.setattr(intervention, "_background", delayed)
    session.context_needed = True
    session.invalidate_needed = session.epoch - 1
    session.pump()
    try:
        callbacks[0]()
        assert client.contexts[-1]["control_epoch"] == session.epoch
    finally:
        # Resolve fake tasks even on assertion failure; never wait for real I/O.
        for future in futures:
            future.set_result(dict(ok=True))


def context_payload(epoch=1, operation='reset_for_resume', **fields):
    return {'assignment_id': 'run', 'env_id': 'env', 'episode_id': 'episode',
            'client_session_id': 'client-one', 'control_epoch': epoch, 'operation': operation, **fields}


@pytest.fixture
def context_client(handler, monkeypatch):
    from fastapi.testclient import TestClient
    from enactive.runtime.inference.manipulation.handler import create_manipulation_policy_app

    handler._seed = 0
    posts = []
    with TestClient(create_manipulation_policy_app(handler)) as http:
        def post(url, *, timeout, data=None, headers=None, json=None):
            payload = json if json is not None else json_numpy.loads(data)
            posts.append((url, payload))
            response = http.post(url, content=json_numpy.dumps(payload), headers=headers)
            result = requests.Response()
            result.status_code, result._content, result.url = response.status_code, response.content, str(response.url)
            return result
        monkeypatch.setattr('enactive.runtime.client.policy.requests.post', post)
        yield EnactiveServerClient('http://testserver/act', action_chunking='sync'), posts


def test_real_handler_clears_memory_once_and_rejects_old_epoch(handler):
    handler = _stateful_handler(handler)
    handler.policy_context(context_payload())
    first = handler.infer(_episode_request(0, control_epoch=1))
    assert first['control_epoch'] == 1 and handler.policy_state.step == 1
    handler.policy_context(context_payload())
    assert handler.policy_state.step == 1
    handler.policy_context(context_payload(2, 'invalidate'))
    with pytest.raises(ManipulationSessionConflict, match='epoch'):
        handler.infer(_episode_request(1, control_epoch=1))
    with pytest.raises(ManipulationSessionConflict, match='epoch'):
        handler.policy_context(context_payload(2))
    handler.policy_context(context_payload(3))
    assert handler.policy_state is None and handler._visual_history == []
    handler.infer(_episode_request(0, request_id='resumed', control_epoch=3))
    assert handler.policy_state.step == 1


@pytest.mark.parametrize('field', ['assignment_id', 'env_id', 'episode_id', 'client_session_id'])
def test_context_cannot_steal_another_session_or_assignment(handler, field):
    handler._seed = 0
    handler.policy_context(context_payload())
    with pytest.raises(ManipulationSessionConflict):
        handler.policy_context(context_payload(2, **{field: 'other'}))
    assert handler.infer(_episode_request(0, control_epoch=1))["control_epoch"] == 1


def test_release_before_first_inference_rejects_delayed_reopen(handler, context_client):
    client, posts = context_client
    client.policy_context(episode_id='episode', control_epoch=1, operation='reset_for_resume')
    payload = dict(posts[-1][1])
    client.end_episode(termination_kind='operator_failure')
    assert posts[-1][0].endswith('/episode_end')
    assert handler._active_identity is None and handler.model.calls == 0
    with pytest.raises(ManipulationSessionConflict, match='ended'):
        handler.policy_context(payload)


def test_late_reset_cannot_reset_newer_ready_memory(handler):
    handler = _stateful_handler(handler)
    reset = handler._reset_locked
    resets = []

    def record_reset(**kwargs):
        resets.append(kwargs)
        return reset(**kwargs)

    handler._reset_locked = record_reset
    with ThreadPoolExecutor(max_workers=1) as pool:
        with handler._request_lock:
            old = pool.submit(handler.policy_context, context_payload())
            deadline = time.monotonic() + 2
            while getattr(handler, '_control_context', None) is None:
                assert time.monotonic() < deadline
                time.sleep(.001)
            handler.policy_context(context_payload(2))
            assert len(resets) == 1
        with pytest.raises(ManipulationSessionConflict, match='superseded'):
            old.result(timeout=2)
    assert len(resets) == 1
    assert handler.infer(_episode_request(0, control_epoch=2))["control_epoch"] == 2


def test_inflight_inference_is_discarded_after_human_epoch(handler):
    from enactive.runtime.inference.manipulation.handler import ManipulationRequestCancelled

    handler = _stateful_handler(handler)
    handler.policy_context(context_payload())
    infer = handler.model.infer_policy

    def takeover(inputs):
        output = infer(inputs)
        handler.policy_context(context_payload(2, 'invalidate'))
        return output

    handler.model.infer_policy = takeover
    with pytest.raises(ManipulationRequestCancelled):
        handler.infer(_episode_request(0, control_epoch=1))
    assert handler._active_identity == ('run', 'env', 'episode')
    assert handler._active_client_session_id == 'client-one'
    assert not handler._response_cache and handler.policy_state is None
    handler.release_session(client_session_id='client-one', assignment_id='run', env_id='env',
                            episode_id='episode', event_id='ended')
    assert handler._active_identity is None


@pytest.mark.parametrize('finish', [False, True])
def test_reordered_http_ack_cannot_reopen_client(handler, context_client, monkeypatch, finish):
    client, _ = context_client
    client.policy_context(episode_id='episode', control_epoch=1, operation='reset_for_resume')
    post = requests.post

    def delayed(url, **kwargs):
        response = post(url, **kwargs)
        payload = kwargs.get('json', {})
        if payload.get('control_epoch') == 2:
            if finish:
                client.end_episode(termination_kind='operator_failure')
            else:
                client.policy_context(episode_id='episode', control_epoch=3, operation='reset_for_resume')
        return response

    monkeypatch.setattr('enactive.runtime.client.policy.requests.post', delayed)
    client.policy_context(episode_id='episode', control_epoch=2, operation='invalidate')
    assert client._context_ready is (not finish)
    if finish:
        assert client._intervention_context is None and handler._active_identity is None
    else:
        assert client._intervention_context[1] == 3
        observation = {'rgb': np.zeros((2, 2, 3), np.uint8), 'state_xyzyaw': [0.] * 4,
                       'proprio_state': [0.] * 3, 'instruction': 'Move', 'episode_id': 'episode',
                       'step_id': 0, 'control_epoch': 3, 'client_capabilities': JOINT_CAPABILITIES}
        assert client.act(observation)['control_epoch'] == 3


def test_lost_first_context_ack_can_release_reserved_server_session(handler, context_client, monkeypatch):
    client, posts = context_client
    post = requests.post

    def lose_ack(url, **kwargs):
        response = post(url, **kwargs)
        if url.endswith('/policy_context'):
            raise requests.Timeout('context applied but acknowledgement lost')
        return response

    monkeypatch.setattr('enactive.runtime.client.policy.requests.post', lose_ack)
    with pytest.raises(requests.Timeout):
        client.policy_context(episode_id='episode', control_epoch=1, operation='reset_for_resume')
    reserved = handler._active_identity
    assert reserved is not None and handler.model.calls == 0
    client.end_episode(termination_kind='interrupted')
    assert posts[-1][0].endswith('/episode_end')
    assert handler._active_identity is None and reserved in handler._ended_sessions


def test_lost_resume_ack_resets_client_sequence_once(handler, context_client, monkeypatch):
    client, posts = context_client
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "rgb": np.zeros((2, 2, 3), np.uint8), "state_xyzyaw": [0.0] * 4,
        "proprio_state": [0.0] * 3, "instruction": "Move", "episode_id": "episode",
    }

    def context(epoch, operation="reset_for_resume"):
        return client.policy_context(episode_id="episode", control_epoch=epoch, operation=operation)

    context(1)
    for step in range(2):
        client.act({**observation, "step_id": step, "control_epoch": 1})
    context(2, "invalidate")
    post = requests.post

    def lost_resume_ack(url, **kwargs):
        response = post(url, **kwargs)
        assert response.status_code == 200
        raise requests.ReadTimeout("resume applied before the ACK was lost")

    with monkeypatch.context() as fault:
        fault.setattr(requests, "post", lost_resume_ack)
        with pytest.raises(requests.ReadTimeout):
            context(3)
    assert handler._next_request_sequence == 0 and not handler._response_cache
    assert context(3)["ok"] is True
    assert posts[-2] == posts[-1]

    resumed = client.act({**observation, "step_id": 2, "control_epoch": 3})
    assert resumed["control_epoch"] == 3
    assert posts[-1][1]["observation"]["request_sequence"] == 0
    assert posts[-1][1]["observation"]["reset"] is True
    context(3)
    client.act({**observation, "step_id": 3, "control_epoch": 3})
    assert posts[-1][1]["observation"]["request_sequence"] == 1
    assert handler._next_request_sequence == 2 and handler.model.calls == 4
    client.end_episode(termination_kind="done")


def test_end_fences_late_motion_response_and_allows_replacement(handler, context_client, monkeypatch):
    from enactive.runtime.client.policy import PolicyServerProtocolError

    client, posts = context_client
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "rgb": np.zeros((2, 2, 3), np.uint8), "state_xyzyaw": [0.0] * 4,
        "proprio_state": [0.0] * 3, "instruction": "Move", "episode_id": "episode", "step_id": 0,
    }
    post = requests.post

    def end_before_motion_ack(url, **kwargs):
        response = post(url, **kwargs)
        if url.endswith("/act"):
            assert response.status_code == 200
            assert client.end_episode(termination_kind="cancelled")["status"] == "success"
        return response

    with monkeypatch.context() as interleave:
        interleave.setattr(requests, "post", end_before_motion_ack)
        with pytest.raises(PolicyServerProtocolError, match="stale"):
            client.act(observation)

    old_assignment = posts[0][1]["observation"]["assignment_id"]
    assert handler._active_identity is None
    assert handler.model.calls == 1
    client.act(observation)
    sent = posts[-1][1]["observation"]
    assert sent["assignment_id"] != old_assignment
    assert sent["request_sequence"] == 0 and handler.model.calls == 2
    client.end_episode(termination_kind="done")


def test_first_end_ack_releases_client_when_overlapping_end_retries_time_out(handler, context_client, monkeypatch):
    client, posts = context_client
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "rgb": np.zeros((2, 2, 3), np.uint8), "state_xyzyaw": [0.0] * 4,
        "proprio_state": [0.0] * 3, "instruction": "Move", "episode_id": "episode", "step_id": 0,
    }
    client.act(observation)
    post = requests.post
    overlap = False

    def lose_overlapping_end_acks(url, **kwargs):
        nonlocal overlap
        assert url.endswith("/episode_end")
        response = post(url, **kwargs)
        assert response.status_code == 200
        if overlap:
            raise requests.ReadTimeout("duplicate End ACK lost")
        overlap = True
        with pytest.raises(requests.ReadTimeout):
            client.end_episode(termination_kind="done")
        return response

    with monkeypatch.context() as fault:
        fault.setattr(requests, "post", lose_overlapping_end_acks)
        assert client.end_episode(termination_kind="done")["status"] == "success"

    ends = posts[1:]
    assert len(ends) == 4 and all(terminal == ends[0] for terminal in ends)
    assert handler._active_identity is None and client._active_identity is None
    client.act(observation)
    assert posts[-1][1]["observation"]["assignment_id"] != ends[0][1]["assignment_id"]
    client.end_episode(termination_kind="done")
