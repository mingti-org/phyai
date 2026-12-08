"""Exercise gateway ownership, physical receipts and operator lifecycle without ROS."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.runtime.simulator.agx_cobot.gateway import AgxCobotRltGateway, GatewayConflictError
from enactive.runtime.simulator.agx_cobot.gateway_client import AgxCobotGatewayClient
from scripts.entrypoints.realworld.agx_cobot_rlt_gateway import _handler


class FakeWorker:
    instances = []

    def __init__(self, **kwargs):
        self.state = np.zeros(14, dtype=np.float32)
        self.commands = []
        self._process = SimpleNamespace(poll=lambda: None)
        self.instances.append(self)

    def request(self, payload):
        self.commands.append(payload["command"])
        if payload["command"] == "observe":
            return {
                "joint_positions": self.state.copy(),
                "images": {key: np.zeros((8, 8, 3), dtype=np.uint8) for key in ("base", "left_wrist", "right_wrist")},
            }
        if payload["command"] == "confirm_enabled":
            return {"confirmed": True}
        if payload["command"] == "execute":
            self.state = np.clip(payload["joint_targets"][-1], -0.05, 0.05).astype(np.float32)
            return {
                "executed_steps": 1,
                "published_commands": 1,
                "executed_target": self.state.copy(),
                "feedback_trace": [{"positions": self.state.copy()}],
            }
        return {"held": True, "authorized": False}

    def close(self):
        self.commands.append("close")


@pytest.fixture
def gateway(tmp_path):
    import json

    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"joint_mapping": [{"index": i, "scale": 2.0, "offset": 0.1} for i in range(14)]})
    )
    FakeWorker.instances = []
    instance = AgxCobotRltGateway(
        config_path=Path(__file__).resolve().parents[2] / "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml",
        calibration_path=calibration,
        motion_enabled=True,
        worker_factory=FakeWorker,
    )
    yield instance
    instance.close()


def wait_ready(gateway):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if gateway.status()["hardware_ready"]:
            return
        time.sleep(0.005)
    raise AssertionError(gateway.status())


def start(gateway, name):
    confirmation = gateway.confirm_enabled("enable-" + name)
    gateway.start_episode("start-" + name, confirmation["enable_confirmation_id"])
    wait_ready(gateway)
    return gateway.status()["episode_id"]


def test_receipt_is_actual_published_action_and_duplicates_do_not_move(gateway):
    episode = start(gateway, "first")
    request = np.full(14, 0.1, dtype=np.float32)
    result = gateway.apply_action(request, episode_id=episode, request_id="one")
    # Requested arm target is .3, worker actually publishes .05.
    assert result["executed_target"][0] == pytest.approx(0.05)
    assert result["executed_action"][0] == pytest.approx(-0.025)
    assert result["executed_action"][6] == pytest.approx(0.05)
    gateway.apply_action(request, episode_id=episode, request_id="one")
    assert FakeWorker.instances[0].commands.count("execute") == 1
    with pytest.raises(GatewayConflictError, match="different"):
        gateway.apply_action(request + 0.01, episode_id=episode, request_id="one")
    with pytest.raises(GatewayConflictError, match="stale"):
        gateway.apply_action(request, episode_id=episode - 1, request_id="two")


@pytest.mark.parametrize("event", ["succeeded", "failed", "emergency_stop"])
def test_gateway_rejects_noncanonical_terminal_events(gateway, event):
    episode = start(gateway, "canonical-events")
    with pytest.raises(ValueError, match="event_type must be success, failure, or safety_stop"):
        gateway.mark_event(event, "invalid", episode_id=episode)
    assert gateway.mark_event("success", "valid", episode_id=episode)["accepted"]


def test_ui_reads_do_not_consume_reward_and_worker_survives_next_episode(gateway):
    episode = start(gateway, "first")
    gateway.mark_event("success", "label", episode_id=episode)
    gateway.frames()
    assert gateway.status()["pending_event"]["reward"] == 1
    observation = gateway.observation()
    assert observation["terminated"]
    assert observation["reward"] == 1
    gateway.mark_event("success", "label", episode_id=episode)
    assert not gateway.observation()["terminated"]
    deadline = time.monotonic() + 2
    while gateway.status()["stopping_worker"] and time.monotonic() < deadline:
        time.sleep(0.005)
    second = start(gateway, "second")
    assert second == episode + 1
    assert len(FakeWorker.instances) == 1
    assert "close" not in FakeWorker.instances[0].commands


def test_http_session_ownership_and_idempotent_start(gateway):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = AgxCobotGatewayClient(f"http://127.0.0.1:{server.server_port}")
    other = AgxCobotGatewayClient(client.url)
    try:
        client.claim()
        with pytest.raises(RuntimeError):
            other.claim()
        with pytest.raises(RuntimeError):
            other.observation()
        # Frames and status are non-consuming public reads.
        other.frames()
        before = client.status()["episode_id"]
        confirmation = client.request("/v1/motion/confirm_enabled", {"request_id": "confirm"})
        body = {
            "request_id": "start",
            "expected_episode_id": before,
            "enable_confirmation_id": confirmation["enable_confirmation_id"],
        }
        first = client.request("/v1/episode/start", body)
        second = client.request("/v1/episode/start", body)
        assert first["episode_id"] == second["episode_id"]
        wait_ready(gateway)
        receipt = client.execute(np.zeros(14), first["episode_id"], "action")
        assert receipt["executed_action"] is not None
        assert receipt["executed_steps"] == 1
        client.event("failure", first["episode_id"], "failure")
        assert client.observation()["reward"] == 0
        client.release()
        other.claim()
        other.release()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_expired_session_holds_and_reports_terminal_event(gateway):
    gateway.claim_session("trainer")
    episode = start(gateway, "expiry")
    gateway._last_owner_contact = time.monotonic() - 60
    deadline = time.monotonic() + 2
    while gateway.status()["episode_active"] and time.monotonic() < deadline:
        time.sleep(0.01)
    status = gateway.status()
    assert not status["episode_active"]
    assert status["pending_event"]["safety_stop"]
    assert status["pending_event"]["reward"] == 0
    assert "heartbeat" in status["pending_event"]["failure_reason"]
    assert gateway.observation()["episode_id"] == episode


def test_manual_reset_reuses_startup_pose_without_creating_episode(gateway):
    episode = start(gateway, "reset")
    initial = np.asarray(gateway.status()["reset_target"])
    gateway.apply_action(np.full(14, -0.04), episode_id=episode, request_id="move")
    gateway.hold_and_revoke()
    gateway.reset_to_startup("manual-reset")
    gateway._reset_thread.join(timeout=3)
    status = gateway.status()
    assert not status["resetting"]
    assert not status["hardware_error"]
    assert not status["episode_active"]
    assert status["episode_id"] == episode
    np.testing.assert_allclose(FakeWorker.instances[0].state, initial, atol=1e-6)
    before = len(FakeWorker.instances[0].commands)
    gateway.reset_to_startup("manual-reset")
    assert len(FakeWorker.instances[0].commands) == before


def test_env_handshake_and_latched_actor_without_gate(gateway):
    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cfg = {
        "mode": "gateway",
        "gateway_url": f"http://127.0.0.1:{server.server_port}",
        "motion_enabled": True,
        "rollout_mode": "train",
        "contract_identity": gateway.contract_identity,
        "instruction": "move the test object",
    }
    env = None
    try:
        with pytest.raises(RuntimeError, match="identity"):
            CobotRLEnvironment({**cfg, "contract_identity": {**gateway.contract_identity, "protocol_version": 99}})
        env = CobotRLEnvironment(cfg)
        env.control({"action": "start", "episode_id": 0, "request_id": "begin"})
        env._start_thread.join(timeout=3)
        env.begin_episode()
        body = {"episode_id": env.episode_id}
        env.control({**body, "action": "actor", "request_id": "actor"})
        assert env.source == "actor"
        with pytest.raises(ValueError, match="Unsupported"):
            env.control({**body, "action": "vla", "request_id": "fallback"})
        env.control({**body, "action": "stop", "request_id": "stop"})
        assert env.label is None
        env.awaiting_label = True
        env.control({**body, "action": "failure", "request_id": "label"})
        assert env.await_outcome() == "failure"
        env.complete_label()
        assert not env.ready_for_episode
        env.set_ready(policy_version=8)
        assert env.ready_for_episode
    finally:
        if env is not None:
            env.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("mode", ["mock", "gateway"])
@pytest.mark.parametrize("source", ["actor", "vla"])
def test_confirmed_cobot_execution_explicitly_reaches_model_replay(gateway, mode, source):
    pytest.importorskip("rlinf")
    from enactive.training.rl.common.rlt_replay import eligible_model_rows
    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    environment = None
    try:
        environment = CobotRLEnvironment(
            {
                "mode": mode,
                "gateway_url": f"http://127.0.0.1:{server.server_port}",
                "motion_enabled": True,
                "rollout_mode": "train",
                "max_episode_steps": 2,
                "contract_identity": gateway.contract_identity,
                "instruction": "fixture",
            }
        )
        if mode == "gateway":
            environment.control({"action": "start", "episode_id": 0, "request_id": "begin"})
            environment._start_thread.join(timeout=3)
        environment.begin_episode()
        receipt = environment.execute(np.full((2, 14), 0.01, dtype=np.float32), source=source, policy_version=0)
        assert receipt["truncated"] and receipt["reason"] == "time_limit"
        assert len(receipt["actions"]) == 2
        assert receipt["q_reason"] == ("mock_execution" if mode == "mock" else "confirmed_execution_ack")
        assert environment._status["fixture"] == (mode == "mock")
        row = {**receipt, "source": source}
        assert eligible_model_rows([row]) == [row]
        # An unexecuted continuation must not inherit eligibility from the preceding ACK.
        environment.active = False
        empty = environment.execute(np.zeros((2, 14), dtype=np.float32), source=source, policy_version=0)
        assert empty["q_eligible"] is False
        assert eligible_model_rows([{**empty, "source": source}]) == []
    finally:
        if environment is not None:
            environment.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_reset_failure_survives_hold_and_is_visible_to_operator(gateway):
    start(gateway, "bad-reset")
    gateway.hold_and_revoke()
    worker = FakeWorker.instances[0]
    worker.state[0] = 9.0
    gateway.reset_to_startup("bad-target")
    gateway._reset_thread.join(timeout=3)
    assert "exceeds" in gateway.status()["hardware_error"]
    assert gateway.status()["motion_state"] == "fault"
    gateway.hold_and_revoke()
    assert gateway.status()["hardware_error"]


def test_failed_physical_enable_can_be_retried_without_ending_ui_session(gateway):
    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    env = CobotRLEnvironment(
        {
            "mode": "gateway",
            "gateway_url": f"http://127.0.0.1:{server.server_port}",
            "motion_enabled": True,
            "rollout_mode": "vla",
            "contract_identity": gateway.contract_identity,
            "instruction": "move the test object",
        }
    )
    result, errors = [], []
    try:
        gateway.frames()
        worker = FakeWorker.instances[0]
        original = worker.request

        def disabled(payload):
            if payload["command"] == "confirm_enabled":
                raise RuntimeError("physical enable is not command-ready")
            return original(payload)

        worker.request = disabled

        def wait_episode():
            try:
                result.append(env.begin_episode())
            except Exception as error:
                errors.append(error)

        waiter = threading.Thread(target=wait_episode, daemon=True)
        waiter.start()
        env.control({"action": "start", "episode_id": 0, "request_id": "disabled"})
        env._start_thread.join(timeout=3)
        assert gateway.status()["enable_confirmation_failed"]
        assert env._status["phase"] == "ready"
        assert waiter.is_alive() and not errors
        assert worker.commands.count("execute") == 0
        worker.request = original
        env.control({"action": "start", "episode_id": 0, "request_id": "enabled"})
        env._start_thread.join(timeout=3)
        waiter.join(timeout=3)
        assert not errors and result and result[0]["episode_id"] == 1
        assert not gateway.status()["enable_confirmation_failed"]
    finally:
        env.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ros_worker_action_request_decodes_without_numpy_installed(dtype):
    import io
    import subprocess
    import sys
    from enactive.runtime.simulator.agx_cobot.client import _AgxCobotWorkerProcess

    worker = object.__new__(_AgxCobotWorkerProcess)
    worker._reader = None
    stream = io.BytesIO()
    worker._process = SimpleNamespace(stdin=stream)
    worker._request_lock = threading.Lock()
    worker._receive = lambda: {"ok": True}
    values = np.arange(28, dtype=dtype).reshape(2, 14)
    worker.request({"command": "execute", "joint_targets": values, "record_feedback": True})
    # -I -S excludes site-packages: this receiver cannot import any NumPy version.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import sys,pickle; d=pickle.loads(sys.stdin.buffer.read()); "
            "assert len(d['joint_targets'])==2; assert d['joint_targets'][1][13]==27; "
            "assert d['record_feedback'] is True",
        ],
        input=stream.getvalue()[8:],
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("restart_required", [False, True])
def test_latched_hardware_fault_keeps_waiter_and_stop_alive(gateway, restart_required):
    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    env = None
    waiter = None
    errors, results = [], []
    try:
        env = CobotRLEnvironment(
            {
                "mode": "gateway",
                "gateway_url": f"http://127.0.0.1:{server.server_port}",
                "motion_enabled": True,
                "rollout_mode": "train",
                "contract_identity": gateway.contract_identity,
                "instruction": "move the test object",
            }
        )
        gateway.frames()
        gateway._hardware_error = "Reset did not reach the stored startup target"
        gateway._restart_required = restart_required

        def begin():
            try:
                results.append(env.begin_episode())
            except Exception as error:
                errors.append(error)

        waiter = threading.Thread(target=begin, daemon=True)
        waiter.start()
        deadline = time.monotonic() + 2
        while env._status["phase"] != "failed" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert env._status["phase"] == "failed"
        assert not env._status["running"]
        assert not env._status["hardware_ready"]
        assert "Reset did not reach" in env._status["message"]
        assert waiter.is_alive() and not errors
        with pytest.raises(ValueError, match="Reset did not reach"):
            env.control({"action": "start", "episode_id": 0, "request_id": "blocked"})
        env.control({"action": "stop", "episode_id": 0, "request_id": "stop-fault"})
        assert FakeWorker.instances[0].commands.count("execute") == 0
        assert gateway.status()["hardware_error"]
        env.close()
        waiter.join(timeout=2)
        assert not waiter.is_alive() and not errors and results == [None]
    finally:
        if env is not None and not env._closed.is_set():
            env.close()
        if waiter is not None:
            waiter.join(timeout=2)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_recovery_of_next_pending_episode_requires_a_new_operator_label():
    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    env = CobotRLEnvironment({"mode": "mock", "instruction": "move the test object"})
    result = []
    try:
        env.label = "success"
        assert env.await_outcome() == "success"
        env.complete_label()
        waiter = threading.Thread(target=lambda: result.append(env.await_outcome()))
        waiter.start()
        deadline = time.monotonic() + 1
        while not env.awaiting_label and time.monotonic() < deadline:
            time.sleep(0.005)
        assert env.awaiting_label
        assert not result
        env.control({"action": "failure", "episode_id": 0, "request_id": "second-label"})
        waiter.join(timeout=1)
        assert result == ["failure"]
    finally:
        env.close()
