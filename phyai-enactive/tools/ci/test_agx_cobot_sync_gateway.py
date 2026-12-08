"""Gateway behaviour for cobot_sync pause results, over the real HTTP layer, without ROS.

A pass proves the gateway treats a worker `paused` result as the expected hand-over path (no latch, no
episode end, no action diagnostic) while real faults still latch exactly as before.
"""
from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.runtime.simulator.agx_cobot.gateway import AgxCobotRltGateway
from enactive.runtime.simulator.agx_cobot.gateway_client import AgxCobotGatewayClient
from scripts.entrypoints.realworld.agx_cobot_rlt_gateway import _handler

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = {"kind": "cobot_sync_forward_v1", "contract_version": 1, "hardware_ack": False, "forward": "confirmed",
            "seq_first": 1, "seq_last": 6, "commands": 6, "window": {"clean": True, "local_index": 3}}


class SyncWorker:
    """Fake worker: answers like the real cobot_sync worker, steered by `mode`."""

    instances = []
    mode = "run"

    def __init__(self, **kwargs):
        self.state = np.zeros(14, dtype=np.float32)
        self.commands = []
        self._process = SimpleNamespace(poll=lambda: None)
        type(self).instances.append(self)

    def request(self, payload):
        self.commands.append(payload["command"])
        name = payload["command"]
        if name == "observe":
            return {"joint_positions": self.state.copy(), "images": {
                key: np.zeros((8, 8, 3), dtype=np.uint8) for key in ("base", "left_wrist", "right_wrist")}}
        if name == "observe_joints":
            return {"joint_positions": self.state.copy(), "control": {"owner": "human" if type(self).mode == "pause" else "model"}}
        if name == "confirm_enabled":
            return {"confirmed": True, "hardware_ack": False}
        if name == "execute":
            mode = type(self).mode
            if mode == "pause":
                return {"executed_steps": 0, "published_commands": 0, "paused": True, "pause_reason": "owner_human",
                        "executed_target": self.state.copy(), "forward_evidence": [],
                        "control": {"owner": "human"}, "hardware_ack": False,
                        "timing": {"publish_times_monotonic": []}}
            if mode == "fault":
                from enactive.runtime.simulator.agx_cobot.worker import CobotSafetyError
                raise CobotSafetyError("cobot_sync forwarded command not confirmed", reason="controller_disconnected")
            self.state = np.clip(payload["joint_targets"][-1], -.05, .05).astype(np.float32)
            return {"executed_steps": 1, "published_commands": 6, "executed_target": self.state.copy(),
                    "feedback_trace": [{"positions": self.state.copy()}], "forward_evidence": [dict(EVIDENCE)],
                    "control": {"owner": "model"}, "hardware_ack": False}
        return {"held": False, "authorized": False, "output_paused": True, "hardware_ack": False}

    def close(self):
        self.commands.append("close")


@pytest.fixture
def gateway(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"joint_mapping": [
        {"index": i, "scale": 2.0, "offset": 0.1} for i in range(14)]}))
    SyncWorker.instances, SyncWorker.mode = [], "run"
    instance = AgxCobotRltGateway(
        config_path=ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2_cobot_sync.yaml",
        calibration_path=calibration, motion_enabled=True, worker_factory=SyncWorker)
    yield instance
    instance.close()


def wait_ready(gateway):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if gateway.status()["hardware_ready"]:
            return
        time.sleep(.005)
    raise AssertionError(gateway.status())


def start(gateway, name):
    confirmation = gateway.confirm_enabled("enable-" + name)
    gateway.start_episode("start-" + name, confirmation["enable_confirmation_id"])
    wait_ready(gateway)
    return gateway.status()["episode_id"]


def act(gateway, episode, request_id, value=0.1):
    return gateway.apply_action(np.full(14, value, dtype=np.float32), episode_id=episode, request_id=request_id)


# -------------------------------------------------------------------------------------------- gateway
def test_pause_is_not_a_fault_and_leaves_the_episode_running(gateway):
    episode = start(gateway, "a")
    SyncWorker.mode = "pause"
    result = act(gateway, episode, "p1")
    assert result["paused"] is True and result["accepted"] is False and result["pause_reason"] == "owner_human"
    assert result["executed_steps"] == 0 and result["hardware_ack"] is False
    assert "executed_action" not in result
    status = gateway.status()
    assert status["episode_active"] is True and status["safety_stop"] is False
    assert status["motion_state"] == "armed" and not status["hardware_error"] and status["paused_actions"] == 1
    assert "hold_and_revoke" not in SyncWorker.instances[0].commands


def test_pause_never_records_an_action_diagnostic(gateway):
    episode = start(gateway, "b")
    SyncWorker.mode = "pause"
    act(gateway, episode, "p1")
    assert gateway._first_action_diagnostic is None and gateway._last_action_diagnostic is None


def test_execution_resumes_after_a_pause_in_the_same_episode(gateway):
    episode = start(gateway, "c")
    SyncWorker.mode = "pause"
    act(gateway, episode, "p1")
    SyncWorker.mode = "run"
    result = act(gateway, episode, "r1")
    assert result["accepted"] is True and result["executed_steps"] == 1
    assert result["forward_evidence"][0]["forward"] == "confirmed" and result["hardware_ack"] is False
    assert len(result["executed_action"]) == 14
    assert gateway.status()["episode_active"] is True


def test_evidence_is_passed_through_on_a_normal_step(gateway):
    episode = start(gateway, "d")
    result = act(gateway, episode, "r1")
    assert result["accepted"] and result["control"] == {"owner": "model"}
    assert result["published_commands"] == 6


def test_a_paused_receipt_is_idempotent_and_does_not_call_the_worker_again(gateway):
    episode = start(gateway, "e")
    SyncWorker.mode = "pause"
    first = act(gateway, episode, "p1")
    calls = SyncWorker.instances[0].commands.count("execute")
    again = act(gateway, episode, "p1")
    assert again["paused"] and again["request_id"] == first["request_id"]
    assert SyncWorker.instances[0].commands.count("execute") == calls


def test_a_real_fault_still_latches_the_episode_exactly_as_before(gateway):
    episode = start(gateway, "f")
    SyncWorker.mode = "fault"
    with pytest.raises(Exception, match="not confirmed"):
        act(gateway, episode, "x1")
    status = gateway.status()
    assert status["safety_stop"] is True and status["episode_active"] is False and status["motion_state"] == "fault"
    assert "hold_and_revoke" in SyncWorker.instances[0].commands


def test_a_pause_does_not_mask_a_following_fault(gateway):
    episode = start(gateway, "g")
    SyncWorker.mode = "pause"
    act(gateway, episode, "p1")
    SyncWorker.mode = "fault"
    with pytest.raises(Exception, match="not confirmed"):
        act(gateway, episode, "x1")
    assert gateway.status()["safety_stop"] is True


def test_paused_counter_resets_with_a_new_episode(gateway):
    episode = start(gateway, "h")
    SyncWorker.mode = "pause"
    act(gateway, episode, "p1")
    act(gateway, episode, "p2")
    assert gateway.status()["paused_actions"] == 2
    gateway.hold_and_revoke()
    SyncWorker.mode = "run"
    start(gateway, "i")
    assert gateway.status()["paused_actions"] == 0


# -------------------------------------------------------------------------------------------- over HTTP
@pytest.fixture
def served(gateway):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = AgxCobotGatewayClient("http://127.0.0.1:%d" % server.server_address[1])
    client.claim()
    yield gateway, client
    server.shutdown()
    thread.join(timeout=2)


def test_http_carries_pause_and_evidence_fields_to_the_client(served):
    gateway, client = served
    episode = start(gateway, "j")
    SyncWorker.mode = "pause"
    paused = client.execute(np.full(14, .1), episode, "h1")
    assert paused["paused"] is True and paused["accepted"] is False and paused["pause_reason"] == "owner_human"
    assert paused["executed_steps"] == 0 and paused["hardware_ack"] is False and paused["control"] == {"owner": "human"}
    assert paused["executed_action"] is None and len(paused["executed_target"]) == 14
    SyncWorker.mode = "run"
    ran = client.execute(np.full(14, .1), episode, "h2")
    assert ran["accepted"] and ran["forward_evidence"][0]["forward"] == "confirmed"
    assert ran["published_commands"] == 6 and ran["hardware_ack"] is False



def test_control_read_never_sends_a_probe_action(served):
    gateway, client = served
    start(gateway, "control")
    SyncWorker.mode = "pause"
    before = SyncWorker.instances[0].commands.count("execute")
    result = client.control()
    assert result == {"available": True, "age_s": 0.0, "control": {"owner": "human"}}
    assert SyncWorker.instances[0].commands.count("execute") == before
