"""End to end through the REAL env worker, REAL HTTP gateway and REAL gateway logic, with only the ROS worker faked.

What this proves: how a cobot_sync hand-over travels from the worker up to the env worker -- the chunk stops, the
episode stays alive, nothing is sent while waiting, the wait needs fresh evidence, and a cut-off chunk can never be
a critic transition.  It does not prove the real sync stack behaves like the fake (see the contract tests).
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

from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment
from enactive.runtime.simulator.agx_cobot.gateway import AgxCobotRltGateway
from scripts.entrypoints.realworld.agx_cobot_rlt_gateway import _handler

ROOT = Path(__file__).resolve().parents[2]


def evidence(first):
    return {
        "kind": "cobot_sync_forward_v1",
        "contract_version": 1,
        "hardware_ack": False,
        "forward": "confirmed",
        "worker_id": "scripted-worker",
        "seq_first": first,
        "seq_last": first + 5,
        "commands": 6,
        "echo_latency_s": {},
        "echo_skew_s": 0.0,
        "window": {
            "clean": True,
            "reason": "clean_model_segment",
            "local_index": 3,
            "segment_id": 2,
            "mirror": True,
            "start_uncertain": False,
        },
    }


class ScriptedWorker:
    """Fake ROS worker.  `script` decides each execute call: "ok", "pause", or ("fault",)."""

    instances = []
    script = []
    owner = {"owner": "model", "fresh": True, "local_index": 3}

    def __init__(self, **kwargs):
        self.state = np.zeros(14, dtype=np.float32)
        self.commands = []
        self.executes = 0
        self._process = SimpleNamespace(poll=lambda: None)
        type(self).instances.append(self)

    def request(self, payload):
        name = payload["command"]
        self.commands.append(name)
        if name == "observe":
            return {
                "joint_positions": self.state.copy(),
                "images": {key: np.zeros((8, 8, 3), dtype=np.uint8) for key in ("base", "left_wrist", "right_wrist")},
                "observation_control": {**type(self).owner, "worker_id": "scripted-worker"},
            }
        if name == "observe_joints":
            return {"joint_positions": self.state.copy(), "control": dict(type(self).owner)}
        if name == "confirm_enabled":
            return {"confirmed": True, "hardware_ack": False}
        if name == "execute":
            self.executes += 1
            step = type(self).script.pop(0) if type(self).script else "ok"
            if step == "pause":
                return {
                    "executed_steps": 0,
                    "published_commands": 0,
                    "paused": True,
                    "pause_reason": "owner_human",
                    "executed_target": self.state.copy(),
                    "forward_evidence": [],
                    "control": {"owner": "human"},
                    "hardware_ack": False,
                    "timing": {},
                }
            self.state = np.clip(payload["joint_targets"][-1], -0.05, 0.05).astype(np.float32)
            return {
                "executed_steps": 1,
                "published_commands": 6,
                "executed_target": self.state.copy(),
                "feedback_trace": [{"positions": self.state.copy()}],
                "forward_evidence": [evidence(6 * self.executes - 5)],
                "control": {"owner": "model"},
                "hardware_ack": False,
            }
        return {"held": False, "authorized": False, "output_paused": True, "hardware_ack": False}

    def close(self):
        self.commands.append("close")


@pytest.fixture
def rig(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"joint_mapping": [{"index": i, "scale": 2.0, "offset": 0.1} for i in range(14)]})
    )
    ScriptedWorker.instances, ScriptedWorker.script = [], []
    ScriptedWorker.owner = {"owner": "model", "fresh": True, "local_index": 3}
    # the shipped cobot_sync config makes the gateway report cobot_sync (for control_snapshot) and refuse resets
    gateway = AgxCobotRltGateway(
        config_path=ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2_cobot_sync.yaml",
        calibration_path=calibration,
        motion_enabled=True,
        worker_factory=ScriptedWorker,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    env = CobotRLEnvironment(
        {
            "mode": "gateway",
            "instruction": "fixture",
            "gateway_url": url,
            "motion_enabled": True,
            "max_episode_steps": 1500,
            "dashboard_port": 0,
            "contract_identity": gateway.contract_identity,
            "handover_max_wait_s": 5.0,
        }
    )
    env.client.start_episode()
    deadline = time.monotonic() + 3
    while not gateway.status()["hardware_ready"] and time.monotonic() < deadline:
        time.sleep(0.005)
    env.begin_episode()
    yield SimpleNamespace(env=env, gateway=gateway, worker=ScriptedWorker.instances[0])
    env._closed.set()
    server.shutdown()
    thread.join(timeout=2)
    gateway.close()


def chunk(n=4, value=0.02):
    return np.full((n, 14), value, dtype=np.float32)


def test_a_normal_chunk_carries_confirmed_evidence_and_is_critic_eligible(rig):
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert len(result["actions"]) == 4 and result["handover"] is None
    assert result["q_eligible"] is True and result["q_reason"] == "ok"
    assert len(result["forward_evidence"]) == 4 and all(e["hardware_ack"] is False for e in result["forward_evidence"])
    assert result["terminated"] is False and result["truncated"] is False and rig.env.active


@pytest.mark.parametrize(
    "control, reason",
    [
        ({"owner": "human", "fresh": True, "local_index": 4}, "owner_human"),
        ({"owner": "model", "fresh": True, "local_index": 5}, "control_segment_changed"),
        ({"owner": "model", "fresh": False, "local_index": 3}, "stale_control"),
        ({"owner": "model", "fresh": True, "local_index": 3, "worker_id": "replacement"}, "worker_changed"),
        (None, "no_control_evidence"),
    ],
)
def test_critic_requires_ownership_at_the_post_action_observation(rig, monkeypatch, control, reason):
    from enactive.training.rl.common.rlt_replay import eligible_model_rows

    request = rig.worker.request

    def observe_after_execution(payload):
        result = request(payload)
        if payload["command"] == "observe" and rig.worker.executes:
            if control is None:
                result.pop("observation_control")
            else:
                result["observation_control"].update(control)
        return result

    monkeypatch.setattr(rig.worker, "request", observe_after_execution)
    result = rig.env.execute(chunk(n=1), source="actor", policy_version=1)
    assert len(result["actions"]) == 1 and result["forward_evidence"][0]["forward"] == "confirmed"
    assert result["handover"] is None and not result["terminated"] and not result["truncated"]
    assert result["q_eligible"] is False and result["q_reason"] == f"next_obs:{reason}"
    assert eligible_model_rows([{**result, "source": "actor"}]) == []


def test_cached_gateway_observation_does_not_carry_control_evidence(rig, monkeypatch):
    assert rig.env.client.observation()["observation_control"]["fresh"] is True
    monkeypatch.setattr(rig.gateway, "_starting_worker", True)
    assert "observation_control" not in rig.env.client.observation()


def test_a_takeover_mid_chunk_stops_the_chunk_keeps_the_episode_and_bars_the_critic(rig):
    ScriptedWorker.script = ["ok", "ok", "pause"]
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert len(result["actions"]) == 2 and rig.worker.executes == 3  # 4th step was never sent
    assert result["handover"]["reason"] == "owner_human" and result["handover"]["executed_steps"] == 2
    assert result["q_eligible"] is False and result["q_reason"] == "handover:owner_human"
    assert result["terminated"] is False and result["truncated"] is False
    assert rig.env.active is True and rig.gateway.status()["episode_active"] is True
    assert len(result["requested_actions"]) == 2 and len(result["robot_targets"]) == 2


def test_after_a_takeover_the_old_action_is_forgotten_so_the_next_chunk_is_not_killed(rig):
    ScriptedWorker.script = ["ok", "pause"]
    rig.env.execute(chunk(4, 0.02), source="actor", policy_version=1)
    assert rig.env._last_executed_action is None
    far = chunk(4, 0.9)  # the human left the arms far from the old action
    result = rig.env.execute(far, source="actor", policy_version=1)
    assert result["reason"] != "action_continuity" and len(result["actions"]) == 4 and rig.env.active


def test_without_the_reset_the_continuity_guard_would_have_killed_it(rig):
    rig.env.execute(chunk(2, 0.02), source="actor", policy_version=1)
    assert rig.env._last_executed_action is not None
    result = rig.env.execute(chunk(2, 0.9), source="actor", policy_version=1)
    assert result["reason"] == "action_continuity" and rig.env.active is False


def test_a_pause_on_the_very_first_step_executes_nothing_and_waits(rig):
    ScriptedWorker.script = ["pause"]
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert len(result["actions"]) == 0 and result["handover"]["executed_steps"] == 0
    assert result["q_eligible"] is False and rig.env.active is True and result["truncated"] is False


def test_no_observation_is_taken_until_the_arms_are_handed_back(rig):
    """The observation (and any reward read) that follows a takeover must come from AFTER the hand-back.

    The human moves the arms while the model waits, so a frame taken at the takeover instant would already be
    stale -- and the gateway's observation call also consumes pending events and rewards.
    """
    ScriptedWorker.script = ["ok", "pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    reads, flipped = [], []
    original = rig.env.client.observation

    def recording():
        reads.append(len(flipped))  # 0 = taken before hand-back
        return original()

    rig.env.client.observation = recording
    out = []
    thread = threading.Thread(target=lambda: out.append(rig.env.execute(chunk(), source="actor", policy_version=1)))
    thread.start()
    time.sleep(0.8)
    assert thread.is_alive() and reads == [0]  # Only the confirmed step before takeover was observed.
    flipped.append(time.monotonic())
    ScriptedWorker.owner = {"owner": "model", "fresh": True, "local_index": 5}
    thread.join(timeout=5)
    assert not thread.is_alive() and out and reads == [0, 1]  # Refresh after hand-back.
    assert out[0]["observation"]["proprio_state"].shape == (14,)


def test_waiting_sends_no_execute_and_needs_two_consecutive_fresh_model_reads(rig):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    out = []
    thread = threading.Thread(target=lambda: out.append(rig.env.execute(chunk(), source="actor", policy_version=1)))
    thread.start()
    time.sleep(0.6)
    assert thread.is_alive() and rig.worker.executes == 1  # blocked, nothing else sent
    ScriptedWorker.owner = {"owner": "model", "fresh": True, "local_index": 5}
    thread.join(timeout=5)
    assert not thread.is_alive() and out and out[0]["truncated"] is False
    assert rig.worker.executes == 1  # still no extra execute while waiting
    assert rig.env.active is True


@pytest.mark.parametrize(
    "owner",
    [
        {"owner": "model", "fresh": False, "local_index": 3},
        {"owner": "idle", "fresh": True, "local_index": 3},
        {"owner": "unknown", "fresh": False, "local_index": None},
    ],
)
def test_stale_idle_or_unknown_control_never_resumes(rig, owner):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = owner
    rig.env.config["handover_max_wait_s"] = 0.6
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert result["truncated"] is True and result["reason"] == "handover_timeout" and rig.env.active is False


def test_a_flickering_hand_over_does_not_resume(rig):
    ScriptedWorker.script = ["pause"]
    seen = []

    def flicker(payload=None):
        seen.append(1)
        index = len(seen)  # a different segment every read
        return {"available": True, "age_s": 0.0, "control": {"owner": "model", "fresh": True, "local_index": index}}

    rig.env.client.control = flicker
    rig.env.config["handover_max_wait_s"] = 0.8
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert result["reason"] == "handover_timeout" and len(seen) >= 3


def test_an_old_snapshot_age_is_rejected_even_if_it_says_model(rig):
    ScriptedWorker.script = ["pause"]
    rig.env.client.control = lambda: {
        "available": True,
        "age_s": 30.0,
        "control": {"owner": "model", "fresh": True, "local_index": 3},
    }
    rig.env.config["handover_max_wait_s"] = 0.6
    assert rig.env.execute(chunk(), source="actor", policy_version=1)["reason"] == "handover_timeout"


def test_the_operator_ending_the_episode_interrupts_the_wait(rig):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    out = []
    thread = threading.Thread(target=lambda: out.append(rig.env.execute(chunk(), source="actor", policy_version=1)))
    thread.start()
    time.sleep(0.4)
    rig.env.active = False  # operator stop / outcome label
    thread.join(timeout=3)
    assert not thread.is_alive() and out[0]["reason"] == "operator_ended_episode" and out[0]["truncated"] is True


def test_closing_the_environment_interrupts_the_wait(rig):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    out = []
    thread = threading.Thread(target=lambda: out.append(rig.env.execute(chunk(), source="actor", policy_version=1)))
    thread.start()
    time.sleep(0.4)
    rig.env._closed.set()
    thread.join(timeout=3)
    assert not thread.is_alive() and out[0]["reason"] == "shutdown"


def test_the_wait_ends_on_its_own_deadline_when_configured(rig):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    rig.env.config["handover_max_wait_s"] = 0.5
    started = time.monotonic()
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert result["reason"] == "handover_timeout" and 0.4 < time.monotonic() - started < 3.0


def test_a_human_holding_the_arms_may_take_as_long_as_they_like(rig):
    """No overall deadline by default: a long takeover is normal, as long as sync keeps saying `human`."""
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = {"owner": "human", "fresh": True, "local_index": 4}
    rig.env.config.pop("handover_max_wait_s")
    rig.env.config["control_lost_max_s"] = 0.3  # would fire if `human` counted as lost
    out = []
    thread = threading.Thread(target=lambda: out.append(rig.env.execute(chunk(), source="actor", policy_version=1)))
    thread.start()
    time.sleep(1.2)
    assert thread.is_alive() and not out
    ScriptedWorker.owner = {"owner": "model", "fresh": True, "local_index": 5}
    thread.join(timeout=5)
    assert out and out[0]["truncated"] is False and rig.env.active


@pytest.mark.parametrize(
    "owner",
    [
        {"owner": "unknown", "fresh": False, "local_index": None},
        {"owner": "model", "fresh": False, "local_index": 3},
    ],
)
def test_losing_sight_of_who_owns_the_arms_is_a_fault_not_a_long_takeover(rig, owner):
    ScriptedWorker.script = ["pause"]
    ScriptedWorker.owner = owner
    rig.env.config.pop("handover_max_wait_s")
    rig.env.config["control_lost_max_s"] = 0.5
    started = time.monotonic()
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert result["reason"] == "control_lost" and result["truncated"] is True and rig.env.active is False
    assert time.monotonic() - started < 4.0


def test_a_brief_loss_of_the_snapshot_does_not_end_a_takeover(rig):
    ScriptedWorker.script = ["pause"]
    rig.env.config.pop("handover_max_wait_s")
    rig.env.config["control_lost_max_s"] = 1.0
    reads = []

    def unreliable():
        reads.append(1)
        n = len(reads)
        if n <= 3:
            return {"available": False, "reason": "worker_error"}  # a few unreadable snapshots
        return {"available": True, "age_s": 0.0, "control": {"owner": "model", "fresh": True, "local_index": 9}}

    rig.env.client.control = unreliable
    result = rig.env.execute(chunk(), source="actor", policy_version=1)
    assert result["truncated"] is False and rig.env.active is True


def test_mock_chunks_have_execution_fields_without_external_control_evidence(rig):
    env = CobotRLEnvironment({"mode": "mock", "instruction": "fixture", "max_episode_steps": 50})
    env.begin_episode()
    result = env.execute(chunk(3, 0.01), source="vla", policy_version=0)
    assert set(result) == {
        "actions",
        "requested_actions",
        "robot_targets",
        "clipped_steps",
        "rewards",
        "late_reward",
        "terminated",
        "truncated",
        "reason",
        "episode_id",
        "observation",
        "q_eligible",
        "q_reason",
    }
    assert result["q_eligible"] is True and result["q_reason"] == "mock_execution"


def test_external_controller_missing_evidence_cannot_train_the_critic(rig):
    class Plain(ScriptedWorker):
        def request(self, payload):
            out = super().request(payload)
            for key in ("forward_evidence", "control", "hardware_ack"):
                out.pop(key, None)
            return out

    rig.gateway._worker = Plain()
    result = rig.env.execute(chunk(2), source="vla", policy_version=0)
    assert result["q_eligible"] is False and result["q_reason"] == "missing_step_evidence"
    assert result["forward_evidence"] == [] and len(result["actions"]) == 2


def test_external_notices_are_diagnostic_and_cannot_change_control(rig):
    env = rig.env
    env.config["accept_sync_notifications"] = True
    before = (env.active, env.source, env.ready_for_episode, env.steps)
    for action in ("intervention:policy", "intervention:hold", "intervention:hold"):
        assert env.control({"action": action}) == {"ok": True, "notification": action}
    assert env._status["sync_notices"] == 3 and env._status["sync_notice"] == "hold"
    assert (env.active, env.source, env.ready_for_episode, env.steps) == before
    with pytest.raises(ValueError, match="request_id"):
        env.control({"action": "intervention:human"})
    with pytest.raises(ValueError, match="Unsupported training control"):
        env.control({"action": "intervention:policy", "request_id": "operator", "episode_id": env.episode_id})


def test_external_notices_require_opt_in_and_confirmed_controller(rig):
    env = rig.env
    for enabled, controller in ((False, True), (True, False)):
        env.config["accept_sync_notifications"] = enabled
        env._requires_forward_evidence = controller
        with pytest.raises(ValueError, match="request_id"):
            env.control({"action": "intervention:policy"})
    assert "sync_notices" not in env._status


def test_dashboard_bind_failure_releases_the_claimed_session(monkeypatch):
    import socket
    import enactive.training.rl.env_workers.agx_cobot as module

    events = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def health(self):
            return {"protocol_version": 3, "controller_kind": "cobot_sync", "motion_enabled": False}

        def claim(self):
            events.append("claim")

        def release(self):
            events.append("release")

    monkeypatch.setattr(module, "AgxCobotGatewayClient", Client)
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        with pytest.raises(OSError):
            CobotRLEnvironment(
                {
                    "mode": "gateway",
                    "instruction": "fixture",
                    "gateway_url": "http://fixture",
                    "dashboard_port": holder.getsockname()[1],
                    "contract_identity": {"protocol_version": 3},
                    "accept_sync_notifications": True,
                }
            )
        assert events == ["claim", "release"]
