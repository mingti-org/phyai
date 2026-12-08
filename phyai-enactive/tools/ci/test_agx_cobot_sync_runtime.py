"""Offline tests of the worker's cobot_sync mode: a fake ROS graph and a fake cobot.sync forwarder.

Nothing here touches ROS, CAN or a robot.  A pass proves the worker logic against the shared stack's
documented behaviour (checked by test_dagger_sync_shared_contract), not that the real stack behaves so.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.runtime.simulator.agx_cobot import sync_contract as C
from enactive.runtime.simulator.agx_cobot.client import load_agx_cobot_config
from enactive.runtime.simulator.agx_cobot.worker import CobotSafetyError, Ros2CobotRuntime

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2_cobot_sync.yaml"
OWN = "enactive_agx_cobot_rlt_sync"
SYNC = "cobot_dagger_sync"
ARMS = ("left", "right")


# ----------------------------------------------------------------------------------------- fakes
class Graph:
    def __init__(self, enabled=ARMS):
        self.subs, self.pubs = {}, {}
        for arm in ARMS:
            self.subs[C.POLICY_TOPICS[arm]] = [SYNC]
            self.pubs[C.POLICY_TOPICS[arm]] = [OWN] if arm in enabled else []
            self.pubs[C.SHARED_JOINT_TOPICS[arm]] = [SYNC]
            self.pubs[C.RECORD_ACTION_TOPICS[arm]] = [SYNC]
            self.pubs["/puppet/joint_%s" % arm] = ["vendor_%s" % arm]
        self.pubs[C.RECORD_SEGMENT_TOPIC] = [SYNC]

    def node(self):
        infos = lambda names: [NS(node_name=n) for n in names]  # noqa: E731
        return NS(get_subscriptions_info_by_topic=lambda t: infos(self.subs.get(t, [])),
                  get_publishers_info_by_topic=lambda t: infos(self.pubs.get(t, [])),
                  get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: None)))


class Rig:
    """A runtime wired to a fake graph and a fake cobot.sync that forwards (or not) what it receives."""

    def __init__(self, enabled=ARMS, **controller):
        cfg = dict(load_agx_cobot_config(CONFIG).worker_payload())
        cfg["controller"] = dict(cfg["controller"], **controller)
        cfg["enabled_arms"] = list(enabled)
        cfg["publish_hz"] = 180.0
        self.graph = Graph(enabled)
        self.received = []                      # what RLT published: (arm, position, frame_id)
        self.rule = lambda index, arm, position: "forward"
        self.timers = []
        rt = object.__new__(Ros2CobotRuntime)
        rt.np = np
        rt.config = cfg
        rt.enabled_arms = tuple(enabled)
        rt.motion_enabled = True
        rt._motion_authorized = True
        rt._sync_mode, rt._bridge_mode = True, False
        rt._last_published_command = None
        rt._command_owner, rt._command_sequence = "client", 0
        rt._condition = threading.Condition()
        rt._init_sync_state()
        rt._joint_positions = {arm: np.zeros(7) for arm in ARMS}
        rt.node = self.graph.node()
        rt.JointState = lambda: NS(header=NS(stamp=None, frame_id=""), name=[], position=[])
        rt._publishers = {arm: NS(publish=lambda msg, a=arm: self._on_publish(a, msg),
                                  get_subscription_count=lambda: 1) for arm in enabled}
        self.feedback = np.zeros(14)
        stamps = lambda: {"left": time.monotonic(), "right": time.monotonic()}  # noqa: E731
        rt._joint_feedback_snapshot = lambda **kw: (self.feedback.copy(), stamps())
        rt._wait_for_tracking = lambda *a, **kw: (self.feedback.copy(), stamps())
        rt._raise_tracking_error = lambda *a, **kw: None
        self.rt = rt

    # -- fake cobot.sync
    def _on_publish(self, arm, msg):
        position = list(msg.position)
        self.received.append((arm, position, msg.header.frame_id))
        action = self.rule(len(self.received), arm, position)
        echo = lambda pos: self.rt._on_sync_echo(arm, NS(position=list(pos)))  # noqa: E731
        if action == "forward":
            echo(position)
        elif action == "dup":
            echo(position)
            echo(position)
        elif isinstance(action, tuple) and action[0] == "mutate":
            echo(action[1])
        elif isinstance(action, tuple) and action[0] == "delay":
            timer = threading.Timer(action[1], echo, args=(position,))
            self.timers.append(timer)
            timer.start()
        elif action != "drop":
            raise AssertionError("unknown rule %r" % (action,))

    def segment(self, mode, segment_id=1, mirror=1.0):
        self.rt._on_sync_segment(NS(position=[float(mode), float(segment_id), float(mirror), 0, 0, 0, 0]))

    def step(self, value=0.012, **kw):
        target = np.full((1, 14), value)
        for arm in ARMS:
            if arm not in self.rt.enabled_arms:
                target[0, ARMS.index(arm) * 7:(ARMS.index(arm) + 1) * 7] = self.feedback[ARMS.index(arm) * 7:(ARMS.index(arm) + 1) * 7]
        return self.rt.execute(target, **kw)

    def close(self):
        for timer in self.timers:
            timer.join(timeout=2.0)


@pytest.fixture
def rig():
    made = []

    def build(**kw):
        item = Rig(**kw)
        made.append(item)
        item.segment(C.MODE_HUMAN, 0, 0.0)
        item.segment(C.MODE_MODEL, 1, 1.0)
        time.sleep(0.002)                        # the window must start after the segment was seen
        return item
    yield build
    for item in made:
        item.close()


# ----------------------------------------------------------------------------------------- normal path
def test_step_publishes_only_to_enabled_policy_publishers_and_confirms_every_forward(rig):
    r = rig()
    result = r.step()
    assert result["executed_steps"] == 1 and result["published_commands"] == 6 and "paused" not in result
    assert len(r.received) == 12 and {a for a, _, _ in r.received} == set(ARMS)
    assert all(len(p) == 7 and fid.startswith("enactive-rlt-sync:") for _, p, fid in r.received)
    expected = np.full(14, 0.012)
    expected[[6, 13]] = 0.01                              # grippers are limited to 0.01 per step
    np.testing.assert_allclose(result["executed_target"], expected)
    (evidence,) = result["forward_evidence"]
    assert evidence["forward"] == "confirmed" and evidence["hardware_ack"] is False and evidence["commands"] == 6
    assert evidence["window"]["clean"] and result["hardware_ack"] is False
    assert result["control"]["owner"] == "model" and C.chunk_q_eligibility([evidence]) == (True, "ok")


def test_consecutive_steps_have_contiguous_sequences_in_one_segment(rig):
    r = rig()
    evidence = [r.step(0.010 + 0.001 * k)["forward_evidence"][0] for k in range(3)]
    assert [e["seq_first"] for e in evidence] == [1, 7, 13]
    assert C.chunk_q_eligibility(evidence) == (True, "ok")


def test_worker_observation_captures_its_own_control_segment(rig):
    fixture = rig()
    runtime = fixture.rt
    runtime._images = {view: np.zeros((4, 4, 3), dtype=np.uint8) for view in runtime.config["image_topics"]}
    runtime._received_at = {
        key: time.monotonic() for key in ("image:base", "image:left_wrist", "image:right_wrist", "joint:left", "joint:right")
    }

    executed = fixture.step()["forward_evidence"]
    before = runtime.observe()["observation_control"]
    fixture.segment(C.MODE_HUMAN, 1, 0.0)
    after = runtime.observe()["observation_control"]
    assert C.observation_control_verdict(executed, before) == (True, "ok")
    assert C.observation_control_verdict(executed, after) == (False, "next_obs:owner_human")


def test_single_arm_config_publishes_and_tracks_only_that_arm(rig):
    r = rig(enabled=("right",))
    result = r.step()
    assert {a for a, _, _ in r.received} == {"right"} and len(r.received) == 6
    assert result["forward_evidence"][0]["forward"] == "confirmed"


# ----------------------------------------------------------------------------------------- pauses (not faults)
@pytest.mark.parametrize("mode,reason", [(C.MODE_HUMAN, "owner_human"), (C.MODE_IDLE, "owner_idle")])
def test_human_or_idle_owner_pauses_without_publishing_or_latching(rig, mode, reason):
    r = rig()
    r.segment(mode, 1, 0.0)
    r.rt._last_published_command = np.full(14, 0.3)
    result = r.step()
    assert result["paused"] is True and result["pause_reason"] == reason and result["executed_steps"] == 0
    assert r.received == [] and result["forward_evidence"] == [] and len(result["executed_target"]) == 14
    assert r.rt._motion_authorized is True and r.rt._last_published_command is None


def test_unknown_or_stale_heartbeat_pauses(rig):
    r = rig()
    r.rt._sync_tracker.last_seen -= 10.0
    result = r.step()
    assert result["paused"] and result["pause_reason"] == "control_unknown" and r.received == []
    fresh = Rig()
    assert fresh.step()["pause_reason"] == "control_unknown"       # never saw a segment message


def test_takeover_mid_step_pauses_cancels_in_flight_and_stays_locked_until_quiet(rig):
    r = rig(resync_quiet_s=0.05)
    r.rt._last_published_command = np.full(14, 0.3)

    def rule(index, arm, position):
        if index == 5:                                  # sync flips to human just before this arrives
            r.segment(C.MODE_HUMAN, 1, 0.0)
        return "drop" if index >= 5 else "forward"
    r.rule = rule
    result = r.step()
    assert result["paused"] and result["pause_reason"] == "control_changed_mid_step"
    assert result["executed_steps"] == 0 and r.rt._last_published_command is None
    (evidence,) = result["forward_evidence"]
    assert evidence["forward"] != "confirmed" and C.chunk_q_eligibility([evidence])[0] is False
    assert r.rt._sync_ledger.desynced == "cancelled_in_flight" and r.rt._motion_authorized is True
    published = len(r.received)
    assert r.step()["pause_reason"] == "owner_human" and len(r.received) == published


def test_handback_resumes_from_feedback_not_from_the_old_anchor_and_after_quiet(rig):
    r = rig(resync_quiet_s=0.05)
    r.rule = lambda i, a, p: (r.segment(C.MODE_HUMAN, 1, 0.0), "drop")[1] if i == 5 else ("drop" if i > 5 else "forward")
    assert r.step()["paused"]
    r.rule = lambda i, a, p: "forward"
    r.segment(C.MODE_MODEL, 2, 1.0)
    r.feedback[:] = 0.04                                 # the human left the arms elsewhere
    first = r.step(0.045)
    assert first["paused"] and first["pause_reason"] == "ledger_resync_pending"
    time.sleep(0.07)
    r.received.clear()
    result = r.step(0.045)
    assert "paused" not in result and result["forward_evidence"][0]["forward"] == "confirmed"
    first_command = r.received[0][1]
    assert max(abs(v - 0.04) for v in first_command) < 0.02   # interpolates from live feedback, not from 0.3


def test_takeover_during_the_final_confirmation_wait_is_a_pause_not_a_fault(rig):
    r = rig(echo_timeout_s=0.05)

    def rule(index, arm, position):
        if index == 11:
            r.segment(C.MODE_HUMAN, 1, 0.0)
        return "drop" if index >= 11 else "forward"
    r.rule = rule
    result = r.step()
    assert result["paused"] and result["pause_reason"] == "control_changed_mid_step"
    assert r.rt._motion_authorized is True and r.rt._sync_ledger.desynced
    assert result["forward_evidence"][0]["forward"] != "confirmed"


@pytest.mark.parametrize("echo_index", [3, 11])
@pytest.mark.parametrize("within_budget", [True, False])
def test_echo_before_handover_label_uses_original_deadline(rig, monkeypatch, echo_index, within_budget):
    runtime = rig(echo_timeout_s=0.1)
    clock = NS(now=time.monotonic())

    def advance(seconds):
        clock.now += seconds

    monkeypatch.setattr(
        "enactive.runtime.simulator.agx_cobot.worker.time",
        NS(monotonic=lambda: clock.now, sleep=advance),
    )

    def deliver_segment(timeout=None):
        assert len(runtime.received) == echo_index + 1
        assert timeout == pytest.approx(runtime.rt._sync_step_started + 0.1 - clock.now)
        advance(timeout / 2 if within_budget else timeout + 0.001)
        runtime.segment(C.MODE_HUMAN, 1, 0.0)
        return True

    def mismatch(index, arm, position):
        if index == echo_index:
            altered = list(position)
            altered[0] += 0.01
            return "mutate", altered
        return "forward"

    monkeypatch.setattr(runtime.rt._condition, "wait", deliver_segment)
    runtime.rule = mismatch
    if within_budget:
        result = runtime.step()
        assert result["paused"] and result["pause_reason"] == "control_changed_mid_step"
        assert result["executed_steps"] == 0 and runtime.rt._motion_authorized is True
        assert not C.chunk_q_eligibility(result["forward_evidence"])[0]
    else:
        with pytest.raises(CobotSafetyError, match="not confirmed|refuses to publish"):
            runtime.step()
        assert not runtime.rt._motion_authorized
        assert runtime.rt._sync_tracker.owner(clock.now) == C.OWNER_HUMAN
    assert len(runtime.received) == echo_index + 1
    assert runtime.rt._last_published_command is None


# ----------------------------------------------------------------------------------------- faults (ambiguity)
def _assert_fault_without_retry(r, publishes):
    with pytest.raises(CobotSafetyError) as raised:
        r.step()
    assert raised.value.reason == "controller_disconnected"
    assert len(r.received) == publishes and r.rt._motion_authorized is False
    assert r.rt._last_published_command is None and r.rt._sync_ledger.desynced
    with pytest.raises(RuntimeError, match="not authorized"):
        r.step()
    assert len(r.received) == publishes                  # nothing was retried or re-sent


def test_one_arm_never_echoed_while_the_model_still_owns_the_arms_is_a_fault(rig):
    r = rig(echo_timeout_s=0.05)
    r.rule = lambda i, arm, p: "drop" if (arm == "right" and i > 6) else "forward"
    _assert_fault_without_retry(r, 12)


def test_echo_with_different_values_is_a_fault(rig):
    r = rig(echo_timeout_s=0.05)

    def rule(index, arm, position):
        if index == 3:
            bad = list(position)
            bad[3] += 1e-3
            return ("mutate", bad)
        return "forward"
    r.rule = rule
    # The mismatch (publish #3, command 2) locks the ledger at once, so the very next command is never
    # published: 4 messages in total, not the 12 a full step would have sent.
    _assert_fault_without_retry(r, 4)


def test_duplicate_echo_is_a_fault(rig):
    r = rig(echo_timeout_s=0.05)
    r.rule = lambda i, arm, p: "dup" if i == 11 else "forward"
    _assert_fault_without_retry(r, 12)


def test_echo_later_than_the_budget_is_a_fault(rig):
    r = rig(echo_timeout_s=0.05)
    r.rule = lambda i, arm, p: ("delay", 0.30) if i == 12 else "forward"
    _assert_fault_without_retry(r, 12)


def test_sync_restart_between_steps_resets_anchor_and_breaks_chunk_eligibility(rig):
    r = rig()
    first = r.step()
    assert r.rt._last_published_command is not None
    r.rt._last_published_command = np.full(14, 0.3)      # distinctive anchor
    r.segment(C.MODE_MODEL, 0, 0.0)                      # segment_id went backwards: sync restarted
    second = r.step()
    assert "paused" not in second
    evidence = [first["forward_evidence"][0], second["forward_evidence"][0]]
    assert evidence[0]["window"]["local_index"] != evidence[1]["window"]["local_index"]
    assert C.chunk_q_eligibility(evidence) == (False, "sequence_gap") or \
        C.chunk_q_eligibility(evidence) == (False, "crosses_segment_boundary")
    assert max(abs(v) for v in second["executed_target"]) < 0.05    # not dragged toward the old 0.3 anchor


# ----------------------------------------------------------------------------------------- graph ownership
def _second_publisher_on_left_policy(g):
    g.pubs[C.POLICY_TOPICS["left"]] = [OWN, "colleague_client"]


@pytest.mark.parametrize("mutate", [
    _second_publisher_on_left_policy,
    lambda g: g.pubs.__setitem__(C.SHARED_JOINT_TOPICS["right"], [SYNC, "someone_else"]),
    lambda g: g.pubs.__setitem__(C.SHARED_JOINT_TOPICS["right"], [OWN]),
    lambda g: g.subs.__setitem__(C.POLICY_TOPICS["right"], []),
    lambda g: g.subs.__setitem__(C.POLICY_TOPICS["right"], ["not_sync"]),
    lambda g: g.pubs.__setitem__(C.RECORD_ACTION_TOPICS["left"], [SYNC, "x"]),
    lambda g: g.pubs.__setitem__(C.RECORD_SEGMENT_TOPIC, []),
    lambda g: g.pubs.__setitem__("/puppet/joint_left", ["vendor_a", "vendor_b"]),
    lambda g: g.pubs.__setitem__("/puppet/joint_right", []),
], ids=["second_policy_publisher", "extra_joint_publisher", "we_publish_joint", "no_sync_subscriber",
        "wrong_sync_subscriber", "echo_two_publishers", "segment_missing", "feedback_two", "feedback_none"])
def test_ownership_conflicts_are_faults_before_anything_is_published(rig, mutate):
    r = rig()
    mutate(r.graph)
    with pytest.raises(CobotSafetyError, match="ownership conflict") as raised:
        r.step()
    assert raised.value.reason == "controller_disconnected" and r.received == []
    assert r.rt._motion_authorized is False


def test_a_disabled_arm_must_have_no_publisher_of_ours(rig):
    r = rig(enabled=("right",))
    r.graph.pubs[C.POLICY_TOPICS["left"]] = [OWN]
    with pytest.raises(CobotSafetyError, match="ownership conflict"):
        r.step()


def test_pinned_feedback_node_names_are_enforced(rig):
    r = rig(feedback_node_names={"left": "vendor_left", "right": "vendor_right"})
    assert "paused" not in r.step()
    r.graph.pubs["/puppet/joint_left"] = ["imposter"]
    with pytest.raises(CobotSafetyError, match="ownership conflict"):
        r.step()


# ----------------------------------------------------------------------------------------- authorization / hold
def test_confirm_enabled_is_a_pure_check_that_publishes_and_calls_nothing(rig):
    r = rig()
    r.rt._motion_authorized = False
    r.rt.Trigger = None                                   # any service call would blow up on this
    result = r.rt.confirm_enabled()
    assert result["confirmed"] is True and result["hardware_ack"] is False and result["control"]["owner"] == "model"
    assert r.rt._motion_authorized is True and r.received == []


@pytest.mark.parametrize("mode", [C.MODE_HUMAN, C.MODE_IDLE])
def test_confirm_enabled_refuses_when_the_model_does_not_own_the_arms(rig, mode):
    r = rig()
    r.rt._motion_authorized = False
    r.segment(mode, 1, 0.0)
    with pytest.raises(CobotSafetyError, match="does not give the model control"):
        r.rt.confirm_enabled()
    assert r.rt._motion_authorized is False and r.received == []


def test_confirm_enabled_refuses_a_foreign_graph(rig):
    r = rig()
    r.rt._motion_authorized = False
    r.graph.pubs[C.POLICY_TOPICS["right"]] = [OWN, "colleague_client"]
    with pytest.raises(CobotSafetyError, match="ownership conflict"):
        r.rt.confirm_enabled()


def test_hold_and_revoke_only_stops_our_own_output(rig):
    r = rig()
    r.step()
    published = len(r.received)
    r.rt.Trigger = None
    result = r.rt.hold_and_revoke()
    assert result == {"held": False, "authorized": False, "output_paused": True,
                      "cancelled_in_flight": 0, "hardware_ack": False}
    assert r.rt._motion_authorized is False and r.rt._last_published_command is None
    assert r.rt.hold()["held"] is False and len(r.received) == published


def test_revoke_cancels_unconfirmed_commands(rig):
    r = rig()
    r.rt._sync_ledger.publish(time.monotonic(), {arm: [0.0] * 7 for arm in ARMS})
    assert r.rt.hold_and_revoke()["cancelled_in_flight"] == 1
    assert r.rt._sync_ledger.desynced == "cancelled_in_flight"


# ----------------------------------------------------------------------------------------- structure
def test_worker_finds_the_contract_when_run_as_a_standalone_script_directory():
    """In production the worker is launched as a script: its directory is sys.path[0], no parent package."""
    import subprocess

    directory = str(ROOT / "enactive" / "runtime" / "simulator" / "agx_cobot")
    # the worker reroutes sys.stdout to stderr on import (stdout carries its binary protocol): use the original
    code = ("import sys; sys.path.insert(0, %r); import worker as w; c = w.sync_contract; "
            "print(c.__name__, c.SYNC_CONTRACT_VERSION, w.__package__ == '', file=sys.__stdout__)" % directory)
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd="/")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["enactive.runtime.simulator.agx_cobot.sync_contract", "1", "True"]






class _Recorder:
    def __init__(self):
        self.publishers, self.subscriptions, self.clients, self.timers = [], [], [], []

    def create_publisher(self, _type, topic, _depth):
        self.publishers.append(topic)
        return NS(publish=lambda m: None, get_subscription_count=lambda: 1)

    def create_subscription(self, _type, topic, _cb, _qos, callback_group=None):
        self.subscriptions.append(topic)
        return object()

    def create_client(self, _type, topic, callback_group=None):
        self.clients.append(topic)
        return object()

    def create_timer(self, period, _cb, callback_group=None):
        self.timers.append(period)
        return object()

    def get_clock(self):
        return NS(now=lambda: NS(to_msg=lambda: None))


def test_real_constructor_wires_only_policy_publishers_and_no_service_clients_or_timers(monkeypatch):
    recorder = _Recorder()
    modules = {
        "rclpy": NS(init=lambda args=None: None, create_node=lambda name: recorder, ok=lambda: False,
                    shutdown=lambda: None),
        "rclpy.callback_groups": NS(MutuallyExclusiveCallbackGroup=lambda: object()),
        "rclpy.executors": NS(MultiThreadedExecutor=lambda num_threads=1: NS(
            add_node=lambda node: None, spin=lambda: None, shutdown=lambda timeout_sec=0: None)),
        "rclpy.qos": NS(qos_profile_sensor_data=object()),
        "sensor_msgs": NS(), "sensor_msgs.msg": NS(Image=object, JointState=object),
        "std_srvs": NS(), "std_srvs.srv": NS(Trigger=object),
        "std_msgs": NS(), "std_msgs.msg": NS(String=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    cfg = dict(load_agx_cobot_config(CONFIG).worker_payload())
    runtime = Ros2CobotRuntime(cfg, True, np, initially_armed=False)
    assert runtime._sync_mode and runtime._motion_authorized is False
    assert sorted(recorder.publishers) == sorted(C.POLICY_TOPICS.values())
    assert recorder.clients == [] and recorder.timers == []
    assert runtime._confirm_enabled_clients is None
    expected = set(C.RECORD_ACTION_TOPICS.values()) | {C.RECORD_SEGMENT_TOPIC}
    assert expected <= set(recorder.subscriptions)
    assert not any(t.startswith("/split_bridge") or t.endswith("confirm_enabled_srv") for t in recorder.subscriptions)
