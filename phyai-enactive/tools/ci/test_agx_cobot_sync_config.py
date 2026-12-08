from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from enactive.runtime.simulator.agx_cobot import sync_contract
from enactive.runtime.simulator.agx_cobot.client import AgxCobotSimulatorClient, load_agx_cobot_config
from enactive.runtime.simulator.agx_cobot.gateway import AgxCobotRltGateway, GatewayConflictError

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2_cobot_sync.yaml"
SPLIT = ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2_split_bridge.yaml"


def variant(tmp_path, edit):
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    edit(data)
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_sync_derives_legacy_policy_command_topics_in_worker_payload(tmp_path):
    resolved = load_agx_cobot_config(CONFIG).worker_payload()
    assert resolved["joint_command_topics"] == sync_contract.POLICY_TOPICS
    legacy = variant(tmp_path, lambda data: data["ros"].update(joint_command_topics=sync_contract.POLICY_TOPICS))
    assert load_agx_cobot_config(legacy).worker_payload() == resolved


def test_sync_preserves_site_joint_names_in_declared_order(tmp_path):
    names = ["shoulder", "arm", "elbow", "roll", "pitch", "yaw", "gripper"]
    path = variant(tmp_path, lambda data: data["ros"].update(joint_names=names))
    assert load_agx_cobot_config(path).worker_payload()["joint_names"] == names
@pytest.mark.parametrize("edit,match", [
    (lambda d: d["ros"].__setitem__("joint_command_topics", {"left": "/joint_left_states", "right": "/joint_right_states"}),
     "must publish only to"),
    (lambda d: d["ros"].__setitem__("joint_command_topics", {"left": "/policy_left_states", "right": "/joint_right_states"}),
     "must publish only to"),
    (lambda d: d["ros"]["joint_state_topics"].update(left="policy_left_states"), "distinct arm feedback"),
    (lambda d: d["ros"]["joint_state_topics"].update(left="/dagger/recording/action_left"), "distinct arm feedback"),
    (lambda d: d["ros"]["joint_state_topics"].update(left="/puppet/joint_right"), "distinct arm feedback"),
    (lambda d: d["ros"]["joint_names"].__setitem__(0, " joint1 "), "seven distinct names"),
    (lambda d: d["ros"].__setitem__("joint_confirm_enable_service_topics",
                                    {"left": "/piper_left/confirm_enabled_srv", "right": "/piper_right/confirm_enabled_srv"}),
     "never confirms or enables"),
    (lambda d: d.__setitem__("bringup", {"probe_timeout_s": 2.0, "startup_timeout_s": 45.0,
                                         "camera_command": ["true"], "joint_command": ["true"]}),
     "bringup must be omitted"),
    (lambda d: d["controller"].__setitem__("hold_service", "/split_bridge/hold_rlt"), "hold_service"),
    (lambda d: d["controller"].__setitem__("operation_can", {"left": "a", "right": "b"}), "operation_can"),
    (lambda d: d["controller"].__setitem__("sync_node_name", ""), "sync_node_name"),
    (lambda d: d["controller"].__setitem__("echo_timeout_s", 0), "echo_timeout_s"),
    (lambda d: d["controller"].__setitem__("segment_stale_s", -1.0), "segment_stale_s"),
    (lambda d: d["controller"].__setitem__("resync_quiet_s", True), "resync_quiet_s"),
    (lambda d: d["controller"].__setitem__("echo_timeout_s", math.inf), "echo_timeout_s"),
    (lambda d: d["controller"].__setitem__("echo_timeout_s", "fast"), "echo_timeout_s"),
    (lambda d: d["controller"].__setitem__("feedback_node_names", {"left": "only_left"}), "feedback_node_names"),
])
def test_loader_rejects_anything_that_could_touch_the_shared_stack(tmp_path, edit, match):
    with pytest.raises(ValueError, match=match):
        load_agx_cobot_config(variant(tmp_path, edit))


def test_pinned_feedback_node_names_are_carried_into_the_worker_payload(tmp_path):
    path = variant(tmp_path, lambda d: d["controller"].__setitem__(
        "feedback_node_names", {"left": "piper_left_ctrl_node", "right": "piper_right_ctrl_node"}))
    assert load_agx_cobot_config(path).worker_payload()["controller"]["feedback_node_names"] == {
        "left": "piper_left_ctrl_node", "right": "piper_right_ctrl_node"}






def test_client_reset_is_refused_in_cobot_sync_before_any_worker_call():
    client = object.__new__(AgxCobotSimulatorClient)
    client.motion_enabled = True
    client.config = NS(controller={"kind": "cobot_sync"})
    client._ensure_worker = lambda: pytest.fail("reset must not reach the worker")
    with pytest.raises(RuntimeError, match="reset belongs to the external operator"):
        client.reset_episode(NS())


def test_client_reset_without_motion_is_untouched_by_the_guard():
    # an observation-only client never moves anything, so the parent's behaviour stays as it was
    client = object.__new__(AgxCobotSimulatorClient)
    client.motion_enabled = False
    client.config = NS(controller={"kind": "cobot_sync"})
    client.reset_episode(NS())


def test_gateway_reset_is_refused_in_cobot_sync_before_taking_any_lock():
    gateway = object.__new__(AgxCobotRltGateway)
    gateway.config = NS(controller={"kind": "cobot_sync"})
    gateway._operation_lock = None            # would raise if the guard did not come first
    with pytest.raises(GatewayConflictError, match="reset belongs to the external operator"):
        gateway.reset_to_startup("r1")
