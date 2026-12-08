"""Robot authorization and receipts must describe the executed command."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from enactive.runtime.client.dashboard import Dashboard
from enactive.runtime.simulator.agx_cobot.worker import Ros2CobotRuntime
from tools.ci.test_cobot_rl_protocol import FakeWorker, start
from tools.ci.test_cobot_rl_protocol import gateway as gateway


@pytest.mark.parametrize("corruption", ["steps", "target", "feedback", "missing_feedback"])
def test_invalid_execution_receipt_revokes_motion_before_any_retry(gateway, corruption):
    episode = start(gateway, "receipt")
    worker = FakeWorker.instances[0]
    original = worker.request

    def corrupt(payload):
        result = original(payload)
        if payload["command"] == "execute":
            if corruption == "steps":
                result["executed_steps"] = 0
            elif corruption == "target":
                result["executed_target"][0] = np.nan
            elif corruption == "feedback":
                result["feedback_trace"] = [{"positions": [float("inf")] * 14}]
            else:
                result.pop("feedback_trace")
        return result

    worker.request = corrupt
    with pytest.raises((RuntimeError, KeyError)):
        gateway.apply_action(np.zeros(14), episode_id=episode, request_id="once")
    assert gateway.status()["motion_state"] == "fault"
    assert gateway.status()["safety_stop"]
    assert not gateway.status()["episode_active"]
    assert "hold_and_revoke" in worker.commands
    with pytest.raises(RuntimeError):
        gateway.apply_action(np.zeros(14), episode_id=episode, request_id="once")
    assert worker.commands.count("execute") == 1


def test_worker_refuses_execute_until_physical_enable_confirmation():
    runtime = object.__new__(Ros2CobotRuntime)
    runtime.motion_enabled = True
    runtime._motion_authorized = False
    with pytest.raises(RuntimeError, match="not authorized"):
        runtime.execute(np.zeros((1, 14)))


def test_failed_driver_confirmation_does_not_leave_worker_authorized():
    runtime = object.__new__(Ros2CobotRuntime)
    runtime.motion_enabled = True
    runtime._motion_authorized = True
    runtime.enabled_arms = ("left", "right")
    runtime.config = {"observation_timeout_s": 0.01}

    def unavailable(timeout):
        raise RuntimeError("controller unavailable")

    runtime._wait_for_controllers = unavailable
    with pytest.raises(RuntimeError, match="controller unavailable"):
        runtime.confirm_enabled()
    assert not runtime._motion_authorized


def test_gateway_camera_identity_preserves_distinct_worker_pixels(gateway):
    from enactive.runtime.simulator.agx_cobot.gateway_client import AgxCobotGatewayClient
    names = ("base", "left_wrist", "right_wrist")
    response = {"joint_positions": np.arange(14, dtype=np.float32),
                "images": {name: np.full((3, 4, 3), i + 1, dtype=np.uint8) for i, name in enumerate(names)}}
    values = gateway._record_worker_observation(response)
    wire = gateway._frames_of(values)
    observation = AgxCobotGatewayClient.canonical_observation(wire, "test")
    for i, name in enumerate(names):
        np.testing.assert_array_equal(observation["rgb_views"][name], response["images"][name])
        assert observation["rgb_views"][name][0, 0, 0] == i + 1
    np.testing.assert_array_equal(observation["proprio_state"], response["joint_positions"])


def test_dashboard_delegates_operator_control_once_and_blocks_observers():
    calls = []
    dashboard = Dashboard(autostart=False)
    dashboard.set_operator_control_handler(lambda body: calls.append(body) or {"ok": True})
    dashboard.set_training_status({"episode_id": 7, "running": False, "phase": "ready"})
    with TestClient(dashboard._app()) as client:
        request = {"action": "start", "episode_id": 7, "request_id": "start-7"}
        assert client.post("/control", json=request).json() == {"ok": True}
        assert calls == [request]
        assert client.post("/instruction", json={"instruction": "changed"}).status_code == 409
        assert client.get("/state").json()["rl_training"]["episode_id"] == 7
        dashboard.observer_mode = True
        assert client.post("/control", json=request).status_code == 403
        assert calls == [request]
