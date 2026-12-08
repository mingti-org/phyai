"""CPU regression for the Habitat-only endpoint STOP / native yaw contract."""

from __future__ import annotations

import importlib.util
import ast
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.runtime.inference.navigation.action_execution import (
    build_model_action_plan,
    trajectory_endpoint_requests_stop,
)
from enactive.runtime.client.deploy import run_one_episode
from enactive.runtime.simulator.base import EpisodeSpec, navigation_stop_policy
from enactive.runtime.simulator.habitat import HabitatAdapter, HabitatSimulatorClient
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.habitat_utils import trajectory_to_discrete_actions_close_to_goal
from tools.ci.habitat_test_support import HABITAT_EVALUATOR, HABITAT_HTTP_CLIENT, habitat_client_method


SPEC = importlib.util.spec_from_file_location(
    "habitat_action_contract", HABITAT_EVALUATOR / "canonical_action.py",
)
client = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(client)
def _response(yaw, *, xy=0.0, horizon=8, forced_stop=None):
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[0] = [xy, 0.0, 0.0, yaw]
    plan = build_model_action_plan(
        chunk, trajectory_representation="step_delta", nominal_execute_horizon=horizon,
        single_step_student=False,
    )
    endpoint = plan.planning_trajectory[-1]
    stop = trajectory_endpoint_requests_stop(
        float(np.linalg.norm(endpoint[:2])), float(endpoint[3]),
        motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25,
    )
    return {
        "schema_version": 2, "control_mode": "continuous", "stop": stop if forced_stop is None else forced_stop,
        "action_horizon": 16, "valid_action_dim": 4,
        "execution_semantics": "canonical_relative_v1",
        "action_format": "relative_delta_xyzyaw", "action_unit": {"xyz": "m", "yaw": "deg"},
        "continuous_action": plan.full_chunk.tolist(), "chunk_execute_horizon": horizon,
    }


@pytest.mark.parametrize("yaw", [0.0, 5.0, -5.0, 7.5, -7.5])
def test_non_executable_net_rotation_keeps_stop(yaw):
    response = _response(yaw)
    assert response["stop"]
    assert client.habitat_actions_from_response(response) == [0]


@pytest.mark.parametrize("yaw,expected", [(10, [2]), (-10, [3]), (45, [2]*3), (-45, [3]*3)])
@pytest.mark.parametrize("xy", [0.0, 0.15])
def test_executable_net_rotation_survives_server_and_both_clients(yaw, expected, xy):
    response = _response(yaw, xy=xy)
    diagnostics = {}
    assert not response["stop"]
    assert client.habitat_actions_from_response(response, diagnostics=diagnostics) == expected
    assert diagnostics["native_actions"] == expected
    assert not diagnostics["forward_fallback"]
    trajectory = client.canonical_response_to_trajectory(response)
    adapter = object.__new__(HabitatAdapter)
    assert adapter.trajectory_to_actions(trajectory, max_actions=8) == expected
    assert trajectory_to_discrete_actions_close_to_goal(
        trajectory, yaw_unit="degree", max_actions=8, final_yaw_alignment_distance_m=0.25,
    ) == expected


def test_budget_and_explicit_stop_are_preserved():
    assert client.habitat_actions_from_response(_response(45, horizon=1)) == [2]
    assert client.habitat_actions_from_response(_response(45, forced_stop=True)) == [0]
    assert client.habitat_actions_from_response({"stop": True}) == [0]


def test_forward_fallback_is_observable_and_unchanged():
    diagnostics = {}
    assert client.habitat_actions_from_response(
        _response(5, forced_stop=False), diagnostics=diagnostics,
    ) == [1]
    assert diagnostics["native_actions"] == []
    assert diagnostics["forward_fallback"]


def test_client_without_yaw_contract_keeps_distance_only_stop():
    assert trajectory_endpoint_requests_stop(0.15, 45, threshold_m=0.25)
    assert not trajectory_endpoint_requests_stop(0.26, 45, threshold_m=0.25)


def test_yaw_wrap_distance_boundary_and_missing_endpoint():
    for yaw in (360, 367.5, -367.5):
        assert trajectory_endpoint_requests_stop(0.25, yaw, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)
    assert not trajectory_endpoint_requests_stop(0.25, 370, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)
    assert not trajectory_endpoint_requests_stop(None, None, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)
    assert not trajectory_endpoint_requests_stop(0.251, 0, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)


def test_later_horizon_rotation_does_not_affect_h8_stop():
    response = _response(0)
    response["continuous_action"][8][3] = 45
    assert response["stop"]
    assert client.canonical_response_to_trajectory(response)[-1, 3] == 0


def test_shared_planner_default_not_changed_for_dagger():
    trajectory = np.array([[0., 0., 0., 0.], [0.15, 0., 0., 45.]])
    assert trajectory_to_discrete_actions_close_to_goal(trajectory, yaw_unit="degree") == []


def test_longer_translation_unchanged():
    response = _response(0, xy=1.0)
    assert not response["stop"]
    assert client.habitat_actions_from_response(response) == [1, 1, 1, 1]


def test_builtin_environment_executes_short_move_yaw_without_forward():
    environment = object.__new__(HabitatSimulatorClient)
    executed = []
    environment._env = SimpleNamespace(episode_over=False, step=lambda action: executed.append(action) or {})
    environment._calls = 0
    environment.max_act_calls = 100
    environment._done = False
    environment._append_client_trajectory_pose = lambda: None
    environment._append_video_frame = lambda: None
    environment.metrics = lambda: {}
    environment.apply_actions(_response(45, xy=0.15))
    assert executed == [2, 2, 2]
    assert [item["action"] for item in environment._last_action_trace] == executed


@pytest.mark.parametrize("success", [False, True])
def test_deploy_stop_applies_native_action_before_scoring_and_ack(tmp_path, monkeypatch, success):
    environment = HabitatSimulatorClient(config_path="")
    native_actions = []
    acknowledgements = []
    environment._env = SimpleNamespace(
        episode_over=False,
        step=lambda action: native_actions.append(action) or {},
        get_metrics=lambda: {"success": np.float32(success and native_actions == [0])},
    )
    monkeypatch.setattr(environment, "get_observation", lambda: {
        "rgb": np.zeros((8, 8, 3), dtype=np.uint8),
        "episode_id": "fixed", "scene_id": "room", "step_id": 0,
    })
    policy = SimpleNamespace(
        act=lambda observation: {"stop": True},
        end_episode=lambda **event: acknowledgements.append(event) or {"ok": True},
    )

    result = run_one_episode(
        environment, policy, tmp_path, spec=EpisodeSpec("fixed", "stop", "room"), episode_index=0,
    )

    assert native_actions == [0]
    assert result["end_reason"] == "model_stop"
    assert result["steps"][-1]["action_execution_status"] == "completed"
    assert result["success"] is success
    event, = acknowledgements
    assert event["observation"]["task_success"] is success


def test_http_payload_identifies_habitat_without_changing_noise_identity(tmp_path):
    # Execute the real payload method without importing the GPU simulator/UI.
    tree = ast.parse(HABITAT_HTTP_CLIENT.read_text(encoding="utf-8"))
    method = habitat_client_method(tree, "_prepare_observation_payload")
    scope = {"np": np, "CLIENT_CAPABILITIES": client.CLIENT_CAPABILITIES}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(HABITAT_HTTP_CLIENT), "exec"), scope)
    observation = {
        "gps": [0., 0.], "yaw": [0.], "camera_height": [1.5],
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
        "episode_id": "928", "scene_id": "TbHJrupSAjP", "step_id": 16,
    }
    payload = scope["_prepare_observation_payload"](None, observation)
    assert payload["backend"] == "habitat"
    tolerance, preserve = navigation_stop_policy(payload)
    assert (tolerance, preserve) == (7.5, True)
    assert not trajectory_endpoint_requests_stop(0.0, 8.0, threshold_m=.25,
        motion_yaw_tolerance_deg=tolerance, preserve_net_yaw=preserve)
    assert "backend" not in observation
    adapter = CanonicalAdapter(debug_dir_fallback=tmp_path)
    old_payload = {key: value for key, value in payload.items() if key != "backend"}
    old = adapter.parse_request({"observation": old_payload})
    new = adapter.parse_request({"observation": payload})
    for key in ("task_type", "split", "episode_id", "scene_id", "step_id"):
        assert getattr(old, key) == getattr(new, key)
    assert adapter.name == "canonical"
