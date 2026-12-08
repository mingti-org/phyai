"""INSIGHT's model contract, independent of Isaac and private SDK availability."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from enactive.runtime.client.insight import EnactivePolicyDriver, first_control_step
from enactive.runtime.simulator.insight import InsightConfig, relative_state
from enactive.runtime.simulator.continuous import canonical_continuous_response_fields
from enactive.runtime.inference.navigation.action_execution import trajectory_endpoint_requests_stop


@pytest.fixture
def config(tmp_path):
    return InsightConfig.from_dict({
        "episodes_path": "episodes.jsonl", "scene_root": "scenes",
        "camera": {"width": 6, "height": 4, "hfov_deg": 120, "height_m": 1.5,
                   "view_yaw_offsets_deg": {"front": 0, "left": 90, "right": -90, "rear": 180}},
        "control": {"dt_sec": .1, "max_steps": 300, "max_horizontal_step_m": .25, "max_yaw_step_deg": 30},
    }, base_dir=tmp_path)


def test_benchmark_identity_is_derived_and_round_trips_in_resolved_artifacts(tmp_path):
    template = Path(__file__).resolve().parents[2] / "scripts/configs/simulators/insight__current4view.yaml"
    profile = yaml.safe_load(template.read_text())
    profile.update(episodes_path="episodes.jsonl", scene_root="scenes")
    profile["camera"]["view_yaw_offsets_deg"]["left"] = 85.0
    path = tmp_path / "insight.yaml"
    path.write_text(yaml.safe_dump(profile))
    config = InsightConfig.load(path)
    assert config.episodes_path == tmp_path / "episodes.jsonl"
    assert config.camera["view_yaw_offsets_deg"]["left"] == 85.0
    resolved = config.as_dict()
    assert resolved["benchmark"] == "insight-bench-v1@1.0.0"
    assert InsightConfig.from_dict(resolved) == config
    with pytest.raises(ValueError, match="INSIGHT requires benchmark="):
        InsightConfig.from_dict({**resolved, "benchmark": "different-suite"})


@pytest.fixture(autouse=True)
def native_response_shape(monkeypatch):
    # The real native driver return type is exercised by the SDK/Grus integration.
    monkeypatch.setitem(sys.modules, "insight_bench.vln_runtime.policy.client",
                        SimpleNamespace(PolicyResponse=lambda **kwargs: SimpleNamespace(**kwargs)))


def observation(step=0, *, x=10, y=20, z=2, yaw=math.pi/2):
    return SimpleNamespace(frame_id=step, pose=SimpleNamespace(x=x, y=y, z=z, yaw=yaw),
                           rgb_views={name: np.full((4, 6, 3), (value + step) % 256, np.uint8)
                                      for value, name in enumerate(("front", "left", "right", "rear"))})


def chunk(*, k=8):
    values = np.tile([.08, -.04, .5, 12.0], (16, 1))
    return {"stop": False, **canonical_continuous_response_fields(
        values, trajectory_representation="step_delta", execute_horizon=k, consumer="test")}


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def act(self, request):
        self.requests.append(request)
        return next(self.responses)


def driver(config, responses):
    client = Client(responses)
    result = EnactivePolicyDriver(client, config=config, identity={
        "assignment_id": "lease", "env_id": "worker:0:1", "episode_id": "episode-name",
    }, scene_id="scene")
    result.reset("Walk to the door", episode_id="episode-name")
    return result, client


def act(driver, step, **kwargs):
    return driver.act(observation(step, **kwargs), episode_id="episode-name", frame_id=step)


def test_first_control_step_uses_path_arc_instead_of_net_displacement():
    trajectory = np.asarray([
        [.1, 0., 0., 0.],
        [0., 0., 0., 0.],
        [.2, 0., 0., 0.],
    ])
    step = first_control_step(trajectory, max_translation_m=.25, max_yaw_deg=30)
    assert step == pytest.approx([.05, 0., 0., 0.])


def test_first_control_step_limits_pure_turn_without_losing_it():
    step = first_control_step(np.asarray([[0., 0., 0., 45.]]),
                              max_translation_m=.25, max_yaw_deg=30)
    assert step == pytest.approx([0., 0., 0., 30.], abs=1e-7)


@pytest.mark.parametrize("yaw,expected", [(5., "STOP"), (7.5, "STOP"), (8., "WAYPOINT"),
                                        (-8., "WAYPOINT"), (45., "WAYPOINT")])
def test_endpoint_stop_decision_reaches_native_driver_without_swallowing_turn(config, yaw, expected):
    values = np.zeros((16, 4), dtype=np.float32)
    values[0, 3] = yaw
    response = {"stop": trajectory_endpoint_requests_stop(0., yaw, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=.25),
                **canonical_continuous_response_fields(values, trajectory_representation="step_delta",
                                                      execute_horizon=8, consumer="test")}
    policy, _ = driver(config, [response])
    action = act(policy, 0)
    assert action.action_name == expected
    if expected == "WAYPOINT":
        expected_yaw = max(-30., min(30., yaw))
        assert action.waypoint["waypoints"][0]["yaw_rad"] == pytest.approx(math.radians(expected_yaw))


def test_four_views_history_prefix_signed_delta_and_model_frame(config):
    policy, client = driver(config, [chunk(), chunk(), {"stop": True}])
    for step in range(2):
        response = act(policy, step, y=20 + step * .1)
        waypoint = response.waypoint["waypoints"][0]
        assert math.hypot(waypoint["forward_m"], waypoint["lateral_m"]) <= .25
        assert abs(waypoint["yaw_rad"]) <= math.radians(30)
        assert response.extra["source_action"]["planning_horizon"] == 8
        policy.on_action_executed(action_limited=False)
    assert act(policy, 2, y=20.2).action_name == "STOP"
    first, second, third = client.requests
    assert [sample["seq"] for sample in first["history_samples"]] == [0]
    assert [sample["seq"] for sample in second["history_samples"]] == [1]
    assert [sample["seq"] for sample in third["history_samples"]] == [2]
    assert second["state_xyzyaw"] == pytest.approx([.1, 0, 2, 0])
    assert second["history_samples"][-1]["state_xyzyaw"] == pytest.approx(second["state_xyzyaw"])
    assert [int(first["rgb_views"][name][0, 0, 0]) for name in ("front", "left", "right", "rear")] == [0, 1, 2, 3]
    assert first["reset"] is True and second["reset"] is third["reset"] is False
    assert first["split"] == "insight-bench-v1@1.0.0"
    assert second["client_capabilities"]["chunk_execute_horizon"] == 8
    assert second["motion_yaw_tolerance_deg"] == 7.5


def test_limit_replans_from_fresh_observation_without_a_queued_prefix(config):
    policy, client = driver(config, [chunk(), chunk()])
    act(policy, 0)
    policy.on_action_executed(action_limited=True)
    response = act(policy, 1, x=9.9, y=20.2)
    assert len(client.requests) == 2
    assert response.extra["source_action"]["planning_horizon"] == 8
    assert client.requests[0]["request_id"] != client.requests[1]["request_id"]
    for key in ("assignment_id", "env_id", "episode_id"):
        assert client.requests[0][key] == client.requests[1][key]
    assert [s["seq"] for s in client.requests[1]["history_samples"]] == [1]


@pytest.mark.parametrize("change", [{"stop": None}, {"continuous_action": []}, {"chunk_execute_horizon": 3},
                                   {"chunk_execute_horizon": None}, {"action_unit": {"xyz": "cm", "yaw": "deg"}},
                                   {"continuous_action": [[float("nan")] * 4] * 16}])
def test_invalid_protocol_never_yields_a_native_action(config, change):
    policy, _ = driver(config, [{**chunk(), **change}])
    with pytest.raises((ValueError, RuntimeError)):
        act(policy, 0)


def test_episode_origin_matches_server_relative_state_math(config):
    start = observation(yaw=math.radians(30)).pose
    current = observation(x=11, y=20, z=2.2, yaw=math.radians(60)).pose
    state = relative_state(current, start)
    assert state == pytest.approx([math.sqrt(3)/2, -.5, 2.2, 30])
    # The server's input origin is [0,0,z0,0], so its remaining subtraction only changes Z.
    server_relative = state - relative_state(start, start)
    assert server_relative == pytest.approx([math.sqrt(3)/2, -.5, .2, 30])


@pytest.mark.parametrize("stop", [True, False])
def test_finish_records_actual_terminal_observation_without_another_request(config, stop):
    policy, client = driver(config, [{"stop": True} if stop else chunk()])
    act(policy, 0)
    final = observation(0 if stop else 1, x=10.01)
    policy.finish(final, episode_id="episode-name")
    trajectory = policy.end_observation()["client_trajectory_xyyaw_m"]
    assert len(trajectory) == (1 if stop else 2)
    assert trajectory[-1] == pytest.approx([0, -.01, 0])
    assert len(trajectory[-1]) == 3 and len(client.requests) == 1


def test_timeout_after_300_controls_does_not_request_again(config):
    policy, client = driver(config, [chunk()] * 300)
    for step in range(300):
        act(policy, step)
        policy.on_action_executed(action_limited=step == 299)
    policy.finish(observation(300), episode_id="episode-name")
    assert len(client.requests) == 300
    assert len(policy.end_observation()["client_trajectory_xyyaw_m"]) == 301


def test_reset_clears_pending_history_queue_and_origin(config):
    policy, client = driver(config, [chunk(), chunk()])
    act(policy, 0)
    policy.reset("new instruction", episode_id="episode-name")
    act(policy, 0, x=30, y=-10)
    assert len(client.requests) == 2
    assert len(client.requests[-1]["history_samples"]) == 1
    assert client.requests[-1]["state_xyzyaw"] == pytest.approx([0, 0, 2, 0])
