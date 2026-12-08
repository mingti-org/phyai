"""CPU contracts for navigation yaw, without loading the simulators."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from enactive.core.geometry.action import (
    CONTINUOUS_YAW_ZERO_TOLERANCE_DEG,
    bounded_se2_command_from_spatial_trajectory,
)
from enactive.runtime.inference.navigation.action_execution import (
    build_model_action_plan,
    trajectory_endpoint_requests_stop,
)
from enactive.runtime.simulator.base import EpisodeSpec, NAVIGATION_RGB_VIEWS, SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.continuous import canonical_continuous_response_fields, canonical_response_to_trajectory
from enactive.runtime.simulator.evtbench import EVTBenchSimulatorClient, canonical_trajectory_to_evt_command
from enactive.runtime.simulator.ue import UEAdapter, UESimulatorClient


ROOT = Path(__file__).resolve().parents[2]
NAVBENCH_ROOT = ROOT / "benchmarks/UE-Navigation-Benchmark"
HAS_NAVBENCH_SOURCE = (NAVBENCH_ROOT / "configs/benchmark/profiles/navbench-standard.json").is_file()
CONTROL = dict(ctrl_freq=40.0, longitudinal_speed=15.0, lateral_speed=10.0, angular_speed=6.28)


def _plan(yaw, xy=0.0, horizon=8):
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[0] = [xy, 0.0, 0.0, yaw]
    return build_model_action_plan(
        chunk,
        trajectory_representation="step_delta",
        nominal_execute_horizon=horizon,
        single_step_student=False,
    )


@pytest.mark.parametrize("distance,yaw,stop", [
    (0., 0., True), (.25, 7.5, True), (.25, -7.5, True),
    (.15, 7.501, False), (.15, -7.501, False), (0., 90., False),
    (.251, 0., False), (.25, 367.5, True), (.25, -367.501, False),
    (.1, None, False),
])
def test_declared_yaw_stop_requires_near_endpoint_and_small_net_turn(distance, yaw, stop):
    assert trajectory_endpoint_requests_stop(distance, yaw, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=.25) == stop


def test_insight_stop_uses_prefix_net_turn_not_individual_rows_or_later_horizon():
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:8, 3] = 5.
    plan = build_model_action_plan(chunk, trajectory_representation="step_delta",
                                   nominal_execute_horizon=8, single_step_student=False)
    assert plan.planning_trajectory[-1, 3] == pytest.approx(40.)
    assert not trajectory_endpoint_requests_stop(0., float(plan.planning_trajectory[-1, 3]),
                                                  motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=.25)
    chunk[:8, 3] = 0.
    chunk[8:, 3] = 45.
    plan = build_model_action_plan(chunk, trajectory_representation="step_delta",
                                   nominal_execute_horizon=8, single_step_student=False)
    assert trajectory_endpoint_requests_stop(0., float(plan.planning_trajectory[-1, 3]),
                                              motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=.25)


@pytest.mark.parametrize("xy", [0.0, 0.15, 0.25])
@pytest.mark.parametrize("yaw", [0.01, -0.01, 2.0, -2.0, 5.0, -5.0, 45.0, -45.0, 370.0])
def test_evtbench_server_and_controller_preserve_net_turn(xy, yaw):
    plan = _plan(yaw, xy)
    end = plan.planning_trajectory[-1]
    assert not trajectory_endpoint_requests_stop(
        float(np.linalg.norm(end[:2])),
        float(end[3]),
        motion_yaw_tolerance_deg=CONTINUOUS_YAW_ZERO_TOLERANCE_DEG, preserve_net_yaw=True,
        threshold_m=0.25,
    )
    response = {
        "stop": False,
        "schema_version": 2,
        "control_mode": "continuous",
        "execution_semantics": "canonical_relative_v1",
        "action_horizon": 16,
        "valid_action_dim": 4,
        "action_format": "relative_delta_xyzyaw",
        "action_unit": {"xyz": "m", "yaw": "deg"},
        "continuous_action": plan.full_chunk.tolist(),
        "chunk_execute_horizon": 8,
    }
    command = canonical_trajectory_to_evt_command(
        canonical_response_to_trajectory(response, consumer="test"), **CONTROL
    )
    net_yaw = (yaw + 180.0) % 360.0 - 180.0
    expected = float(np.clip(math.radians(net_yaw), -6.28 / 40, 6.28 / 40))
    assert not command.held
    np.testing.assert_array_equal(command.velocity[:2], [0, 0])
    assert command.velocity[2] == pytest.approx(expected / (6.28 / 40))
    assert command.target_pose[3] == pytest.approx(math.degrees(expected))


@pytest.mark.parametrize("yaw", [0.0, 0.0001, -0.0001, 360.0])
def test_evtbench_zero_and_numeric_residual_hold(yaw):
    plan = _plan(yaw, 0.15)
    end = plan.planning_trajectory[-1]
    assert trajectory_endpoint_requests_stop(0.15, float(end[3]), motion_yaw_tolerance_deg=CONTINUOUS_YAW_ZERO_TOLERANCE_DEG, preserve_net_yaw=True, threshold_m=0.25)
    command = canonical_trajectory_to_evt_command(plan.planning_trajectory, **CONTROL)
    assert command.held
    np.testing.assert_array_equal(command.velocity, [0, 0, 0])


def test_evtbench_numeric_threshold_is_shared_and_later_horizon_is_ignored():
    for sign in [-1, 1]:
        for factor in [0.99, 1.01]:
            yaw = sign * CONTINUOUS_YAW_ZERO_TOLERANCE_DEG * factor
            command = canonical_trajectory_to_evt_command(_plan(yaw).planning_trajectory, **CONTROL)
            stop = trajectory_endpoint_requests_stop(
                0, float(_plan(yaw).planning_trajectory[-1, 3]), motion_yaw_tolerance_deg=CONTINUOUS_YAW_ZERO_TOLERANCE_DEG, preserve_net_yaw=True, threshold_m=0.25
            )
            assert command.held == stop == (factor < 1)
    plan = _plan(0)
    plan.full_chunk[8, 3] = 45
    assert np.all(plan.planning_trajectory[:, 3] == 0)


@pytest.mark.parametrize("yaw", [0.0, 5.0, -5.0, 7.5, -7.5])
def test_hm3d_near_origin_small_yaw_requests_stop(yaw):
    assert trajectory_endpoint_requests_stop(0.25, yaw, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)


@pytest.mark.parametrize("yaw", [7.6, -7.6, 45.0, -45.0])
def test_hm3d_near_origin_executable_turn_survives_stop_gate(yaw):
    assert not trajectory_endpoint_requests_stop(0.25, yaw, motion_yaw_tolerance_deg=7.5, preserve_net_yaw=True, threshold_m=0.25)


def test_normal_motion_and_shared_teacher_preview_are_unchanged():
    path = _plan(25, 2).planning_trajectory
    old = bounded_se2_command_from_spatial_trajectory(path, **CONTROL)
    new = canonical_trajectory_to_evt_command(path, **CONTROL)
    np.testing.assert_array_equal(old.velocity, new.velocity)
    assert old.selected_row == new.selected_row
    # Teacher-side clearance preview is outside this policy-execution repair.
    assert bounded_se2_command_from_spatial_trajectory(_plan(45).planning_trajectory, **CONTROL).held


@pytest.mark.parametrize("tolerance", [1.0, 3.0, 5.0])
def test_ue_uses_declared_follower_tolerance(tolerance):
    for yaw in [0.0, tolerance, -tolerance]:
        assert trajectory_endpoint_requests_stop(
            0.15, yaw, preserve_net_yaw=True, threshold_m=0.25, motion_yaw_tolerance_deg=tolerance
        )
    for yaw in [tolerance + 0.1, -tolerance - 0.1, 45.0, -45.0]:
        assert not trajectory_endpoint_requests_stop(
            0.15, yaw, preserve_net_yaw=True, threshold_m=0.25, motion_yaw_tolerance_deg=tolerance
        )
    assert not trajectory_endpoint_requests_stop(
        0.251, 0, preserve_net_yaw=True, threshold_m=0.25, motion_yaw_tolerance_deg=tolerance
    )


@pytest.mark.parametrize("tolerance", [None, True, 0, -1, float("nan"), float("inf"), 180])
def test_ue_missing_or_invalid_tolerance_does_not_silently_use_habitat(tolerance):
    with pytest.raises(ValueError, match="motion_yaw_tolerance_deg"):
        trajectory_endpoint_requests_stop(0, 45, preserve_net_yaw=True, threshold_m=0.25, motion_yaw_tolerance_deg=tolerance)


@pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out")
def test_direct_ue_adapter_reads_the_native_profile(tmp_path):
    profile = json.loads(
        (ROOT / "benchmarks/UE-Navigation-Benchmark/configs/benchmark/profiles/navbench-standard.json").read_text()
    )
    adapter = UEAdapter(debug_dir_fallback=tmp_path)
    rgb = {"__numpy__": bytes(12), "dtype": "uint8", "shape": [2, 2, 3]}
    obs = adapter.parse_request(
        {"observation": {"instruction": "Turn left", "episode_id": "static", "step_id": 0, "rgb": rgb}}
    )
    assert obs.raw["backend"] == "ue"
    assert obs.raw["motion_yaw_tolerance_deg"] == profile["yaw_tolerance_deg"]


@pytest.mark.parametrize("pose_format", ["native", "canonical"])
@pytest.mark.parametrize("distance,yaw_factor,expected_stop", [
    (0.0, 0.0, True), (0.25, 1.0, True), (0.25, -1.0, True),
    (0.15, 2.0, False), (0.15, -2.0, False), (0.251, 0.0, False),
])
def test_live_ue_client_declares_follower_tolerance_for_server_stop(
    tmp_path, pose_format, distance, yaw_factor, expected_stop,
):
    profile_path = ROOT / "benchmarks/UE-Navigation-Benchmark/configs/benchmark/profiles/navbench-standard.json"
    if not profile_path.is_file():
        pytest.skip("private NavBench checkout is not available")
    tolerance = float(json.loads(profile_path.read_text())["yaw_tolerance_deg"])
    client = UESimulatorClient(instruction="Turn left", ue_bridge_url="http://unused-ue-bridge")
    # Native bridge observations do not carry the server's execution metadata.
    client._last = {
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
        "episode_id": "ue-live", "scene_id": "scene", "step_id": 0,
        **({"pos_xyz_cm": [0.0, 0.0, 0.0], "yaw_deg": 0.0} if pose_format == "native"
           else {"state_xyzyaw": [0.0, 0.0, 0.0, 0.0]}),
    }
    observation = client.get_observation()
    prepared = client.prepare_observation_for_act(observation)
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request({"observation": prepared})
    assert parsed.raw["backend"] == "ue"
    assert trajectory_endpoint_requests_stop(
        distance, tolerance * yaw_factor, preserve_net_yaw=True, threshold_m=0.25,
        motion_yaw_tolerance_deg=parsed.raw.get("motion_yaw_tolerance_deg"),
    ) is expected_stop
    assert parsed.raw["motion_yaw_tolerance_deg"] == tolerance
    assert "motion_yaw_tolerance_deg" not in client._last


@pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out")
def test_ue_native_follower_requires_position_and_yaw():
    # Source-level coverage only: UE binary/runtime verification is not claimed.
    source = (
        ROOT / "benchmarks/UE-Navigation-Benchmark/ue/Source/NavBenchHost/Private/NavBench/NavAgentComponent.cpp"
    ).read_text()
    assert "if (!bContinuousPositionReached || !bYawReached)" in source
    assert "<= ContinuousYawArrivalToleranceDeg" in source
    assert "ContinuousYawArrivalToleranceDeg = Task.Follower.YawToleranceDeg" in source


def test_explicit_stop_remains_a_stop(tmp_path):
    adapter = CanonicalAdapter(debug_dir_fallback=tmp_path)
    response = adapter.action_response(SimulatorActionPlan(wants_stop=True))
    assert response["stop"] is True


@pytest.mark.parametrize("yaw,stop", [(5, False), (-5, False), (45, False), (-45, False), (0, True), (45, True)])
def test_evtbench_client_executes_one_tick_and_stop_only_holds(tmp_path, yaw, stop):
    class Worker:
        def __init__(self):
            self.calls = []

        def request(self, request):
            self.calls.append(request)
            assert request["command"] == "step"
            vx, vy, omega = request["velocity"]
            assert vx == vy == 0
            # Deterministic no-collision integrator, not a native simulator test.
            return {
                "done": False,
                "metrics": {"facing": 1.0},
                "step": 1,
                "pose_world": [0, 0, 0, omega * CONTROL["angular_speed"] / CONTROL["ctrl_freq"]],
                "rgb_views": {view: np.zeros((2, 2, 3), dtype=np.uint8) for view in NAVIGATION_RGB_VIEWS},
            }

    client = EVTBenchSimulatorClient(
        env_config="stt", env_root=tmp_path, env_python=tmp_path / "python", action_execute_horizon=8
    )
    client._worker = Worker()
    client._control = CONTROL
    client._current_spec = EpisodeSpec(
        "stt_000000", "Follow", "scene", {"artifact_id": "stt_000000", "dataset_index": 0, "official_episode_id": "0"}
    )
    client._initial_world_pose = np.zeros(4)
    client._trajectory = [[0, 0, 0]]
    result = {"stop": stop}
    if not stop:
        result.update(
            canonical_continuous_response_fields(
                _plan(yaw).full_chunk, trajectory_representation="step_delta", execute_horizon=8, consumer="test"
            )
        )
    client.apply_actions(result)
    assert len(client._worker.calls) == client._executed_native_ticks == 1
    assert client._held_action_ticks == int(stop)
    assert not client.is_done()
    vx, vy, omega = client._worker.calls[0]["velocity"]
    assert (omega == 0) == stop
    if not stop:
        assert math.copysign(1, omega) == math.copysign(1, yaw)
        assert abs(omega) <= 1
        assert abs(client.pose_xyyaw()[2]) == pytest.approx(min(abs(yaw), math.degrees(6.28 / 40)))
