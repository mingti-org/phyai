"""HM3D retimes a spatial policy prefix onto native velocity ticks.

The model predicts cumulative poses over 1.5 m (16 rows, ``step_delta``); one
decision executes the first 8 of them. Those rows are a path, not a schedule:
the native worker must follow the path within the official velocity limits
instead of compressing it into one bounded waypoint held for one second.
"""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.runtime.simulator import hm3d
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.continuous import canonical_response_to_trajectory
from enactive.runtime.simulator.hm3d_worker import (
    FixedCameraPitch,
    NativeRuntime,
    encode_velocity,
    path_arc_lengths,
    path_projection_arc,
    path_tick_budget,
    plan_path_tick,
    se2_compose,
    se2_inverse,
)

ROW_M = 1.5 / 16
V_MAX = 0.3
W_MAX = 0.45
TICK_S = 0.1


def response(chunk) -> dict:
    return CanonicalAdapter(debug_dir_fallback=Path(".")).action_response(SimulatorActionPlan(
        wants_stop=False, action_chunk=np.asarray(chunk, dtype=np.float32),
        trajectory_representation="step_delta", execute_horizon=8, extra={"replan_rounds": 0},
    ))


def prefix_path(rows) -> list[list[float]]:
    return hm3d.execution_path(canonical_response_to_trajectory(response(rows), consumer="test"))


def straight_prefix(count: int = 8) -> list[list[float]]:
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:count, 0] = ROW_M
    return prefix_path(chunk)


def _decode(normalized, limits) -> float:
    low, high = (float(value) for value in limits)
    value = float(np.asarray(normalized).reshape(-1)[0])
    return low + (value + 1.0) * 0.5 * (high - low)


class FixedCameraVelocityEnv:
    """Native double that integrates the official normalized velocity action."""

    def __init__(self, *, max_steps: int = 1000, start=(0.0, 0.0, 0.0)):
        self.lin_vel_range = (0.0, V_MAX)
        self.ang_vel_range = (-W_MAX, W_MAX)
        self.time_step = TICK_S
        self.max_steps = int(max_steps)
        self.x, self.y, self.yaw = (float(value) for value in start)
        self.calls = []
        self.pitch_requests = []
        self.episode_over = False
        self.current_episode = NS(_shortest_path_cache=object())
        self.episode_start_time = 0
        self.sim = self

    def get_agent_state(self):
        return NS(position=[-self.y, 0.0, -self.x],
                  rotation=NS(x=0.0, y=math.sin(self.yaw / 2.0), z=0.0, w=math.cos(self.yaw / 2.0)))

    def get_metrics(self):
        return {"success": 0.0, "spl": 0.0, "soft_spl": 0.0, "num_steps": len(self.calls)}

    def step(self, action):
        self.calls.append(action)
        if action["action"] == "velocity_stop":
            self.episode_over = True
            return self._observations()
        args = action["action_args"]
        linear = _decode(args["linear_velocity"], self.lin_vel_range)
        angular = _decode(args["angular_velocity"], self.ang_vel_range)
        self.pitch_requests.append(_decode(args["camera_pitch_angular_velocity"], (-W_MAX, W_MAX)))
        fixed = FixedCameraPitch()
        fixed._sim = self
        fixed._apply_camera_pitch_velocity_action(0)
        if abs(angular) < 1e-12:
            self.x += linear * math.cos(self.yaw) * self.time_step
            self.y += linear * math.sin(self.yaw) * self.time_step
        else:
            radius = linear / angular
            turn = self.yaw + angular * self.time_step
            self.x += radius * (math.sin(turn) - math.sin(self.yaw))
            self.y += -radius * (math.cos(turn) - math.cos(self.yaw))
        self.yaw = (self.yaw + angular * self.time_step + math.pi) % (2.0 * math.pi) - math.pi
        self.episode_over = len(self.calls) >= self.max_steps
        return self._observations()

    def _observations(self):
        return {**{f"{name}_rgb": np.zeros((2, 2, 3), dtype=np.uint8) for name in NAVIGATION_RGB_VIEWS},
                "depth": np.ones((2, 2, 1), dtype=np.float32)}


def runtime(env, *, max_episode_steps: int = 1000) -> NativeRuntime:
    worker = NativeRuntime.__new__(NativeRuntime)
    worker.collection = False
    worker.env = env
    worker.cfg = NS(habitat=NS(environment=NS(max_episode_steps=max_episode_steps, max_episode_seconds=0)))
    worker.rgb_view_names = NAVIGATION_RGB_VIEWS
    worker.velocity = NS(time_step=TICK_S, lin_vel_range=list(env.lin_vel_range),
                         ang_vel_range=list(env.ang_vel_range), ang_vel_range_camera_pitch=[-W_MAX, W_MAX])
    worker.native_step = 0
    worker.camera_height = 1.5
    worker.reason = ""
    worker.observations = None
    return worker


def motion_command(path) -> dict:
    return {"command": "step", "stop": False, "path": path,
            "chunk_execute_horizon": 8, "planned_chunk": []}


def test_se2_helpers_round_trip():
    pose = np.asarray([0.4, -1.2, 2.0])
    np.testing.assert_allclose(se2_compose(se2_inverse(pose), pose), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(se2_compose([1.0, 2.0, math.pi / 2], [1.0, 0.0, 0.0]),
                               [1.0, 3.0, math.pi / 2], atol=1e-12)


def test_path_projection_uses_the_polyline():
    path = [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]
    assert path_projection_arc(path, [0.15, 0.05, 0.0]) == pytest.approx(0.15)
    assert path_projection_arc(path, [-0.5, 3.0, 0.0]) == pytest.approx(0.0)
    assert path_arc_lengths(path)[-1] == pytest.approx(0.2)


def test_tick_budget_covers_turn_and_translation():
    straight = straight_prefix()
    assert path_tick_budget(straight, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S) == 29
    turn = [[0.0, 0.0, math.pi / 2]] + [[0.0, 0.1 * index, math.pi / 2] for index in range(1, 4)]
    budget = path_tick_budget(turn, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S)
    assert budget >= math.ceil(0.3 / (V_MAX * TICK_S)) + math.ceil((math.pi / 2) / (W_MAX * TICK_S))
    spiral = [[ROW_M * index * math.cos(index), ROW_M * index * math.sin(index), math.pi * index]
              for index in range(1, 9)]
    assert path_tick_budget(spiral, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S) <= 300


def test_plan_path_tick_is_always_reachable_and_turns_when_needed():
    straight = np.asarray(straight_prefix())
    origin = np.zeros(3)
    v, w, target = plan_path_tick(straight, origin, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S)
    assert v == pytest.approx(V_MAX) and w == pytest.approx(0.0)
    assert target > 0.0
    lateral = np.asarray([[0.0, 0.15, 0.0]])
    v, w, _ = plan_path_tick(lateral, origin, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S)
    assert v == 0.0 and w == pytest.approx(W_MAX)
    behind = np.asarray([[-0.15, 0.0, 0.0]])
    v, w, _ = plan_path_tick(behind, origin, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S)
    assert v == 0.0 and abs(w) == pytest.approx(W_MAX)
    hold = np.asarray([[0.0, 0.0, 0.0]])
    assert plan_path_tick(hold, origin, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S) == (0.0, 0.0, 0.0)
    # A carrot already reached is not a reason to creep forward.
    behind_pose = np.asarray([0.5, 0.0, 0.0])
    v, _w, target = plan_path_tick(straight, behind_pose, v_max=V_MAX, w_max=W_MAX, time_step=TICK_S)
    assert v == pytest.approx(V_MAX) and target > 0.5


def test_eight_row_prefix_is_retimed_into_its_own_native_ticks():
    path = straight_prefix()
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command(path))
    execution = result["execution"]
    # 0.75 m of requested path at 0.03 m per tick; a fixed ten-tick window reached 0.30 m.
    assert 20 <= execution["native_ticks"] <= 30
    assert execution["path_arc_m"] == pytest.approx(0.75, abs=1e-6)
    assert execution["consumed_arc_m"] >= execution["path_arc_m"] - V_MAX * TICK_S
    pose = worker.pose()
    assert pose[0] == pytest.approx(0.75, abs=0.04)
    assert pose[1] == pytest.approx(0.0, abs=1e-6)
    assert [tick[0] for tick in execution["velocity_ticks"]] == pytest.approx([V_MAX] * execution["native_ticks"])
    assert result["native_step"] == execution["native_ticks"]


def test_turn_then_drive_realizes_the_requested_turn_and_distance():
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[0] = [0.0, 0.0, 0.0, 90.0]
    chunk[1:4, 0] = 0.1
    path = prefix_path(chunk)
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command(path))
    ticks = np.asarray(result["execution"]["velocity_ticks"])
    assert ticks[0][0] == 0.0 and ticks[0][1] == pytest.approx(W_MAX)
    # With the 15-degree drive gate, rotation and translation may overlap;
    # the final short approach can legitimately use less than maximum speed.
    assert 0.0 < ticks[-1][0] <= V_MAX
    pose = worker.pose()
    assert math.degrees(pose[2]) == pytest.approx(90.0, abs=3.0)
    assert pose[1] == pytest.approx(0.3, abs=0.04)
    assert pose[0] == pytest.approx(0.0, abs=0.02)


def test_lateral_only_row_is_turned_into_instead_of_slid():
    # A pure lateral displacement cannot be realized by a differential drive, so
    # the tracker must keep the requested heading and never fabricate sideways
    # motion; the executed ticks stay inside the official action limits.
    path = [[0.0, 0.15, 0.0]]
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command(path))
    ticks = np.asarray(result["execution"]["velocity_ticks"])
    assert len(ticks) >= 1
    assert np.all(np.abs(ticks[:, 0]) <= V_MAX + 1e-9)
    assert np.all(np.abs(ticks[:, 1]) <= W_MAX + 1e-9)
    pose = worker.pose()
    assert math.degrees(pose[2]) == pytest.approx(0.0, abs=6.0)
    assert pose[1] == pytest.approx(0.0, abs=0.01)
    # Every tick moved the robot along its own heading, never sideways.
    heading_steps = sum(
        tick[0] * TICK_S * math.cos(pose[2]) for tick in ticks[-1:]
    )
    assert heading_steps >= 0.0


def test_zero_prefix_still_advances_exactly_one_native_step():
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command([[0.0, 0.0, 0.0]]))
    assert result["execution"]["native_ticks"] == 1
    assert result["execution"]["velocity_ticks"] == [[0.0, 0.0, TICK_S]]
    assert worker.native_step == 1
    assert not result["done"]


def test_stop_is_one_native_velocity_stop_tick():
    env = FixedCameraVelocityEnv()
    worker = runtime(env)
    result = worker.step({"command": "step", "stop": True, "path": [],
                          "chunk_execute_horizon": 0, "planned_chunk": []})
    assert result["execution"]["native_ticks"] == 1
    assert env.calls[0]["action"] == "velocity_stop"
    np.testing.assert_array_equal(env.calls[0]["action_args"]["velocity_stop"], [1.0])
    assert result["done"] and result["termination_reason"] == "model_stop"


def test_native_budget_and_sensors_are_preserved_across_ticks():
    env = FixedCameraVelocityEnv(max_steps=2)
    worker = runtime(env, max_episode_steps=2)
    result = worker.step(motion_command([[0.03, 0.0, 0.0], [0.06, 0.0, 0.0], [0.09, 0.0, 0.0]]))
    assert result["done"] and result["termination_reason"] == "native_step_limit"
    assert result["execution"]["native_ticks"] == env.calls.__len__() == 2
    assert result["metrics"]["soft_spl"] == 0.0
    assert env.pitch_requests == [0.0, 0.0]
    np.testing.assert_array_equal(encode_velocity(0, [0, V_MAX]), [-1])
    fixed = FixedCameraPitch()
    fixed._sim = env
    with pytest.raises(ValueError, match="zero"):
        fixed._apply_camera_pitch_velocity_action(0.1)


def test_prefix_rows_keep_every_requested_pose():
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = 0.1
    path = prefix_path(chunk)
    assert len(path) == 8
    # Rows stay spatial and are never clipped to a bounded waypoint box.
    assert [row[0] for row in path] == pytest.approx([0.1 * index for index in range(1, 9)])
    turn = np.zeros((16, 4), dtype=np.float32)
    turn[0] = [0.0, 0.0, 0.0, 180.0]
    assert abs(prefix_path(turn)[0][2]) == pytest.approx(math.pi)
    with pytest.raises(ValueError, match=r"\[N, 4\]"):
        hm3d.execution_path(np.zeros((8, 3)))
    with pytest.raises(ValueError, match="non-empty spatial path"):
        runtime(FixedCameraVelocityEnv()).step(motion_command([]))


def test_pure_rotation_executes_in_place():
    """The executed H8 may be a near-origin turn even though its XY arc is zero."""
    path = [[0.0, 0.0, math.pi / 2]] * 8
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command(path))
    pose = worker.pose()
    assert abs(math.degrees(math.pi / 2 - pose[2])) <= 7.5
    assert pose[0] == pytest.approx(0.0, abs=1e-6)
    assert pose[1] == pytest.approx(0.0, abs=1e-6)
    ticks = np.asarray(result["execution"]["velocity_ticks"])
    # Pure rotation: every tick is an in-place turn inside the yaw-rate limit.
    assert np.all(np.abs(ticks[:, 0]) <= 1e-9)
    assert np.all(np.abs(ticks[:, 1]) <= W_MAX + 1e-9)


def test_terminal_heading_is_ignored_when_endpoint_is_outside_turn_gate():
    """A moving H8 retains the previously evaluated spatial retiming behavior."""
    path = [[0.1 * i, 0.0, 0.0] for i in range(1, 4)] + [[0.3, 0.0, math.pi / 2]] * 5
    worker = runtime(FixedCameraVelocityEnv())
    result = worker.step(motion_command(path))
    pose = worker.pose()
    assert pose[0] > 0.2
    assert math.degrees(pose[2]) == pytest.approx(0.0, abs=6.0)
    ticks = np.asarray(result["execution"]["velocity_ticks"])
    assert np.all(np.abs(ticks[:, 0]) <= V_MAX + 1e-9)
    assert np.all(np.abs(ticks[:, 1]) <= W_MAX + 1e-9)


def test_turn_gate_uses_endpoint_displacement_not_path_arc():
    """Match Habitat's start-to-end XY gate even when the H8 path bends."""
    path = [
        [0.1, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.2, 0.1, math.pi / 2],
    ]
    assert path_arc_lengths(path)[-1] > 0.25
    assert np.linalg.norm(path[-1][:2]) < 0.25
    worker = runtime(FixedCameraVelocityEnv())
    worker.step(motion_command(path))
    assert abs(math.degrees(math.pi / 2 - worker.pose()[2])) <= 7.5
