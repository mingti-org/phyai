import copy
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.hm3d_teacher import canonicalize_hm3d_teacher_plan
from enactive.runtime.simulator.hm3d_shadow import assert_pose_matches
from enactive.runtime.simulator.hm3d_worker import NativeRuntime
from tools.ci.test_hm3d_teacher import _plan, _context, _config


def test_reference_anchor_does_not_change_shadow_label():
    p = _plan()
    first = canonicalize_hm3d_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)[0]
    p.update(path_xy=[[99, -99], [-99, 99]], reference_progress_index=999)
    np.testing.assert_array_equal(
        first, canonicalize_hm3d_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)[0]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("main_pose_unchanged", False),
        ("controls", []),
        ("requested_length_m", 4),
        ("stop_reason", "budget"),
        ("traveled_m", 0.01),
        ("collisions", []),
    ],
)
def test_invalid_shadow_is_not_training_data(field, value):
    p = _plan()
    p["shadow_rollout"][field] = value
    with pytest.raises(ValueError):
        canonicalize_hm3d_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)


@pytest.mark.parametrize("phase", ["student", "correction", "escort"])
def test_wrong_stop_only_escorts_student_or_at_handoff(phase):
    cfg = _config()
    c = DaggerCollector(cfg)
    c.objectnav_orchestrator.phase = phase
    c.objectnav_orchestrator.takeover_distance = 2.
    ctx = _context(_plan(), wants_stop=True)
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.phase == ("correction" if phase == "correction" else "escort")
    assert out.label.execute_teacher
    assert out.label.teacher_execute_horizon == 1


def test_generic_stop_radius_cannot_override_hm3d_teacher():
    cfg = _config(stop_at_final_radius_m=0.25)
    c = DaggerCollector(cfg)
    c.objectnav_orchestrator.phase = "escort"
    ctx = _context(_plan(distance_to_goal_m=0.2), move_dist=0, current_state=np.zeros(4), gt_progress_index=0)
    ctx.sim_obs.raw["metrics"] = {"distance_to_goal": 0.2, "reference_path_gps": [[0, 0], [2, 0]]}
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.phase != "stop_at_final" and not out.label.oracle_stop_label


def test_measured_height_and_yaw_survive_labels():
    p = _plan()
    r = p["shadow_rollout"]
    r["poses_global"] = [[0, 0, 0, a] for a in (0, 30, 60, 90)] + [[0, i * 0.1, i * 0.01, 90] for i in range(1, 16)]
    r["controls"] = [[0, math.pi / 3, 0.5]] * 3 + [[0.2, 0, 0.5]] * 15
    r["collisions"] = [False] * 18
    chunk = canonicalize_hm3d_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)[0]
    assert chunk[:, 3].sum() == pytest.approx(90)
    assert chunk[:, 2].sum() == pytest.approx(0.15)


def test_pose_comparison_wraps_yaw_but_rejects_translation():
    assert_pose_matches([0, 0, 0, 180], [0, 0, 0, -180])
    with pytest.raises(RuntimeError):
        assert_pose_matches([0, 0, 0, 0], [0.01, 0, 0, 0])


def test_student_execution_resets_teacher_progress():
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.collection = True
    runtime.teacher_best_distance = 0.01
    runtime.teacher_no_progress_s = 20
    runtime.env = NS(episode_over=False)
    runtime.pose = lambda: np.zeros(3)
    runtime._tick = lambda *args, **kw: None
    runtime.observation = lambda execution: execution
    runtime.step(
        {"stop": True, "path": [], "chunk_execute_horizon": 0, "planned_chunk": [], "execution_owner": "student"}
    )
    assert runtime.teacher_best_distance is None and runtime.teacher_no_progress_s == 0


def test_teacher_tick_uses_shadow_control_and_preserves_takeover_baseline():
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.collection = True
    runtime.teacher_best_distance = 2.0
    runtime.teacher_no_progress_s = 1.0
    runtime.env = NS(episode_over=False, sim=NS(get_agent_state=lambda: None))
    runtime.shadow_module = NS(
        assert_pose_matches=assert_pose_matches, measured_pose=lambda *_: [float(runtime.position), 0, 0, 0]
    )
    runtime.position = 0.0
    runtime.pose = lambda: np.array([runtime.position, 0, 0])
    runtime.shadow_prefix = ([[0.2, 0, 0.5]], [[0, 0, 0, 0], [0.1, 0, 0, 0]])
    runtime._tick = lambda *args: setattr(runtime, "position", 0.1)
    runtime._fixed_target_distance = lambda: 1.9
    runtime.observation = lambda execution: execution
    command = {
        "stop": False,
        "path": [[0.1, 0, 0]],
        "planned_chunk": [[0.1, 0, 0, 0]],
        "chunk_execute_horizon": 1,
        "execution_owner": "teacher",
    }
    wrong = copy.deepcopy(command)
    wrong["planned_chunk"][0][0] = 0.2
    with pytest.raises(RuntimeError, match="command differs"):
        runtime.step(wrong)
    result = runtime.step(command)
    assert result["velocity_ticks"] == [[0.2, 0, 0.5]]
    assert runtime.teacher_best_distance == 1.9 and runtime.teacher_no_progress_s == 0


def test_teacher_rejects_obsolete_multi_tick_prefix():
    from tools.ci.test_hm3d_path_execution import runtime, FixedCameraVelocityEnv
    from enactive.runtime.simulator.hm3d_shadow import measured_pose
    r = runtime(FixedCameraVelocityEnv())
    r.collection = True
    r.teacher_best_distance, r.teacher_no_progress_s = None, 0.
    r.shadow_module = NS(assert_pose_matches=assert_pose_matches, measured_pose=measured_pose)
    r.shadow_prefix = ([[.3, 0., .1]] * 10, [[i * .03, 0, 0, 0] for i in range(11)])
    r._fixed_target_distance = lambda: 2. - r.pose()[0]
    r.observation = lambda execution: execution
    command = dict(stop=False, path=[[.3, 0., 0.]], planned_chunk=[[.03, 0, 0, 0]] * 10,
                   chunk_execute_horizon=10, execution_owner="teacher")
    wrong = copy.deepcopy(command)
    wrong["planned_chunk"][-1][0] = .04
    with pytest.raises(RuntimeError, match="one shadow action"):
        r.step(wrong)
    assert r.native_step == 0
    with pytest.raises(RuntimeError, match="one shadow action"):
        r.step(command)
