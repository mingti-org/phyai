"""ObjectNav goal-progress scheduling and native collection execution contracts."""

import math
from dataclasses import replace
from types import MappingProxyType
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.hm3d_teacher import HM3DObjectNavTeacher
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from enactive.data.dagger.ovon_teacher import OVONObjectNavTeacher
from enactive.data.dagger.collector import DaggerCollector
from enactive.runtime.simulator.hm3d_worker import NativeRuntime
from tools.ci import test_hm3d_teacher as hm, test_ovon_dagger as ov
from tools.ci.test_hm3d_path_execution import runtime, FixedCameraVelocityEnv, motion_command, straight_prefix


ACTION_CLOCK = OVONObjectNavTeacher.progress_clock({})
SECOND_CLOCK = HM3DObjectNavTeacher.progress_clock({
    "native_step_duration_s": .1,
    "no_progress_budget_s": 2 * math.pi / .45 + 1.5 / .3,
})


def step(c, n, d=10., *, stop=False, teacher_stop=False, clock=ACTION_CLOCK):
    return c.step(distance=d, native_step=n, clock=clock,
                  policy=ObjectNavRecoveryPolicy(), wants_stop=stop, teacher_stop=teacher_stop)


def test_small_progress_does_not_reset_student_window():
    c = ObjectNavOrchestrator()
    step(c, 0)
    for n in range(1, 5):
        assert step(c, n, 10 - n * .005)["phase"] == "student"
    assert step(c, 5, 9.975)["phase"] == "correction"


def test_student_window_uses_net_progress_and_rolls():
    c = ObjectNavOrchestrator()
    for n in range(11):
        assert step(c, n, 10 - n * .02)["phase"] == "student"
    assert step(c, 11, 9.98)["phase"] == "correction"


def test_window_extension_handoff_resets_student_anchor():
    c = ObjectNavOrchestrator()
    step(c, 0)
    assert step(c, 18)["phase"] == "correction"
    out = step(c, 24, 9.9, stop=True)
    assert out["phase"] == "correction" and out["reason"] == "continue_correction_window"
    assert step(c, 30, 9.75)["phase"] == "student"
    assert c.anchor == 9.75 and c.no_progress == 0
    assert step(c, 34, 9.8)["phase"] == "student"
    assert step(c, 35, 9.8)["phase"] == "correction"


@pytest.mark.parametrize("clock,limit", [(ACTION_CLOCK, 5), (SECOND_CLOCK, 50)])
def test_five_action_or_second_student_window(clock, limit):
    c = ObjectNavOrchestrator()
    for n in range(limit):
        assert step(c, n, clock=clock)["phase"] == "student"
    out = step(c, limit, clock=clock)
    assert out["phase"] == "correction"
    assert out["reason"] == "student_no_goal_progress"
    assert out["student_window_budget"] == 5.0
    assert out["clock_unit"] == clock.unit


@pytest.mark.parametrize("progress,phase", [(.099, "correction"), (.1, "student"), (.101, "student")])
def test_five_step_progress_boundary(progress, phase):
    c = ObjectNavOrchestrator()
    step(c, 0)
    assert step(c, 5, 10 - progress)["phase"] == phase


def test_handoff_wrong_stop_and_terminal_escort():
    c = ObjectNavOrchestrator()
    step(c, 0)
    step(c, 18)
    assert step(c, 21, 9.7, stop=True)["phase"] == "correction"
    assert step(c, 24, 9.7, stop=True)["reason"] == "handoff_student_wrong_stop"
    assert step(c, 30, 9)["phase"] == "escort"
    assert step(c, 31, .1, teacher_stop=True)["phase"] == "stop_at_final"


def test_three_corrections_then_escort():
    c = ObjectNavOrchestrator()
    step(c, 0)
    for cycle in range(3):
        n = cycle * 24
        d = 10 - cycle * .3
        assert step(c, n + 18, d)["phase"] == "correction"
        out = step(c, n + 24, d - .3)
        assert out["phase"] == ("escort" if cycle == 2 else "student")
    assert out["correction_count"] == 3


@pytest.mark.parametrize("clock,limit", [(ACTION_CLOCK, 18), (SECOND_CLOCK, 190)])
def test_teacher_no_progress_budget_and_stop_priority(clock, limit):
    c = ObjectNavOrchestrator()
    assert step(c, 0, stop=True, clock=clock)["phase"] == "escort"
    assert step(c, limit - 1, clock=clock)["phase"] == "escort"
    assert step(c, limit, clock=clock)["phase"] == "abort"
    c = ObjectNavOrchestrator()
    step(c, 0, stop=True, clock=clock)
    assert step(c, limit, teacher_stop=True, clock=clock)["phase"] == "stop_at_final"


@pytest.mark.parametrize("fixtures", [hm, ov])
def test_reference_and_legacy_stagnation_do_not_trigger(fixtures):
    cfg = fixtures._config()
    c = DaggerCollector(cfg)
    ctx = fixtures._context(fixtures._plan(), gt_path_error_m=100,
                            gt_path_error_delta_m=99, stagnation_count=100, force_teacher_label=True)
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.phase == "student" and not out.label.execute_teacher
    ctx.wants_stop = True
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.phase == ("correction" if fixtures is ov else "escort")
    record = {}
    c._apply_orchestration_to_record(record, out, cfg)
    assert record["objectnav_control"]["reason"] == "student_wrong_stop"
    c.reset_episode()
    assert c.objectnav_orchestrator.phase == "student"


def test_collector_consumes_registered_progress_and_turn_contract(monkeypatch):
    from enactive.data.dagger import collector

    cfg = hm._config()
    ctx = hm._context(hm._plan())
    label = replace(
        HM3DObjectNavTeacher().label(ctx, cfg),
        teacher_action_contract={"fixed_target_distance_m": 3.0, "source_step": 2, "current_pose": [0., 0., 0.]},
    )
    clock = ObjectNavProgressClock(.25, 9., 2., "seconds")
    agreement = {"matching_turn": True, "measured_turn_deg": 20.0}
    teacher = NS(
        label_mode=cfg.teacher_label_mode, failure_prefix="fixture",
        supports=lambda context: context is ctx,
        label=lambda context, config: label,
        progress_clock=lambda contract: clock,
        recovery_policy=lambda config: config.objectnav_recovery,
        progress_position=lambda contract: None,
        action_agreement=lambda trajectory, *, contract: agreement,
    )
    monkeypatch.setattr(collector, "OBJECTNAV_TEACHERS", MappingProxyType({teacher.label_mode: teacher}))
    instance = DaggerCollector(cfg)
    assert instance.teacher.label(ctx, cfg) is label
    outcome = instance._orchestrate(ctx, label, cfg, client_machine_flag=False)
    assert outcome.objectnav_control["no_progress_budget"] == 9.
    assert outcome.objectnav_control["window_budget"] == 2.
    assert outcome.objectnav_control["clock_unit"] == "seconds"
    assert outcome.objectnav_control["action_agreement"] is agreement
    assert outcome.label.failure_type == "fixture_continue"


def test_hm3d_student_collection_caps_ticks_but_eval_does_not():
    for collecting in (False, True):
        r = runtime(FixedCameraVelocityEnv())
        r.collection = collecting
        r.observation = lambda execution: execution
        result = r.step(motion_command(straight_prefix()))
        assert (result["native_ticks"] == 1) if collecting else (result["native_ticks"] > 10)


def test_hm3d_native_guard_retains_elapsed_time_abort():
    r = NativeRuntime.__new__(NativeRuntime)
    r.collection = True
    r.selection_identity = "subset-sha"
    r.native_step, r.loaded_scene = 3, "scene-a"
    r.env = NS(current_episode=NS(info={"enactive_subset": {
        "source_episode_id": "source-7", "output_dataset_index": 7}}))
    r.teacher_state = dict(status="ready", target_identity=["object", 0, 1],
                          target_position=[2., 0., 0.], goal_object_id="object", reference=[])
    r.pose = lambda: np.zeros(3)
    r._fixed_target_distance = lambda: 2.
    r.env.get_metrics = lambda: {"distance_to_goal": 2.}
    r.velocity = NS(lin_vel_range=[0., .3], ang_vel_range=[-.45, .45], time_step=.1)
    r.teacher_length_m, r.teacher_best_distance = 1.5, 2.
    r.teacher_no_progress_s = 2 * math.pi / .45 + 1.5 / .3
    assert r._teacher_plan()["status"] == "precision_limited"


def test_one_second_student_action_realizes_thirty_degrees():
    env = FixedCameraVelocityEnv(max_steps=500)
    env.time_step = 1.
    env.lin_vel_range = [0., .25]
    env.ang_vel_range = [-math.pi / 6, math.pi / 6]
    r = runtime(env, max_episode_steps=500)
    r.velocity.time_step = 1.
    r.collection = True
    r.observation = lambda execution: execution
    out = r.step(motion_command([[0., 0., math.pi / 2]]))
    assert out["native_ticks"] == 1
    assert out["pose_after"][2] == pytest.approx(math.pi / 6)


def test_hm3d_official_stop_strict_boundary_and_fixed_goal_independence():
    from enactive.data.dagger.hm3d_teacher import canonicalize_hm3d_teacher_plan
    for distance, expected in ((.099, True), (.1, False), (.101, False)):
        plan = hm._plan(distance_to_goal_m=distance, fixed_target_distance_m=2.)
        _, _, stop = canonicalize_hm3d_teacher_plan(plan, action_horizon=16, target_path_length_m=1.5)
        assert stop is expected


@pytest.mark.parametrize("path,expected", [
    ([[0., .2, math.pi / 2]], [0., .2]),
    ([[.2, 0., 0.]], [.2, 0.]),
    ([[.75, 0., 0.]], [.75, 0.]),
])
def test_one_second_eval_does_not_drop_short_translation(path, expected):
    env = FixedCameraVelocityEnv(max_steps=500)
    env.time_step = 1.
    env.lin_vel_range = [0., .25]
    env.ang_vel_range = [-math.pi / 6, math.pi / 6]
    r = runtime(env, max_episode_steps=500)
    r.velocity.time_step = 1.
    r.observation = lambda execution: execution
    out = r.step(motion_command(path))
    np.testing.assert_allclose(out["pose_after"][:2], expected, atol=.001)


@pytest.mark.parametrize("collecting", [False, True])
@pytest.mark.parametrize("heading", [10., 14.9, 15.1, -10., -14.9, -15.1])
def test_fifteen_degree_alignment_shared_by_collection_and_eval(collecting, heading):
    env = FixedCameraVelocityEnv(max_steps=500)
    env.time_step = 1.
    env.lin_vel_range = [0., .25]
    env.ang_vel_range = [-math.pi / 6, math.pi / 6]
    r = runtime(env, max_episode_steps=500)
    r.velocity.time_step = 1.
    r.collection = collecting
    r.observation = lambda execution: execution
    angle = math.radians(heading)
    out = r.step(motion_command([[.75 * math.cos(angle), .75 * math.sin(angle), angle]]))
    v, w, dt = out["velocity_ticks"][0]
    assert (v > 0) is (abs(heading) < 15.)
    assert w == pytest.approx(angle)
    assert dt == 1.
    if collecting:
        assert out["native_ticks"] == 1
