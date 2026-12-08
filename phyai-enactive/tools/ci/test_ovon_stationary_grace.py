"""Only stationary forward/turn disagreement gets the new shared recovery window."""
import pytest
import numpy as np

from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from enactive.data.dagger.collector import DaggerCollector
from tools.ci import test_ovon_dagger as ov, test_hm3d_teacher as hm


def step(c, n, *, xy=(0., 0.), distance=10., mismatch=True, stop=False,
         teacher_stop=False, forward=False, turn=False):
    return c.step(distance=distance, native_step=n, clock=ObjectNavProgressClock(1., 18., 6., "actions"),
                  wants_stop=stop, teacher_stop=teacher_stop, position_xy=xy,
                  forward_turn_mismatch=mismatch, matching_forward=forward,
                  matching_turn=turn, policy=ObjectNavRecoveryPolicy(wrong_stop_as_correction=True))


def test_stationary_window_persists_but_expires_without_refresh():
    c = ObjectNavOrchestrator()
    for n in range(5):
        assert step(c, n)['reason'] == 'continue'
    out = step(c, 5)
    assert out['reason'] == 'student_stationary_mismatch_grace'
    assert out['student_window_travel_m'] == 0.
    for n in range(6, 10):
        assert step(c, n, mismatch=False)['reason'] == 'student_stationary_mismatch_grace'
    assert step(c, 10)['reason'] == 'student_no_goal_progress'
    assert c.progress_grace_start is None and not c.stationary_grace_active


@pytest.mark.parametrize('xy', [[(n*.02, 0.) for n in range(6)],
                               [(0., 0.), (.25, 0.), (0., 0.), (0., 0.), (0., 0.), (0., 0.)]])
def test_travel_threshold_uses_path_length_not_endpoint(xy):
    c = ObjectNavOrchestrator()
    for n, pos in enumerate(xy):
        out = step(c, n, xy=pos)
    assert out['student_window_travel_m'] >= .1
    assert out['reason'] == 'student_no_goal_progress'


def test_opposite_turns_do_not_get_new_grace():
    c = ObjectNavOrchestrator()
    for n in range(6):
        out = step(c, n, mismatch=False)
    assert out['reason'] == 'student_no_goal_progress'


@pytest.mark.parametrize('initial', ['turn', 'forward', 'stationary'])
def test_grace_types_share_one_budget(initial):
    c = ObjectNavOrchestrator()
    for n in range(5):
        step(c, n, mismatch=False)
    step(c, 5, mismatch=initial=='stationary', forward=initial=='forward', turn=initial=='turn')
    for n in range(6, 10):
        assert step(c, n, mismatch=True, forward=True)['phase'] == 'student'
        assert c.progress_grace_start == 5.
    assert step(c, 10, forward=True, turn=True)['phase'] == 'correction'


@pytest.mark.parametrize('teacher_stop,phase', [(False, 'correction'), (True, 'stop_at_final')])
def test_stop_interrupts_grace(teacher_stop, phase):
    c = ObjectNavOrchestrator()
    for n in range(6):
        step(c, n)
    assert step(c, 6, stop=True, teacher_stop=teacher_stop)['phase'] == phase


def test_progress_resets_grace_and_teacher_motion_is_not_student_history():
    c = ObjectNavOrchestrator()
    for n in range(6):
        step(c, n)
    assert step(c, 6, xy=(.25, 0.), distance=9.75)['reason'] == 'continue'
    assert not c.stationary_grace_active and c.progress_grace_start is None
    assert step(c, 7, xy=(.25, 0.), distance=9.75, stop=True)['phase'] == 'correction'
    assert step(c, 13, xy=(2., 0.), distance=8.)['reason'] == 'goal_progress_handoff'
    for n in range(14, 18):
        assert step(c, n, xy=(2., 0.), distance=8.)['reason'] == 'continue'
    out = step(c, 18, xy=(2., 0.), distance=8.)
    assert out['student_window_travel_m'] == 0.
    assert out['reason'] == 'student_stationary_mismatch_grace'


@pytest.mark.parametrize('student,teacher,allowed', [(1, 2, True), (1, 3, True),
                                                    (2, 1, True), (3, 1, True),
                                                    (2, 3, False), (3, 2, False)])
def test_collector_native_action_pairs(student, teacher, allowed):
    cfg = ov._config()
    c = DaggerCollector(cfg)
    for n in range(6):
        plan = ov._plan(source_step=n, next_action=teacher)
        if teacher in (2, 3):
            yaw = 30. if teacher == 2 else -30.
            angle = np.deg2rad(yaw)
            plan['shadow_rollout']['poses_global'] = [[0., 0., 0., 0.]] + [
                [i*.25*np.cos(angle), i*.25*np.sin(angle), 0., yaw] for i in range(7)]
            plan['shadow_rollout']['actions'] = [teacher] + [1]*6
            plan['shadow_rollout']['collisions'] = [False]*7
        traj = np.array([[.1*(i+1), 0., 0., 0.] for i in range(8)]) if student==1 else np.array([[0., 0., 0., 30. if student==2 else -30.]]*8)
        ctx = ov._context(plan, recon_traj_4d_discrete=traj)
        ctx.sim_obs.raw['native_step'] = n
        label = c.teacher.label(ctx, cfg)
        assert not label.abort_episode
        out = c._orchestrate(ctx, label, cfg, client_machine_flag=False)
    assert out.objectnav_control['forward_turn_mismatch'] == allowed
    assert out.phase == ('student' if allowed else 'correction')
    assert out.objectnav_control['student_window_budget'] == 5.


def test_hm3d_does_not_collect_position_or_enable_mismatch():
    cfg = hm._config()
    c = DaggerCollector(cfg)
    ctx = hm._context(hm._plan())
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.objectnav_control['student_window_budget'] == 5.
    assert out.objectnav_control['student_window_travel_m'] is None
    assert not out.objectnav_control['forward_turn_mismatch']


@pytest.mark.parametrize("position", [(float("nan"), 0.), (0., float("inf")), (0.,), (0., 0., 0.)])
def test_invalid_native_position_is_rejected(position):
    with pytest.raises(ValueError, match="XY position"):
        step(ObjectNavOrchestrator(), 0, xy=position)


def test_grace_exposes_explicit_native_execution_limit_without_reason_dispatch():
    c = ObjectNavOrchestrator()
    assert step(c, 0)["student_native_action_limit"] is None
    out = step(c, 5)
    assert out["reason"] == "student_stationary_mismatch_grace"
    assert out["student_native_action_limit"] == 1
    assert step(c, 10)["student_native_action_limit"] is None
