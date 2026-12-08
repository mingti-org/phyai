"""OVON forward agreement grants one bounded student recovery window."""
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from tools.ci import test_hm3d_teacher as hm, test_ovon_dagger as ov


def step(c, n, *, distance=10., forward=False, turn=False, stop=False, teacher_stop=False):
    return c.step(distance=distance, native_step=n, clock=ObjectNavProgressClock(1., 18., 6., "actions"),
                  policy=ObjectNavRecoveryPolicy(), wants_stop=stop, teacher_stop=teacher_stop,
                  matching_forward=forward, matching_turn=turn)


def prime(c):
    for n in range(5):
        assert step(c, n)['phase'] == 'student'


def test_forward_window_is_granted_once_even_if_next_action_changes():
    c = ObjectNavOrchestrator()
    prime(c)
    assert step(c, 5, forward=True)['reason'] == 'student_matching_forward_grace'
    for n in range(6, 10):
        assert step(c, n)['phase'] == 'student'
        assert c.corrections == 0
    out = step(c, 10, forward=True)
    assert out['phase'] == 'correction'
    assert out['progress_grace_elapsed'] == 5.
    assert c.corrections == 1
    assert c.progress_grace_start is None and not c.forward_grace_active


def test_turn_and_forward_cannot_stack_grace_windows():
    c = ObjectNavOrchestrator()
    prime(c)
    step(c, 5, turn=True)
    step(c, 6, forward=True)
    for n in range(7, 10):
        assert step(c, n, turn=True)['phase'] == 'student'
    assert step(c, 10, turn=True)['phase'] == 'correction'


@pytest.mark.parametrize('teacher_stop,expected', [(False, 'escort'), (True, 'stop_at_final')])
def test_stop_priority_unchanged_during_forward_grace(teacher_stop, expected):
    c = ObjectNavOrchestrator()
    prime(c)
    step(c, 5, forward=True)
    assert step(c, 6, stop=True, teacher_stop=teacher_stop)['phase'] == expected


def test_actual_progress_and_teacher_handoff_reset_forward_grace():
    c = ObjectNavOrchestrator()
    prime(c)
    step(c, 5, forward=True)
    assert step(c, 6, distance=9.8)['phase'] == 'student'
    assert c.progress_grace_start is None and not c.forward_grace_active
    for n in range(7, 11):
        step(c, n, distance=9.8)
    assert step(c, 11, distance=9.8, forward=True)['reason'] == 'student_matching_forward_grace'
    assert step(c, 16, distance=9.8)['phase'] == 'correction'
    assert step(c, 22, distance=9.5)['phase'] == 'student'
    assert c.progress_grace_start is None and not c.forward_grace_active
    assert step(c, 26, distance=9.5)['reason'] == 'continue'


@pytest.mark.parametrize('fixtures,expected', [(ov, 'student'), (hm, 'correction')])
def test_collector_enables_forward_grace_only_for_ovon(fixtures, expected):
    cfg = fixtures._config()
    c = DaggerCollector(cfg)
    for n in range(6):
        plan = fixtures._plan(source_step=n, distance_to_goal_m=2., fixed_target_distance_m=2.)
        # HM3D uses native seconds; choose timestamps spanning its five-second window.
        if fixtures is hm:
            plan['source_step'] = n * 10
        ctx = fixtures._context(plan)
        ctx.sim_obs.raw['native_step'] = plan['source_step']
        label = c.teacher.label(ctx, cfg)
        assert not label.abort_episode
        out = c._orchestrate(ctx, label, cfg, client_machine_flag=False)
    assert out.phase == expected
    assert out.objectnav_control['matching_forward'] == (fixtures is ov)
    if fixtures is ov:
        assert out.objectnav_control['reason'] == 'student_matching_forward_grace'
