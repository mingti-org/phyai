"""OVON wrong STOP uses the normal bounded correction and handoff contract."""
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from tools.ci import test_ovon_dagger as ov, test_hm3d_teacher as hm


def step(c, n, d=10., stop=False, teacher_stop=False):
    return c.step(distance=d, native_step=n, clock=ObjectNavProgressClock(1., 18., 6., "actions"),
                  wants_stop=stop, teacher_stop=teacher_stop, policy=ObjectNavRecoveryPolicy(wrong_stop_as_correction=True))


def test_wrong_stop_then_teacher_progress_hands_back_to_student():
    c = ObjectNavOrchestrator()
    out = step(c, 0, stop=True)
    assert out['phase'] == 'correction' and out['correction_count'] == 1
    for n in range(1, 6):
        out = step(c, n, d=9.7, stop=True)
        assert out['phase'] == 'correction' and out['correction_count'] == 1
    out = step(c, 6, d=9.7)
    assert out['phase'] == 'student' and out['execution_owner'] == 'student'
    assert out['reason'] == 'goal_progress_handoff'


def test_repeated_stop_only_counts_at_completed_rounds_and_caps_at_three():
    c = ObjectNavOrchestrator()
    step(c, 0, stop=True)
    for n, d, count in [(6, 9.7, 2), (12, 9.4, 3)]:
        out = step(c, n, d, stop=True)
        assert out['phase'] == 'correction' and out['correction_count'] == count
        assert out['reason'] == 'handoff_student_wrong_stop_correction'
        assert out['execution_owner'] == 'teacher'
        assert c.takeover_distance == d and c.window_elapsed == 0.
        assert c.no_progress == 0. and c.windows == 0
    out = step(c, 18, 9.1, stop=True)
    assert out['phase'] == 'escort' and out['correction_count'] == 3
    assert out['reason'] == 'correction_limit'


def test_no_progress_and_stop_share_the_same_budget():
    c = ObjectNavOrchestrator()
    step(c, 0)
    assert step(c, 5)['correction_count'] == 1
    assert step(c, 11, 9.7)['phase'] == 'student'
    assert step(c, 12, 9.7, stop=True)['correction_count'] == 2
    assert step(c, 18, 9.4)['phase'] == 'student'
    assert step(c, 23, 9.4)['correction_count'] == 3
    assert step(c, 29, 9.1)['phase'] == 'escort'


def test_teacher_progress_is_required_and_no_progress_guard_still_ends():
    c = ObjectNavOrchestrator()
    step(c, 0, stop=True)
    assert step(c, 6, stop=True)['correction_count'] == 1
    assert step(c, 12, stop=True)['correction_count'] == 1
    assert step(c, 18, stop=True)['phase'] == 'abort'
    assert step(c, 19, .1, teacher_stop=True)['phase'] == 'stop_at_final'


@pytest.mark.parametrize('fixtures,expected', [(ov, 'correction'), (hm, 'escort')])
def test_collector_scope_and_new_round_cycle_identity(fixtures, expected):
    cfg = fixtures._config()
    collector = DaggerCollector(cfg)
    def act(n, d, wants_stop):
        plan = fixtures._plan(source_step=n, distance_to_goal_m=d, fixed_target_distance_m=d)
        ctx = fixtures._context(plan, wants_stop=wants_stop)
        ctx.sim_obs.raw['native_step'] = n
        label = collector.teacher.label(ctx, cfg)
        return collector._orchestrate(ctx, label, cfg, client_machine_flag=False)
    out = act(0, 2., True)
    assert out.phase == expected and out.label.execute_teacher
    first_id = collector._correction_cycle_id
    if fixtures is ov:
        out = act(6, 1.7, True)
        assert out.phase == 'correction' and out.label.execute_teacher
        assert collector._correction_cycle_id == first_id + 1
        assert out.objectnav_control['correction_count'] == 2
        assert act(7, 1.7, True).phase == 'correction'
        assert collector._correction_cycle_id == first_id + 1
        assert act(12, 1.4, False).phase == 'student'
        assert collector._correction_cycle_id == first_id + 1


def test_forward_grace_does_not_delay_wrong_stop():
    c = ObjectNavOrchestrator()
    for n in range(6):
        out = c.step(distance=10., native_step=n, clock=ObjectNavProgressClock(1., 18., 6., "actions"),
                     wants_stop=False, teacher_stop=False, matching_forward=True, policy=ObjectNavRecoveryPolicy(wrong_stop_as_correction=True))
    assert out['reason'] == 'student_matching_forward_grace'
    assert step(c, 6, stop=True)['phase'] == 'correction'
