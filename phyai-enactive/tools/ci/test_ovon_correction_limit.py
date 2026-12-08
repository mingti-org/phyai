"""OVON allows five complete corrections; HM3D retains three."""
import pytest

from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from enactive.data.dagger.collector import DaggerCollector
from tools.ci import test_ovon_dagger as ov, test_hm3d_teacher as hm


def step(c, n, d=10., stop=False, teacher_stop=False):
    return c.step(distance=d, native_step=n, clock=ObjectNavProgressClock(1., 18., 6., "actions"),
                  wants_stop=stop, teacher_stop=teacher_stop, policy=ObjectNavRecoveryPolicy(wrong_stop_as_correction=True, max_corrections=5))


def test_five_rounds_share_stop_and_no_progress_and_complete_before_escort():
    c = ObjectNavOrchestrator()
    step(c, 0)
    assert step(c, 5)['correction_count'] == 1
    assert step(c, 11, 9.7)['phase'] == 'student'
    assert step(c, 12, 9.7, stop=True)['correction_count'] == 2
    assert step(c, 18, 9.4)['phase'] == 'student'
    assert step(c, 23, 9.4)['correction_count'] == 3
    assert step(c, 29, 9.1)['phase'] == 'student'
    assert step(c, 30, 9.1, stop=True)['correction_count'] == 4
    assert step(c, 36, 8.8)['phase'] == 'student'
    assert step(c, 41, 8.8)['correction_count'] == 5
    assert step(c, 46, 8.5)['phase'] == 'correction'
    out = step(c, 47, 8.5)
    assert out['reason'] == 'correction_limit' and out['phase'] == 'escort'
    assert out['correction_count'] == out['max_corrections'] == 5


def test_repeated_stop_does_not_count_until_completed_round():
    c = ObjectNavOrchestrator()
    step(c, 0, stop=True)
    for n in range(1, 31):
        out = step(c, n, 10.-.3*(n//6), stop=True)
        assert out['correction_count'] == min(1+n//6, 5)
        assert out['phase'] == ('escort' if n==30 else 'correction')
        assert out['execution_owner'] == 'teacher'


def test_teacher_stop_and_stalled_teacher_budget_remain_immediate():
    c = ObjectNavOrchestrator()
    step(c, 0, stop=True)
    assert step(c, 17, stop=True)['phase'] == 'correction'
    assert step(c, 18, stop=True)['phase'] == 'abort'
    assert step(c, 19, .1, teacher_stop=True)['phase'] == 'stop_at_final'


@pytest.mark.parametrize('fixtures,limit', [(ov, 5), (hm, 3)])
def test_collector_routes_backend_limit(fixtures, limit):
    cfg = fixtures._config()
    c = DaggerCollector(cfg)
    ctx = fixtures._context(fixtures._plan())
    out = c._orchestrate(ctx, c.teacher.label(ctx, cfg), cfg, client_machine_flag=False)
    assert out.objectnav_control['max_corrections'] == limit
