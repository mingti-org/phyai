import math
import numpy as np
import pytest

from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.hm3d_teacher import HM3DObjectNavTeacher
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy
from enactive.data.dagger.ovon_teacher import OVONObjectNavTeacher
from enactive.core.geometry.action import relative_action_to_trajectory


def call(c, step, *, dt=1., matching=True, distance=10., stop=False, teacher_stop=False):
    return c.step(distance=distance, native_step=step,
                  clock=ObjectNavProgressClock(dt, 18., 3., "seconds"),
                  policy=ObjectNavRecoveryPolicy(), wants_stop=stop, teacher_stop=teacher_stop, matching_turn=matching)


@pytest.mark.parametrize("dt", [1., .1])
def test_grace_retains_history_and_has_hard_cap(dt):
    c = ObjectNavOrchestrator()
    for n in range(round(10 / dt)):
        out = call(c, n, dt=dt)
        assert out['phase'] == 'student'
        assert c.corrections == 0
        if n * dt >= 5:
            assert out['reason'] == 'student_matching_turn_grace'
            assert out['student_window_progress_m'] == 0
    out = call(c, round(10 / dt), dt=dt)
    assert out['phase'] == 'correction'
    assert out['progress_grace_elapsed'] == pytest.approx(5.)
    assert c.corrections == 1 and c.progress_grace_start is None


def test_disagreement_does_not_get_a_fresh_five_step_window():
    c = ObjectNavOrchestrator()
    for n in range(6):
        call(c, n)
    assert call(c, 6, matching=False)['phase'] == 'correction'


@pytest.mark.parametrize('teacher_stop', [False, True])
def test_stop_has_priority_over_turn_grace(teacher_stop):
    c = ObjectNavOrchestrator()
    for n in range(6):
        call(c, n)
    assert call(c, 6, stop=True, teacher_stop=teacher_stop)['phase'] == (
        'stop_at_final' if teacher_stop else 'escort')


def test_actual_progress_resets_grace_and_handoff_clears_it():
    c = ObjectNavOrchestrator()
    for n in range(6):
        call(c, n)
    assert call(c, 6, distance=9.8)['phase'] == 'student'
    assert c.progress_grace_start is None
    for n in range(7, 11):
        call(c, n, distance=9.8)
    assert call(c, 11, distance=9.8)['reason'] == 'student_matching_turn_grace'
    assert call(c, 12, distance=9.8, matching=False)['phase'] == 'correction'
    assert call(c, 15, distance=9.5)['phase'] == 'student'
    assert c.progress_grace_start is None
    assert call(c, 19, distance=9.5)['reason'] == 'continue'


@pytest.mark.parametrize('student_yaw,teacher_yaw,expected', [
    (30, 30, True), (30, 25, True), (30, 24.9, False), (30, -30, False),
    (30, 16.566, False), (0, 30, False), (.5, .5, False)])
def test_hm3d_compares_native_rotation_magnitude(student_yaw, teacher_yaw, expected):
    chunk = np.zeros((16, 4))
    chunk[0, 3] = student_yaw
    c = dict(native_step_duration_s=1., native_max_linear_velocity=.25,
             native_max_angular_velocity=math.pi/6,
             shadow_rollout={'controls': [[0., math.radians(teacher_yaw), 1.]]})
    trajectory = relative_action_to_trajectory(np.zeros(4), chunk[:8])
    out = HM3DObjectNavTeacher.action_agreement(trajectory, contract=c)
    assert out['matching_turn'] is expected


@pytest.mark.parametrize('yaw,action,expected', [(90,2,True),(-90,3,True),(90,3,False),(0,1,False)])
def test_ovon_compares_native_primitive_and_never_exempts_forward(yaw, action, expected):
    chunk = np.zeros((16, 4))
    chunk[:, 0] = .1
    chunk[0, 3] = yaw
    trajectory = relative_action_to_trajectory(np.zeros(4), chunk[:8])
    out = OVONObjectNavTeacher.action_agreement(trajectory, contract={'next_action':action})
    assert out['matching_turn'] is expected
