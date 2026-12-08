"""Shadow label semantics without model weights or GPU allocation."""

import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.ovon_teacher import canonicalize_ovon_teacher_plan
from enactive.runtime.simulator.ovon_shadow import OVONShadowTeacher, ShadowUnavailable
from enactive.runtime.simulator.ovon_worker import habitat_pose_to_se2
from tools.ci.test_ovon_dagger import _plan, _context, _config
from enactive.data.dagger.collector import DaggerCollector


def test_measured_rotation_and_height_are_preserved():
    p = _plan(next_action=2)
    poses = [[0, 0, 0, a] for a in (0, 30, 60, 90)]
    poses += [[0, i * .25, i * .01, 90] for i in range(1, 7)]
    p['shadow_rollout'].update(poses_global=poses, actions=[2] * 3 + [1] * 6,
                               collisions=[False] * 9)
    chunk, execution, _, stop = canonicalize_ovon_teacher_plan(
        p, action_horizon=16, target_path_length_m=1.5)
    assert not stop and execution[0, 3] == 30
    assert np.sum(chunk[:, 3]) == pytest.approx(90)
    assert np.sum(chunk[:, 2]) == pytest.approx(.06)
    # The reference path and its selected anchor no longer own the label.
    p['path_xy'] = [[100, 100], [-100, -100]]
    p['reference_progress_index'] = 999
    again = canonicalize_ovon_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)[0]
    np.testing.assert_array_equal(again, chunk)


def test_measured_forward_displacement_can_exceed_nominal_step():
    p = _plan()
    poses = np.asarray(p['shadow_rollout']['poses_global'], dtype=float)
    poses[1:, 0] += .025
    p['shadow_rollout']['poses_global'] = poses.tolist()
    p['shadow_rollout']['traveled_m'] = float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum())
    chunk, execution, _, stop = canonicalize_ovon_teacher_plan(
        p, action_horizon=16, target_path_length_m=1.5)
    assert not stop
    assert np.isfinite(chunk).all()
    assert execution[0, 0] == .25


@pytest.mark.parametrize('field,value', [
    ('main_pose_unchanged', False), ('actions', [2] * 6),
    ('requested_length_m', 2.0), ('stop_reason', 'max_steps'),
    ('poses_global', [[0, 0, 0, 0], [20, 0, 0, 0]]),
])
def test_invalid_shadow_payload_cannot_be_a_motion_label(field, value):
    p = _plan()
    p['shadow_rollout'][field] = value
    with pytest.raises(ValueError):
        canonicalize_ovon_teacher_plan(p, action_horizon=16, target_path_length_m=1.5)


@pytest.mark.parametrize('phase', ['normal', 'post_error', 'rejoin', 'hold', 'escort'])
def test_wrong_stop_uses_bounded_correction_and_preserves_shadow_label(phase):
    cfg = _config()
    collector = DaggerCollector(cfg)
    collector.orchestrator.phase = phase
    ctx = _context(_plan(), wants_stop=True, actions_list=[0])
    label = collector.teacher.label(ctx, cfg)
    outcome = collector._orchestrate(ctx, label, cfg, client_machine_flag=False)
    assert outcome.phase == 'correction' and outcome.label.execute_teacher
    assert outcome.objectnav_control['correction_count'] == 1
    assert outcome.objectnav_control['max_corrections'] == cfg.ovon_recovery.max_corrections
    assert collector.orchestrator.phase == phase
    np.testing.assert_array_equal(outcome.label.teacher_action_chunk, label.teacher_action_chunk)


class FakeSim:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.state = NS(position=np.zeros(3), rotation=NS(x=0., y=0., z=0., w=1.))
        self.collided = False
        self.pathfinder = NS(find_path=self.find_path)

    def find_path(self, query):
        query.geodesic_distance = .1
        return True

    def get_agent(self, index):
        return self

    def get_state(self):
        return copy.deepcopy(self.state)

    def set_state(self, state, reset_sensors):
        self.state = copy.deepcopy(state)

    def make_greedy_follower(self, *args, **kwargs):
        return NS(next_action_along=lambda target: next(self.actions))

    def step(self, action):
        if action == 1:
            self.state.position[2] -= .25
        return {'collided': self.collided}


def test_native_rollout_records_actual_steps_and_does_not_mutate_start(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'habitat_sim', NS(
        AgentState=lambda: NS(), ShortestPath=lambda: NS(),
        errors=NS(GreedyFollowerError=RuntimeError)))
    teacher = OVONShadowTeacher.__new__(OVONShadowTeacher)
    teacher.pose_converter = habitat_pose_to_se2
    teacher.sim = FakeSim([1] * 6)
    start = teacher.sim.get_state()
    result = teacher.rollout(start, [0, 0, -3], 1.5)
    assert result['actions'] == [1] * 6 and result['traveled_m'] == 1.5
    assert result['collisions'] == [False] * 6
    np.testing.assert_array_equal(start.position, [0, 0, 0])
    teacher.sim = FakeSim([1] * 6)
    teacher.sim.collided = True
    result = teacher.rollout(start, [0, 0, -3], 1.5)
    assert result['collisions'] == [True] * 6
    teacher.sim = FakeSim([2] * 128)
    with pytest.raises(ShadowUnavailable, match='budget_exhausted'):
        teacher.rollout(start, [0, 0, -3], 1.5)
