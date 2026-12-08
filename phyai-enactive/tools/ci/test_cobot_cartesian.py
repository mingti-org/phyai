"""Cartesian targets use existing Cobot joint limits, rate limiting and authorization."""
import numpy as np
import pytest
from enactive.core.geometry.robot_kinematics import COBOT_MAGIC_KINEMATIC_MODEL as MODEL, end_effector_pose
from enactive.runtime.simulator.agx_cobot.worker import Ros2CobotRuntime
from enactive.runtime.simulator.agx_cobot.cartesian import execute_cartesian_primitive


class Runtime:
    def __init__(self, arm):
        self.motion_enabled = self._motion_authorized = True
        self.enabled_arms = (arm,)
        self.np = np
        self.state = np.tile([.1, .35, -.45, .15, -.25, .2, .04], 2)
        self.config = {
            'position_min': [-2.6179, 0., -2.967, -1.745, -1.22, -2.09439, 0.] * 2,
            'position_max': [2.6179, 3.14, 0., 1.745, 1.22, 2.09439, .07] * 2,
            'command_offsets': [0.] * 14, 'max_step_delta': [.005]*14,
        }
        self.requested = []
        self.executed = []
    def _joint_feedback_snapshot(self):
        return self.state.copy(), {'left': 1., 'right': 1.}
    def execute(self, targets, *, record_feedback):
        assert record_feedback
        assert self.motion_enabled and self._motion_authorized
        self.requested.append(targets.copy())
        # Actual production validator/rate limiter, with deterministic feedback.
        values = Ros2CobotRuntime._validate_targets(self, targets, self.state)
        self.executed.append(values.copy())
        self.state = values[-1].copy()
        return {'executed_steps': len(values), 'executed_target': self.state.tolist(),
                'feedback_trace': [{'positions': self.state.tolist(), 'timestamps': {'left': 1., 'right': 1.}}]}


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_cartesian_targets_respect_active_arm_rate_bounds_and_receipts(arm):
    runtime = Runtime(arm)
    initial = runtime.state.copy()
    pose = end_effector_pose(MODEL, initial, role=f'{arm}_eef')
    target = pose.position_xyz + [.001, 0., 0.]
    result = execute_cartesian_primitive(runtime, 'move_to', {'arm': arm, 'xyz': target.tolist(), 'tol': 1e-5, 'max_steps': 40})
    assert result['converged'], result
    assert result['execution_receipts']
    states = np.vstack([initial, *[v[-1] for v in runtime.executed]])
    assert np.max(np.abs(np.diff(states, axis=0))) <= .0050001
    other = slice(7, 14) if arm == 'left' else slice(0, 7)
    np.testing.assert_array_equal(runtime.state[other], initial[other])
    assert runtime.state[6] == initial[6] and runtime.state[13] == initial[13]
    assert result['steps_used'] == len(runtime.executed)
    assert result['frame'] == 'cobot_base'


@pytest.mark.parametrize('authorized,enabled', [(False, True), (True, False)])
def test_cartesian_has_no_motion_before_authorization(authorized, enabled):
    runtime = Runtime('left')
    runtime._motion_authorized, runtime.motion_enabled = authorized, enabled
    with pytest.raises(RuntimeError, match='authorized physical enable'):
        execute_cartesian_primitive(runtime, 'move_to', {'arm': 'left', 'xyz': [0., 0., 0.]})
    assert not runtime.requested


@pytest.mark.parametrize('arguments', [
    {'arm': 'right', 'xyz': [0., 0., 0.]}, {'arm': 'left', 'xyz': [0., '0', 0.]},
    {'arm': 'left', 'xyz': [0., 0., np.nan]}, {'arm': 'left', 'xyz': [0., 0., 0.], 'max_steps': True},
    {'arm': 'left', 'xyz': [0., 0., 0.], 'tol': float('inf')},
])
def test_bad_cartesian_request_never_reaches_joint_executor(arguments):
    runtime = Runtime('left')
    with pytest.raises(ValueError):
        execute_cartesian_primitive(runtime, 'move_to', arguments)
    assert not runtime.requested


def test_unreachable_cartesian_target_never_reaches_joint_executor():
    runtime = Runtime('left')
    result = execute_cartesian_primitive(runtime, 'move_to', {'arm': 'left', 'xyz': [10., 10., 10.]})
    assert result['failed'] and not result['completed']
    assert result['steps_used'] == 0
    assert not runtime.requested


@pytest.mark.parametrize('name,args', [('rotate_wrist', {'delta_yaw': .01}), ('rotate_pitch', {'delta_pitch': .01}),
                                     ('move_pose', {'target_yaw': .01})])
def test_cartesian_rotation_or_full_pose_uses_same_bounded_executor(name, args):
    runtime = Runtime('right')
    pose = end_effector_pose(MODEL, runtime.state, role='right_eef')
    if name == 'move_pose':
        # An explicitly unchanged pose tests full-pose parsing without branch-specific calibration.
        matrix = pose.rotation.as_matrix()
        args = {'xyz': pose.position_xyz.tolist(), 'target_yaw': float(np.arctan2(matrix[1,0],matrix[0,0]))}
    result = execute_cartesian_primitive(runtime, name, {'arm': 'right', 'max_steps': 200, 'tol': .001, **args})
    assert result['converged'], result
    assert result['position_error_m'] <= .001


def test_grounding_context_is_preserved_without_becoming_a_motion_parameter():
    runtime = Runtime('left')
    pose = end_effector_pose(MODEL, runtime.state, role='left_eef')
    result = execute_cartesian_primitive(runtime, 'move_to', {
        'arm': 'left', 'xyz': pose.position_xyz.tolist(),
        'grounding_id': 'frame:1', 'grounding_stage': 'fine_correction',
    })
    assert result['grounding_id'] == 'frame:1' and result['converged']
    with pytest.raises(ValueError, match='supports only'):
        execute_cartesian_primitive(runtime, 'move_to', {'arm': 'left', 'xyz': pose.position_xyz.tolist(), 'gripper': 1.})
