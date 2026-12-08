"""IK closes against the one calibrated FK model and execution-supplied bounds."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from enactive.core.geometry.robot_kinematics import (
    COBOT_MAGIC_KINEMATIC_MODEL as MODEL,
    end_effector_pose,
    solve_end_effector_ik,
)

LOWER = np.array([-2.6179, 0., -2.967, -1.745, -1.22, -2.09439])
UPPER = np.array([2.6179, 3.14, 0., 1.745, 1.22, 2.09439])


def _problem(arm, q=None):
    offset = 0 if arm == 'left' else 7
    state = np.tile([.1, .35, -.45, .15, -.25, .2, .04], 2)
    if q is not None:
        state[offset:offset+6] = q
    options = dict(role=f'{arm}_eef', active_joints=MODEL.joints[offset:offset+6],
                   joint_min=LOWER, joint_max=UPPER)
    return state, offset, options


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_round_trip_uses_same_camera_and_dashboard_model(arm):
    target_state, offset, options = _problem(arm)
    pose = end_effector_pose(MODEL, target_state, role=options['role'])
    seed = target_state.copy()
    seed[offset:offset+6] += .01
    result = solve_end_effector_ik(MODEL, seed, pose.position_xyz, pose.rotation,
                                 **options, position_tolerance_m=1e-7,
                                 orientation_tolerance_rad=1e-7, max_evaluations=400)
    assert result.success
    assert result.position_error_m <= 1e-7
    assert result.orientation_error_rad <= 1e-7
    inactive = np.ones(14, dtype=bool)
    inactive[offset:offset+6] = False
    np.testing.assert_array_equal(result.joint_positions[inactive], seed[inactive])
    active = result.joint_positions[offset:offset+6]
    assert np.all(active >= LOWER) and np.all(active <= UPPER)
    assert next(c for c in MODEL.cameras if c.name == f'{arm}_eye_in_hand').attachment_role == options['role']


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_position_only_preserves_feedback_orientation(arm):
    seed, _, options = _problem(arm)
    pose = end_effector_pose(MODEL, seed, role=options['role'])
    target = pose.position_xyz + [.0001, 0., 0.]
    result = solve_end_effector_ik(MODEL, seed, target, **options)
    assert result.success
    actual = end_effector_pose(MODEL, result.joint_positions, role=options['role'])
    assert np.linalg.norm((actual.rotation.inv() * pose.rotation).as_rotvec()) <= 1e-4


def test_quaternion_sign_does_not_change_target():
    seed, _, options = _problem('left')
    pose = end_effector_pose(MODEL, seed, role=options['role'])
    result = solve_end_effector_ik(MODEL, seed, pose.position_xyz,
                                 Rotation.from_quat(-pose.rotation.as_quat()), **options)
    assert result.success


def test_unreachable_has_no_executable_target():
    seed, _, options = _problem('right')
    result = solve_end_effector_ik(MODEL, seed, [10., 10., 10.], **options, max_evaluations=15)
    assert not result.success
    assert result.joint_positions is None
    assert result.failure_reason in {'unreachable_target', 'max_evaluations'}


@pytest.mark.parametrize('target', [[0., 0.], [np.nan, 0., 0.], [np.inf, 0., 0.]])
def test_nonfinite_and_wrong_shape_are_rejected(target):
    seed, _, options = _problem('right')
    with pytest.raises(ValueError, match='target_position'):
        solve_end_effector_ik(MODEL, seed, target, **options)


@pytest.mark.parametrize('override', [dict(joint_min=np.ones(6)), dict(max_evaluations=True),
    dict(position_tolerance_m=0.), dict(orientation_tolerance_rad=np.nan),
    dict(active_joints=(MODEL.joints[0], MODEL.joints[0]))])
def test_invalid_limits_or_budgets_are_rejected(override):
    seed, _, options = _problem('right')
    with pytest.raises(ValueError):
        solve_end_effector_ik(MODEL, seed, [0., 0., 0.], **{**options, **override})


def test_urdf_loader_and_ik_share_prismatic_fixed_and_revolute_chain(tmp_path):
    from enactive.core.geometry.robot_kinematics import load_urdf_kinematic_model
    urdf = tmp_path / 'arm.urdf'
    urdf.write_text('''<robot name="fixture">
      <joint name="x" type="prismatic"><parent link="base"/><child link="x_link"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="yaw" type="revolute"><parent link="x_link"/><child link="arm"/>
        <axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
      <joint name="tool" type="fixed"><parent link="arm"/><child link="eef"/>
        <origin xyz=".2 0 0" rpy="0 0 0"/></joint>
    </robot>''')
    model, limits = load_urdf_kinematic_model(urdf, root_link='base', end_effector_links={'eef': 'eef'})
    assert model.joints == ('x', 'yaw')
    assert limits == {'x': (-1., 1.), 'yaw': (-3., 3.)}
    pose = end_effector_pose(model, [.3, .5], role='eef')
    np.testing.assert_allclose(pose.position_xyz, [.3 + .2*np.cos(.5), .2*np.sin(.5), 0.])
    solved = solve_end_effector_ik(model, [0., 0.], pose.position_xyz, pose.rotation,
                                 role='eef', active_joints=model.joints,
                                 joint_min=[-1., -3.], joint_max=[1., 3.])
    assert solved.success
    np.testing.assert_allclose(solved.joint_positions, [.3, .5], atol=1e-5)
