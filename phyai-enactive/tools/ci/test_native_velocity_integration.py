"""Real Habitat-Sim integration, independent of scene assets or rendering."""
import numpy as np
import pytest

habitat_sim = pytest.importorskip("habitat_sim")
mn = pytest.importorskip("magnum")


@pytest.mark.parametrize("yaw", [0., .2, -.2])
def test_native_velocity_translates_in_starting_body_frame(yaw):
    control = habitat_sim.physics.VelocityControl()
    control.controlling_lin_vel = control.controlling_ang_vel = True
    control.lin_vel_is_local = control.ang_vel_is_local = True
    control.linear_velocity = mn.Vector3(.3, 0, .1)
    control.angular_velocity = mn.Vector3(0, yaw, 0)
    start = habitat_sim.RigidState(mn.Quaternion.rotation(mn.Rad(.7), mn.Vector3.y_axis()), mn.Vector3(1, 2, 3))
    result = control.integrate_transform(1., start)
    expected = start.translation + start.rotation.transform_vector(control.linear_velocity)
    np.testing.assert_allclose(result.translation, expected, atol=1e-6)


@pytest.mark.parametrize("heading", [0., .7, -2.4])
@pytest.mark.parametrize("target", [[.3, .1, 0., 20.], [.3, -.1, 0., -20.], [1.2, .6, 0., 90.]])
def test_bounded_production_command_reaches_reported_pose_in_native_sdk(heading, target):
    from enactive.core.geometry.action import bounded_se2_command_from_spatial_trajectory

    command = bounded_se2_command_from_spatial_trajectory(
        np.asarray([target]), ctrl_freq=10., longitudinal_speed=4.,
        lateral_speed=2., angular_speed=4., hold_translation_m=0.,
    )
    assert not command.held
    control = habitat_sim.physics.VelocityControl()
    control.controlling_lin_vel = control.controlling_ang_vel = True
    control.lin_vel_is_local = control.ang_vel_is_local = True
    # BaseVelNonCylinderAction uses +X forward, -Z left and +Y yaw.
    control.linear_velocity = mn.Vector3(4. * command.velocity[0], 0., -2. * command.velocity[1])
    control.angular_velocity = mn.Vector3(0., 4. * command.velocity[2], 0.)
    start = habitat_sim.RigidState(mn.Quaternion.rotation(mn.Rad(heading), mn.Vector3.y_axis()), mn.Vector3(1, 2, 3))
    result = control.integrate_transform(.1, start)
    local = start.rotation.inverted().transform_vector(result.translation - start.translation)
    relative_heading = (start.rotation.inverted() * result.rotation).transform_vector(mn.Vector3.x_axis())
    actual = [local.x, -local.z, local.y, np.rad2deg(np.arctan2(-relative_heading.z, relative_heading.x))]
    np.testing.assert_allclose(actual, command.target_pose, atol=1e-5)
