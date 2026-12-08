from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf, open_dict
from scipy.spatial.transform import Rotation

from enactive.runtime.simulator.habitat import (
    HabitatSimulatorClient,
    habitat_local_xyz_to_model_xy,
    quat_inverse_rotate_xyzw,
    quat_rotate_xyzw,
)


def test_habitat_quaternion_rotation_round_trip() -> None:
    angle = np.deg2rad(90.0) / 2.0
    quaternion = np.array([0.0, 0.0, np.sin(angle), np.cos(angle)])
    point = np.array([[1.0, 0.0, 0.0]])

    rotated = quat_rotate_xyzw(point, quaternion)
    restored = quat_inverse_rotate_xyzw(rotated, quaternion, np.zeros(3))

    np.testing.assert_allclose(rotated, [[0.0, 1.0, 0.0]], atol=1e-7)
    np.testing.assert_allclose(restored, point, atol=1e-7)


def test_habitat_local_xyz_uses_enactive_forward_left_signs() -> None:
    local_xyz = np.array([[2.0, 0.0, -3.0]])
    np.testing.assert_array_equal(
        habitat_local_xyz_to_model_xy(local_xyz),
        np.array([[3.0, -2.0]], dtype=np.float32),
    )


_FRONT_ORIENTATIONS = [
    pytest.param([0.0, 0.0, 0.0], id="level"),
    pytest.param([-0.5, 0.35, 0.0], id="pitched-with-yaw"),
    pytest.param([0.2, -0.6, 0.0], id="upward-with-negative-yaw"),
    pytest.param([-0.3, 2.8, 0.0], id="yaw-wraparound"),
]


def _configured_cameras(front_orientation):
    config = OmegaConf.create({
        "habitat": {
            "simulator": {
                "habitat_sim_v0": {},
                "agents": {
                    "main_agent": {
                        "sim_sensors": {
                            "rgb_sensor": {
                                "uuid": "rgb",
                                "orientation": front_orientation,
                                "position": [0.0, 1.5, 0.0],
                                "height": 120,
                                "width": 160,
                                "hfov": 90.0,
                            },
                        },
                    },
                },
            },
        },
    })
    client = object.__new__(HabitatSimulatorClient)
    client.eval_split = None
    client.sim_gpu = None
    client.success_distance = None
    client.save_video = False
    # Only the optional Habitat configuration context is supplied here; the
    # production method creates every sensor and its orientation unchanged.
    habitat_module = SimpleNamespace(config=SimpleNamespace(read_write=open_dict))
    client._configure_habitat_config(habitat_module, config)
    return config.habitat.simulator.agents.main_agent.sim_sensors


def _camera_forward(orientation):
    # Habitat applies fixed-axis X, then Y, then Z sensor rotations. The native
    # test below independently checks this convention using SensorFactory.
    return Rotation.from_euler("xyz", orientation).apply([0.0, 0.0, -1.0])


@pytest.mark.parametrize("front_orientation", _FRONT_ORIENTATIONS)
def test_configured_camera_names_follow_physical_view_directions(front_orientation):
    cameras = _configured_cameras(front_orientation)
    front = _camera_forward(cameras.rgb_sensor.orientation)
    horizontal_front = front * [1.0, 0.0, 1.0]
    horizontal_front /= np.linalg.norm(horizontal_front)
    physical_left = np.cross([0.0, 1.0, 0.0], horizontal_front)
    for view, expected_heading in (
        ("left", physical_left),
        ("right", -physical_left),
        ("rear", -horizontal_front),
    ):
        camera = cameras[f"rgb_{view}_sensor"]
        forward = _camera_forward(camera.orientation)
        horizontal = forward * [1.0, 0.0, 1.0]
        horizontal /= np.linalg.norm(horizontal)
        np.testing.assert_allclose(horizontal, expected_heading, atol=1e-7)
        np.testing.assert_allclose(forward[1], front[1], atol=1e-7)
        assert camera.uuid == f"rgb_{view}"
        for setting in ("position", "height", "width", "hfov"):
            assert camera[setting] == cameras.rgb_sensor[setting]
    np.testing.assert_array_equal(cameras.rgb_sensor.orientation, front_orientation)


@pytest.mark.parametrize("front_orientation", _FRONT_ORIENTATIONS)
def test_configured_camera_views_match_native_habitat_turns(front_orientation):
    # No renderer, scene assets, GPU, or benchmark checkout is needed. The
    # optional runtime supplies real sensor transforms and registered actions.
    habitat_sim = pytest.importorskip("habitat_sim")
    quaternion = pytest.importorskip("quaternion")
    magnum = pytest.importorskip("magnum")
    cameras = _configured_cameras(front_orientation)
    agent_config = habitat_sim.AgentConfiguration()
    for camera in cameras.values():
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = camera.uuid
        spec.sensor_type = habitat_sim.SensorType.COLOR
        spec.orientation = magnum.Vector3(*camera.orientation)
        spec.position = magnum.Vector3(*camera.position)
        agent_config.sensor_specifications.append(spec)
    agent_config.action_space = {
        name: habitat_sim.ActionSpec(name, habitat_sim.ActuationSpec(amount=15.0))
        for name in ("turn_left", "turn_right")
    }
    scene = habitat_sim.SceneGraph()
    agent = habitat_sim.Agent(scene.get_root_node().create_child(), agent_config)
    try:
        initial_state = habitat_sim.AgentState()
        initial_state.position = np.array([1.0, 0.0, -2.0])
        initial_state.rotation = quaternion.from_rotation_vector([0.0, 0.73, 0.0])
        agent.set_state(initial_state)
        baseline = agent.get_state()
        for camera in cameras.values():
            native_forward = quaternion.rotate_vectors(
                baseline.rotation.inverse() * baseline.sensor_states[camera.uuid].rotation,
                [0.0, 0.0, -1.0],
            )
            np.testing.assert_allclose(native_forward, _camera_forward(camera.orientation), atol=1e-6)
        for view, action, count in (
            ("left", "turn_left", 6),
            ("right", "turn_right", 6),
            ("rear", "turn_left", 12),
        ):
            agent.set_state(initial_state)
            for _ in range(count):
                agent.act(action)
            turned = agent.get_state()
            expected = quaternion.rotate_vectors(
                baseline.sensor_states[f"rgb_{view}"].rotation, [0.0, 0.0, -1.0],
            )
            actual = quaternion.rotate_vectors(turned.sensor_states["rgb"].rotation, [0.0, 0.0, -1.0])
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            np.testing.assert_allclose(turned.position, baseline.position, atol=1e-7)
    finally:
        agent.close()
