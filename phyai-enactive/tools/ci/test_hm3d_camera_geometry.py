"""Four-view geometry for the camera profiles consumed by HM3D and OVON."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from enactive.runtime.simulator.objectnav_camera import load_objectnav_camera_profile


ROOT = Path(__file__).resolve().parents[2]
PROFILES = sorted((ROOT / "scripts/configs/simulators").glob("hm3d__*.yaml"))
DIRECTIONS = {
    "front": [0.0, 0.0, -1.0],
    "left": [-1.0, 0.0, 0.0],
    "right": [1.0, 0.0, 0.0],
    "rear": [0.0, 0.0, 1.0],
}


@pytest.mark.parametrize("profile_path", PROFILES, ids=lambda path: path.stem)
def test_native_navigation_profiles_name_physical_view_directions(profile_path):
    profile = load_objectnav_camera_profile(profile_path, requested_views=tuple(DIRECTIONS))
    assert set(profile.views) == set(DIRECTIONS)
    for view, expected in DIRECTIONS.items():
        forward = Rotation.from_euler("xyz", profile.views[view]).apply(DIRECTIONS["front"])
        np.testing.assert_allclose(forward, expected, atol=1e-7)


@pytest.mark.parametrize("overrides,match", [
    ({"camera_heigth": 1.5}, "unknown fields.*camera_heigth"),
    ({"width": True}, "positive integers"),
    ({"hfov": 180.0}, "hfov"),
    ({"camera_height": np.inf}, "camera_height.*finite"),
    ({"min_depth": 11.0, "max_depth": 10.0}, "min_depth < max_depth"),
    ({"views": {"left": [0.0, 1.2, 0.0]}}, "lacks requested views.*front"),
    ({"views": {"front": [0.0, 0.0]}}, "three orientation values"),
    ({"views": {"front": [0.0, np.nan, 0.0]}}, "views.front.*finite"),
    ({"views": {"front": [0.1, 0.0, 0.0]}}, "fixed horizontal orientation"),
    ({"views": {"front": [0.0, 0.0, 0.0], "forth": [0.0, 0.0, 0.0]}}, "canonical names"),
])
def test_native_camera_profile_rejects_invalid_geometry(tmp_path, overrides, match):
    path = tmp_path / "camera.yaml"
    payload = yaml.safe_load(PROFILES[0].read_text())
    path.write_text(yaml.safe_dump({**payload, **overrides}))
    with pytest.raises(ValueError, match=match):
        load_objectnav_camera_profile(path, requested_views=("front",))


def test_native_camera_profile_preserves_omegaconf_calibration_and_optional_views(tmp_path):
    path = tmp_path / "camera.yaml"
    payload = yaml.safe_load(PROFILES[0].read_text())
    payload.update(width=320, height="${width}", hfov=123.5, views={"front": [0.0, 0.25, 0.0]})
    path.write_text(yaml.safe_dump(payload))
    profile = load_objectnav_camera_profile(path, requested_views=("front",))
    assert (profile.width, profile.height, profile.hfov) == (320, 320, 123)
    assert profile.views == {"front": (0.0, 0.25, 0.0)}
    with pytest.raises(ValueError, match="lacks requested views.*rear"):
        load_objectnav_camera_profile(path, requested_views=("rear",))


@pytest.mark.parametrize("profile_path", PROFILES, ids=lambda path: path.stem)
@pytest.mark.parametrize("heading", [0.0, 0.73, -2.2])
def test_native_profile_sensor_transforms_match_registered_habitat_turns(profile_path, heading):
    habitat_sim = pytest.importorskip("habitat_sim")
    quaternion = pytest.importorskip("quaternion")
    magnum = pytest.importorskip("magnum")
    profile = load_objectnav_camera_profile(profile_path, requested_views=tuple(DIRECTIONS))
    config = habitat_sim.AgentConfiguration()
    for view, orientation in profile.views.items():
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid = f"{view}_rgb"
        sensor.sensor_type = habitat_sim.SensorType.COLOR
        sensor.orientation = magnum.Vector3(*orientation)
        sensor.position = magnum.Vector3(0.0, profile.camera_height, 0.0)
        config.sensor_specifications.append(sensor)
    config.action_space = {
        name: habitat_sim.ActionSpec(name, habitat_sim.ActuationSpec(amount=30.0))
        for name in ("turn_left", "turn_right")
    }
    scene = habitat_sim.SceneGraph()
    agent = habitat_sim.Agent(scene.get_root_node().create_child(), config)
    try:
        initial = habitat_sim.AgentState()
        initial.position = np.array([1.0, 0.0, -2.0])
        initial.rotation = quaternion.from_rotation_vector([0.0, heading, 0.0])
        agent.set_state(initial)
        baseline = agent.get_state()
        for view, expected in DIRECTIONS.items():
            sensor = baseline.sensor_states[f"{view}_rgb"]
            direction = quaternion.rotate_vectors(
                baseline.rotation.inverse() * sensor.rotation, DIRECTIONS["front"],
            )
            np.testing.assert_allclose(direction, expected, atol=1e-6)
        for view, action, count in (
            ("left", "turn_left", 3),
            ("right", "turn_right", 3),
            ("rear", "turn_left", 6),
        ):
            agent.set_state(initial)
            for _ in range(count):
                agent.act(action)
            turned = agent.get_state()
            expected = quaternion.rotate_vectors(
                baseline.sensor_states[f"{view}_rgb"].rotation, DIRECTIONS["front"],
            )
            actual = quaternion.rotate_vectors(turned.sensor_states["front_rgb"].rotation, DIRECTIONS["front"])
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            np.testing.assert_allclose(turned.position, baseline.position, atol=1e-7)
    finally:
        agent.close()
