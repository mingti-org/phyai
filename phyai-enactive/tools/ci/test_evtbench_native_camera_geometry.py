"""Optional EVTBench camera geometry test; requires its Habitat-Lab/Sim runtime.

Run separately with the EVTBench habitat-lab checkout first on PYTHONPATH. Uses
real sensor nodes and registered native turns, without rendering or scene assets.
The physics body is represented only by its observed rigid transform; robot
loading, locomotion and full EVTBench rollouts are outside this test's scope.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("body_heading", (0.0, 0.73, -2.2))
def test_spot_camera_producer_matches_physical_axes_and_native_turns(body_heading):
    habitat_sim = pytest.importorskip("habitat_sim")
    mn = pytest.importorskip("magnum")
    quaternion = pytest.importorskip("quaternion")
    spot_module = importlib.import_module("habitat.articulated_agents.robots.spot_robot")
    expected_source = Path(__file__).resolve().parents[2] / (
        "benchmarks/EVTBench/habitat-lab/habitat/articulated_agents/robots/spot_robot.py"
    )
    assert Path(spot_module.__file__).resolve() == expected_source.resolve(), (
        "Run with benchmarks/EVTBench/habitat-lab first on PYTHONPATH; "
        "testing another Habitat fork does not validate EVTBench."
    )
    from habitat.articulated_agents.manipulator import Manipulator

    # Construct only the camera owner state: the actual producer's parameters
    # and update method run unchanged against native Habitat camera nodes.
    robot = object.__new__(spot_module.SpotRobot)
    robot.params = robot._get_spot_params()
    names = {"front": "jaw", "left": "left", "right": "right", "rear": "back"}
    config = habitat_sim.AgentConfiguration()
    for name in names.values():
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = f"agent_1_articulated_agent_{name}_rgb"
        spec.sensor_type = habitat_sim.SensorType.COLOR
        config.sensor_specifications.append(spec)
    config.action_space = {
        name: habitat_sim.ActionSpec(name, habitat_sim.ActuationSpec(amount=15.0))
        for name in ("turn_left", "turn_right")
    }
    scene = habitat_sim.SceneGraph()
    agent = habitat_sim.Agent(scene.get_root_node().create_child(), config)
    try:
        # A nonidentity agent frame exercises the producer's inverse-agent
        # transform, not just camera rotations in an identity scene.
        agent.scene_node.transformation = mn.Matrix4.translation(mn.Vector3(1, 0, -2)) @ mn.Matrix4.rotation_y(mn.Rad(-0.4))
        initial_agent_transform = agent.scene_node.transformation
        robot._sim = SimpleNamespace(
            _default_agent=agent,
            _sensors={key: SimpleNamespace(_sensor_object=value) for key, value in agent._sensors.items()},
        )
        robot.sim_obj = SimpleNamespace(
            transformation=mn.Matrix4.translation(mn.Vector3(2, 0.7, -3)) @ mn.Matrix4.rotation_y(mn.Rad(body_heading)),
            awake=False,
        )
        robot._cameras = {
            f"articulated_agent_{name}_rgb": [f"agent_1_articulated_agent_{name}_rgb"]
            for name in names.values()
        }
        robot._fix_joint_values = None
        for prefix in robot._cameras:
            assert robot.params.cameras[prefix].attached_link_id == -1
        Manipulator.update(robot)
        baseline = agent.get_state()
        body_forward = np.asarray(robot.base_transformation.transform_vector(mn.Vector3(1, 0, 0)))
        body_left = np.cross([0, 1, 0], body_forward)
        expected = {"front": body_forward, "left": body_left, "right": -body_left, "rear": -body_forward}
        axes = {}
        for view, native_name in names.items():
            sensor = baseline.sensor_states[f"agent_1_articulated_agent_{native_name}_rgb"]
            axes[view] = quaternion.rotate_vectors(sensor.rotation, [0, 0, -1])
            # The upstream Spot profile uses rounded 1.571/3.142 rad angles.
            np.testing.assert_allclose(axes[view], expected[view], atol=5e-4)
        for view, action, count in (
            ("left", "turn_left", 6),
            ("right", "turn_right", 6),
            ("rear", "turn_left", 12),
        ):
            agent.scene_node.transformation = initial_agent_transform
            for _ in range(count):
                agent.act(action)
            front = agent.get_state().sensor_states["agent_1_articulated_agent_jaw_rgb"]
            np.testing.assert_allclose(quaternion.rotate_vectors(front.rotation, [0, 0, -1]), axes[view], atol=5e-4)
            np.testing.assert_allclose(agent.get_state().position, baseline.position, atol=1e-6)
    finally:
        agent.close()
