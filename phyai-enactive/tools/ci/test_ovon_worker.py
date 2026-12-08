"""Small OVON worker contracts; benchmark assets are not opened here."""

from pathlib import Path
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.runtime.simulator.ovon_worker import (
    NativeRuntime,
    _named_rgb_sensor_config,
    NATIVE_ACTIONS,
    _assert_shadow_pose_unchanged,
    _collection_scene_config,
    _logical_scene_id,
    habitat_pose_to_se2,
    register_ovon_simulator,
)


@pytest.mark.parametrize("kind", ["attrs", "dataclass"])
def test_named_rgb_config_preserves_native_fields(kind):
    import attr
    from dataclasses import dataclass, field
    from omegaconf import OmegaConf

    if kind == "attrs":
        @attr.s(auto_attribs=True, slots=True)
        class Base:
            width: int = 640
            height: int = 480
            hfov: int = 90
            position: list[float] = attr.Factory(lambda: [0., 0., 0.])
    else:
        @dataclass
        class Base:
            width: int = 640
            height: int = 480
            hfov: int = 90
            position: list[float] = field(default_factory=lambda: [0., 0., 0.])

    cls = _named_rgb_sensor_config(Base)
    first = cls(width=320, height=240, hfov=120, uuid="left_rgb")
    second = cls()
    first.position[1] = 1.5
    assert second.position == [0., 0., 0.]
    cfg = OmegaConf.structured(first)
    assert (cfg.width, cfg.height, cfg.hfov, cfg.uuid, cfg.type) == (
        320, 240, 120, "left_rgb", "OVONNamedRGBSensor")


def test_ovon_navmesh_lifecycle_and_failure(monkeypatch):
    events = []

    class Settings:
        def set_defaults(self):
            pass

    class Sim:
        def __init__(self, config):
            self.habitat_config = config
            self.pathfinder = object()
            self.succeed = True

        def reconfigure(self, config, ep_info, should_close_on_new_scene):
            events.append(("reconfigure", config.scene, ep_info, should_close_on_new_scene))
            self.habitat_config = config

        def recompute_navmesh(self, pathfinder, settings, *, include_static_objects):
            assert pathfinder is self.pathfinder
            assert include_static_objects is False
            events.append(("rebuild", settings.agent_height, settings.agent_radius,
                           settings.agent_max_climb, settings.cell_height))
            return self.succeed

    registered = {"Sim-v0": Sim}

    def register_simulator(*, name):
        def decorate(cls):
            registered[name] = cls
            return cls
        return decorate

    monkeypatch.setitem(sys.modules, "habitat_sim", SimpleNamespace(NavMeshSettings=Settings))
    monkeypatch.setitem(sys.modules, "habitat.core.registry", SimpleNamespace(
        registry=SimpleNamespace(register_simulator=register_simulator)))
    monkeypatch.setitem(sys.modules, "habitat.sims.habitat_simulator.habitat_simulator",
                        SimpleNamespace(HabitatSim=Sim))
    cls = register_ovon_simulator()

    def config(scene, radius=.17):
        return SimpleNamespace(scene_dataset="scenes.json", scene=scene, agents=SimpleNamespace(
            main_agent=SimpleNamespace(height=1.41, radius=radius)))

    sim = cls(config("a"))
    assert registered["Sim-v0"] is Sim
    assert events == [("rebuild", 1.41, .17, .1, .05)]
    sim.reconfigure(config("a"), ep_info="episode", should_close_on_new_scene=False)
    assert events[-1] == ("reconfigure", "a", "episode", False)
    sim.reconfigure(config("b"))
    assert [event[0] for event in events[-2:]] == ["reconfigure", "rebuild"]
    sim.reconfigure(config("b", radius=.2))
    assert events[-1] == ("rebuild", 1.41, .2, .1, .05)
    sim.succeed = False
    for _ in range(2):
        with pytest.raises(RuntimeError, match="OVON navmesh rebuild failed for c"):
            sim.reconfigure(config("c"))


@pytest.mark.parametrize("pattern", ["/foreign/hm3d/*.glb", "../hm3d/*.glb"])
def test_collection_scene_config_rejects_nonportable_paths(tmp_path, pattern):
    path = tmp_path / "scenes.json"
    path.write_text(json.dumps({"stages": {"paths": {".glb": [pattern]}}}))
    with pytest.raises(ValueError, match="relative to --ovon-scenes-dir"):
        _collection_scene_config(path, tmp_path / "assets")


def test_teacher_progress_resets_on_student_handoff_not_teacher_phase():
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.collection = True
    runtime.shadow_first_step = None
    runtime.teacher_best_distance = None
    runtime.teacher_stagnation = 0
    runtime.teacher_actions = []
    runtime.native_step = 0
    runtime.pose = lambda: np.zeros(3)
    runtime.observation = lambda extra: extra
    distances = iter([.3, 2., 1.8, 1.8, 1.8])
    state = SimpleNamespace(distance=.5)
    def step(action):
        state.distance = next(distances)
        return {}
    runtime.env = SimpleNamespace(episode_over=False, step=step,
                                  current_episode=SimpleNamespace(_shortest_path_cache=object()))
    runtime._teacher_target_distance = lambda: state.distance
    runtime.step(1, execution_owner='teacher')
    assert runtime.env.current_episode._shortest_path_cache is None
    assert runtime.teacher_best_distance == .3
    runtime.step(1, execution_owner='student')
    assert runtime.teacher_best_distance is None
    runtime.step(1, execution_owner='teacher')
    assert runtime.teacher_best_distance == 1.8
    assert runtime.teacher_stagnation == 0
    runtime.step(2, execution_owner='teacher')
    runtime.step(2, execution_owner='teacher')
    assert runtime.teacher_stagnation == 2
    assert runtime.teacher_best_distance == 1.8


def test_teacher_progress_distance_uses_fixed_target_navmesh(monkeypatch):
    import sys
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.teacher_state = {'target_position': [3., 0., 4.]}
    def find_path(query):
        np.testing.assert_array_equal(query.requested_start, [0., 0., 0.])
        np.testing.assert_array_equal(query.requested_end, [3., 0., 4.])
        query.geodesic_distance = 7.
        return True
    runtime.env = SimpleNamespace(sim=SimpleNamespace(
        get_agent_state=lambda: SimpleNamespace(position=[0., 0., 0.]),
        pathfinder=SimpleNamespace(find_path=find_path)))
    monkeypatch.setitem(sys.modules, 'habitat_sim', SimpleNamespace(ShortestPath=SimpleNamespace))
    assert runtime._teacher_target_distance() == 7.


def test_shadow_isolation_normalizes_source_quaternion_and_detects_changes():
    from scipy.spatial.transform import Rotation

    def state(q, position=(0., 0., 0.)):
        return SimpleNamespace(position=np.array(position), rotation=SimpleNamespace(
            x=q[0], y=q[1], z=q[2], w=q[3]))

    # Real source episode 66: the old self-dot check falsely rejected this.
    q = np.array([0., .93988, 0., -.34149], dtype=np.float32).astype(float)
    assert q @ q < 1 - 1e-7
    before = state(q)
    for equivalent in (q, -q, q / np.linalg.norm(q), 2 * q):
        _assert_shadow_pose_unchanged(before, state(equivalent))
    changed = (Rotation.from_quat(q) * Rotation.from_euler('y', .01, degrees=True)).as_quat()
    with pytest.raises(RuntimeError, match='changed the main agent state'):
        _assert_shadow_pose_unchanged(before, state(changed))
    with pytest.raises(RuntimeError, match='changed the main agent state'):
        _assert_shadow_pose_unchanged(before, state(q, (.001, 0., 0.)))
    with pytest.raises(ValueError):
        _assert_shadow_pose_unchanged(before, state(np.zeros(4)))


def test_ovon_native_action_and_pose_contract():
    assert NATIVE_ACTIONS == {
        0: "stop",
        1: "move_forward",
        2: "turn_left",
        3: "turn_right",
    }
    np.testing.assert_allclose(
        habitat_pose_to_se2([0, 0, -2], [0, 0, 0, 1]), [2, 0, 0]
    )
    left = habitat_pose_to_se2(
        [-2, 0, 0], [0, math.sqrt(0.5), 0, math.sqrt(0.5)]
    )
    np.testing.assert_allclose(left, [0, 2, math.pi / 2], atol=1e-7)


def test_ovon_scene_identity_is_relative_to_scene_root():
    root = Path("/datasets/scene_datasets")
    scene = root / "hm3d/val/00877-scene/scene.basis.glb"
    assert _logical_scene_id(str(scene), root) == (
        "hm3d/val/00877-scene/scene.basis.glb"
    )
    assert _logical_scene_id(
        "./data/scene_datasets/hm3d/val/00877-scene/scene.basis.glb", root
    ) == "hm3d/val/00877-scene/scene.basis.glb"
    with pytest.raises(ValueError, match="Unsupported OVON scene path"):
        _logical_scene_id("/foreign/scene.glb", root)
