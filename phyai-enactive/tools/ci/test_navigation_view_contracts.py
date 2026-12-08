"""Exercise simulator-owned camera routing before the shared canonical adapter."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import json_numpy
import numpy as np
import pytest

from enactive.core.common.wire_io import encode_image
from enactive.runtime.inference.navigation.visual import collect_current_view_rgbs
from enactive.runtime.simulator.base import EpisodeSpec
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.evtbench import EVTBenchSimulatorClient
from enactive.runtime.simulator.ue import UESimulatorClient


VIEWS = ("front", "left", "right", "rear")
UE_ROOT = Path(__file__).resolve().parents[2] / "benchmarks/UE-Navigation-Benchmark"


@pytest.fixture
def images():
    y, x = np.indices((7, 11))
    return {
        name: np.stack((x * 9 + i * 30, y * 12 + i * 20, x + 7 * y + i * 40), axis=-1).astype(np.uint8)
        for i, name in enumerate(VIEWS)
    }


def _native_ue_observation(images, order=VIEWS):
    return {
        "assignment_id": "run:episode", "env_id": "ue-0", "episode_id": "episode",
        "scene_id": "room", "instruction": "Inspect every direction.",
        "step_id": 0, "reset": True, "pos_xyz_cm": [125, -210, 75], "yaw_deg": 37,
        "image": encode_image(images["front"], ext=".png"),
        **{f"rgb_{name}": encode_image(images[name], ext=".png") for name in order},
        "dashboard_rgb_overhead": encode_image(np.full_like(images["front"], 251), ext=".png"),
    }


def _assert_canonical_images(packet, images, tmp_path):
    # Cross the actual JSON/numpy serialization and canonical receiver boundary.
    packet = json.loads(json_numpy.dumps(packet))
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(packet)
    selected = collect_current_view_rgbs(parsed, parsed.rgb, view_names=VIEWS, logger=None)
    assert tuple(selected) == VIEWS
    assert set(parsed.rgb_views) == set(VIEWS)
    for name in VIEWS:
        np.testing.assert_array_equal(selected[name], images[name])
    np.testing.assert_array_equal(parsed.rgb, images["front"])


@pytest.mark.parametrize("order", (VIEWS, tuple(reversed(VIEWS))))
def test_live_ue_native_four_views_reach_canonical_receiver(images, tmp_path, order, ue_follower_yaw_tolerance):
    client = UESimulatorClient(ue_bridge_url="http://unused.invalid", instruction="Inspect every direction.")
    client._last = _native_ue_observation(images, order)
    observation = client.get_observation()
    prepared = client.prepare_observation_for_act(observation)
    assert prepared["motion_yaw_tolerance_deg"] == ue_follower_yaw_tolerance
    assert not any(key.startswith("dashboard_") for key in prepared)
    _assert_canonical_images({"observation": prepared}, images, tmp_path)


def test_live_ue_canonical_views_are_authoritative(images, tmp_path, ue_follower_yaw_tolerance):
    client = UESimulatorClient(ue_bridge_url="http://unused.invalid", instruction="Inspect every direction.")
    client._last = _native_ue_observation({name: np.zeros_like(image) for name, image in images.items()})
    client._last["rgb_views"] = images
    prepared = client.prepare_observation_for_act(client.get_observation())
    _assert_canonical_images({"observation": prepared}, images, tmp_path)


@pytest.mark.parametrize("missing", VIEWS)
def test_live_ue_missing_native_view_is_not_replaced_by_front(images, tmp_path, missing, ue_follower_yaw_tolerance):
    client = UESimulatorClient(ue_bridge_url="http://unused.invalid", instruction="Inspect every direction.")
    client._last = _native_ue_observation(images)
    del client._last[f"rgb_{missing}"]
    prepared = client.prepare_observation_for_act(client.get_observation())
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request({"observation": prepared})
    with pytest.raises(ValueError, match=missing):
        collect_current_view_rgbs(parsed, parsed.rgb, view_names=VIEWS, logger=None)


@pytest.fixture
def navbench(monkeypatch):
    # Import the checked-out supported benchmark, not a test reimplementation.
    if not (UE_ROOT / "src/navbench/agents/canonical_http.py").is_file():
        pytest.skip("The UE benchmark submodule is not checked out")
    monkeypatch.syspath_prepend(str(UE_ROOT / "src"))
    return SimpleNamespace(
        config=importlib.import_module("navbench.agents.config"),
        http=importlib.import_module("navbench.agents.canonical_http"),
        codec=importlib.import_module("navbench.agents.models.enactive_evalsim"),
        core=importlib.import_module("navbench.core.agent"),
        worker=importlib.import_module("navbench.environment.hosting.worker"),
    )


@pytest.mark.parametrize("body_yaw", (-120, 0, 73))
def test_ue_launch_profile_camera_directions_in_physical_body_frame(navbench, body_yaw):
    profile = navbench.config.load_agent_profile("enactive")
    rig, width, height, capture_views = navbench.worker._sensor_rig_launch_settings({
        "schema": "navbench_sensor_rig", "sensors": profile.observation.as_wire(),
    })
    assert capture_views.split(",") == list(VIEWS)
    assert (width, height) == profile.observation.resolution
    # UE +X is forward, +Y is right, +yaw turns right. Compare each configured
    # optical axis with physical body axes after rotating the whole character.
    heading = math.radians(body_yaw)
    forward = np.array([math.cos(heading), math.sin(heading), 0])
    right = np.array([-math.sin(heading), math.cos(heading), 0])
    expected = {"front": forward, "left": -right, "right": right, "rear": -forward}
    for sensor in rig["sensors"]:
        geometry = sensor["geometry"]
        assert geometry["extrinsics_frame"] == "ue_embodiment_base_x_forward_y_right_z_up"
        pitch, yaw, _roll = map(math.radians, geometry["rotation_pyr_deg"])
        axis = np.array([
            math.cos(pitch) * math.cos(yaw + heading),
            math.cos(pitch) * math.sin(yaw + heading), math.sin(pitch),
        ])
        np.testing.assert_allclose(axis, expected[sensor["name"].split(".")[1]], atol=1e-6)


def test_formal_ue_native_png_codec_and_http_agent_keep_camera_identity(navbench, images, tmp_path):
    health = {
        "status": "ok", "simulator_name": "canonical", "session_capacity": 1,
        "current_view_names": list(VIEWS), "prompt_recipe": "cot_10img_current4view",
        "num_understander_frames": 6, "high_policy_active": False,
        "high_policy_mode": "off", "high_policy_scheduler": "env_steps",
    }
    captured = []

    def response(payload):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    def post(url, **kwargs):
        assert url.endswith("/act")
        captured.append(kwargs["json"])
        return response({"schema_version": 2, "control_mode": "continuous", "stop": True})

    session = SimpleNamespace(get=lambda *_args, **_kwargs: response(health), post=post, close=lambda: None)
    agent = navbench.http.CanonicalHTTPAgent(
        agent_profile=navbench.config.load_agent_profile("enactive"), endpoint="http://policy.invalid",
        connect_timeout_s=1, request_timeout_s=1, transport_retries=0,
        motion_yaw_tolerance_deg=3, session=session,
    )
    native = json.loads(json.dumps(_native_ue_observation(images, tuple(reversed(VIEWS)))))
    observation = navbench.codec.decode_evalsim_request(native)
    agent.reset(navbench.core.EpisodeContext(observation.identity, "vln", "go2", policy_context={
        "instruction": native["instruction"],
    }))
    decision = agent.act(observation)
    assert isinstance(decision.action, navbench.core.StopAction)
    assert len(captured) == 1
    assert not any(key.startswith("dashboard_") for key in captured[0]["observation"])
    _assert_canonical_images(captured[0], images, tmp_path)


@pytest.mark.parametrize("reverse", (False, True))
def test_evtbench_native_sensor_names_reach_canonical_receiver(images, tmp_path, reverse):
    from enactive.runtime.simulator.evtbench_worker import _collect_rgb_views

    # These are native sensor UUIDs, including back -> canonical rear. Keep the
    # fixture independent from the implementation's mapping to detect swaps.
    native = {
        "agent_1_articulated_agent_jaw_rgb": images["front"],
        "agent_1_articulated_agent_left_rgb": images["left"],
        "agent_1_articulated_agent_right_rgb": images["right"],
        "agent_1_articulated_agent_back_rgb": images["rear"],
        "agent_0_head_rgb": np.full_like(images["front"], 254),
    }
    # Habitat delivers RGBA; alpha must be stripped without channel changes.
    native = {key: np.dstack((value, np.full(value.shape[:2], 199, dtype=np.uint8))) for key, value in native.items()}
    if reverse:
        native = dict(reversed(tuple(native.items())))
    response = {"pose_world": [10, 2, 20, 0.7], "step": 0, "rgb_views": _collect_rgb_views(native)}
    client = EVTBenchSimulatorClient(env_config="stt", env_root=tmp_path, env_python=tmp_path / "python")
    client._current_spec = EpisodeSpec("ep", "Follow the person.", "room", {
        "artifact_id": "stt_000001", "dataset_index": 1, "official_episode_id": "native-ep",
    })
    client._initial_world_pose = np.asarray(response["pose_world"], dtype=np.float64)
    client._trajectory = [[0, 0, 0]]
    client._update_observation(response, reset=True)
    prepared = client.prepare_observation_for_act(client.get_observation())
    _assert_canonical_images({"observation": prepared}, images, tmp_path)


@pytest.mark.parametrize("native_name", ("jaw", "left", "right", "back"))
def test_evtbench_missing_native_sensor_fails_at_worker_boundary(images, native_name):
    from enactive.runtime.simulator.evtbench_worker import _collect_rgb_views

    observations = {
        f"agent_1_articulated_agent_{native}_rgb": images[view]
        for native, view in zip(("jaw", "left", "right", "back"), VIEWS, strict=True)
    }
    del observations[f"agent_1_articulated_agent_{native_name}_rgb"]
    with pytest.raises(KeyError, match=native_name):
        _collect_rgb_views(observations)
