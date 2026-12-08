from __future__ import annotations

import logging
import json

import json_numpy
import numpy as np
import pytest

from enactive.runtime.inference.navigation.visual import collect_current_view_rgbs
from enactive.runtime.client.dashboard import Dashboard
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator import go2
from enactive.runtime.simulator.go2 import (
    GO2_MODEL_CAMERA_VIEWS,
    GO2_SINGLE_CAMERA_VIEWS,
    Go2Adapter,
    Go2SimulatorClient,
    normalize_go2_camera_views,
)


def _seed_pose(client: Go2SimulatorClient) -> None:
    client._odom[0] = 1.0
    client._odom[4] = 1.0
    client._origin = (0.0, 0.0, 0.0)
    client._obs_origin = (0.0, 0.0, 0.0)


def _rgb(value: int) -> np.ndarray:
    return np.full((64, 96, 3), value, dtype=np.uint8)


def _assert_resized_constant_view(image: np.ndarray, value: int) -> None:
    assert image.shape == (270, 480, 3)
    assert image.dtype == np.uint8
    assert int(image.min()) == value
    assert int(image.max()) == value


def test_go2_camera_views_auto_follows_server_current4view() -> None:
    assert normalize_go2_camera_views("front") == GO2_SINGLE_CAMERA_VIEWS
    assert normalize_go2_camera_views("front,left,right,rear") == GO2_MODEL_CAMERA_VIEWS
    assert (
        normalize_go2_camera_views(
            "auto",
            server_current_view_names=("front", "left", "right", "rear"),
        )
        == GO2_MODEL_CAMERA_VIEWS
    )
    assert (
        normalize_go2_camera_views(
            "auto",
            server_current_view_names=(),
        )
        == GO2_SINGLE_CAMERA_VIEWS
    )


def test_go2_front_mode_keeps_legacy_d435_payload() -> None:
    client = Go2SimulatorClient("go forward", camera_views="front")
    try:
        _seed_pose(client)
        depth = np.ones((64, 96), dtype=np.float32)
        with client._frame_cond:
            client._latest_views = {"front": _rgb(17)}
            client._latest_depth = depth
            client._latest_capture_ts = 10.0
        obs = client.get_observation()
        assert obs["camera_views"] == ["front"]
        assert obs["camera_source"] == "d435"
        assert "depth" in obs
        assert "rgb_front" not in obs
        np.testing.assert_array_equal(obs["rgb"], _rgb(17))
    finally:
        client.close()


def test_go2_fourcam_payload_feeds_current_views(tmp_path) -> None:
    client = Go2SimulatorClient(
        "go forward",
        camera_views="front,left,right,rear",
        fourcam_map=str(tmp_path / "missing.json"),
    )
    try:
        _seed_pose(client)
        views = {
            "front": _rgb(10),
            "left": _rgb(20),
            "right": _rgb(30),
            "rear": _rgb(40),
        }
        with client._frame_cond:
            client._latest_views = dict(views)
            client._latest_depth = None
            client._latest_capture_ts = 10.0
        obs = client.get_observation()
        assert obs["camera_views"] == list(GO2_MODEL_CAMERA_VIEWS)
        assert obs["camera_source"].startswith("usb_fourcam")
        assert "depth" not in obs
        for name, image in views.items():
            _assert_resized_constant_view(obs["rgb_views"][name], int(image[0, 0, 0]))
        _assert_resized_constant_view(obs["rgb"], 10)

        adapter = Go2Adapter(debug_dir_fallback=tmp_path)
        sim_obs = adapter.parse_request({"observation": obs})
        current_views = collect_current_view_rgbs(
            sim_obs,
            sim_obs.rgb,
            view_names=GO2_MODEL_CAMERA_VIEWS,
            logger=logging.getLogger("test_go2_multiview"),
        )
        assert tuple(current_views) == GO2_MODEL_CAMERA_VIEWS
        for name, image in views.items():
            _assert_resized_constant_view(current_views[name], int(image[0, 0, 0]))
    finally:
        client.close()


def test_dashboard_live_preview_exposes_go2_four_raw_views() -> None:
    dashboard = Dashboard(port=0, autostart=False)
    views = {
        "front": _rgb(10),
        "left": _rgb(20),
        "right": _rgb(30),
        "rear": _rgb(40),
    }
    dashboard.update_live_views(views, pose=[0.0, 0.0, 0.0], instruction="go forward")
    assert dashboard._state["raw_view_names"] == list(GO2_MODEL_CAMERA_VIEWS)
    assert set(dashboard._frame_bundle_frames) == {
        "overlay",
        "front",
        "left",
        "right",
        "rear",
    }


@pytest.mark.parametrize("mode", ("stream", "snapshot", "retrieve_fallback"))
def test_go2_uvc_mapping_and_rgb_orientation_reach_model_views(tmp_path, monkeypatch, mode):
    y, x = np.indices((6, 9))
    views = {
        name: np.stack((x * 8 + i * 40, y * 13 + i * 20, x + y * 2 + i * 30), axis=-1).astype(np.uint8)
        for i, name in enumerate(("front", "left", "right", "rear"))
    }
    # Physical device association is installation data, not dictionary order.
    devices = dict(zip(("rear", "front", "right", "left"), ("port-a", "port-b", "port-c", "port-d"), strict=True))
    native_bgr = {devices[name]: image[..., ::-1].copy() for name, image in views.items()}
    mapping = tmp_path / "fourcam.json"
    mapping.write_text(json.dumps({name: {"device": device, "usb_bus": ""} for name, device in devices.items()}))

    class Capture:
        def __init__(self, device):
            self.frame = native_bgr[device]

        def grab(self):
            return True

        def retrieve(self):
            return (False, None) if mode == "retrieve_fallback" else self.read()

        def read(self):
            return True, self.frame.copy()

        def release(self):
            pass

    # Only USB discovery and VideoCapture are substituted. Mapping load, device
    # association, capture mode, BGR decode, payload and receiver execute normally.
    monkeypatch.setattr(go2, "_candidate_video_devices", lambda spec: [spec["device"]])
    monkeypatch.setattr(go2, "_open_cv_capture", lambda device, **kwargs: Capture(device))
    client = Go2SimulatorClient(
        "Inspect the cameras", camera_views="front,left,right,rear", fourcam_map=str(mapping),
        fourcam_capture_mode="stream" if mode == "retrieve_fallback" else mode,
        history_width=9, history_height=6,
    )
    try:
        _seed_pose(client)
        client._cam.start()
        captured, depth = client._read_camera()
        assert depth is None
        with client._frame_cond:
            client._latest_views = captured
            client._latest_capture_ts = 10.0
        packet = json.loads(json_numpy.dumps({"observation": client.get_observation()}))
        observation = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(packet)
        selected = collect_current_view_rgbs(observation, observation.rgb, view_names=tuple(views), logger=None)
        for name, expected in views.items():
            np.testing.assert_array_equal(selected[name], expected)
        np.testing.assert_array_equal(observation.rgb, views["front"])
    finally:
        client.close()
