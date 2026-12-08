from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import threading
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pytest
import yaml
from scipy.spatial.transform import Rotation

from cli.commands import data as data_command
from enactive.data.trajectory.studio import _is_loopback_host, create_sources
from enactive.data.trajectory.studio.annotation import (
    AnnotationValidationError,
    default_annotation_document,
    normalize_annotation_document,
)
from enactive.data.trajectory.studio.camera import (
    attach_registered_camera,
    build_camera_calibration,
    normalize_camera_specs,
)
from enactive.data.trajectory.studio.contract import CameraCalibration
from enactive.data.trajectory.studio.kinematics import derive_kinematic_scene
from enactive.data.trajectory.studio import materialize as studio_materialize
from enactive.data.trajectory.studio.materialize import materialize_lerobot_v3_episode
from enactive.core.geometry.robot_description import load_dataset_kinematic_models
from enactive.data.trajectory.studio.semantics import semantic_dimension_label
from enactive.data.common.lerobot_metadata import feature_image_size
from enactive.data.trajectory.studio.formatting import (
    canonicalize_support_frame,
    format_numeric_channels,
    infer_support_frame,
    normalize_coordinate_spec,
    normalize_format_spec,
)
from enactive.data.trajectory.studio.source import _demo_track
from enactive.data.trajectory.studio import source as studio_source
from enactive.data.trajectory.studio.server import TrajectoryStudio, TrajectoryStudioServer
from enactive.data.trajectory.studio.source import LeRobotStudioSource, SyntheticStudioSource
from enactive.data.trajectory.studio.workspace import AnnotationWorkspace
from enactive.data.trajectory.joint_position import LeRobotV3JointPositionDataset


ROOT = Path(__file__).resolve().parents[2]
OFFLINE_RUNTIME = Path("scripts/configs/runtime/rlt__offline_actor_critic.yaml")


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (48, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_lerobot_fixture(root: Path) -> None:
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v2.0",
        "robot_type": "panda",
        "fps": 10,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.image": {"dtype": "image", "shape": [32, 48, 3]},
            "observation.wrist_image": {"dtype": "image", "shape": [32, 48, 3]},
            "observation.state": {
                "dtype": "float32",
                "shape": [8],
                "names": ["state"],
            },
            "action": {"dtype": "float32", "shape": [7], "names": ["actions"]},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 4, "tasks": [0]}) + "\n",
        encoding="utf-8",
    )
    (root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "把方块放到托盘中"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    state = np.asarray(
        [
            [0.30, -0.10, 0.60, 0.0, 0.0, 0.0, 0.04, -0.04],
            [0.34, -0.08, 0.64, 0.0, 0.1, 0.0, 0.03, -0.03],
            [0.38, -0.04, 0.70, 0.0, 0.2, 0.0, 0.02, -0.02],
            [0.42, 0.00, 0.66, 0.0, 0.3, 0.0, 0.005, -0.005],
        ],
        dtype=np.float32,
    )
    rows = []
    for index in range(4):
        rows.append(
            {
                "observation.image": {"bytes": _png_bytes((40 + index * 20, 100, 130)), "path": None},
                "observation.wrist_image": {"bytes": _png_bytes((120, 45 + index * 20, 70)), "path": None},
                "observation.state": state[index].tolist(),
                "action": [0.01 * index] * 7,
                "frame_index": index,
                "episode_index": 0,
                "task_index": 0,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet")


def _write_materializable_lerobot_v3_fixture(root: Path) -> None:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    video = root / "videos/observation.images.front/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 48, 32, "yuv420p"
        for index in range(7):
            pixels = np.full((32, 48, 3), 20 + index * 30, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    info = {
        "codebase_version": "v3.0",
        "robot_type": "fixture_arm",
        "fps": 10,
        "total_episodes": 1,
        "total_frames": 5,
        "total_tasks": 1,
        "total_videos": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["joint_0", "joint_1"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["joint_0", "joint_1"]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "observation.images.front": {
                "dtype": "video",
                "shape": [32, 48, 3],
                "names": ["height", "width", "channels"],
            },
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    rows = [
        {
            "observation.state": [float(index), float(index + 1)],
            "action": [float(index + 0.5), float(index + 1.5)],
            "timestamp": index / 10,
            "frame_index": index,
            "episode_index": 0,
            "index": index,
            "task_index": 0,
        }
        for index in range(5)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    episode = {
        "episode_index": 0,
        "tasks": ["Stack the cube."],
        "length": 5,
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": 5,
        "videos/observation.images.front/chunk_index": 0,
        "videos/observation.images.front/file_index": 0,
        "videos/observation.images.front/from_timestamp": 0.2,
        "videos/observation.images.front/to_timestamp": 0.7,
    }
    pq.write_table(pa.Table.from_pylist([episode]), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": "Stack the cube."}]),
        root / "meta/tasks.parquet",
    )


def _write_lerobot_v3_fixture(root: Path) -> None:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "unitree_g1",
        "fps": 30,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [4],
                "names": [
                    "left_leg_joint_1_rad",
                    "right_leg_joint_1_rad",
                    "left_arm_joint_1_rad",
                    "right_arm_joint_1_rad",
                ],
            },
            "action": {
                "dtype": "float32",
                "shape": [2],
                "names": ["left_arm_joint_1_rad", "right_arm_joint_1_rad"],
            },
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": 0,
                    "tasks": ["move box"],
                    "length": 3,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "stats/observation.state/q01": [0.0] * 4,
                    "stats/observation.state/q99": [0.1] * 4,
                },
                {
                    "episode_index": 1,
                    "tasks": ["missing shard"],
                    "length": 2,
                    "data/chunk_index": 0,
                    "data/file_index": 1,
                    "stats/observation.state/q01": [0.0] * 4,
                    "stats/observation.state/q99": [100.0] * 4,
                },
                {
                    "episode_index": 2,
                    "tasks": ["moving locally"],
                    "length": 3,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "stats/observation.state/q01": [0.0] * 4,
                    "stats/observation.state/q99": [2.0] * 4,
                },
            ]
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "observation.state": [float(index)] * 4,
                    "action": [float(index)] * 2,
                    "episode_index": 0,
                    "frame_index": index,
                    "task_index": 0,
                }
                for index in range(3)
            ]
            + [
                {
                    "observation.state": [float(index + 3)] * 4,
                    "action": [float(index + 3)] * 2,
                    "episode_index": 2,
                    "frame_index": index,
                    "task_index": 0,
                }
                for index in range(3)
            ]
        ),
        root / "data/chunk-000/file-000.parquet",
    )


def _g1_joint_names() -> list[str]:
    return [
        "kLeftHipPitch.q",
        "kLeftHipRoll.q",
        "kLeftHipYaw.q",
        "kLeftKnee.q",
        "kLeftAnklePitch.q",
        "kLeftAnkleRoll.q",
        "kRightHipPitch.q",
        "kRightHipRoll.q",
        "kRightHipYaw.q",
        "kRightKnee.q",
        "kRightAnklePitch.q",
        "kRightAnkleRoll.q",
        "kWaistYaw.q",
        "kWaistRoll.q",
        "kWaistPitch.q",
        "kLeftShoulderPitch.q",
        "kLeftShoulderRoll.q",
        "kLeftShoulderYaw.q",
        "kLeftElbow.q",
        "kLeftWristRoll.q",
        "kLeftWristPitch.q",
        "kLeftWristyaw.q",
        "kRightShoulderPitch.q",
        "kRightShoulderRoll.q",
        "kRightShoulderYaw.q",
        "kRightElbow.q",
        "kRightWristRoll.q",
        "kRightWristPitch.q",
        "kRightWristYaw.q",
    ]


def test_synthetic_studio_covers_all_robot_morphologies() -> None:
    source = SyntheticStudioSource()
    views = [source.episode(index) for index in range(3)]

    assert [view.task_type for view in views] == ["navigation", "manipulation", "whole_body"]
    assert len(views[0].cameras) == 4
    assert all(camera.calibration is not None for view in views for camera in view.cameras)
    assert all(
        len(camera.calibration.positions) == view.frame_count
        for view in views
        for camera in view.cameras
    )
    assert [camera.attachment_role for camera in views[0].cameras] == ["base"] * 4
    assert [camera.attachment_role for camera in views[1].cameras] == [
        "center",
        "left_eef",
        "right_eef",
        "",
    ]
    assert [camera.attachment_role for camera in views[2].cameras] == [
        "root",
        "left_eef",
        "right_eef",
    ]
    assert {track.role for track in views[1].trajectories} >= {"center", "left_eef", "right_eef"}
    assert {track.comparison_group for track in views[0].trajectories} == {"navigation-path"}
    assert not any("fingertip" in track.role for track in views[2].trajectories)
    articulated = [track for track in views[2].trajectories if track.articulation_points]
    assert {(track.role, len(track.articulation_edges)) for track in articulated} == {
        ("left_eef", 15),
        ("right_eef", 15),
    }
    assert len(views[2].signals[0].dimension_labels) == 32
    assert views[0].support_frame.kind == "base_support"
    assert views[0].support_frame.source_origin == (0.0, 0.0, 0.0)
    assert views[1].support_frame.kind == "base_support"
    assert views[2].support_frame.kind == "base_support"
    assert all(view.support_frame.origin_quality != "local_estimate" for view in views)


def test_fingertip_xyz_remains_raw_instead_of_becoming_history_tracks() -> None:
    trajectories, _, raw_fields, task_type = format_numeric_channels(
        {
            "observation.left_fingertips": np.zeros((4, 5, 3), dtype=np.float32),
        },
        info={
            "robot_type": "custom_dexterous_hand",
            "features": {
                "observation.left_fingertips": {
                    "names": ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"],
                },
            },
        },
        profile="auto",
    )

    assert task_type == "whole_body"
    assert trajectories == []
    assert raw_fields[0].detected_as == "numeric"


def test_lerobot_source_formats_cameras_pose_and_signals(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot"
    _write_lerobot_fixture(dataset)
    source = LeRobotStudioSource(dataset, source_id="fixture")

    summary = source.summary()
    view = source.episode(0)
    assert summary.task_type == "manipulation"
    assert all(camera.image_size == (48, 32) for camera in view.cameras)
    assert all(camera.calibration is not None for camera in view.cameras)
    assert all(camera.calibration.fov_quality == "unavailable" for camera in view.cameras)
    assert summary.camera_count == 2
    assert view.instruction == "把方块放到托盘中"
    assert view.support_frame.kind == "single_track_local_support"
    assert view.support_frame.origin_quality == "local_estimate"
    assert view.support_frame.source_origin == (0.3, -0.1, 0.0)
    assert [camera.label for camera in view.cameras] == ["主相机", "腕部相机"]
    assert [(track.id, track.source_type, track.category) for track in view.trajectories] == [
        ("observation-state", "state", "eef"),
        ("action-eef-target", "action", "eef"),
    ]
    tracks = {track.id: track for track in view.trajectories}
    wrist = next(camera for camera in view.cameras if camera.key == "observation.wrist_image")
    assert wrist.calibration.positions == []
    assert wrist.calibration.position_quality == "unavailable"
    assert wrist.calibration.orientation_quality == "unavailable"
    main = next(camera for camera in view.cameras if camera.key == "observation.image")
    assert main.calibration.position_quality == "unavailable"
    assert main.calibration.positions == []
    assert tracks["observation-state"].comparison_group == "eef"
    assert tracks["action-eef-target"].comparison_group == "eef"
    expected_source_target = (
        np.asarray([0.38, -0.04, 0.70]) + np.asarray([0.02, 0.02, 0.02]) * 0.05
    )
    np.testing.assert_allclose(
        tracks["action-eef-target"].positions[2],
        expected_source_target - np.asarray(view.support_frame.source_origin),
        atol=1e-6,
    )
    assert tracks["action-eef-target"].line_style == "dashed"
    assert tracks["observation-state"].gripper_openings == [0.08, 0.06, 0.04, 0.01]
    assert tracks["action-eef-target"].gripper_openings == [0.04, 0.0396, 0.0392, 0.0388]
    assert tracks["observation-state"].gripper_opening_unit == "m"
    assert tracks["observation-state"].gripper_opening_quality == "control_contract"
    assert len(tracks["observation-state"].gripper_axes) == 4
    assert len(tracks["action-eef-target"].gripper_axes) == 4
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(tracks["observation-state"].gripper_axes), axis=1),
        np.ones(4),
        atol=1e-6,
    )
    assert {signal.key for signal in view.signals} == {
        "observation.state",
        "action",
        "studio.observed_response",
    }
    signals = {signal.key: signal for signal in view.signals}
    assert signals["observation.state"].dimension_labels == [
        "eef_x",
        "eef_y",
        "eef_z",
        "axis_angle_x",
        "axis_angle_y",
        "axis_angle_z",
        "left_gripper_qpos",
        "right_gripper_qpos",
    ]
    assert signals["action"].dimension_labels[-1] == "gripper_command"
    assert tracks["observation-state"].orientation_format == "rotvec"
    response = next(signal for signal in view.signals if signal.id == "signal-observed-response")
    assert response.dimension_labels[:3] == [
        "response_delta_x",
        "response_delta_y",
        "response_delta_z",
    ]
    with Image.open(BytesIO(source.frame(0, view.cameras[1].id, 2))) as image:
        assert image.size == (48, 32)


def test_video_frames_use_shared_bounded_decoder(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "lerobot-video"
    _write_lerobot_fixture(dataset)
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["observation.image"]["dtype"] = "video"
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    info_path.write_text(json.dumps(info), encoding="utf-8")
    video_path = dataset / "videos/chunk-000/observation.image/episode_000000.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.touch()
    calls = []

    def decode(path, index, *, fps):
        calls.append((Path(path), index, fps))
        return np.full((32, 48, 3), 127, dtype=np.uint8)

    monkeypatch.setattr(studio_source, "_decode_video_frame", decode)
    source = LeRobotStudioSource(dataset, source_id="video")
    camera = next(item for item in source.episode(0).cameras if item.key == "observation.image")

    for _ in range(2):
        with Image.open(BytesIO(source.frame(0, camera.id, 2))) as image:
            assert image.size == (48, 32)

    assert calls == [(video_path, 2, 10.0), (video_path, 2, 10.0)]
    assert "video_readers" not in source._bundle(0).__dataclass_fields__


def test_video_reader_cache_is_globally_bounded(monkeypatch, tmp_path: Path) -> None:
    created = []

    class Reader:
        def __init__(self, path, *, fps):
            self.path = Path(path)
            self.fps = fps
            self.closed = False
            created.append(self)

        def __getitem__(self, index):
            return np.full((2, 3, 3), index, dtype=np.uint8)

        def close(self):
            self.closed = True

    studio_source.close_video_readers()
    monkeypatch.setattr(studio_source, "_PyAvVideoReader", Reader)
    try:
        for index in range(4):
            decoded = studio_source._decode_video_frame(
                tmp_path / f"camera-{index}.mp4",
                index,
                fps=30.0,
            )
            assert decoded[0, 0, 0] == index
        assert len(studio_source._VIDEO_READERS) == studio_source._MAX_VIDEO_READERS == 3
        assert created[0].closed
        assert all(not reader.closed for reader in created[1:])
    finally:
        studio_source.close_video_readers()


def test_lerobot_camera_calibration_uses_support_frame_and_intrinsics(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot-camera"
    _write_lerobot_fixture(dataset)
    source_from_camera = [
        [0.0, 0.0, 1.0, 0.4],
        [-1.0, 0.0, 0.0, -0.2],
        [0.0, -1.0, 0.0, 1.1],
        [0.0, 0.0, 0.0, 1.0],
    ]
    source = LeRobotStudioSource(
        dataset,
        source_id="calibrated",
        format_spec={
            "cameras": {
                "observation.image": {
                    "source_from_camera": source_from_camera,
                    "intrinsics": [[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]],
                    "attachment_role": "eef",
                }
            }
        },
    )

    view = source.episode(0)
    camera = next(item for item in view.cameras if item.key == "observation.image")
    calibration = camera.calibration
    assert calibration is not None
    np.testing.assert_allclose(calibration.positions, [[0.1, -0.1, 1.1]], atol=1e-6)
    np.testing.assert_allclose(calibration.forward_vectors, [[1.0, 0.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(calibration.up_vectors, [[0.0, 0.0, 1.0]], atol=1e-6)
    assert calibration.horizontal_fov_deg == pytest.approx(61.927513, abs=1e-6)
    assert calibration.vertical_fov_deg == pytest.approx(43.602819, abs=1e-6)
    assert calibration.position_quality == "explicit"
    assert calibration.orientation_quality == "explicit"
    assert calibration.fov_quality == "explicit"
    assert camera.attachment_role == "eef"
    wrist = next(item for item in view.cameras if item.key == "observation.wrist_image")
    assert wrist.image_size == (48, 32)
    assert wrist.calibration is not None
    assert wrist.calibration.positions == []
    assert wrist.calibration.position_quality == "unavailable"
    assert wrist.calibration.forward_vectors == []
    assert wrist.calibration.horizontal_fov_deg is None
    assert wrist.calibration.fov_quality == "unavailable"


def test_camera_image_size_handles_hwc_and_chw_metadata() -> None:
    assert feature_image_size(
        {"shape": [3, 480, 640], "names": ["channels", "height", "width"]}
    ) == (640, 480)
    assert feature_image_size(
        {"shape": [720, 1280, 3], "names": ["height", "width", "channels"]}
    ) == (1280, 720)
    assert feature_image_size(
        {
            "shape": [3, 1, 1],
            "info": {"video.width": 1920, "video.height": 1080},
        }
    ) == (1920, 1080)


def test_explicit_bilateral_gripper_scale_attaches_to_eef_tracks() -> None:
    frame_count = 4
    state = np.zeros((frame_count, 14), dtype=np.float32)
    action = np.zeros_like(state)
    state[:, 12:] = [[1.7, 1.7], [1.7, 1.2], [1.7, 0.8], [1.7, 0.45]]
    action[:] = state
    scale_state = np.asarray([[0.96, 0.97], [0.96, 0.7], [0.96, 0.4], [0.96, 0.26]])
    scale_action = np.asarray([[1.0, 1.0], [1.0, 0.75], [1.0, 0.5], [1.0, 0.0]])
    pose_state = np.zeros((frame_count, 12), dtype=np.float32)
    pose_state[:, :3] = [0.4, 0.2, 0.8]
    pose_state[:, 6:9] = [0.4, -0.2, 0.8]
    pose_action = pose_state.copy()
    joint_names = [
        *[f"left_arm_joint_{index}_rad" for index in range(1, 7)],
        *[f"right_arm_joint_{index}_rad" for index in range(1, 7)],
        "left_gripper_open",
        "right_gripper_open",
    ]
    pose_names = [
        f"{side}_eef_{kind}_{axis}"
        for side in ("left", "right")
        for kind in ("pos", "rot")
        for axis in "xyz"
    ]

    trajectories, _, _, task_type = format_numeric_channels(
        {
            "observation.state": state,
            "action": action,
            "eef_sim_pose_state": pose_state,
            "eef_sim_pose_action": pose_action,
            "gripper_open_scale_state": scale_state,
            "gripper_open_scale_action": scale_action,
        },
        info={
            "robot_type": "generic_mobile_manipulator",
            "features": {
                "observation.state": {"names": joint_names},
                "action": {"names": joint_names},
                "eef_sim_pose_state": {"names": pose_names},
                "eef_sim_pose_action": {"names": pose_names},
                "gripper_open_scale_state": {
                    "names": ["left_gripper_open_scale", "right_gripper_open_scale"]
                },
                "gripper_open_scale_action": {
                    "names": ["left_gripper_open_scale", "right_gripper_open_scale"]
                },
            },
        },
        profile="auto",
    )

    tracks = {(track.role, track.source_type): track for track in trajectories}
    assert task_type == "manipulation"
    np.testing.assert_allclose(tracks[("left_eef", "state")].gripper_openings, scale_state[:, 0])
    np.testing.assert_allclose(tracks[("right_eef", "action")].gripper_openings, scale_action[:, 1])
    assert all(track.gripper_opening_unit == "normalized" for track in tracks.values())
    assert all(track.gripper_opening_quality == "metadata_semantic" for track in tracks.values())
    assert all(len(track.gripper_axes) == frame_count for track in tracks.values())


def test_nested_arm_axes_support_structural_gripper_inference() -> None:
    labels = [
        *[f"arm.jointStatePosition.puppetLeft.joint{index}" for index in range(7)],
        *[f"arm.jointStatePosition.puppetRight.joint{index}" for index in range(7)],
    ]
    values = np.zeros((4, 14), dtype=np.float32)
    values[:, 1] = [0.0, 0.4, 0.8, 1.2]
    values[:, 8] = [0.0, -0.4, -0.8, -1.2]
    values[:, 6] = [0.0, 0.02, 0.06, 0.1]
    values[:, 13] = [0.1, 0.06, 0.02, 0.0]

    trajectories, signals, _, task_type = format_numeric_channels(
        {"observation.state": values},
        info={
            "robot_type": "generic_bimanual",
            "features": {"observation.state": {"names": [labels]}},
        },
        profile="auto",
    )

    assert task_type == "manipulation"
    assert trajectories == []
    assert signals[0].dimension_labels[6] == "left_gripper_opening_inferred"
    assert signals[0].dimension_labels[13] == "right_gripper_opening_inferred"


def _cobot_magic_axis_labels(kind: str) -> list[str]:
    return [
        *[
            f"arm.jointStatePosition.{kind}Left.joint{index}"
            for index in range(7)
        ],
        *[
            f"arm.jointStatePosition.{kind}Right.joint{index}"
            for index in range(7)
        ],
    ]


def test_registered_cobot_magic_fk_maps_master_targets_to_puppet_geometry() -> None:
    state = np.asarray(
        [
            [0.0] * 14,
            [0.1, -0.2, -0.3, 0.4, -0.5, 0.6, 0.02,
             -0.1, 0.2, -0.4, 0.3, 0.5, -0.6, 0.03],
        ],
        dtype=np.float32,
    )
    action = np.asarray(
        [
            [0.0] * 14,
            [0.2, -0.1, -0.4, 0.5, -0.3, 0.7, 0.01,
             -0.2, 0.1, -0.5, 0.4, 0.3, -0.7, 0.04],
        ],
        dtype=np.float32,
    )
    trajectories, signals, _, task_type = format_numeric_channels(
        {"observation.state": state, "action": action},
        info={
            "robot_type": "cobot_magic",
            "features": {
                "observation.state": {
                    "names": [_cobot_magic_axis_labels("puppet")]
                },
                "action": {"names": [_cobot_magic_axis_labels("master")]},
            },
        },
        profile="auto",
    )

    tracks = {(track.role, track.source_type): track for track in trajectories}
    assert task_type == "manipulation"
    assert set(tracks) == {
        ("base", "state"),
        ("left_eef", "state"),
        ("right_eef", "state"),
        ("left_eef", "action"),
        ("right_eef", "action"),
    }
    np.testing.assert_allclose(
        tracks[("left_eef", "state")].positions,
        [[0.429397, 0.301415, 1.000057], [0.264359, 0.26147, 1.230425]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tracks[("right_eef", "state")].positions,
        [[0.429397, -0.298585, 1.000057], [0.425746, -0.285218, 1.041388]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tracks[("left_eef", "action")].positions[-1],
        [0.302311, 0.281478, 1.234467],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tracks[("right_eef", "action")].positions[-1],
        [0.394605, -0.303722, 1.148661],
        atol=1e-6,
    )
    assert np.linalg.norm(
        np.asarray(tracks[("left_eef", "state")].positions[0])
        - np.asarray(tracks[("right_eef", "state")].positions[0])
    ) == pytest.approx(0.6, abs=0.005)
    assert tracks[("left_eef", "state")].gripper_opening_quality == "structure_inferred"
    assert tracks[("right_eef", "action")].gripper_opening_quality == "structure_inferred"
    for side in ("left_eef", "right_eef"):
        state_track = tracks[(side, "state")]
        tool_forward = np.asarray(state_track.directions)
        opening_axis = np.asarray(state_track.gripper_axes)
        np.testing.assert_allclose(np.linalg.norm(tool_forward, axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(opening_axis, axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(
            np.sum(tool_forward * opening_axis, axis=1),
            np.zeros(len(state)),
            atol=1e-6,
        )
    assert [len(signal.dimension_labels) for signal in signals] == [14, 14]
    base = tracks[("base", "state")]
    assert len(base.articulation_points) == len(state)
    assert len(base.articulation_points[0]) == 15
    assert len(base.articulation_edges) == 14
    assert len(base.articulation_labels) == 15
    assert set(base.articulation_attachment_roles) >= {"base", "left_eef", "right_eef"}
    left_eef_node = base.articulation_labels.index("左手末端状态 · FK")
    right_eef_node = base.articulation_labels.index("右手末端状态 · FK")
    skeleton = np.asarray(base.articulation_points)
    np.testing.assert_allclose(
        skeleton[:, left_eef_node],
        tracks[("left_eef", "state")].positions,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        skeleton[:, right_eef_node],
        tracks[("right_eef", "state")].positions,
        atol=1e-6,
    )
    assert not np.allclose(skeleton[0], skeleton[-1])
    assert not any(
        track.articulation_points
        for track in tracks.values()
        if track.source_type == "action"
    )

    frame = infer_support_frame(trajectories)
    assert frame.kind == "base_support"
    assert frame.origin_quality == "support_assumed"
    assert frame.motion_quality == "unavailable"
    assert frame.heading_quality == "model_derived"
    assert frame.scale_quality == "model_derived"

    scene = derive_kinematic_scene(
        {"observation.state": state, "action": action},
        features={
            "observation.state": {"names": [_cobot_magic_axis_labels("puppet")]},
            "action": {"names": [_cobot_magic_axis_labels("master")]},
        },
        robot_type="cobot_magic",
    )
    empty = CameraCalibration([], [], [], [], None, None, "unavailable", "unavailable", "unavailable")
    left_camera, left_label = attach_registered_camera(
        "observation.images.left", empty, scene.cameras, support_frame=frame
    )
    right_camera, right_label = attach_registered_camera(
        "observation.images.right", empty, scene.cameras, support_frame=frame
    )
    front_camera, front_label = attach_registered_camera(
        "observation.images.front", empty, scene.cameras, support_frame=frame
    )
    assert (left_label, right_label, front_label) == ("左手眼相机", "右手眼相机", "")
    assert [camera.attachment_role for camera in scene.cameras] == ["left_eef", "right_eef"]
    assert left_camera.position_quality == "registered_model"
    assert left_camera.orientation_quality == "registered_model"
    assert left_camera.horizontal_fov_deg is None
    assert right_camera.position_quality == "registered_model"
    assert front_camera.positions == []
    assert len(left_camera.positions) == len(state)
    assert len(left_camera.forward_vectors) == len(state)
    assert len(left_camera.up_vectors) == len(state)
    assert not np.allclose(left_camera.positions[0], left_camera.positions[-1])
    assert not np.allclose(right_camera.positions[0], right_camera.positions[-1])
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(left_camera.forward_vectors), axis=1),
        np.ones(len(state)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.sum(
            np.asarray(left_camera.forward_vectors) * np.asarray(left_camera.up_vectors),
            axis=1,
        ),
        np.zeros(len(state)),
        atol=1e-6,
    )
    left_tool_forward = np.asarray(tracks[("left_eef", "state")].directions)
    left_camera_forward = np.asarray(left_camera.forward_vectors)
    np.testing.assert_allclose(
        np.sum(left_tool_forward * left_camera_forward, axis=1),
        np.full(len(state), np.cos(0.35)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.sum(
            np.asarray(tracks[("left_eef", "state")].gripper_axes)
            * left_camera_forward,
            axis=1,
        ),
        np.zeros(len(state)),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("robot_type", "state_names"),
    [
        ("generic_bimanual", _cobot_magic_axis_labels("puppet")),
        ("cobot_magic", _cobot_magic_axis_labels("puppet")[:-1]),
    ],
)
def test_cobot_magic_fk_requires_exact_identity_and_joint_contract(
    robot_type: str,
    state_names: list[str],
) -> None:
    state = np.zeros((2, len(state_names)), dtype=np.float32)
    trajectories, _, _, _ = format_numeric_channels(
        {"observation.state": state},
        info={
            "robot_type": robot_type,
            "features": {"observation.state": {"names": [state_names]}},
        },
        profile="auto",
    )
    assert trajectories == []


def test_dynamic_camera_pose_field_is_sampled_per_frame(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot-camera-dynamic"
    _write_lerobot_fixture(dataset)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    info["features"]["observation.camera_pose"] = {"dtype": "float32", "shape": [16]}
    specs = normalize_camera_specs(
        {
            "cameras": {
                "observation.image": {
                    "source_from_camera_field": "observation.camera_pose",
                    "horizontal_fov_deg": 90.0,
                }
            }
        },
        info=info,
    )
    matrices = np.repeat(np.eye(4, dtype=np.float64)[None], 2, axis=0)
    matrices[:, :3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    matrices[:, 0, 3] = [0.3, 0.8]
    support_frame = LeRobotStudioSource(dataset, source_id="frame").episode(0).support_frame

    calibration = build_camera_calibration(
        specs["observation.image"],
        columns={"observation.camera_pose": matrices.reshape(2, 16)},
        support_frame=support_frame,
        frame_count=2,
    )

    np.testing.assert_allclose(calibration.positions, [[0.0, 0.1, 0.0], [0.5, 0.1, 0.0]], atol=1e-6)
    assert calibration.frame_indices == [0, 1]
    assert calibration.vertical_fov_deg == pytest.approx(67.380135, abs=1e-6)


def test_camera_calibration_rejects_ambiguous_or_non_rigid_extrinsics(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot-camera-invalid"
    _write_lerobot_fixture(dataset)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="at most one"):
        normalize_camera_specs(
            {
                "cameras": {
                    "observation.image": {
                        "source_from_camera": np.eye(4).tolist(),
                        "source_from_camera_field": "observation.camera_pose",
                        "horizontal_fov_deg": 60.0,
                    }
                }
            },
            info=info,
        )
    with pytest.raises(ValueError, match="right-handed and orthonormal"):
        normalize_camera_specs(
            {
                "cameras": {
                    "observation.image": {
                        "source_from_camera": np.diag([-1.0, 1.0, 1.0, 1.0]).tolist(),
                        "horizontal_fov_deg": 60.0,
                    }
                }
            },
            info=info,
        )


def test_camera_intrinsics_respect_off_center_principal_point(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot-camera-off-center"
    _write_lerobot_fixture(dataset)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    spec = normalize_camera_specs(
        {
            "cameras": {
                "observation.image": {
                    "source_from_camera": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    "intrinsics": [[40.0, 0.0, 12.0], [0.0, 40.0, 8.0], [0.0, 0.0, 1.0]],
                }
            }
        },
        info=info,
    )["observation.image"]

    expected_horizontal = np.degrees(np.arctan(12.0 / 40.0) + np.arctan(36.0 / 40.0))
    expected_vertical = np.degrees(np.arctan(8.0 / 40.0) + np.arctan(24.0 / 40.0))
    assert spec.horizontal_fov_deg == pytest.approx(expected_horizontal)
    assert spec.vertical_fov_deg == pytest.approx(expected_vertical)


@pytest.mark.parametrize("empty_shard", [False, True])
def test_lerobot_v3_shared_shards_and_partial_downloads(tmp_path: Path, empty_shard: bool) -> None:
    dataset = tmp_path / "lerobot-v3"
    _write_lerobot_v3_fixture(dataset)
    if empty_shard:
        shared_path = dataset / "data/chunk-000/file-000.parquet"
        shared = pq.read_table(shared_path)
        pq.write_table(shared.slice(0, 0), shared_path.with_name("file-001.parquet"))
        misplaced = shared.slice(0, 2).set_column(
            shared.schema.get_field_index("episode_index"), "episode_index", pa.array([1, 1]),
        )
        pq.write_table(pa.concat_tables([shared, misplaced]), shared_path)
    source = LeRobotStudioSource(dataset, source_id="v3")

    assert source.summary().episode_count == 2
    listing = source.episodes()
    assert listing["default_index"] == 1
    assert [item["episode_id"] for item in listing["items"]] == ["0", "2"]
    assert [item["recommended"] for item in listing["items"]] == [False, True]
    view = source.episode(0)
    assert view.instruction == "move box"
    assert view.frame_count == 3
    assert view.task_type == "whole_body"
    assert {signal.key: len(signal.dimension_labels) for signal in view.signals} == {
        "observation.state": 4,
        "action": 2,
    }


def test_empty_lerobot_episode_cannot_be_annotated(tmp_path: Path) -> None:
    dataset = tmp_path / "empty-lerobot"
    _write_lerobot_fixture(dataset)
    data = dataset / "data/chunk-000/episode_000000.parquet"
    pq.write_table(pq.read_table(data).slice(0, 0), data)
    source = LeRobotStudioSource(dataset, source_id="empty")
    studio = TrajectoryStudio([source], annotation_workspace=AnnotationWorkspace(tmp_path / "workspace"))

    with pytest.raises(ValueError, match="Episode 0 has no frames"):
        studio.annotation(source.id, 0)


def test_registered_g1_fk_preserves_bilateral_geometry_and_raw_signals() -> None:
    frame_count = 4
    state = np.zeros((frame_count, 29), dtype=np.float32)
    state[:, 3] = np.linspace(0.1, 0.4, frame_count)
    state[:, 18] = np.linspace(0.0, 0.6, frame_count)
    state[:, 25] = np.linspace(0.0, -0.4, frame_count)
    action = np.zeros((frame_count, 18), dtype=np.float32)
    action[:, 3] = np.linspace(0.2, 0.8, frame_count)
    action[:, 10] = np.linspace(-0.1, -0.7, frame_count)
    action_names = _g1_joint_names()[15:] + ["remote.lx", "remote.ly", "remote.rx", "remote.ry"]

    trajectories, signals, _, task_type = format_numeric_channels(
        {"observation.state": state, "action": action},
        info={
            "robot_type": "unitree_g1",
            "features": {
                "observation.state": {"names": _g1_joint_names()},
                "action": {"names": action_names},
            },
        },
        profile="auto",
    )

    tracks = {(track.category, track.source_type): track for track in trajectories}
    assert task_type == "whole_body"
    assert set(tracks) == {
        ("center", "state"),
        ("left_eef", "state"),
        ("right_eef", "state"),
        ("left_foot", "state"),
        ("right_foot", "state"),
        ("left_eef", "action"),
        ("right_eef", "action"),
    }
    left_wrist = np.asarray(tracks[("left_eef", "state")].positions)
    right_wrist = np.asarray(tracks[("right_eef", "state")].positions)
    left_foot = np.asarray(tracks[("left_foot", "state")].positions)
    right_foot = np.asarray(tracks[("right_foot", "state")].positions)
    pelvis = np.asarray(tracks[("center", "state")].positions)
    assert np.linalg.norm(left_wrist[0] - right_wrist[0]) > 0.25
    assert np.linalg.norm(left_foot[0] - right_foot[0]) > 0.2
    assert not np.allclose(left_wrist[0], left_wrist[-1])
    assert not np.allclose(pelvis[0], pelvis[-1])
    assert min(
        np.linalg.norm(left_foot[-1] - left_foot[0]),
        np.linalg.norm(right_foot[-1] - right_foot[0]),
    ) < 1e-6
    assert not np.allclose(
        tracks[("left_eef", "state")].positions,
        tracks[("left_eef", "action")].positions,
    )
    body = tracks[("center", "state")]
    assert len(body.articulation_points) == frame_count
    assert len(body.articulation_points[0]) == 34
    assert len(body.articulation_edges) == 33
    assert len(body.articulation_labels) == 34
    left_wrist_node = body.articulation_labels.index("左手末端状态 · FK")
    right_foot_node = body.articulation_labels.index("右足中心状态 · FK")
    skeleton = np.asarray(body.articulation_points)
    np.testing.assert_allclose(skeleton[:, left_wrist_node], left_wrist, atol=1e-6)
    np.testing.assert_allclose(skeleton[:, right_foot_node], right_foot, atol=1e-6)
    assert not np.allclose(skeleton[0], skeleton[-1])
    assert not any(
        track.articulation_points
        for track in trajectories
        if track.source_type == "action"
    )
    frame = infer_support_frame(trajectories)
    assert frame.kind == "estimated_robot_support"
    assert frame.origin_quality == "kinematic_estimate"
    assert frame.motion_quality == "kinematic_estimate"
    assert frame.heading_quality == "kinematic_estimate"
    assert frame.scale_quality == "model_derived"
    assert frame.source_origin[:2] == (0.0, 0.0)
    feet_z = np.mean(
        [
            tracks[("left_foot", "state")].positions[0][2],
            tracks[("right_foot", "state")].positions[0][2],
        ]
    )
    assert frame.source_origin[2] == pytest.approx(feet_z, abs=1e-6)
    assert [len(signal.dimension_labels) for signal in signals] == [29, 18]
    assert np.allclose(signals[0].values, state)
    assert np.allclose(signals[1].values, action)


def test_registered_g1_fk_uses_measured_root_pose_when_available() -> None:
    frame_count = 4
    state = np.zeros((frame_count, 29), dtype=np.float32)
    action = np.zeros((frame_count, 18), dtype=np.float32)
    root_pose = np.zeros((frame_count, 7), dtype=np.float32)
    root_pose[:, 0] = np.linspace(0.0, 0.6, frame_count)
    root_pose[:, 2] = 0.8
    root_pose[:, 6] = 1.0
    action_names = _g1_joint_names()[15:] + ["remote.lx", "remote.ly", "remote.rx", "remote.ry"]

    trajectories, _, _, _ = format_numeric_channels(
        {
            "observation.state": state,
            "observation.root_pose": root_pose,
            "action": action,
        },
        info={
            "robot_type": "unitree_g1",
            "features": {
                "observation.state": {"names": _g1_joint_names()},
                "observation.root_pose": {"names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
                "action": {"names": action_names},
            },
        },
        profile="auto",
    )

    tracks = {(track.category, track.source_type): track for track in trajectories}
    root = np.asarray(tracks[("center", "state")].positions)
    left_wrist = np.asarray(tracks[("left_eef", "state")].positions)
    np.testing.assert_allclose(root[:, 0], root_pose[:, 0], atol=1e-6)
    np.testing.assert_allclose(np.diff(left_wrist[:, 0]), np.full(3, 0.2), atol=1e-6)
    frame = infer_support_frame(trajectories)
    assert frame.kind == "robot_support"
    assert frame.origin_quality == "hybrid_measured"
    assert frame.motion_quality == "measured"


def test_registered_g1_fk_applies_measured_root_rotation_to_every_point() -> None:
    state = np.zeros((2, 29), dtype=np.float32)
    root_pose = np.zeros((2, 7), dtype=np.float32)
    root_pose[:, 2] = 0.8
    root_pose[0, 6] = 1.0
    root_pose[1, 5] = np.sin(np.pi / 4)
    root_pose[1, 6] = np.cos(np.pi / 4)

    trajectories, _, _, _ = format_numeric_channels(
        {
            "observation.state": state,
            "observation.root_pose": root_pose,
        },
        info={
            "robot_type": "unitree_g1",
            "features": {
                "observation.state": {"names": _g1_joint_names()},
                "observation.root_pose": {"names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
            },
        },
        profile="auto",
    )

    root = next(track for track in trajectories if track.role == "root")
    left_wrist = next(track for track in trajectories if track.role == "left_eef")
    relative_0 = np.asarray(left_wrist.positions[0]) - np.asarray(root.positions[0])
    relative_1 = np.asarray(left_wrist.positions[1]) - np.asarray(root.positions[1])
    np.testing.assert_allclose(relative_1, [-relative_0[1], relative_0[0], relative_0[2]], atol=1e-6)


def test_registered_fk_requires_robot_identity_as_well_as_joint_names() -> None:
    trajectories, signals, _, _ = format_numeric_channels(
        {"observation.state": np.zeros((3, 29), dtype=np.float32)},
        info={
            "robot_type": "different_humanoid",
            "features": {
                "observation.state": {"names": _g1_joint_names()},
            },
        },
        profile="auto",
    )

    assert trajectories == []
    assert len(signals[0].dimension_labels) == 29


def test_registered_dex3_fk_attaches_hand_skeletons_to_arm_end_effectors() -> None:
    frame_count = 3
    joint_names = [
        *[f"left_arm_joint_{index}_rad" for index in range(1, 8)],
        *[f"right_arm_joint_{index}_rad" for index in range(1, 8)],
        *[f"left_hand_joint_{index}_rad" for index in range(1, 8)],
        *[f"right_hand_joint_{index}_rad" for index in range(1, 8)],
    ]
    pose_names = [
        f"{side}_eef_{kind}_{axis}"
        for side in ("left", "right")
        for kind in ("pos", "rot")
        for axis in "xyz"
    ]
    state = np.zeros((frame_count, 28), dtype=np.float32)
    action = np.zeros_like(state)
    state[-1, 0:7] = np.asarray([0.1, -0.2, 0.15, 0.35, -0.1, 0.2, -0.15])
    state[-1, 7:14] = np.asarray([-0.1, 0.2, -0.15, -0.35, 0.1, -0.2, 0.15])
    state[:, 14:21] = np.asarray([0.1, -0.2, -0.3, 0.4, 0.5, 0.6, 0.7])
    state[:, 21:28] = np.asarray([-0.1, 0.2, 0.3, -0.4, -0.5, -0.6, -0.7])
    action[:] = state
    action[-1, 17:21] += 0.25
    action[-1, 24:28] -= 0.25
    pose_state = np.zeros((frame_count, 12), dtype=np.float32)
    pose_state[:, :3] = [0.4, 0.2, 0.9]
    pose_state[:, 3:6] = [0.2, -0.3, 0.4]
    pose_state[:, 6:9] = [0.4, -0.2, 0.9]
    pose_action = pose_state.copy()

    trajectories, signals, _, task_type = format_numeric_channels(
        {
            "observation.state": state,
            "action": action,
            "eef_sim_pose_state": pose_state,
            "eef_sim_pose_action": pose_action,
        },
        info={
            "robot_type": "Unitree_G1edu-u3",
            "features": {
                "observation.state": {"names": joint_names},
                "action": {"names": joint_names},
                "eef_sim_pose_state": {"names": pose_names},
                "eef_sim_pose_action": {"names": pose_names},
            },
        },
        profile="auto",
    )

    assert task_type == "whole_body"
    assert not any("fingertip" in track.category for track in trajectories)
    assert {(track.role, track.source_type) for track in trajectories} == {
        ("left_eef", "state"),
        ("left_eef", "action"),
        ("right_eef", "state"),
        ("right_eef", "action"),
    }
    articulated = [track for track in trajectories if track.articulation_points]
    assert len(articulated) == 4
    assert all(len(track.articulation_points) == frame_count for track in articulated)
    state_articulated = [track for track in articulated if track.source_type == "state"]
    action_articulated = [track for track in articulated if track.source_type == "action"]
    assert all(len(track.articulation_points[0]) == 19 for track in state_articulated)
    assert all(len(track.articulation_edges) == 18 for track in state_articulated)
    assert all(len(track.articulation_labels) == 19 for track in state_articulated)
    assert all("躯干" in track.articulation_labels for track in state_articulated)
    assert all(len(track.articulation_points[0]) == 11 for track in action_articulated)
    assert all(len(track.articulation_edges) == 10 for track in action_articulated)
    assert all(len(track.articulation_labels) == 11 for track in action_articulated)
    left = next(
        track for track in articulated
        if track.role == "left_eef" and track.source_type == "state"
    )
    right = next(
        track for track in articulated
        if track.role == "right_eef" and track.source_type == "state"
    )
    left_points = np.asarray(left.articulation_points)
    right_points = np.asarray(right.articulation_points)
    left_labels = {label: index for index, label in enumerate(left.articulation_labels)}
    thumb_chain = (
        ("左手末端", "左拇指关节 1", 0.0255),
        ("左拇指关节 1", "左拇指关节 2", np.hypot(0.0025, 0.0193)),
        ("左拇指关节 2", "左拇指关节 3", 0.0458),
        ("左拇指关节 3", "左拇指指尖", 0.051962),
    )
    for start, end, expected in thumb_chain:
        assert np.linalg.norm(
            left_points[0, left_labels[end]] - left_points[0, left_labels[start]]
        ) == pytest.approx(expected, abs=2e-6)
    assert np.mean(left_points[0, :, 1]) > np.mean(right_points[0, :, 1])
    assert not np.allclose(
        left_points[0, left_labels["左肘"]],
        left_points[-1, left_labels["左肘"]],
    )
    np.testing.assert_allclose(
        left_points[:, left_labels["左手末端"]],
        pose_state[:, :3],
        atol=1e-6,
    )
    expected_index_joint = np.asarray([0.4, 0.2, 0.9]) + Rotation.from_euler(
        "xyz", [0.2, -0.3, 0.4]
    ).apply([0.0777, 0.0016, 0.0285])
    np.testing.assert_allclose(
        left_points[0, left_labels["左食指关节 1"]],
        expected_index_joint,
        atol=1e-6,
    )
    assert left.orientation_format == "euler_xyz"
    left_action = next(
        track for track in articulated
        if track.role == "left_eef" and track.source_type == "action"
    )
    right_action = next(
        track for track in articulated
        if track.role == "right_eef" and track.source_type == "action"
    )
    assert not np.allclose(left_action.articulation_points[0], left_action.articulation_points[-1])
    assert not np.allclose(right_action.articulation_points[0], right_action.articulation_points[-1])
    assert [len(signal.dimension_labels) for signal in signals[:2]] == [28, 28]


def test_registered_dex3_fk_requires_complete_robot_and_anchor_contract() -> None:
    names = [f"left_hand_joint_{index}_rad" for index in range(1, 8)]
    pose_names = [f"left_eef_{kind}_{axis}" for kind in ("pos", "rot") for axis in "xyz"]
    columns = {
        "observation.state": np.zeros((2, 7), dtype=np.float32),
        "eef_sim_pose_state": np.zeros((2, 6), dtype=np.float32),
    }
    for robot_type, joint_names in (
        ("different_robot", names),
        ("Unitree_G1edu-u3", names[:-1]),
    ):
        trajectories, _, _, _ = format_numeric_channels(
            columns,
            info={
                "robot_type": robot_type,
                "features": {
                    "observation.state": {"names": joint_names},
                    "eef_sim_pose_state": {"names": pose_names},
                },
            },
            profile="auto",
        )
        assert not any(track.articulation_points for track in trajectories)


def test_registered_revo2_fk_attaches_five_finger_skeletons_without_tip_tracks() -> None:
    frame_count = 4
    joint_names = [
        *[f"left_hand_joint_{index}_rad" for index in range(1, 7)],
        *[f"right_hand_joint_{index}_rad" for index in range(1, 7)],
    ]
    pose_names = [
        f"{side}_eef_{kind}_{axis}"
        for side in ("left", "right")
        for kind in ("pos", "rot")
        for axis in "xyz"
    ]
    state = np.zeros((frame_count, 12), dtype=np.float32)
    action = np.zeros_like(state)
    state[:, 0] = np.linspace(0.0, 0.8, frame_count)
    state[:, 1] = 0.1
    state[:, 2:6] = np.linspace(0.0, 1.2, frame_count)[:, None]
    state[:, 6:] = state[:, :6]
    action[:] = state
    action[-1, 2:6] = 1.4
    pose = np.zeros((frame_count, 12), dtype=np.float32)
    pose[:, :3] = [0.45, 0.25, 0.92]
    pose[:, 6:9] = [0.45, -0.25, 0.92]

    trajectories, signals, _, task_type = format_numeric_channels(
        {
            "observation.state": state,
            "action": action,
            "eef_sim_pose_state": pose,
            "eef_sim_pose_action": pose,
        },
        info={
            "robot_type": "Leju_Kuavo_4",
            "features": {
                "observation.state": {"names": joint_names},
                "action": {"names": joint_names},
                "eef_sim_pose_state": {"names": pose_names},
                "eef_sim_pose_action": {"names": pose_names},
            },
        },
        profile="auto",
    )

    assert task_type == "whole_body"
    assert not any("fingertip" in track.category for track in trajectories)
    assert {(track.role, track.source_type) for track in trajectories} == {
        ("left_eef", "state"),
        ("left_eef", "action"),
        ("right_eef", "state"),
        ("right_eef", "action"),
    }
    assert all(len(track.articulation_points) == frame_count for track in trajectories)
    assert all(len(track.articulation_points[0]) == 17 for track in trajectories)
    assert all(len(track.articulation_edges) == 16 for track in trajectories)
    assert all(len(track.articulation_labels) == 17 for track in trajectories)
    assert all(any("无名指" in label for label in track.articulation_labels) for track in trajectories)
    assert all(any("小指" in label for label in track.articulation_labels) for track in trajectories)
    left_state = next(
        track for track in trajectories
        if track.role == "left_eef" and track.source_type == "state"
    )
    left_action = next(
        track for track in trajectories
        if track.role == "left_eef" and track.source_type == "action"
    )
    assert not np.allclose(
        left_state.articulation_points[0], left_state.articulation_points[-1]
    )
    assert not np.allclose(
        left_state.articulation_points[-1], left_action.articulation_points[-1]
    )
    assert [len(signal.dimension_labels) for signal in signals[:2]] == [12, 12]
    assert signals[0].dimension_labels[:6] == [
        "左拇指屈曲",
        "左拇指侧摆",
        "左食指屈曲",
        "左中指屈曲",
        "左无名指屈曲",
        "左小指屈曲",
    ]
    assert signals[0].dimension_labels[6:12] == [
        "右拇指屈曲",
        "右拇指侧摆",
        "右食指屈曲",
        "右中指屈曲",
        "右无名指屈曲",
        "右小指屈曲",
    ]


def test_joint_only_data_without_exact_model_contract_does_not_invent_xyz() -> None:
    trajectories, signals, _, _ = format_numeric_channels(
        {"observation.state": np.ones((3, 28), dtype=np.float32)},
        info={
            "robot_type": "unitree_g1",
            "features": {
                "observation.state": {"names": _g1_joint_names()[:-1]},
            },
        },
        profile="auto",
    )

    assert trajectories == []
    assert len(signals[0].dimension_labels) == 28


def test_explicit_sim_pose_wins_over_embedded_pose_in_same_semantic_frame() -> None:
    labels = [
        "left_eef_pos_x_m",
        "left_eef_pos_y_m",
        "left_eef_pos_z_m",
        "right_eef_pos_x_m",
        "right_eef_pos_y_m",
        "right_eef_pos_z_m",
    ]
    embedded = np.ones((3, 6), dtype=np.float32)
    explicit = np.full((3, 6), 2.0, dtype=np.float32)
    trajectories, _, _, _ = format_numeric_channels(
        {"observation.state": embedded, "eef_sim_pose_state": explicit},
        info={
            "robot_type": "generic_bimanual",
            "features": {
                "observation.state": {"names": labels},
                "eef_sim_pose_state": {"names": labels},
            },
        },
        profile="auto",
    )

    assert len(trajectories) == 2
    assert {track.key for track in trajectories} == {"eef_sim_pose_state"}
    assert all(np.allclose(track.positions, 2.0) for track in trajectories)


def test_studio_http_contract_and_static_assets(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot"
    _write_lerobot_fixture(dataset)
    studio = TrajectoryStudio(
        [SyntheticStudioSource(), LeRobotStudioSource(dataset, source_id="fixture")]
    )
    server = TrajectoryStudioServer(("127.0.0.1", 0), studio)
    assert server.max_workers == 12
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base}/api/catalog") as response:  # noqa: S310
            catalog = json.load(response)
        with urlopen(f"{base}/api/episode?source=fixture&episode=0") as response:  # noqa: S310
            episode = json.load(response)
        with urlopen(f"{base}/api/frame?source=fixture&episode=0&camera=observation-wrist-image&frame=1") as response:  # noqa: S310
            frame = response.read()
        with urlopen(f"{base}/studio.js") as response:  # noqa: S310
            javascript = response.read().decode("utf-8")
        with urlopen(f"{base}/studio.css") as response:  # noqa: S310
            stylesheet = response.read().decode("utf-8")
        with urlopen(base) as response:  # noqa: S310
            html = response.read().decode("utf-8")
        with urlopen(f"{base}/vendor/three.core.min.js") as response:  # noqa: S310
            three_core = response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert catalog["schema_version"] == 15
    assert catalog["editable"] is False
    assert [source["id"] for source in catalog["sources"]] == ["demo", "fixture"]
    assert episode["support_frame"] == {
        "source_origin": [0.3, -0.1, 0.0],
        "source_from_robot": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "meters_per_source_unit": 1.0,
        "kind": "single_track_local_support",
        "label": "首帧空间锚点的局部支撑估计",
        "origin_quality": "local_estimate",
        "motion_quality": "measured",
        "heading_quality": "axis_assumed",
        "scale_quality": "assumed",
        "source_track_ids": ["observation-state"],
        "convention": "x_forward_y_left_z_up",
        "unit": "m",
    }
    assert frame.startswith(b"\xff\xd8")
    assert "OrbitControls" in javascript
    assert "originMode: \"support\"" in javascript
    assert "state.episode.support_frame" in javascript
    assert "function supportToSource" in javascript
    assert "function supportVectorToSource" in javascript
    assert "function createFluAxes" in javascript
    assert "function updateCameraObject" in javascript
    assert "function cameraHasOrientation" in javascript
    assert "function cameraHasFrustum" in javascript
    assert "function cameraHasPosition" in javascript
    assert "function cameraAttachmentTrack" in javascript
    assert "articulation_attachment_roles?.includes(camera.attachment_role)" in javascript
    assert "function cameraVisualColor" in javascript
    assert "function cameraAttachmentIsVisible" in javascript
    assert "pathGeometry" not in javascript
    assert "CAMERA_COLORS" not in javascript
    assert '"FOV 不可辨识"' in javascript
    assert '"位置不可辨识"' in javascript
    assert '"朝向不可辨识"' in javascript
    assert '" · 三维不显示（位置不可辨识）"' in javascript
    assert "camera.visualization" not in javascript
    assert "function createArticulation" in javascript
    assert "function updateArticulation" in javascript
    assert "state.sourceId !== requestedSource" in javascript
    assert "state.episodeIndex !== requestedEpisode" in javascript
    assert "function cameraPositions" in javascript
    assert 'episode.cameras.filter(cameraHasPosition)' in javascript
    assert '"不可辨识"' in javascript
    assert "function renderAxisLabels" in javascript
    assert "-Number(value[1] || 0)" in javascript
    assert "Number(value[2] || 0)" in javascript
    assert "-Number(value[0] || 0)" in javascript
    assert "return worldPoint(value);" in javascript
    assert "AxesHelper" not in javascript
    assert "function selectSharedOrigin" not in javascript
    assert 'episode.cameras.length === 1 ? "单镜头" : "多镜头"' in javascript
    assert "payload.default_index ?? payload.items[0]?.index" in javascript
    assert 'id="camera-panel-title"' in html
    assert "Trajectory Studio v15" in html
    assert 'id="annotation-studio"' in html
    assert 'id="annotation-tracks"' in html
    assert 'id="crop-in-button"' in html
    assert "function renderAnnotationStudio" in javascript
    assert "function persistAnnotation" in javascript
    persist_start = javascript.index("async function persistAnnotation")
    persist_end = javascript.index("async function materializeAnnotation")
    persist_block = javascript[persist_start:persist_end]
    assert "elements.materialize.disabled = !state.materializable;" in persist_block
    assert "function startSegmentDrag" in javascript
    assert 'method: "PUT"' in javascript
    assert "X 前" in html and "Y 左" in html and "Z 上" in html
    assert ".camera-grid.single .camera-view, .camera-grid.single .camera-feed { width: 100%; height: 100%; aspect-ratio: auto; }" in stylesheet
    assert 'figure.dataset.loading === "true"' in javascript
    assert "figure.dataset.targetFrame !== figure.dataset.requestedFrame" in javascript
    assert "buildSignalDimensions" in javascript
    assert 'document.createElement("video")' in javascript
    assert 'video.src = `/api/video?${params}`' in javascript
    assert "syncNativeVideos" in javascript
    assert "if (!state.episode || !state.playing) return;" in javascript
    assert '["waiting", "stalled", "seeking"]' in javascript
    assert "function playableNativeVideos" in javascript
    assert "function holdNativeVideos" in javascript
    assert "video.requestVideoFrameCallback" in javascript
    assert "if (nativeVideos.length && !nativePlaybackReady)" in javascript
    terminal_playback = javascript.index("if (next >= playbackEndFrame())")
    terminal_fallback = javascript.index("} else {", terminal_playback)
    terminal_block = javascript[terminal_playback:terminal_fallback]
    assert "stopPlayback();" in terminal_block
    assert "syncNativeVideos(false);" not in terminal_block
    assert "function playbackEndFrame" in javascript
    assert "native-playing" in stylesheet
    assert "mergeGripperDimensions" in javascript
    assert "groupComparableTracks" in javascript
    assert "signalDiagnostics" in javascript
    assert "createGripperEnvelope" in javascript
    assert "rebuildGripperEnvelope" in javascript
    assert "leftLine" not in javascript
    assert "rightLine" not in javascript
    assert "ribsGeometry" not in javascript
    assert 'child.geometry.getAttribute("position")?.count' in javascript
    assert javascript.index("renderPlanes();") < javascript.index("world?.load(episode);")
    assert javascript.index("renderSignals();") < javascript.index("world?.load(episode);")
    assert len(three_core) > 300_000


def test_studio_annotation_workspace_round_trip_and_revision_conflict(tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot"
    _write_lerobot_fixture(dataset)
    workspace = AnnotationWorkspace(tmp_path / "annotations")
    studio = TrajectoryStudio(
        [LeRobotStudioSource(dataset, source_id="fixture")],
        annotation_workspace=workspace,
    )
    server = TrajectoryStudioServer(("127.0.0.1", 0), studio)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    url = f"{base}/api/annotation?source=fixture&episode=0"
    try:
        with urlopen(url) as response:  # noqa: S310
            document = json.load(response)
        assert document["revision"] == 0
        assert document["crop"] == {"start_frame": 0, "end_frame": 3}
        document["task"] = "把方块稳定地放到托盘中"
        document["subtasks"] = [{"id": "st-0", "label": "抓取方块", "color": "#247d70"}]
        document["segments"] = [
            {
                "id": "seg-0",
                "track_id": "st-0",
                "start_frame": 1,
                "end_frame": 2,
                "label": "抓取方块",
                "tags": {"outcome": "success"},
            }
        ]
        malformed = {**document, "schema_version": document["schema_version"] + 0.5}
        invalid_request = Request(
            url,
            data=json.dumps(malformed).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with pytest.raises(HTTPError) as invalid_version:
            urlopen(invalid_request, timeout=10)
        assert invalid_version.value.code == 400

        request = Request(
            url,
            data=json.dumps(document).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with urlopen(request) as response:  # noqa: S310
            saved = json.load(response)
        assert saved["revision"] == 1
        assert saved["task"] == "把方块稳定地放到托盘中"
        assert saved["segments"][0]["start_frame"] == 1

        with pytest.raises(HTTPError) as conflict:
            urlopen(request)  # noqa: S310
        assert conflict.value.code == 409

        source = studio.source("fixture")
        stored = workspace.path(source.annotation_key(), source.episode(0).episode_id)
        legacy = {**saved, "schema_version": malformed["schema_version"]}
        stored.write_text(json.dumps(legacy), encoding="utf-8")
        with urlopen(url) as response:  # noqa: S310
            restored = json.load(response)
        assert restored == saved
        reset = Request(f"{url}&revision=1", method="DELETE")
        with urlopen(reset) as response:  # noqa: S310
            cleared = json.load(response)
        with pytest.raises(HTTPError) as stale_write:
            urlopen(request)  # noqa: S310
        assert stale_write.value.code == 409
        assert cleared["revision"] == 2
        assert cleared["segments"] == []
        with urlopen(url) as response:  # noqa: S310
            assert json.load(response) == cleared
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_studio_instances_cannot_both_commit_the_same_annotation_revision(tmp_path, monkeypatch) -> None:
    workspace_path = tmp_path / "shared"
    before_publish = threading.Event()
    release_publish = threading.Event()

    class ObservedWorkspace(AnnotationWorkspace):
        def __init__(self):
            super().__init__(workspace_path)
            self.write_started = threading.Event()
            self.writer = None

        def write(self, *args, **kwargs):
            self.writer = threading.current_thread()
            self.write_started.set()
            return super().write(*args, **kwargs)

    source = SyntheticStudioSource("shared-fixture")
    workspaces = (ObservedWorkspace(), ObservedWorkspace())
    studios = [TrajectoryStudio([source], annotation_workspace=workspace) for workspace in workspaces]
    servers = [TrajectoryStudioServer(("127.0.0.1", 0), studio) for studio in studios]
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
    paths = [f"http://127.0.0.1:{server.server_port}/api/annotation?source={source.id}&episode=0" for server in servers]
    original = studios[0].annotation(source.id, 0)
    destination = workspaces[0].path(source.annotation_key(), source.episode(0).episode_id)
    replace = os.replace

    def pause_first_publish(temporary, target):
        if Path(target) == destination and threading.current_thread() is workspaces[0].writer:
            before_publish.set()
            assert release_publish.wait(timeout=10)
        replace(temporary, target)

    def save(url, task):
        body = json.dumps({**original, "task": task}).encode("utf-8")
        request = Request(url, data=body, headers={"Content-Type": "application/json"}, method="PUT")
        try:
            with urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

    monkeypatch.setattr(os, "replace", pause_first_publish)
    for thread in threads:
        thread.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(save, paths[0], "First task")
            try:
                assert before_publish.wait(timeout=10)
                second = workers.submit(save, paths[1], "Second task")
                assert workspaces[1].write_started.wait(timeout=10)
                wait([second], timeout=1)
            finally:
                release_publish.set()
            status, saved = first.result(timeout=10)
            assert status == 200 and saved["revision"] == 1 and saved["task"] == "First task"
            status, conflict = second.result(timeout=10)
            assert status == 409, conflict
            assert studios[1].annotation(source.id, 0) == saved
    finally:
        for server, thread in zip(servers, threads, strict=True):
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()


def test_annotation_outcome_contract_normalizes_records_and_rejects_invalid_targets() -> None:
    source = SyntheticStudioSource("outcome-fixture")
    episode = source.episode(0)
    document = default_annotation_document(source.id, 0, episode)
    document["ordering"] = "permutable"
    document["subtasks"] = [{"id": "st-0", "label": "Grasp", "color": "#247d70"}]
    document["segments"] = [
        {
            "id": "seg-0",
            "track_id": "st-0",
            "start_frame": 0,
            "end_frame": 1,
            "label": "Grasp",
            "tags": {},
        }
    ]
    document["subtask_records"] = {
        "st-0": {
            "status": "execution_failure",
            "failure_mode": "grasping_error",
            "predicate": "holding(cube)",
            "lesson": "Close the gripper after centering.",
            "source": "human",
        }
    }
    document["segment_outcomes"] = {"seg-0": {"status": "success", "source": "human"}}

    normalized = normalize_annotation_document(
        document,
        source_id=source.id,
        episode_index=0,
        episode=episode,
    )

    assert normalized["ordering"] == "permutable"
    assert normalized["subtask_records"]["st-0"]["failure_modes"] == ["grasping_error"]
    assert normalized["segment_outcomes"]["seg-0"]["status"] == "success"

    document["segment_outcomes"]["seg-0"]["status"] = "skipped"
    with pytest.raises(AnnotationValidationError, match="status must be one of"):
        normalize_annotation_document(
            document,
            source_id=source.id,
            episode_index=0,
            episode=episode,
        )

    document["segment_outcomes"] = {"missing": {"status": "success"}}
    with pytest.raises(AnnotationValidationError, match="unknown id"):
        normalize_annotation_document(
            document,
            source_id=source.id,
            episode_index=0,
            episode=episode,
        )


def test_annotation_segments_must_be_inside_crop_and_globally_non_overlapping() -> None:
    source = SyntheticStudioSource("segment-fixture")
    episode = source.episode(0)
    document = default_annotation_document(source.id, 0, episode)
    document["crop"] = {"start_frame": 2, "end_frame": 8}
    document["subtasks"] = [
        {"id": "st-0", "label": "Approach", "color": "#247d70"},
        {"id": "st-1", "label": "Grasp", "color": "#d46b45"},
    ]
    document["segments"] = [
        {"id": "seg-0", "track_id": "st-0", "start_frame": 2, "end_frame": 5, "label": "", "tags": {}},
        {"id": "seg-1", "track_id": "st-1", "start_frame": 5, "end_frame": 8, "label": "", "tags": {}},
    ]

    with pytest.raises(AnnotationValidationError, match="overlap"):
        normalize_annotation_document(
            document,
            source_id=source.id,
            episode_index=0,
            episode=episode,
        )

    document["segments"][1]["start_frame"] = 6
    document["segments"][1]["end_frame"] = 9
    with pytest.raises(AnnotationValidationError, match="inside crop"):
        normalize_annotation_document(
            document,
            source_id=source.id,
            episode_index=0,
            episode=episode,
        )


def test_read_only_studio_loads_existing_workspace_but_rejects_writes(tmp_path: Path) -> None:
    source = SyntheticStudioSource("review-fixture")
    workspace = AnnotationWorkspace(tmp_path / "annotations")
    editable = TrajectoryStudio([source], annotation_workspace=workspace)
    document = editable.annotation(source.id, 0)
    document["task"] = "Reviewed task"
    saved = editable.save_annotation(source.id, 0, document)

    read_only = TrajectoryStudio(
        [SyntheticStudioSource("review-fixture")],
        annotation_workspace=workspace,
        editable=False,
    )

    assert not read_only.catalog()["editable"]
    assert read_only.annotation(source.id, 0)["task"] == "Reviewed task"
    with pytest.raises(PermissionError, match="read-only"):
        read_only.save_annotation(source.id, 0, saved)


def test_create_sources_discovers_lerobot_collection_directory(tmp_path: Path) -> None:
    collection = tmp_path / "collection"
    _write_lerobot_fixture(collection / "dataset-b")
    _write_lerobot_fixture(collection / "dataset-a")

    sources = create_sources([collection])
    original_ids = {source.summary().label: source.id for source in sources}
    _write_lerobot_fixture(collection / "dataset-0")
    expanded = create_sources([collection])

    assert [source.summary().label for source in sources] == ["dataset-a", "dataset-b"]
    assert all(isinstance(source, LeRobotStudioSource) for source in sources)
    assert {source.summary().label: source.id for source in expanded if source.summary().label in original_ids} == original_ids


def test_write_enabled_studio_host_contract_is_loopback_only() -> None:
    assert _is_loopback_host("127.0.0.1")
    assert _is_loopback_host("127.1.2.3")
    assert _is_loopback_host("::1")
    assert _is_loopback_host("localhost")
    assert not _is_loopback_host("0.0.0.0")
    assert not _is_loopback_host("studio.example.com")


def test_materialize_crops_without_mutating_source_and_writes_semantic_tasks(tmp_path: Path) -> None:
    dataset = tmp_path / "source"
    _write_materializable_lerobot_v3_fixture(dataset)
    source_data = dataset / "data/chunk-000/file-000.parquet"
    original_bytes = source_data.read_bytes()
    source = LeRobotStudioSource(dataset, source_id="fixture")
    episode = source.episode(0)
    annotation = default_annotation_document("fixture", 0, episode)
    annotation["task"] = "Pick and place the cube."
    annotation["crop"] = {"start_frame": 1, "end_frame": 3}
    annotation["subtasks"] = [
        {"id": "st-0", "label": "Approach cube", "color": "#247d70"},
        {"id": "st-1", "label": "Close gripper", "color": "#d46b45"},
    ]
    annotation["segments"] = [
        {"id": "seg-0", "track_id": "st-0", "start_frame": 1, "end_frame": 2, "label": "", "tags": {}},
        {"id": "seg-1", "track_id": "st-1", "start_frame": 3, "end_frame": 3, "label": "", "tags": {}},
    ]

    curated = tmp_path / "curated"
    studio = TrajectoryStudio(
        [source],
        annotation_workspace=AnnotationWorkspace(tmp_path / "annotations"),
        materialize_root=curated,
    )
    annotation = studio.save_annotation("fixture", 0, annotation)
    server = TrajectoryStudioServer(("127.0.0.1", 0), studio)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/materialize?source=fixture&episode=0"

    def post_revision(revision):
        return Request(
            url,
            data=json.dumps({"revision": revision}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    try:
        for invalid in (True, 1.5, "1", None):
            with pytest.raises(HTTPError) as invalid_revision:
                urlopen(post_revision(invalid), timeout=10)
            assert invalid_revision.value.code == 400
        with pytest.raises(HTTPError) as stale_revision:
            urlopen(post_revision(0), timeout=10)
        assert stale_revision.value.code == 409
        assert not curated.exists()
        with urlopen(post_revision(annotation["revision"]), timeout=30) as response:
            payload = json.load(response)
        assert payload["revision"] == annotation["revision"]
        output = Path(payload["path"])
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    table = pq.read_table(output / "data/chunk-000/file-000.parquet")
    tasks = pq.read_table(output / "meta/tasks.parquet").to_pylist()
    episodes = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    info = json.loads((output / "meta/info.json").read_text(encoding="utf-8"))
    materialization = json.loads((output / "meta/materialization.json").read_text(encoding="utf-8"))
    assert table.num_rows == 3
    assert table["frame_index"].to_pylist() == [0, 1, 2]
    assert table["timestamp"].to_pylist() == pytest.approx([0.0, 0.1, 0.2])
    assert table["task_index"].to_pylist() == [0, 0, 1]
    original_table = pq.read_table(source_data).slice(1, 3)
    assert table["observation.state"].equals(original_table["observation.state"])
    assert table["action"].equals(original_table["action"])
    assert tasks == [
        {"task_index": 0, "task": "Approach cube"},
        {"task_index": 1, "task": "Close gripper"},
    ]
    assert episodes[0]["tasks"] == ["Approach cube", "Close gripper"]
    assert info["total_frames"] == 3
    assert info["total_tasks"] == 2
    assert materialization["source_frame_range_inclusive"] == [1, 3]
    assert source_data.read_bytes() == original_bytes
    reopened = LeRobotStudioSource(output, source_id="curated")
    try:
        view = reopened.episode(0)
        assert view.frame_count == 3
        for index, gray in enumerate([110, 140, 170]):
            with Image.open(BytesIO(reopened.frame(0, view.cameras[0].id, index))) as image:
                assert np.asarray(image).mean() == pytest.approx(gray, abs=3)
        assert view.instruction == annotation["task"]
        assert reopened.episodes()["items"][0]["instruction"] == annotation["task"]
    finally:
        studio_source.close_video_readers()
    training_dataset = LeRobotV3JointPositionDataset(
        output,
        image_views={
            "base": "observation.images.front",
            "left_wrist": "observation.images.front",
        },
        action_horizon=2,
        valid_action_dim=2,
    )
    assert len(training_dataset) == 3
    samples = [training_dataset[index] for index in range(len(training_dataset))]
    assert [sample["instruction"] for sample in samples] == [annotation["task"]] * 3
    assert [sample["cot"] for sample in samples] == ["Approach cube", "Approach cube", "Close gripper"]


def test_failed_materialization_does_not_remove_another_workers_staging(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "source"
    _write_materializable_lerobot_v3_fixture(dataset)
    source = LeRobotStudioSource(dataset, source_id="fixture")
    annotation = default_annotation_document("fixture", 0, source.episode(0))
    curated = tmp_path / "curated"
    encoded = threading.Event()
    resume = threading.Event()
    real_slice = studio_materialize._slice_video

    def slice_video(*args, **kwargs) -> None:
        real_slice(*args, **kwargs)
        if threading.current_thread() is threading.main_thread():
            raise OSError("injected failure after encoding")
        encoded.set()
        assert resume.wait(timeout=15)

    monkeypatch.setattr(studio_materialize, "_slice_video", slice_video)
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(materialize_lerobot_v3_episode, source, 0, annotation, curated)
        try:
            assert encoded.wait(timeout=15)
            with pytest.raises(OSError, match="injected failure after encoding"):
                materialize_lerobot_v3_episode(source, 0, annotation, curated)
        finally:
            resume.set()
        destination = pending.result(timeout=15)

    assert list(curated.iterdir()) == [destination]
    reopened = LeRobotStudioSource(destination, source_id="curated")
    assert reopened.episode(0).frame_count == 5


def test_studio_video_endpoint_supports_http_byte_ranges(tmp_path: Path) -> None:
    media = tmp_path / "episode.mp4"
    media.write_bytes(b"0123456789")

    class MediaSource(SyntheticStudioSource):
        def video(self, episode_index: int, camera_id: str) -> Path:
            assert episode_index == 0
            assert camera_id == "camera"
            return media

    server = TrajectoryStudioServer(("127.0.0.1", 0), TrajectoryStudio([MediaSource("media")]))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(  # noqa: S310
            f"http://127.0.0.1:{server.server_port}/api/video?source=media&episode=0&camera=camera",
            headers={"Range": "bytes=2-5"},
        )
        with urlopen(request) as response:  # noqa: S310
            assert response.status == 206
            assert response.headers["Accept-Ranges"] == "bytes"
            assert response.headers["Content-Range"] == "bytes 2-5/10"
            assert response.read() == b"2345"
        head = Request(request.full_url, headers={"Range": "bytes=4-7"}, method="HEAD")  # noqa: S310
        with urlopen(head) as response:  # noqa: S310
            assert response.status == 206
            assert response.headers["Content-Length"] == "4"
            assert response.headers["Content-Range"] == "bytes 4-7/10"
            assert response.read() == b""
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_dataset_local_urdf_registers_unknown_robot_without_python_branch(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "arm.urdf").write_text(
        """<robot name="fixture">
  <link name="base"/><link name="tool"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="tool"/><axis xyz="0 0 1"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    (meta / "studio_robot.yaml").write_text(
        """schema_version: 1
name: fixture_arm
robot_types: [future_robot]
urdf: arm.urdf
root_link: base
root_motion: fixed
joint_fields: {shoulder: arm_joint_1}
state_joints: [shoulder]
points:
  - name: tool
    link: tool
    offset: [1, 0, 0]
    label: 工具末端
    role: eef
    category: eef
cameras:
  - name: wrist
    aliases: [wrist]
    link: tool
    position: [0, 0, 0]
    quaternion_wxyz: [1, 0, 0, 0]
    label: 腕部相机
    attachment_role: eef
""",
        encoding="utf-8",
    )
    models = load_dataset_kinematic_models(tmp_path, {"robot_type": "future_robot"})
    scene = derive_kinematic_scene(
        {"observation.state": np.asarray([[0.0], [np.pi / 2]])},
        features={"observation.state": {"names": ["arm_joint_1"]}},
        robot_type="future_robot",
        models=models,
    )

    assert [model.name for model in models] == ["fixture_arm"]
    assert len(scene.trajectories) == 1
    np.testing.assert_allclose(scene.trajectories[0].positions, [[1, 0, 0], [0, 1, 0]], atol=1e-6)
    assert scene.cameras[0].label == "腕部相机"
    assert scene.cameras[0].attachment_role == "eef"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("left_arm_joint_1_rad", "左臂 · 关节 1 · 角度"),
        ("right_eef_pos_x_m", "右末端执行器 · 位置 X"),
        ("eef_x", "末端执行器 · 位置 X"),
        ("delta_x", "位移增量 X"),
        ("gripper_command", "夹爪 · 指令"),
        ("arm.jointStatePosition.puppetLeft.joint0", "左臂 · 关节 0 · 位置"),
        ("remote.lx", "遥控器左摇杆 X"),
        ("左手拇指屈曲", "左手拇指屈曲"),
    ],
)
def test_semantic_dimension_labels_are_compositional(raw: str, expected: str) -> None:
    assert semantic_dimension_label(raw, 0) == expected


def test_support_frame_uses_root_xy_foot_plane_and_flu_heading() -> None:
    root = np.asarray([[10.0, 20.0, 1.0], [10.0, 21.0, 1.0], [10.0, 22.0, 1.0]])
    left_foot = np.asarray([[9.8, 20.0, 0.1], [9.8, 21.0, 0.1], [9.8, 22.0, 0.1]])
    right_foot = np.asarray([[10.2, 20.0, 0.1], [10.2, 21.0, 0.1], [10.2, 22.0, 0.1]])
    tracks = [
        _demo_track("root-contract", "根部", "root", root),
        _demo_track("left-foot-contract", "左足", "left_foot", left_foot),
        _demo_track("right-foot-contract", "右足", "right_foot", right_foot),
    ]

    transformed, frame = canonicalize_support_frame(tracks)
    by_role = {track.role: np.asarray(track.positions) for track in transformed}

    assert frame.kind == "robot_support"
    assert frame.origin_quality == "measured"
    assert frame.heading_quality == "motion_estimate"
    np.testing.assert_allclose(frame.source_origin, [10.0, 20.0, 0.1], atol=1e-6)
    np.testing.assert_allclose(by_role["root"][0], [0.0, 0.0, 0.9], atol=1e-6)
    np.testing.assert_allclose(by_role["root"][1], [1.0, 0.0, 0.9], atol=1e-6)
    assert by_role["left_foot"][0, 1] > 0
    assert by_role["right_foot"][0, 1] < 0


def test_support_frame_round_trip_preserves_all_relative_geometry() -> None:
    left = _demo_track(
        "left-contract", "左末端", "left_eef", np.asarray([[2.0, 4.0, 1.0], [2.3, 4.2, 1.1]])
    )
    right = _demo_track(
        "right-contract", "右末端", "right_eef", np.asarray([[2.0, 2.0, 1.2], [2.2, 1.9, 1.4]])
    )
    transformed, frame = canonicalize_support_frame([left, right])
    basis = np.asarray(frame.source_from_robot)
    origin = np.asarray(frame.source_origin)

    assert frame.kind == "bilateral_local_support"
    assert frame.origin_quality == "local_estimate"
    for source, canonical in zip((left, right), transformed, strict=True):
        restored = np.asarray(canonical.positions) @ basis.T + origin
        np.testing.assert_allclose(restored, source.positions, atol=1e-6)
    source_distance = np.linalg.norm(np.asarray(left.positions[0]) - np.asarray(right.positions[0]))
    canonical_distance = np.linalg.norm(
        np.asarray(transformed[0].positions[0]) - np.asarray(transformed[1].positions[0])
    )
    assert canonical_distance == pytest.approx(source_distance, abs=1e-6)


def test_explicit_source_axes_and_units_produce_metric_flu_support_frame() -> None:
    spec = normalize_coordinate_spec(
        {
            "coordinate_frame": {
                "forward": [0, 1, 0],
                "left": [-1, 0, 0],
                "up": [0, 0, 1],
                "meters_per_unit": 0.01,
            }
        }
    )
    root = _demo_track(
        "root-centimeters",
        "根部",
        "root",
        np.asarray([[100.0, 200.0, 90.0], [100.0, 200.0, 90.0]]),
    )
    transformed, frame = canonicalize_support_frame([root], coordinate_spec=spec)

    assert frame.kind == "base_support"
    assert frame.origin_quality == "support_assumed"
    assert frame.heading_quality == "declared"
    assert frame.scale_quality == "declared"
    assert frame.meters_per_source_unit == 0.01
    np.testing.assert_allclose(frame.source_origin, [100.0, 200.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(transformed[0].positions[0], [0.0, 0.0, 0.9], atol=1e-6)


@pytest.mark.parametrize(
    "coordinate_frame",
    [
        {"forward": [1, 0, 0], "left": [1, 0, 0], "up": [0, 0, 1]},
        {"forward": [1, 0, 0], "left": [0, 1, 0], "up": [0, 0, -1]},
        {"forward": [2, 0, 0], "left": [0, 1, 0], "up": [0, 0, 1]},
        {"forward": [1, 0, 0], "left": [0, 1, 0], "up": [0, 0, 1], "meters_per_unit": 0},
    ],
)
def test_coordinate_spec_rejects_non_rigid_or_non_positive_contracts(
    coordinate_frame: dict,
) -> None:
    with pytest.raises(ValueError):
        normalize_coordinate_spec({"coordinate_frame": coordinate_frame})


def test_create_sources_defaults_to_demo() -> None:
    sources = create_sources([])
    assert len(sources) == 1
    assert isinstance(sources[0], SyntheticStudioSource)


@pytest.mark.parametrize(
    "mapping",
    [
        {"fields": {"state": {"absolute": "false"}}},
        {"fields": {"state": {"kind": "positions"}}},
        {"fields": {"state": {"position_indices": [0, True, 2]}}},
        {"fields": {"state": {"orientation_format": "quaternion"}}},
        {"fields": {"state": {"dimension_labels": ["x", 2]}}},
        {"fields": {"state": {"source_type": "prediction"}}},
        {"fields": {"state": {"category": "arm"}}},
    ],
)
def test_format_spec_rejects_ambiguous_types(mapping: dict) -> None:
    with pytest.raises(ValueError):
        normalize_format_spec(mapping)


def test_format_spec_accepts_explicit_dimension_labels() -> None:
    mapping = normalize_format_spec(
        {"fields": {"joint_state": {"kind": "signal", "dimension_labels": ["shoulder", "elbow"]}}}
    )
    assert mapping["joint_state"].dimension_labels == ("shoulder", "elbow")


def test_format_spec_accepts_explicit_trajectory_filters() -> None:
    mapping = normalize_format_spec(
        {
            "fields": {
                "target": {
                    "kind": "trajectory",
                    "source_type": "action",
                    "category": "left_eef",
                    "comparison_group": "left_arm",
                }
            }
        }
    )
    assert mapping["target"].source_type == "action"
    assert mapping["target"].category == "left_eef"
    assert mapping["target"].comparison_group == "left_arm"


def test_named_dual_eef_poses_and_high_dimensional_signals_are_preserved() -> None:
    frames = 5
    labels = [
        "left_arm_joint_1_rad",
        "left_eef_pos_x_m",
        "left_eef_pos_y_m",
        "left_eef_pos_z_m",
        "left_eef_rot_euler_x_rad",
        "left_eef_rot_euler_y_rad",
        "left_eef_rot_euler_z_rad",
        "right_eef_pos_x_m",
        "right_eef_pos_y_m",
        "right_eef_pos_z_m",
        "right_eef_rot_euler_x_rad",
        "right_eef_rot_euler_y_rad",
        "right_eef_rot_euler_z_rad",
        *[f"joint_{index}" for index in range(39)],
    ]
    state = np.arange(frames * len(labels), dtype=np.float32).reshape(frames, len(labels)) / 100
    action = state + 0.01
    trajectories, signals, _, task_type = format_numeric_channels(
        {"observation.state": state, "action": action},
        info={
            "robot_type": "generic_humanoid",
            "features": {
                "observation.state": {"names": labels},
                "action": {"names": labels},
            },
        },
        profile="auto",
    )

    assert task_type == "whole_body"
    assert [(track.role, track.source_type) for track in trajectories] == [
        ("left_eef", "state"),
        ("right_eef", "state"),
        ("left_eef", "action"),
        ("right_eef", "action"),
    ]
    assert all(track.line_style == "dashed" for track in trajectories[2:])
    assert [len(signal.dimension_labels) for signal in signals] == [52, 52]
    assert [len(signal.values[0]) for signal in signals] == [52, 52]


def test_whole_body_morphology_is_inferred_from_named_axes() -> None:
    _, signals, _, task_type = format_numeric_channels(
        {"observation.state": np.zeros((3, 4), dtype=np.float32)},
        info={
            "robot_type": "generic_robot",
            "features": {
                "observation.state": {
                    "names": [
                        "left_leg_joint_1_rad",
                        "right_leg_joint_1_rad",
                        "left_hand_joint_1_rad",
                        "right_hand_joint_1_rad",
                    ]
                }
            },
        },
        profile="auto",
    )

    assert task_type == "whole_body"
    assert signals[0].dimension_labels[-1] == "right_hand_joint_1_rad"


def test_data_studio_cli_uses_packaged_module(monkeypatch, tmp_path: Path) -> None:
    dataset = tmp_path / "lerobot"
    _write_lerobot_fixture(dataset)
    captured = {}

    def _capture(_args, command, *, cwd):
        captured["command"] = [str(part) for part in command]
        captured["cwd"] = cwd
        return 0

    monkeypatch.setattr(data_command, "run_process", _capture)
    args = SimpleNamespace(
        repo=ROOT,
        sources=[str(dataset)],
        host="127.0.0.1",
        port=8050,
        format_spec=None,
        include_demo=True,
        workspace=tmp_path / "annotations",
        read_only=True,
        materialize_root=tmp_path / "curated",
    )
    assert data_command.trajectory_studio(args) == 0
    assert captured["command"][1:3] == ["-m", "enactive.data.trajectory.studio"]
    assert str(dataset) in captured["command"]
    assert "--include-demo" in captured["command"]
    assert captured["command"][-5:] == [
        "--workspace",
        str((tmp_path / "annotations").resolve()),
        "--read-only",
        "--materialize-root",
        str((tmp_path / "curated").resolve()),
    ]
    assert captured["cwd"] == ROOT


def test_legacy_navigation_only_visualizer_is_removed() -> None:
    assert not (ROOT / "enactive/data/trajectory/sharded/viz").exists()


@pytest.fixture
def config_studio_http(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    studio = TrajectoryStudio(
        [SyntheticStudioSource()],
        annotation_workspace=AnnotationWorkspace(tmp_path / "annotations"),
    )
    server = TrajectoryStudioServer(("127.0.0.1", 0), studio)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _config_request(base: str, route: str, payload=None):
    request = Request(
        f"{base}/api/config/{route}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request) as response:  # noqa: S310
            return response.status, json.load(response)
    except HTTPError as response:
        return response.code, json.load(response)


def test_config_studio_save_reload_preserves_arrays_and_presets(config_studio_http) -> None:
    server, base = config_studio_http
    config = {
        "datasets": [
            {"adapter": "joint_position", "path": "数据/robot: 'trial'", "image_views": ["front", "wrist"]},
            {"adapter": "vqa_jsonl", "path": "answers.jsonl", "enabled": False, "extra": None},
        ],
        "action_horizon": 16,
        "strings": ["true", "null", "001", "a\nb", "don't", "x: y"],
    }
    preset = server.repo_root / "scripts/configs/data/example.yaml"
    preset.parent.mkdir(parents=True)
    preset.write_text("action_horizon: 8\ndatasets: []\n", encoding="utf-8")
    original = preset.read_bytes()
    status, saved = _config_request(base, "save", {"kind": "data", "name": "example", "config": config})
    assert status == 200
    output = server.repo_root / saved["path"]
    assert output == server.repo_root / "outputs/config_studio/data/example.yaml"
    assert yaml.safe_load(output.read_text(encoding="utf-8")) == config
    assert preset.read_bytes() == original
    assert _config_request(base, "load?kind=data&name=example&source=exports")[1]["config"] == config
    assert _config_request(base, "load?kind=data&name=example")[1]["config"]["action_horizon"] == 8
    status, catalog = _config_request(base, "catalog")
    assert status == 200 and catalog["editable"] is True
    assert {item["source"] for item in catalog["kinds"]["data"]} == {"presets", "exports"}
    assert _config_request(base, "save", {"kind": "unknown", "name": "bad", "config": config})[0] == 400
    assert _config_request(base, "save", {"kind": "data", "name": "bad", "config": []})[0] == 400
    assert _config_request(base, "load?kind=data&name=../../example")[0] == 400


def test_config_studio_rl_recipe_validate_save_and_reload(config_studio_http, monkeypatch) -> None:
    from enactive.training.rl.config import load_rl_config, validate_rl_config
    from tools.ci.fixtures.rlt_model import tiny_rlt_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    server, base = config_studio_http
    preset = Path("scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml")
    preset.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / preset, preset)
    original = preset.read_bytes()
    checkpoint = _checkpoint_fixture(server.repo_root / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    model_yaml = Path("scripts/configs/models/studio_fixture.yaml")
    model_yaml.parent.mkdir(parents=True)
    model_yaml.write_text(yaml.safe_dump(tiny_rlt_model()))
    registry = server.repo_root / "cli/presets/models.yaml"
    registry.parent.mkdir(parents=True)
    selected = yaml.safe_load(original)["model"]["config"]
    registry.write_text(yaml.safe_dump({"entries": {"studio-model": str(model_yaml)}, "aliases": {selected: "studio-model"}}))
    status, catalog = _config_request(base, "catalog")
    assert status == 200 and [entry["path"] for entry in catalog["kinds"]["rl"]] == [str(preset)]
    status, entry = _config_request(base, f"load?kind=rl&name={preset.stem}")
    assert status == 200 and entry["source"] == "presets"
    draft = {"kind": "rl", "name": "trial", "origin": entry["path"], "config": entry["config"]}
    config = draft["config"]
    assert config["model"]["model_path"] == "${ENACTIVE_RLT_FEATURE_CHECKPOINT}"
    config["training"]["replay_stride"] = 0
    status, invalid = _config_request(base, "validate", draft)
    assert status == 200 and not invalid["ok"] and "replay_stride" in invalid["issues"][0]["message"]
    config["training"]["replay_stride"] = 1
    outside = server.repo_root / "other-cwd"
    outside.mkdir()
    with monkeypatch.context() as moved:
        moved.chdir(outside)
        status, valid = _config_request(base, "validate", draft)
    assert status == 200 and valid["ok"] and not valid["issues"], valid
    stage1 = tiny_rlt_model()
    del stage1["model"]["rlt_head"]
    feature_model = preset.with_name("features.yaml")
    feature_model.write_text(yaml.safe_dump(stage1))
    feature_only = {**config, "model": {**config["model"], "config": feature_model.name}}
    status, invalid = _config_request(base, "validate", {**draft, "config": feature_only})
    assert status == 200 and not invalid["ok"] and "rlt_head" in invalid["issues"][0]["message"]
    for field, value in {
        "action_std": 0.002, "output_activation": "tanh", "critic_input_projection": None,
        "action_encoding": config["env"]["arx"]["action_encoding"],
    }.items():
        mixed = {**config, "algorithm": {**config["algorithm"], field: value}}
        status, invalid = _config_request(base, "validate", {**draft, "config": mixed})
        assert status == 200 and not invalid["ok"] and f"algorithm.{field} is retired" in invalid["issues"][0]["message"]
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["path"] == "outputs/config_studio/rl/trial.yaml"
    assert _config_request(base, "load?kind=rl&name=trial&source=exports")[1]["config"] == config
    summary = validate_rl_config(load_rl_config(Path(saved["path"]), repo=server.repo_root))
    assert summary["model_config"]["rlt_head"]["actor"]["hidden_dims"] == [16, 16]
    shadow = Path(saved["path"]).with_name(config["model"]["config"])
    shadow.write_text(yaml.safe_dump(tiny_rlt_model(rlt={"embed_dim": 16})))
    with monkeypatch.context() as moved:
        moved.chdir(outside)
        status, pinned = _config_request(base, "save", {**draft, "name": "pinned"})
    assert status == 200 and pinned["config"]["model"]["config"] == str(model_yaml.resolve())
    changed = tiny_rlt_model()
    changed["model"]["rlt_head"]["actor"]["hidden_dims"] = [24, 12]
    model_yaml.write_text(yaml.safe_dump(changed))
    summary = validate_rl_config(load_rl_config(Path(pinned["path"]), repo=server.repo_root))
    assert summary["model_config"]["rlt_head"]["actor"]["hidden_dims"] == [24, 12]
    shadow.unlink()
    runtime = Path("scripts/configs/runtime/rlt__arx_features.yaml")
    runtime.parent.mkdir(parents=True)
    runtime.write_text(yaml.safe_dump({"runtime": {"compute_precision": config["model"].pop("compute_precision")}}))
    config["runtime"] = "../runtime/rlt__arx_features.yaml"
    assert _config_request(base, "validate", draft)[1]["ok"]
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["config"]["runtime"] == str(runtime.resolve())
    assert validate_rl_config(load_rl_config(Path(saved["path"]), repo=server.repo_root))
    exported = Path(saved["path"])
    previous = exported.read_bytes()
    config["runtime"] = "${ENACTIVE_TEST_DRAFT_RUNTIME}"
    monkeypatch.delenv("ENACTIVE_TEST_DRAFT_RUNTIME", raising=False)
    status, rejected = _config_request(base, "save", draft)
    assert status == 400 and "runtime" in rejected["error"]
    assert exported.read_bytes() == previous

    local_draft = {**draft, "origin": saved["path"], "name": "local_copy"}
    status, invalid = _config_request(base, "validate", local_draft)
    assert status == 200 and not invalid["ok"] and "runtime" in invalid["issues"][0]["message"]
    status, local = _config_request(base, "save", local_draft)
    assert status == 200 and yaml.safe_load(Path(local["path"]).read_text()) == config
    sibling = exported.with_name(runtime.name)
    shutil.copyfile(runtime, sibling)
    monkeypatch.setenv("ENACTIVE_TEST_DRAFT_RUNTIME", sibling.name)
    assert _config_request(base, "validate", local_draft)[1]["ok"]
    assert validate_rl_config(load_rl_config(Path(local["path"]), repo=server.repo_root))
    assert preset.read_bytes() == original
    server.studio.editable = False
    assert _config_request(base, "validate", draft)[0] == 403
    assert _config_request(base, "save", draft)[0] == 403


def test_config_studio_online_model_reference_follows_catalog_origin_without_runtime(config_studio_http, monkeypatch) -> None:
    from enactive.training.rl.config import load_rl_config, validate_rl_config
    from tools.ci.fixtures.rlt_model import tiny_rlt_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    server, base = config_studio_http
    checkpoint = _checkpoint_fixture(server.repo_root / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    origin = Path("scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml")
    model = tiny_rlt_model()
    model["model"]["rlt_head"]["actor"].update(hidden_dims=[19, 11], output_activation="identity")
    source = origin.parent / "models/head.yaml"
    source.parent.mkdir(parents=True)
    source.write_text(yaml.safe_dump(model))
    config = yaml.safe_load((ROOT / origin).read_text())
    config["model"]["config"] = "${STUDIO_TEST_MODEL}"
    monkeypatch.setenv("STUDIO_TEST_MODEL", "models/head.yaml")
    origin.write_text(yaml.safe_dump(config))
    exported = Path("outputs/config_studio/rl/relocated.yaml")
    shadow = exported.parent / "models/head.yaml"
    shadow.parent.mkdir(parents=True)
    shadow.write_text(yaml.safe_dump(tiny_rlt_model(rlt={"embed_dim": 16})))

    draft = {"kind": "rl", "name": exported.stem, "origin": str(origin), "config": config}
    status, report = _config_request(base, "validate", draft)
    assert status == 200 and report["ok"], report
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["path"] == str(exported)
    assert saved["config"]["model"] == {**config["model"], "config": str(source.resolve())}
    assert _config_request(base, f"load?kind=rl&name={exported.stem}&source=exports")[1]["config"] == saved["config"]
    resolved = load_rl_config(exported, repo=server.repo_root)
    assert resolved["model"]["config"] == model
    assert validate_rl_config(resolved)["model_config"]["rlt_head"]["actor"]["hidden_dims"] == [19, 11]
    assert yaml.safe_load(origin.read_text()) == config

    previous = exported.read_bytes()
    with monkeypatch.context() as unset:
        unset.delenv("STUDIO_TEST_MODEL")
        status, invalid = _config_request(base, "validate", draft)
        assert status == 200 and not invalid["ok"] and "model.config" in invalid["issues"][0]["message"]
        status, rejected = _config_request(base, "save", draft)
        assert status == 400 and "model.config" in rejected["error"] and exported.read_bytes() == previous

    same_dir = {**draft, "origin": str(exported), "name": "local"}
    status, report = _config_request(base, "validate", same_dir)
    assert status == 200 and not report["ok"]
    status, saved = _config_request(base, "save", same_dir)
    assert status == 200 and saved["config"] == config

    config["model"]["config"] = model
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["config"] == config
    assert _config_request(base, "validate", draft)[1]["ok"]


def test_config_studio_episode_component_initialization_survives_save_as(config_studio_http, monkeypatch) -> None:
    pytest.importorskip("rlinf")
    from safetensors.torch import save_file

    from enactive.modeling.models.common.component_factory import build_component
    from enactive.modeling.models.common.rlt_initialization import digest_payload, file_digest
    from enactive.training.rl.common.rlt_assets import feature_execution_identity
    from enactive.training.rl.config import load_rl_config, validate_rl_config
    from enactive.training.rl.rlt_bc_mc_config import feature_input_contract
    from tools.ci.fixtures.rlt_model import tiny_rlt_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    server, base = config_studio_http
    origin = Path("scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml")
    origin.parent.mkdir(parents=True)
    config = yaml.safe_load((ROOT / origin).read_text())
    checkpoint = _checkpoint_fixture(server.repo_root / "stage1")
    config["model"].update(config=tiny_rlt_model(), model_path=str(checkpoint))
    summary = validate_rl_config(config)
    component = origin.parent / "offline-fit/model"
    component.mkdir(parents=True)
    weights = component / "model.safetensors"
    policy = build_component(summary["head_component"])
    save_file({f"policy.{key}": tensor for key, tensor in policy.state_dict().items()}, str(weights))
    manifest = {
        "schema": "enactive_rlt_actor_critic_component", "version": 2, "trainable_component": "rlt_head",
        "model": summary["model_config"], "input_contract": feature_input_contract(summary["head_component"]["actor_config"]),
        "feature": feature_execution_identity(checkpoint, summary), "weights_sha256": file_digest(weights),
    }
    manifest["digest"] = digest_payload(manifest)
    (component / "component_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("STUDIO_OFFLINE_FIT", "offline-fit")
    config["training"]["component_init_dir"] = "${STUDIO_OFFLINE_FIT}/model"
    origin.write_text(yaml.safe_dump(config))
    draft = {"kind": "rl", "name": "initialized", "origin": str(origin), "config": config}
    status, report = _config_request(base, "validate", draft)
    assert status == 200 and report["ok"], report
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["config"]["training"]["component_init_dir"] == str(component.resolve())
    saved_path = Path(saved["path"])
    assert validate_rl_config(load_rl_config(saved_path, repo=server.repo_root))["component_init_digest"] == manifest["digest"]
    assert yaml.safe_load(origin.read_text()) == config

    config["training"]["actor_init_dir"] = "imitation"
    _, invalid = _config_request(base, "validate", draft)
    assert not invalid["ok"] and "mutually exclusive" in invalid["issues"][0]["message"]
    del config["training"]["actor_init_dir"]
    weights.write_bytes(b"changed after fit")
    _, invalid = _config_request(base, "validate", draft)
    assert not invalid["ok"] and "weights digest" in invalid["issues"][0]["message"]
    previous = saved_path.read_bytes()
    monkeypatch.delenv("STUDIO_OFFLINE_FIT")
    status, rejected = _config_request(base, "save", draft)
    assert status == 400 and "training.component_init_dir" in rejected["error"] and saved_path.read_bytes() == previous


def test_config_studio_offline_save_as_keeps_legacy_job_paths(config_studio_http, monkeypatch) -> None:
    from enactive.core.config.presets import PresetResolver

    server, base = config_studio_http
    job = Path("outputs/config_studio/bc_mc/legacy.yaml")
    job.parent.mkdir(parents=True)
    linked = Path("scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml")
    linked.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / linked, linked)
    job.write_text(yaml.safe_dump({
        "rl_config": "../../../" + str(linked), "features": "../../../outputs/rlt/bc_mc/features",
        "output_dir": "../../../outputs/rlt/bc_mc/fit", "prepare": {"data": "../../../data.yaml"},
        "training": {"max_steps": 20000},
    }))
    original = job.read_bytes()
    config = yaml.safe_load(original)
    monkeypatch.delenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", raising=False)

    _, catalog = _config_request(base, "catalog")
    assert {item["path"] for item in catalog["kinds"]["rl"]} == {str(linked.resolve().relative_to(server.repo_root))}
    assert "bc_mc" not in catalog["kinds"]
    assert [item["path"] for item in catalog["kinds"]["offline_actor_critic"]] == [str(job)]
    status, entry = _config_request(base, f"load?kind=bc_mc&name={job.stem}&source=exports")
    assert status == 200 and entry["config"] == config
    draft = {"kind": "offline_actor_critic", "name": "trial", "origin": entry["path"], "config": entry["config"]}
    _, missing = _config_request(base, "validate", draft)
    selected = yaml.safe_load(linked.read_text())["model"]["config"]
    assert not missing["ok"] and selected in missing["issues"][0]["message"]
    registry = server.repo_root / "cli/presets/models.yaml"
    registry.parent.mkdir(parents=True)
    shutil.copyfile(PresetResolver(ROOT).resolve("models", selected).path, server.repo_root / "model.yaml")
    registry.write_text(yaml.safe_dump({"entries": {"local": "model.yaml"}, "aliases": {selected: "local"}}))
    assert _config_request(base, "validate", draft)[1]["ok"]
    config = draft["config"]
    config["rl_config"] = "missing.yaml"
    status, report = _config_request(base, "validate", draft)
    assert status == 200 and not report["ok"] and "missing.yaml" in report["issues"][0]["message"]
    config["rl_config"] = yaml.safe_load(original)["rl_config"]
    annotation_env = "ENACTIVE_TEST_BC_MC_ANNOTATION_DIR"
    config["prepare"]["annotations"] = "${" + annotation_env + "}/intervals.json"
    config["training"]["max_steps"] = 2
    target = Path("outputs/config_studio/bc_mc/trial.yaml")
    monkeypatch.delenv(annotation_env, raising=False)
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["path"] == str(target)
    parent = target.parent
    result = _config_request(base, "load?kind=bc_mc&name=trial&source=exports")[1]["config"]
    assert saved["legacy"] and saved["config"] == result == yaml.safe_load(target.read_text())
    for field in ("rl_config", "features", "output_dir"):
        assert (parent / result[field]).resolve() == (job.parent / config[field]).resolve()
    assert (parent / result["prepare"]["data"]).resolve() == (job.parent / config["prepare"]["data"]).resolve()
    assert result["prepare"]["annotations"] == config["prepare"]["annotations"]
    assert result["training"] == config["training"] and job.read_bytes() == original
    assert _config_request(base, "validate", {**draft, "config": result, "origin": saved["path"]})[1]["ok"]

    preset = linked.parent / "bc_mc" / "old.yaml"
    preset.parent.mkdir()
    config = {**config, "rl_config": "../" + linked.name, "features": "inputs/cache", "output_dir": "fit"}
    preset.write_text(yaml.safe_dump(config))
    status, entry = _config_request(base, "load?kind=bc_mc&name=old")
    assert status == 200 and entry["path"] == str(preset)
    draft = {"kind": "bc_mc", "name": "from_preset", "origin": entry["path"], "config": entry["config"]}
    status, error = _config_request(base, "save", draft)
    assert status == 400 and "annotations" in error["error"]
    monkeypatch.setenv(annotation_env, "labels")
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and Path(saved["path"]).parent == job.parent
    rebased = saved["config"]
    for field in ("rl_config", "features", "output_dir"):
        assert Path(rebased[field]) == (preset.parent / config[field]).resolve()
    assert Path(rebased["prepare"]["annotations"]) == (preset.parent / "labels/intervals.json").resolve()
    assert yaml.safe_load(preset.read_text()) == config
    assert _config_request(base, "validate", {**draft, "origin": saved["path"], "config": rebased})[1]["ok"]

    standalone = {"features": "cache", "output_dir": "runs/fit", "objective": {"gamma": 0.9}}
    fit_only = preset.with_name("fit_only.yaml")
    fit_only.write_text(yaml.safe_dump(standalone))
    status, entry = _config_request(base, "load?kind=offline_actor_critic&name=fit_only")
    assert status == 200 and entry["legacy"]
    draft = {"kind": "offline_actor_critic", "name": "fit_copy", "origin": entry["path"], "config": entry["config"]}
    assert _config_request(base, "validate", draft)[1]["ok"]
    status, invalid = _config_request(base, "validate", {**draft, "config": {**standalone, "output_dir": "cache/fit"}})
    assert status == 200 and not invalid["ok"] and "disjoint" in invalid["issues"][0]["message"]
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["path"] == str(job.with_name("fit_copy.yaml"))
    assert _config_request(base, "load?kind=bc_mc&name=fit_copy&source=exports")[1]["config"] == standalone


def test_config_studio_full_rlt_model_head_roundtrip(config_studio_http) -> None:
    from enactive.core.config.presets import PresetResolver

    _, base = config_studio_http
    resolver = PresetResolver(ROOT)
    feature_preset = resolver.resolve("models", "pi05-rlt").path.relative_to(ROOT)
    preset = resolver.resolve("models", "pi05-rlt-actor-critic").path.relative_to(ROOT)
    registry = Path("cli/presets/models.yaml")
    for path in (feature_preset, preset, registry):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, path)
    kinds = _config_request(base, "catalog")[1]["kinds"]
    assert [item["path"] for item in kinds["models"] if "pi05-rlt" in item["aliases"]] == [str(feature_preset)]
    assert [item["path"] for item in kinds["models"] if "pi05-rlt-actor-critic" in item["aliases"]] == [str(preset)]
    status, feature = _config_request(base, f"load?kind=models&name={feature_preset.stem}")
    assert status == 200 and feature["config"]["model"]["rlt"] and "rlt_head" not in feature["config"]["model"]
    status, entry = _config_request(base, f"load?kind=models&name={preset.stem}")
    assert status == 200
    config = entry["config"]
    model = config["model"]
    assert model["model_type"] == "layerwise" and model["generator_core"] == "action_flow" and model["rlt"]
    head = model["rlt_head"]
    assert head["component_type"] == "rlt_actor_critic"
    head["actor"].update(hidden_dims=[128, 64], action_std=0.2)
    head["critic"].update(num_q_heads=3, input_projection=None)
    draft = {"kind": "models", "name": "custom_rlt", "origin": entry["path"], "config": config}
    for purpose in ("structure", "training"):
        status, valid = _config_request(base, "validate", {**draft, "purpose": purpose})
        assert status == 200 and valid["ok"], valid
        for invalid in (head, {**model, "rlt_head": {**head, "component_version": 2}}, {**model, "rlt": None}):
            status, report = _config_request(base, "validate", {**draft, "config": {"model": invalid}, "purpose": purpose})
            assert status == 200 and not report["ok"] and report["issues"], report
    status, options = _config_request(base, "options", {**draft, "paths": ["model_type", "generator_core"]})
    assert status == 200 and not options["errors"]
    assert not any(choice["value"] == head["component_type"] for choice in options["fields"]["model_type"])
    status, saved = _config_request(base, "save", draft)
    assert status == 200 and saved["path"] == "outputs/config_studio/models/custom_rlt.yaml"
    restored = _config_request(base, "load?kind=models&name=custom_rlt&source=exports")[1]["config"]
    assert restored == config == yaml.safe_load(Path(saved["path"]).read_text())
    original = yaml.safe_load((ROOT / preset).read_text())
    assert restored == {"model": {**original["model"], "rlt_head": head}}
    assert preset.read_bytes() == (ROOT / preset).read_bytes()


def test_config_studio_offline_runtime_roundtrip_and_validation(config_studio_http) -> None:
    _, base = config_studio_http
    OFFLINE_RUNTIME.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / OFFLINE_RUNTIME, OFFLINE_RUNTIME)
    ordinary = OFFLINE_RUNTIME.with_name("sft.yaml")
    ordinary.write_text("runtime: {compute_precision: bf16}\n")
    _, catalog = _config_request(base, "catalog")
    assert [item["path"] for item in catalog["kinds"]["runtime"]] == [str(ordinary)]
    assert [item["path"] for item in catalog["kinds"]["offline_actor_critic"]] == [str(OFFLINE_RUNTIME)]
    assert "bc_mc" not in catalog["kinds"]
    status, entry = _config_request(base, f"load?kind=offline_actor_critic&name={OFFLINE_RUNTIME.stem}")
    assert status == 200 and entry["source"] == "presets" and not entry.get("legacy")
    config = entry["config"]
    runtime = config["runtime"]
    objectives = runtime["objectives"]
    objectives["behavior_cloning"]["weight"] = 19.5
    objectives["monte_carlo_return"].update(weight=0.8, gamma=0.91)
    runtime["num_inference_steps"] = 7
    draft = {"kind": "offline_actor_critic", "name": ordinary.stem, "origin": entry["path"], "config": config}
    assert _config_request(base, "validate", draft)[1]["ok"]
    assert _config_request(base, "validate", {**draft, "kind": "runtime"})[1]["ok"]
    status, saved = _config_request(base, "save", draft)
    target = Path("outputs/config_studio/runtime/sft.yaml")
    assert status == 200 and saved["path"] == str(target) and saved["kind"] == draft["kind"]
    assert yaml.safe_load(target.read_text()) == saved["config"] == config
    assert not Path("outputs/config_studio/offline_actor_critic").exists()
    assert not Path("outputs/config_studio/bc_mc").exists()
    assert _config_request(base, "load?kind=offline_actor_critic&name=sft&source=exports")[1]["config"] == config
    assert _config_request(base, "load?kind=runtime&name=sft")[1]["path"] == str(ordinary)
    assert _config_request(base, "load?kind=runtime&name=sft&source=exports")[0] == 400
    assert OFFLINE_RUNTIME.read_bytes() == (ROOT / OFFLINE_RUNTIME).read_bytes()
    for misplaced, invalid in (
        ("action_encoding", {**runtime, "action_encoding": {"version": "chunk_anchor_v1"}}),
        ("runtime.actor", {**runtime, "actor": {"output_activation": "identity"}}),
        ("runtime.critic", {**runtime, "critic": {"input_projection": None}}),
        ("action_std", {**runtime, "objectives": {**objectives, "behavior_cloning": {"weight": 1, "action_std": 0.2}}}),
        ("input_projection", {**runtime, "objectives": {**objectives, "monte_carlo_return": {"weight": 1, "input_projection": None}}}),
    ):
        wrong_scope = {**config, "runtime": invalid}
        status, report = _config_request(base, "validate", {**draft, "config": wrong_scope})
        assert status == 200 and not report["ok"] and misplaced in report["issues"][0]["message"], report


def test_config_studio_rejects_ambiguous_or_unknown_runtime_recipes(config_studio_http) -> None:
    _, base = config_studio_http
    folder = Path("scripts/configs/runtime")
    folder.mkdir(parents=True)
    for index, config in enumerate((
        {"runtime": {"recipe": "unknown"}},
        {"runtime": {"bc_mc": {}, "recipe": "offline_actor_critic"}},
        {"runtime": {"bc_mc": {}, "chunk_size": 25}},
        {"runtime": {"actor": {"objective": "behavior_cloning"}}},
        {"runtime": {"recipe": "offline_actor_critic"}, "rl_config": "old.yaml"},
    )):
        name = f"bad_{index}"
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(config))
        for kind in ("runtime", "offline_actor_critic"):
            draft = {"kind": kind, "name": name, "config": config}
            status, report = _config_request(base, "validate", draft)
            assert status == 200 and not report["ok"] and report["issues"], report
            assert _config_request(base, "save", draft)[0] == 400
        assert _config_request(base, f"load?kind=runtime&name={name}")[0] == 400
    kinds = _config_request(base, "catalog")[1]["kinds"]
    assert not kinds["offline_actor_critic"]
    assert len(kinds["runtime"]) == 5 and all(item.get("error") and "config" not in item for item in kinds["runtime"])
    assert not Path("outputs/config_studio").exists()


def test_config_studio_offline_same_name_legacy_exports_keep_identity(config_studio_http) -> None:
    _, base = config_studio_http
    root = Path("outputs/config_studio")
    target = root / "runtime" / "same.yaml"
    old_target = root / "bc_mc" / target.name
    legacy = {"runtime": {"bc_mc": {"action_std": 0.15, "gamma": 0.9}}, "training": {"max_steps": 9}}
    canonical = yaml.safe_load((ROOT / OFFLINE_RUNTIME).read_text())
    for path, config in ((target, canonical), (old_target, legacy)):
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(config))
    kinds = _config_request(base, "catalog")[1]["kinds"]
    assert not kinds["runtime"]
    assert {entry["path"] for entry in kinds["offline_actor_critic"]} == {str(target), str(old_target)}
    route = "load?kind=offline_actor_critic&name=same&source=exports"
    assert _config_request(base, route)[0] == 400
    assert _config_request(base, route + "&path=outside")[0] == 400
    for path, config in ((target, canonical), (old_target, legacy)):
        status, loaded = _config_request(base, route + "&" + urlencode({"path": path}))
        assert status == 200 and loaded["config"] == config
    assert _config_request(base, "load?kind=bc_mc&name=same&source=exports")[1]["config"] == legacy
    legacy["runtime"]["bc_mc"]["action_std"] = 0.2
    for kind in ("bc_mc", "offline_actor_critic"):
        draft = {"kind": kind, "origin": str(old_target), "name": "same", "config": legacy}
        assert _config_request(base, "validate", draft)[1]["ok"]
        status, saved = _config_request(base, "save", draft)
        assert status == 200 and saved["path"] == str(old_target) and saved["config"] == legacy
    assert yaml.safe_load(target.read_text()) == canonical
    assert not (root / "offline_actor_critic").exists()


def test_config_studio_model_aliases_match_cli_and_stay_with_the_preset(config_studio_http) -> None:
    from enactive.core.config.presets import PresetResolver

    server, base = config_studio_http
    repo = server.repo_root
    shutil.copytree(ROOT / "scripts/configs/models", repo / "scripts/configs/models")
    registry = repo / "cli/presets/models.yaml"
    registry.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "cli/presets/models.yaml", registry)
    resolver = PresetResolver(repo)
    expected = {
        (alias, str(resolver.resolve("models", alias).path.relative_to(repo)))
        for alias in resolver.load("models")["aliases"]
    }
    model_path = resolver.resolve("models", "default").path
    data_path = repo / "scripts/configs/data" / model_path.name
    data_path.parent.mkdir()
    data_path.write_text("datasets: []\n", encoding="utf-8")
    status, draft = _config_request(base, "save", {"kind": "models", "name": model_path.stem, "config": {}})
    assert status == 200 and not draft.get("aliases")

    status, catalog = _config_request(base, "catalog")
    assert status == 200
    assert {
        (alias, entry["path"]) for entries in catalog["kinds"].values()
        for entry in entries for alias in entry.get("aliases", [])
    } == expected
    status, loaded = _config_request(base, f"load?kind=models&name={model_path.stem}")
    assert status == 200
    assert set(loaded["aliases"]) == {alias for alias, path in expected if path == loaded["path"]}
    status, reloaded = _config_request(base, f"load?kind=models&name={model_path.stem}&source=exports")
    assert status == 200 and not reloaded.get("aliases")


def test_config_studio_supports_symlinked_outputs_without_allowing_kind_escape(config_studio_http) -> None:
    server, base = config_studio_http
    run_outputs = server.repo_root.parent / f"{server.repo_root.name}-run-outputs"
    run_outputs.mkdir()
    (server.repo_root / "outputs").symlink_to(run_outputs, target_is_directory=True)
    config = {"datasets": [{"adapter": "joint_position", "path": "data/robot"}], "action_horizon": 16}
    status, saved = _config_request(base, "save", {"kind": "data", "name": "draft", "config": config})
    assert status == 200
    assert saved["path"] == "outputs/config_studio/data/draft.yaml"
    assert yaml.safe_load((run_outputs / "config_studio/data/draft.yaml").read_text()) == config
    assert _config_request(base, "load?kind=data&name=draft&source=exports")[1]["config"] == config

    outside = server.repo_root / "private"
    outside.mkdir()
    (outside / "draft.yaml").write_text("private: true\n", encoding="utf-8")
    (run_outputs / "config_studio/runtime").symlink_to(outside, target_is_directory=True)
    assert _config_request(base, "save", {"kind": "runtime", "name": "draft", "config": config})[0] == 400
    assert _config_request(base, "load?kind=runtime&name=draft&source=exports")[0] == 400
    assert (outside / "draft.yaml").read_text(encoding="utf-8") == "private: true\n"
    assert _config_request(base, "catalog")[1]["kinds"]["runtime"] == []


def test_config_studio_validation_uses_shared_scope_contract(config_studio_http) -> None:
    from enactive.core.config.validation import validate_config_bundle

    server, base = config_studio_http
    models = [
        {"model_type": "layerwise", "generator_core": "action_flow"},
        {"model_type": "conditioned"},
        {"model_type": "generator"},
    ]
    for model in models:
        config = {"model": model}
        status, report = _config_request(base, "validate", {"kind": "models", "config": config})
        expected = validate_config_bundle(model_config=config, repo=server.repo_root).to_dict()
        assert status == 200
        assert report == {"kind": "models", **expected}
        assert report["ok"], report
    status, invalid = _config_request(base, "validate", {"kind": "models", "config": {"model": {"model_type": "layerwise"}}})
    assert status == 200 and invalid["ok"] is False
    assert any(issue["code"] == "model.structure" for issue in invalid["issues"])
    for kind, argument, config in [
        ("data", "data_config", {"datasets": [], "action_horizon": -1}),
        ("runtime", "runtime_config", {"runtime": {"compute_precision": "invalid"}}),
        ("accelerate", "accelerate_config", {"distributed_type": "NO", "mixed_precision": "bf16"}),
    ]:
        status, report = _config_request(base, "validate", {"kind": kind, "config": config})
        assert status == 200
        assert report == {"kind": kind, **validate_config_bundle(**{argument: config}, repo=server.repo_root).to_dict()}
        assert report["ok"] is False


def test_config_studio_training_checks_strict_yaml_fields(config_studio_http) -> None:
    _, base = config_studio_http
    config = {"model": {"model_type": "conditioned", "action_dmi": 32}}
    payload = {"kind": "models", "config": config}
    status, structure = _config_request(base, "validate", {**payload, "purpose": "structure"})
    assert status == 200 and structure["ok"]
    status, training = _config_request(base, "validate", {**payload, "purpose": "training"})
    assert status == 200 and not training["ok"]
    assert any(
        issue["code"] == "training.arguments"
        and "Unknown model configuration field model.action_dmi" in issue["message"]
        for issue in training["issues"]
    )


def test_config_studio_read_only_and_output_boundary(config_studio_http) -> None:
    server, base = config_studio_http
    payload = {"kind": "models", "name": "draft", "config": {"model": {}}}
    target = server.repo_root / "private.yaml"
    target.write_text("unchanged", encoding="utf-8")
    output = server.repo_root / "outputs/config_studio/models/draft.yaml"
    output.parent.mkdir(parents=True)
    output.symlink_to(target)
    assert _config_request(base, "save", payload)[0] == 400
    assert target.read_text(encoding="utf-8") == "unchanged"
    assert _config_request(base, "load?kind=models&name=draft&source=exports")[0] == 400
    output.unlink()
    request = Request(
        f"{base}/api/config/save", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Origin": "https://other.example"},
    )
    with pytest.raises(HTTPError) as cross_origin:
        urlopen(request)  # noqa: S310
    assert cross_origin.value.code == 403
    assert not output.exists()
    server.studio.editable = False
    assert _config_request(base, "catalog")[1]["editable"] is False
    assert _config_request(base, "save", payload)[0] == 403
    assert _config_request(base, "validate", payload)[0] == 403
    assert not output.exists()
    with urlopen(f"{base}/config-studio.html") as response:  # noqa: S310
        assert "validation-results" in response.read().decode()


def test_config_studio_structure_validation_and_incomplete_draft_save(config_studio_http) -> None:
    _, base = config_studio_http
    config = {"model": {"model_type": "layerwise", "generator_core": "action_flow"}}
    payload = {"kind": "models", "config": config}
    status, structure = _config_request(base, "validate", {**payload, "purpose": "structure"})
    assert status == 200 and structure["ok"], structure
    assert structure["purpose"] == "structure"
    status, training = _config_request(base, "validate", {**payload, "purpose": "training"})
    assert status == 200 and training["ok"], training

    config["model"].update(generator_attention_layout="match_understander", generator_memory={"type": "ttt"})
    status, incompatible = _config_request(base, "validate", {**payload, "purpose": "structure"})
    assert status == 200 and not incompatible["ok"]
    assert any("generator_attention_layout" in issue["message"] for issue in incompatible["issues"])
    status, saved = _config_request(base, "save", {**payload, "name": "incomplete-composition"})
    assert status == 200 and saved["config"] == config
    assert _config_request(base, "validate", {**payload, "purpose": "unknown"})[0] == 400


def test_config_studio_options_follow_composition_and_allow_draft_repairs(config_studio_http) -> None:
    server, base = config_studio_http
    config = {"model": {
        "model_type": "layerwise", "generator_core": "action_flow",
        "understander_backend": "qwen3_vl", "generator_memory": {"type": "ttt"},
        "generator_attention_layout": "full",
    }}
    paths = ["understander_backend", "generator_core", "generator_attention_layout", "generator_memory.type", "model_type"]
    payload = {"kind": "models", "config": config, "paths": paths}

    def options():
        status, result = _config_request(base, "options", payload)
        assert status == 200, result
        return result, {path: {item["value"]: item for item in values} for path, values in result["fields"].items()}

    result, choices = options()
    assert result["errors"] == []
    assert choices["understander_backend"]["qwen3_vl"]["enabled"]
    assert all(item["enabled"] for item in choices["understander_backend"].values())
    assert choices["generator_core"]["video_action_flow"]["enabled"]
    assert not choices["generator_attention_layout"]["match_understander"]["enabled"]
    assert all(item["enabled"] for item in choices["model_type"].values())

    config["model"]["rlt"] = {}
    assert options()[0]["errors"] == []
    # Two invalid axes must be repairable independently, without a disabled UI dead end.
    config["model"].update(rlt={"unknown": True}, generator_attention_layout="match_understander")
    result, choices = options()
    assert len(result["errors"]) >= 2
    assert choices["understander_backend"]["qwen3_vl"]["enabled"]
    assert choices["generator_attention_layout"]["full"]["enabled"]
    assert choices["generator_memory.type"]["none"]["enabled"]

    config["model"].pop("rlt")
    config["model"]["generator_memory"] = {"type": "none"}
    _, choices = options()
    assert choices["understander_backend"]["gemma3"]["enabled"]
    assert choices["generator_attention_layout"]["match_understander"]["enabled"]
    assert _config_request(base, "options", {**payload, "paths": ["arbitrary.field"]})[0] == 400
    assert _config_request(base, "options", {**payload, "paths": "understander_backend"})[0] == 400
    assert _config_request(base, "options", {**payload, "kind": "data"})[0] == 400
    server.studio.editable = False
    assert _config_request(base, "options", payload)[0] == 200


def test_config_studio_understander_options_include_visual_memory_without_a_generator(config_studio_http) -> None:
    _, base = config_studio_http
    for backend in ("qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"):
        payload = {
            "kind": "models", "config": {"model": {
                "model_type": "understander", "understander_backend": backend,
                "state_input_mode": "und", "visual_memory": {"type": "video_vit"},
            }},
            "paths": ["visual_memory.type", "state_input_mode"],
        }
        status, result = _config_request(base, "options", payload)
        assert status == 200 and not result["errors"], result
        visual = {item["value"]: item for item in result["fields"]["visual_memory.type"]}
        assert visual["native"]["enabled"] and visual["video_vit"]["enabled"]
        assert {item["value"] for item in result["fields"]["state_input_mode"] if item["enabled"]} == {"und"}


def test_config_studio_rejects_model_memory_aliases_in_both_validation_modes(config_studio_http) -> None:
    _, base = config_studio_http
    model = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "visual_memory": {"type": "video_vit", "pose_dim": 4}, "video_vit_pose_dim": 0,
        "cognitive_map_enabled": True,
    }
    payload = {"kind": "models", "config": {"model": model}}
    for purpose in ("structure", "training"):
        status, report = _config_request(base, "validate", {**payload, "purpose": purpose})
        assert status == 200 and not report["ok"], report
        for field in ("model.visual_memory.pose_dim", "model.cognitive_map.enabled"):
            assert any(field in issue["message"] for issue in report["issues"])

    status, options = _config_request(base, "options", {**payload, "paths": ["visual_memory.type"]})
    assert status == 200
    assert any("video_vit_pose_dim" in error for error in options["errors"])
    assert all(
        any("video_vit_pose_dim" in reason for reason in choice["reasons"])
        for choice in options["fields"]["visual_memory.type"]
    )

    model["visual_memory"]["pose_dim"] = model.pop("video_vit_pose_dim")
    model["cognitive_map"] = model.pop("cognitive_map_enabled")
    status, report = _config_request(base, "validate", payload)
    assert status == 200 and report["ok"], report


def test_config_studio_descriptions_follow_component_registries(config_studio_http, monkeypatch) -> None:
    from enactive.data.adapters import list_dataset_adapters
    from enactive.modeling.models.common.model_catalog import model_component_specs
    from enactive.modeling.models.layerwise.components import registered_generator_cores
    from enactive.modeling.components.vlm.names import implemented_understander_backend_names

    assets = ROOT / "enactive/data/trajectory/studio/static"
    _, base = config_studio_http
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        schema = json.load(response)
    model_field = next(field for field in schema["scopes"]["models"]["fields"] if field["path"] == "model_type")
    assert set(model_field["options"]) == {spec.name for spec in model_component_specs()}
    fields = [field for fragment in schema["fragments"].values() for field in fragment.get("fields", [])]
    fields += [field for recipe in schema["recipes"] for field in recipe.get("fields", [])]
    core_field = next(field for field in fields if field["path"] == "generator_core")
    assert set(core_field["options"]) == set(registered_generator_cores())
    from enactive.modeling.components.catalog import component_specs
    memory_field = next(field for field in fields if field["path"] == "generator_memory.type")
    assert set(memory_field["options"]) == {spec.name for spec in component_specs(kind="generator_memory")}
    for field in fields:
        if field["path"] == "understander_backend":
            assert set(field["options"]) == {"auto", *implemented_understander_backend_names()}
    adapter_field = next(field for field in schema["scopes"]["data"]["fields"] if field["path"] == "datasets.0.adapter")
    assert set(adapter_field["options"]) == set(list_dataset_adapters())
    raw_schema = json.loads((assets / "config-architecture.json").read_text())

    def check_sources(value):
        if isinstance(value, dict):
            if "options_source" in value:
                assert "options" not in value
            for child in value.values():
                check_sources(child)
        elif isinstance(value, list):
            for child in value:
                check_sources(child)

    check_sources(raw_schema)
    from enactive.modeling.components import catalog
    from enactive.modeling.components.spec import ComponentSpec

    registered = catalog._specs
    monkeypatch.setattr(catalog, "_specs", lambda: (
        *registered(),
        ComponentSpec(kind="generator_memory", name="registered_in_test", summary="Registry refresh probe"),
    ))
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        refreshed = json.load(response)
    memory = next(field for fragment in refreshed["fragments"].values()
                  for field in fragment.get("fields", []) if field["path"] == "generator_memory.type")
    assert "registered_in_test" in memory["options"]
    # Architecture selection belongs to descriptors, never the UI controller or renderer.
    for name in ("config-graph.js", "config-studio.js"):
        source = (assets / name).read_text()
        for selector in ("model_type", "generator_core", "conditioned_action_core", "understander_backend"):
            assert selector not in source, (name, selector)
        for retired in ("renderGeneratorArchitecture", "renderModelArchitecture", "modelDiagramKind"):
            assert retired not in source, (name, retired)


def test_config_studio_discovers_new_model_yaml_fields_without_presentation_edits(config_studio_http, monkeypatch) -> None:
    from dataclasses import field, make_dataclass

    from enactive.modeling.models.layerwise.video_action_flow import config as video_config
    from enactive.training.sft import args, cli_config

    extended = make_dataclass("ExtendedModelArguments", [
        ("new_width", int, field(default=0)),
        ("new_label", str, field(default="")),
        ("new_switch", bool, field(default=False)),
        ("new_mode", str, field(default="auto", metadata={"choices": ("auto", "explicit")})),
        ("inherited_width", int | None, field(default=None)),
    ], bases=(args.ModelArguments,))
    monkeypatch.setattr(args, "ModelArguments", extended)
    normalize_action = video_config.normalize_action_config

    def normalize_with_new_fields(**kwargs):
        result = normalize_action(**kwargs)
        result["latent_action"]["new_axes"] = [0, 2]
        return result

    monkeypatch.setattr(video_config, "normalize_action_config", normalize_with_new_fields)
    _, base = config_studio_http
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        schema = json.load(response)
    layerwise = next(recipe for recipe in schema["recipes"] if recipe["id"] == "layerwise")
    by_core = {
        profile["when"]["all"][0]["equals"]: {field["path"]: field for field in profile["fields"]}
        for profile in layerwise["field_profiles"]
        if len(profile["when"]["all"]) == 1
    }
    fields = by_core["video_action_flow"]
    assert fields["new_width"]["default"] == 0 and fields["new_width"]["type"] == "number"
    assert fields["new_label"]["default"] == "" and fields["new_label"]["type"] == "text"
    assert fields["new_switch"]["default"] is False and fields["new_switch"]["type"] == "boolean"
    assert fields["inherited_width"]["default"] is None and fields["inherited_width"]["type"] == "number"
    assert fields["latent_action.new_axes"]["default"] == [0, 2]
    assert fields["latent_action.new_axes"]["type"] == "json"
    assert "latent_action.new_axes" not in by_core["action_flow"]
    status, options = _config_request(base, "options", {
        "kind": "models", "config": {"model_type": "layerwise", "generator_core": "video_action_flow"},
        "paths": ["new_mode"],
    })
    assert status == 200, options
    assert [choice["value"] for choice in options["fields"]["new_mode"]] == ["auto", "explicit"]
    cli_config.validate_training_yaml_configs([("model", "draft", {"model": {
        "model_type": "layerwise", "generator_core": "video_action_flow", "new_width": 7,
        "new_switch": False, "latent_action": {"new_axes": [1, 3]},
    }})])


def test_config_studio_model_defaults_are_family_local_and_owned(config_studio_http) -> None:
    from enactive.core.config.source_fields import CHECKPOINT_LAUNCH_FIELDS
    from enactive.core.config.visual_memory import VISUAL_MEMORY_MODEL_ALIASES
    from enactive.modeling.components.cognitive_map.config import COGNITIVE_MAP_MODEL_ALIASES
    from enactive.modeling.models.common.model_catalog import model_component_specs
    from enactive.training.sft.cli_config import model_yaml_fields

    _, base = config_studio_http
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        schema = json.load(response)
    recipes = {recipe["id"]: recipe for recipe in schema["recipes"] if recipe["scope"] == "models"}
    assert recipes.keys() == {family.name for family in model_component_specs()}
    visible_roots = {field["path"] for field in schema["scopes"]["models"]["fields"]}
    for recipe in recipes.values():
        for profile in recipe["field_profiles"]:
            paths = [field["path"] for field in profile["fields"]]
            for field in profile["fields"]:
                visible_roots.update(path.split(".")[0] for path in (field["path"], *field.get("alternatives", [])))
            assert len(paths) == len(set(paths))
            assert not {path.split(".")[0] for path in paths} & (CHECKPOINT_LAUNCH_FIELDS | {"action_horizon"})
            assert not any(path.endswith("_pretrained_path") for path in paths)
    public_roots = {name for name, field in model_yaml_fields().items() if field.metadata.get("yaml_scopes", True)}
    assert visible_roots == public_roots - VISUAL_MEMORY_MODEL_ALIASES - COGNITIVE_MAP_MODEL_ALIASES
    fields = {field["path"]: field for field in recipes["understander"]["field_profiles"][0]["fields"]}
    assert "understander_state_prompt_dims" not in visible_roots
    assert "generator_core" not in fields
    assert "conditioned_action_core" not in fields
    generator = {field["path"]: field for field in recipes["generator"]["field_profiles"][-1]["fields"]}
    backbone = "generator_init_config.generator_cfg.config"
    assert "embodiment_tag" in generator
    assert not {"compute_dtype", "generator_init_config.compute_dtype", "generator_init_config.embodiment_tag"} & generator.keys()
    assert f"{backbone}.component_type" not in generator
    assert "default" not in generator[f"{backbone}.diffusion_model_cfg.model_type"]
    assert f"{backbone}.diffusion_model_cfg.in_dim" not in generator
    assert generator[f"{backbone}.tune_diffusion_model"]["default"] is True
    assert generator[f"{backbone}.tune_projector"]["default"] is True
    layerwise = recipes["layerwise"]["field_profiles"]
    memory_profile = next(profile for profile in layerwise if {"path": "generator_memory.type", "equals": "ttt"} in profile["when"]["all"])
    memory = {field["path"]: field for field in memory_profile["fields"]}
    assert memory["generator_memory.num_register_tokens"]["default"] > 0
    assert memory["generator_attention_layout"]["default"] == "full"


def test_config_studio_discovers_conditioned_component_fields(config_studio_http, monkeypatch) -> None:
    from inspect import Parameter, signature

    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig

    constructor = ConditionedGeneratorConfig.__init__
    original = signature(constructor)
    parameters = list(original.parameters.values())
    parameters.insert(-1, Parameter("new_component_option", Parameter.KEYWORD_ONLY, default=False))
    monkeypatch.setattr(constructor, "__signature__", original.replace(parameters=parameters), raising=False)

    _, base = config_studio_http
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        schema = json.load(response)
    recipe = next(recipe for recipe in schema["recipes"] if recipe["id"] == "conditioned")
    cross, joint, unselected = (
        {field["path"]: field for field in profile["fields"]}
        for profile in recipe["field_profiles"]
    )
    for fields in (cross, unselected):
        assert fields["dit_config.dinov2_encoder_name"]["default"] == "vits"
        assert fields["dit_config.new_component_option"]["default"] is False
        assert fields["dit_config.new_component_option"]["type"] == "boolean"
        assert "dit_config.action_core" not in fields
    assert "dit_config.dinov2_encoder_name" not in joint
    assert "dit_config.new_component_option" not in joint
    for fields in (cross, joint, unselected):
        assert "bridge_config.vlm_hidden_dim" not in fields
        assert "inject_rel_pose_generator" not in fields
        bridge = fields["bridge_config.q_former_num_heads"]
        assert bridge["default"] is None and bridge["type"] == "number"
        assert bridge["nullable"]


def test_config_studio_rejects_model_fields_with_no_owner_or_shadow_defaults() -> None:
    from enactive.core.config.schema import resolve_config_schema_options

    source = ROOT / "enactive/data/trajectory/studio/static/config-architecture.json"
    for invalid in ({"path": "action_dims"}, {"path": "action_dim", "default": 987}):
        schema = json.loads(source.read_text())
        next(recipe for recipe in schema["recipes"] if recipe["id"] == "tiny")["fields"].append(invalid)
        with pytest.raises(ValueError, match=invalid["path"]):
            resolve_config_schema_options(schema)


def test_config_studio_browser_drafts_validation_and_yaml_roundtrip(tmp_path: Path, config_studio_http) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the Config Studio browser contract")
    script = Path(__file__).resolve().parents[2] / "enactive/data/trajectory/studio/static/config-studio.js"
    _, base = config_studio_http
    for kind in ("models", "data", "runtime", "rl"):
        folder = Path("scripts/configs") / kind
        shutil.copytree(ROOT / folder, tmp_path / folder)
    registry = Path("cli/presets/models.yaml")
    registry.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / registry, registry)
    old_dir = tmp_path / "outputs/config_studio/bc_mc"
    old_dir.mkdir(parents=True)
    (old_dir / "old_runtime.yaml").write_text("runtime: {bc_mc: {action_std: 0.003, output_activation: tanh, gamma: 0.95}}\n")
    (old_dir / "old_job.yaml").write_text("rl_config: ../online.yaml\nfeatures: previous_cache\noutput_dir: fit\n")
    (old_dir / "fit_only.yaml").write_text("features: old_cache\noutput_dir: old_run\nobjective: {gamma: 0.9}\n")
    status, catalog = _config_request(base, "catalog")
    assert status == 200 and catalog["kinds"]["offline_actor_critic"] and "bc_mc" not in catalog["kinds"]
    assert all(entry["config"]["model"].get("model_type") for entry in catalog["kinds"]["models"])
    with urlopen(f"{base}/config-studio.html") as response:  # noqa: S310
        html = response.read().decode()
    assert 'data-kind="offline_actor_critic"' in html and 'data-kind="bc_mc"' not in html
    examples = [{"scope": scope, **entry} for scope, entries in catalog["kinds"].items() for entry in entries]
    fixtures = tmp_path / "configs.json"
    fixtures.write_text(json.dumps(examples))
    architecture = tmp_path / "config-architecture.json"
    with urlopen(f"{base}/config-architecture.json") as response:  # noqa: S310
        architecture.write_bytes(response.read())
    harness = r'''
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const architecture=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));

const elements = new Map(), blobs = [], storage = new Map(), windowEvents = {};
const media = {matches:true,addEventListener(type,callback){this[type]=callback}};
function element(key) {
  if (!elements.has(key)) {
    const classes = new Set(key === '#raw-panel' ? ['hidden'] : []);
    elements.set(key, {value:'', textContent:'', innerHTML:'', dataset:{}, disabled:false, click(){}, showModal(){this.open=true}, close(){this.open=false}, setAttribute(key,value){this[key]=value}, classList:{
      add(name){classes.add(name)}, remove(name){classes.delete(name)}, contains(name){return classes.has(name)},
      toggle(name, enabled){if(enabled === undefined)enabled = !classes.has(name);enabled?classes.add(name):classes.delete(name)}
    }});
  }
  return elements.get(key);
}
let finishCatalog;
const catalog = new Promise(resolve => {finishCatalog = resolve});
const preset=(kind,name)=>({kind,name,source:'presets',path:`scripts/configs/${kind}/${name}.yaml`,config:{marker:name}});
const initial=preset('models','initial'), older=preset('models','older'), latest=preset('models','latest');
const runtime=preset('runtime','runtime');
const tabs=['models','runtime','rl'].map(kind=>({dataset:{kind},classList:{toggle(){}}}));
const tab=kind=>tabs.find(button=>button.dataset.kind===kind);
const presetButtons=[older,latest].map(({name,source,path})=>({dataset:{name,source,path}}));
const startupLoads=[];
const context = vm.createContext({
  document:{querySelector:element,querySelectorAll:selector=>({'.lib-tab':tabs,'.config-item':presetButtons}[selector]||[]),createElement:()=>element('anchor'),body:element('body'),documentElement:element('html')},
  window:{confirm:()=>true,matchMedia:()=>media,addEventListener(type,callback){windowEvents[type]=callback},localStorage:{getItem:key=>storage.get(key)??null,setItem:(key,value)=>storage.set(key,value)}}, setTimeout:()=>0,
  Blob:class {constructor(parts){this.content=parts.join('')}},
  URL:{createObjectURL(blob){blobs.push(blob);return 'blob:test'},revokeObjectURL(){}},
  fetch:async url=>({ok:true,json:async()=>{
    if(url.includes('/api/config/load?')){
      startupLoads.push(url);
      return url.includes('kind=runtime')?runtime:initial;
    }
    return url==='config-architecture.json'?architecture:catalog;
  }}),
});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
async function checkNavigation(){
  const requests=new Map();
  context.fetch=url=>{
    if(!url.includes('/api/config/load?'))return Promise.resolve({ok:true,json:async()=>({fields:{}})});
    const query=new URL(url,'http://studio.test').searchParams,name=query.get('name');
    assert.equal(query.get('path'),[initial,older,latest,runtime].find(entry=>entry.name===name).path);
    return new Promise(resolve=>requests.set(name,(payload,ok=true)=>resolve({ok,json:async()=>payload})));
  };
  const [openOlder,openLatest]=presetButtons.map(button=>()=>button.onclick());
  const value=expression=>vm.runInContext(expression,context);
  function reply(entry,payload=entry,ok=true){
    const finish=requests.get(entry.name);
    assert.equal(typeof finish,'function',`No pending load for ${entry.name}`);
    requests.delete(entry.name);
    finish(payload,ok);
  }
  const openModels=tab('models').onclick();
  await Promise.resolve();
  reply(initial);
  await openModels;

  const first=openOlder(), second=openLatest();
  reply(latest);
  await second;
  reply(older);
  await first;
  assert.equal(value('state.entry.name'),latest.name);
  assert.equal(element('#config-name').value,latest.name);

  const switchRuntime=tab('runtime').onclick();
  await Promise.resolve();
  const keepModels=openOlder();
  reply(older);
  await keepModels;
  const toast=element('#toast').textContent;
  reply(runtime,{error:'stale failure'},false);
  await switchRuntime;
  assert.equal(value('state.kind'),'models');
  assert.equal(value('state.entry.name'),older.name);
  assert.equal(element('#toast').textContent,toast);

  const supersededLoad=openOlder();
  await element('#new-config').onclick();
  reply(older);
  await supersededLoad;
  assert.equal(value('state.entry'),null);
  assert.equal(element('#config-name').value,'my_models_config');
  assert.equal(value('state.dirty'),true);

  let prompts=0;
  context.window.confirm=()=>{prompts++;return true};
  const confirmedLoad=openLatest();
  assert.equal(prompts,1);
  value('selectInspectorPanel("raw")');
  element('#raw-json').value='{"model":';
  element('#raw-json').oninput();
  reply(latest);
  await confirmedLoad;
  assert.equal(element('#raw-json').value,'{"model":');
  assert.equal(value('state.entry'),null);
  assert.equal(value('state.dirty'),true);

  const pendingLoad=openLatest();
  context.window.confirm=()=>false;
  await element('#new-config').onclick();
  reply(latest);
  await pendingLoad;
  assert.equal(element('#raw-json').value,'{"model":');

  context.window.confirm=()=>true;
  const displacedLoad=openOlder();
  await tab('rl').onclick();
  reply(older);
  await displacedLoad;
  assert.equal(value('state.kind'),'rl');
  assert.equal(value('state.entry'),null);
  assert.equal(value('state.dirty'),false);
}
(async()=>{
  const supersededSwitch=tab('runtime').onclick();
  const supersededDraft=element('#new-config').onclick();
  const switching=tab('rl').onclick();
  assert.equal(vm.runInContext('state.kind',context),'models');
  finishCatalog({kinds:{models:[initial,older,latest],runtime:[runtime]},editable:true});
  await Promise.all([supersededSwitch,supersededDraft,switching]);
  assert.deepEqual(startupLoads,[]);
  assert.equal(vm.runInContext('state.kind',context),'rl');
  assert.equal(vm.runInContext('state.dirty',context),false);
  assert.equal(element('html').dataset.theme,'dark');
  media.matches=false;media.change();
  assert.equal(element('html').dataset.theme,'light');
  element('#theme').onclick();
  assert.equal(storage.get('trajectory-studio-theme'),'light');
  media.matches=true;media.change();
  assert.equal(element('html').dataset.theme,'light');
  element('#theme').onclick();
  assert.equal(element('html').dataset.theme,'dark');
  assert.equal(vm.runInContext('storedTheme()',context),'dark');
  element('#theme').onclick();
  assert.equal(vm.runInContext('state.theme',context),'system');
  windowEvents.storage({key:'trajectory-studio-theme',newValue:'light'});
  assert.equal(element('html').dataset.theme,'light');
  windowEvents.storage({key:'trajectory-studio-theme',newValue:null});
  assert.equal(element('html').dataset.theme,'dark');
  assert.equal(vm.runInContext('state.dirty',context),false);
  await checkNavigation();
  for (const config of [
    {}, {model:{}}, {model_type:'conditioned'}, {model:{model_type:'generator'}},
    {model:{model_type:'tiny'}},
    {model:{model_type:'understander',understander_backend:'paligemma',state_input_mode:'und'}},
  ]) {
    context.config = config;
    vm.runInContext('state.config=config;state.kind="models";updateForm()', context);
    assert.equal(element('#inspector-validation-status').textContent,'');
  }
  assert.match(element('#canvas').innerHTML, /data-node="action-output"/);
  assert.doesNotMatch(element('#canvas').innerHTML, /Generator · Wan|Tiny Smoke/);
  vm.runInContext(`
    state.creating=false;document.querySelector('#show-unset').checked=false;
    for(const [model,expectedPath] of [
      [{model_type:'layerwise',generator_core:'action_flow'},'operators.mot_attention.backend'],
      [{model_type:'conditioned',conditioned_action_core:'cross_attention_dit'},'dit_config.generator_cfg.q_sources'],
      [{model_type:'conditioned',conditioned_action_core:'joint_attention_dit'},null],
      [{model_type:'generator'},'generator_init_config.generator_cfg.config.diffusion_model_cfg.qk_norm'],
      [{model_type:'understander',understander_backend:'paligemma'},null],
    ]){
      state.config={model};updateForm();
      const inspector=document.querySelector('#structured-panel').innerHTML;
      const sectionOrder=Array.from(inspector.matchAll(/data-section="([^"]+)"/g),match=>match[1]);
      if(sectionOrder.slice(0,2).join('|')!=='模型架构|算子与执行')throw Error(model.model_type+': incorrect inspector section order');
      const section=inspector.split('data-section="算子与执行"')[1]?.split('<details class="inspector-section"')[0];
      if(!section||section.split('>')[0].trim())throw Error(model.model_type+': missing collapsed operator section');
      const operators=state.controls.fields.filter(field=>field.section==='算子与执行');
      if(expectedPath){
        if(!operators.some(field=>field.path===expectedPath)||!section.includes('data-path="'+expectedPath+'"'))throw Error(model.model_type+': missing operator control');
      }else if(operators.length||!section.includes('无独立覆盖项')){
        throw Error(model.model_type+': expected provider-owned operator description');
      }
      if(model.model_type!=='layerwise'&&operators.some(field=>field.path.startsWith('operators.')||field.path==='training_attention_execution'))throw Error(model.model_type+': incompatible Layerwise operator selector');
    }
  `,context);
  // Every committed config goes through the same compiler and SVG renderer.
  context.examples=JSON.parse(fs.readFileSync(process.argv[4],'utf8'));
  vm.runInContext(`for(const example of examples){
    const graph=ConfigGraph.compile(state.schema,example.scope,example.config);
    if(!graph.nodes.length)throw Error(example.name+': missing graph description');
    const svg=ConfigGraph.render(graph);
    const hasNode=id=>graph.nodes.some(node=>node.id===id);
    const inputs=id=>graph.edges.filter(edge=>edge.to===id).map(edge=>edge.from).sort().join(',');
    if(example.scope==='offline_actor_critic'){
      const {runtime,rl_config,features}=example.config;
      if(hasNode('environment')||inputs('prepare')!==((runtime||rl_config)?'checkpoint,data,recipe':''))throw Error('Only recipes with feature extraction should show offline preparation');
      if(runtime?.recipe){
        if(graph.id!==runtime.recipe||inputs('fit')!=='behavior_cloning,checkpoint,features,model,monte_carlo_return,recipe')throw Error('Only the fit needs the full Model and objectives');
        for(const [name,objective] of Object.entries(runtime.objectives)){
          const details=graph.nodes.find(node=>node.id===name).details.join(' ');
          if(!details.includes('权重 · '+objective.weight)||!details.includes(name))throw Error('Missing objective weight: '+name);
        }
        if(!svg.includes(String(runtime.objectives.monte_carlo_return.gamma))||!svg.includes('只训练 rlt_head')||!svg.includes('enactive train --model STAGE2_MODEL --runtime RUNTIME --init STAGE1 --features CACHE --output RUN'))throw Error('The fit needs a Stage 2 Model and a separate Stage 1 checkpoint');
        if(!graph.nodes.find(node=>node.id==='model').details.join(' ').includes('pi05-rlt-actor-critic')||!graph.caption.includes('RUN/model')||!graph.caption.includes('training.component_init_dir'))throw Error('The offline fit must identify its Stage 2 Model example and online weight artifact');
      }else if(runtime||rl_config){
        if(inputs('fit')!=='checkpoint,features,recipe'||!example.legacy)throw Error('Incorrect legacy fit');
        const values=runtime?[runtime.bc_mc.action_std,runtime.bc_mc.output_activation,'runtime.bc_mc']:[rl_config,features];
        if(!values.every(value=>svg.includes(String(value))))throw Error('The legacy graph must read the original fields');
      }else{
        if(!example.legacy||hasNode('prepare')||inputs('fit')!=='features'||!svg.includes(features)||!svg.includes(example.config.output_dir))throw Error('A standalone legacy fit reads its existing cache without a Runtime or Model');
      }
    }
    if(example.scope==='rl'){
      const {env,model,algorithm,rollout,training}=example.config,backend=env.backend;
      const environment=graph.nodes.find(node=>node.id==='environment');
      if(!environment.details.join(' ').includes(backend)||hasNode('prepare'))throw Error('Online rollout must use the explicitly selected backend');
      if(hasNode('observations')!==(rollout.mode==='observe'))throw Error('Observe mode must not promise execution or updates');
      if(algorithm.name==='rlt_ac'&&backend!=='maniskill'&&example.config.contract?.execution!=='native_batched'){
        if(!svg.includes(model.config)||inputs('rlt-head')!=='model'||!svg.includes('model.rlt_head.actor')||!svg.includes('model.rlt_head.critic'))throw Error('The selected complete Model must own both networks');
        const objective=graph.nodes.find(node=>node.id==='algorithm').details;
        if(!objective.includes(algorithm.name)||!objective.includes('BC 权重 · '+algorithm.bc_weight)||!objective.includes('Q 权重 · '+algorithm.q_weight))throw Error('The objective must display the declared BC and Q weights');
        const learnerInputs=['algorithm','rlt-head','samples'];
        if(training.component_init_dir&&!training.resume_dir)learnerInputs.push('component-init');
        if(training.actor_init_dir&&!training.resume_dir)learnerInputs.push('actor-init');
        if(hasNode('learner')!==(rollout.mode==='train')||inputs('learner')!==(rollout.mode==='train'?learnerInputs.sort().join(','):''))throw Error('The learner must follow the job mode and selected initialization');
        if(!env[backend]?.action_encoding||inputs('environment')!=='backend-encoding'||!svg.includes('env.'+backend+'.action_encoding')||graph.nodes.some(node=>node.id.startsWith('retired-')))throw Error('Episode presets must use the selected backend conversion');
        const compile=overrides=>ConfigGraph.compile(state.schema,'rl',{...example.config,...overrides});
        for(const [field,id,artifact,label] of [
          ['component_init_dir','component-init','../offline-fit/model','初始化 Actor 与 Critic'],
          ['actor_init_dir','actor-init','imitation/validated','初始化 Actor']
        ]){
          const selected={[field]:artifact};
          const initialized=compile({rollout:{...rollout,mode:'train'},training:selected});
          const node=initialized.nodes.find(item=>item.id===id);
          if(!node?.details.includes(artifact)||!node.details.includes('training.'+field)||!initialized.edges.some(edge=>edge.from===id&&edge.to==='learner'&&edge.label===label)||!ConfigGraph.render(initialized).includes(artifact))throw Error('Wrong initialization source for '+field);
          for(const [mode,settings] of [['observe',selected],['vla',selected],['train',{...selected,resume_dir:'snapshot'}]]){
            const view=compile({rollout:{...rollout,mode},training:settings});
            if(view.edges.some(edge=>edge.from===id))throw Error('Unexpected fresh learner initialization in '+mode);
          }
        }
        const conflict=compile({training:{component_init_dir:'offline-fit/model',actor_init_dir:'imitation'},rollout:{mode:'train'}});
        if(!ConfigGraph.render(conflict).includes('初始化来源互斥')||conflict.edges.some(edge=>['component-init','actor-init'].includes(edge.from)))throw Error('Conflicting artifacts must not initialize the learner');
        for(const [field,value,target] of [
          ['action_std',0.002,'model.rlt_head.actor.action_std'],['output_activation','tanh','model.rlt_head.actor.output_activation'],
          ['critic_input_projection',null,'model.rlt_head.critic.input_projection'],['action_encoding',env[backend].action_encoding,'env.'+backend+'.action_encoding']
        ]){
          const old=compile({algorithm:{...algorithm,[field]:value},env:{...env,[backend]:{...env[backend],action_encoding:undefined}}});
          const error=old.nodes.find(node=>node.title.includes('迁移错误')&&node.title.includes('algorithm.'+field));
          if(!error||!ConfigGraph.render(old).includes(target)||!error.details.join(' ').includes(target))throw Error('Missing migration target for '+field);
          if(old.nodes.some(node=>node.id==='backend-encoding')||old.edges.some(edge=>edge.from===error.id||edge.to==='environment')||old.nodes.find(node=>node.id==='algorithm').details.join()!==objective.join())throw Error('Retired fields must not supply structure or backend coordinates');
        }
        const complete=JSON.parse(JSON.stringify(examples.find(entry=>entry.scope==='models'&&entry.config.model.rlt_head).config));
        const head=complete.model.rlt_head;
        Object.assign(head.actor,{hidden_dims:[25,11],output_activation:'tanh',action_std:0.007});
        Object.assign(head.critic,{hidden_dims:[13,9],num_q_heads:3,input_projection:{z_dim:4,action_dim:5,proprio_dim:2}});
        const inline=compile({model:{...model,config:complete}}),details=inline.nodes.find(node=>node.id==='rlt-head').details.join(' ');
        for(const value of ['[25,11]','tanh','0.007','[13,9]','Q 头数 · 3',JSON.stringify(head.critic.input_projection)]){
          if(!details.includes(value))throw Error('Inline head must read its declared value: '+value);
        }
        if(!ConfigGraph.render(inline).includes('内联 Model')||inline.nodes.find(node=>node.id==='algorithm').details.join()!==objective.join())throw Error('Changing the head must preserve the objective');
        delete complete.model.rlt_head;
        for(const selected of [complete,undefined,{},head,{model:{rlt_head:{}}}]){
          const missing=compile({model:{...model,config:selected}});
          if(missing.nodes.some(node=>node.id==='rlt-head')||missing.edges.some(edge=>edge.from==='rlt-head'))throw Error('An absent head cannot come from the objective');
          const hint=selected?.model?'内联 Model 缺少 Actor–Critic 头':'请选择完整的 Stage 2 Model';
          if(!ConfigGraph.render(missing).includes(hint))throw Error('Incomplete selections must say which Model is needed');
        }
        for(const native of [{env:{backend:'maniskill'}},{contract:{execution:'native_batched'}}]){
          const batched=compile({...native,training:{component_init_dir:'offline-fit/model'}});
          if(batched.nodes.some(node=>['rlt-head','backend-encoding','learner','component-init'].includes(node.id))||!ConfigGraph.render(batched).includes('原生'))throw Error('Native-batched RLT must keep its own protocol');
        }
      }else if(hasNode('rlt-head')||hasNode('backend-encoding')){
        throw Error('Other online algorithms must not acquire an episode RLT component');
      }
    }
    if(example.scope==='data'&&hasNode('joint-metadata')!==Boolean(example.config.joint_action_coordinates))throw Error('Only declared physical coordinates belong in the Data view');
    if(['rl','offline_actor_critic'].includes(example.scope)){
      state.kind=example.scope;state.config=example.config;updateForm();
      const canonical=example.scope==='offline_actor_critic'&&Boolean(example.config.runtime?.recipe);
      const episode=graph.id==='rlt-episode';
      if(document.querySelector('.ins-tab[data-panel="structured"]').hidden===(canonical||episode))throw Error('Canonical offline and episode jobs must expose their respective controls');
      if(episode){
        const inspector=document.querySelector('#structured-panel').innerHTML;
        for(const path of ['model.config','model.model_path','training.component_init_dir','training.actor_init_dir']){
          if(!inspector.includes('data-path="'+path+'"'))throw Error('Missing episode control: '+path);
        }
      }
      const panel=document.querySelector('#parameter-panel').innerHTML;
      for(const [key,value] of Object.entries(example.config)){
        const attribute=value!==null&&typeof value==='object'?'data-container':'data-parameter';
        if(!panel.includes(attribute+'="'+key+'"'))throw Error('Missing RL parameter '+key);
      }
      if(example.scope==='offline_actor_critic'&&example.config.runtime){
        const legacy=example.legacy;
        if(panel.includes('data-container="runtime.bc_mc" open')!==Boolean(legacy))throw Error('Only old Runtimes should expose runtime.bc_mc');
        const parents=legacy?['runtime']:['runtime','runtime.objectives','runtime.objectives.behavior_cloning','runtime.objectives.monte_carlo_return','training'];
        for(const path of parents){if(!panel.includes('data-container="'+path+'" open'))throw Error('Not expanded: '+path)}
        if(!legacy){
          const paths=['recipe','device','chunk_size','feature_compute_precision','feature_parameter_precision','objectives.behavior_cloning.weight','objectives.behavior_cloning.reference_dropout_prob','objectives.behavior_cloning.weight_schedule','objectives.monte_carlo_return.weight','objectives.monte_carlo_return.gamma'];
          for(const path of paths){if(!panel.includes('="runtime.'+path+'"'))throw Error('Missing recipe parameter: '+path)}
          if(graph.fields.some(field=>['actor','critic','bc_mc','action_std','output_activation','input_projection'].some(key=>field.path.split('.').includes(key))))throw Error('The Runtime editor must not offer component structure or legacy controls');
        }else if(panel.includes('data-container="runtime.objectives"'))throw Error('Legacy editor must not introduce canonical sections');
      }
    }
    const model=example.config.model||example.config;
    if(example.scope==='models'&&model.rlt_head){
      state.kind='models';state.config=example.config;updateForm();
      if(graph.id!=='layerwise'||!hasNode('rlt-representation')||inputs('rlt-actor')!=='rlt-representation'||inputs('rlt-critic')!=='rlt-representation')throw Error('The RLT head belongs in the full action-flow Model graph');
      if(document.querySelector('#validate-training').classList.contains('hidden')||!graph.fields.some(field=>field.path==='model_type')||!graph.fields.some(field=>field.path==='rlt_head'))throw Error('A head declaration must preserve the policy Model editor and validation');
      const tree=document.querySelector('#parameter-panel').innerHTML;
      for(const path of ['rlt_head','rlt_head.actor','rlt_head.critic']){
        if(!tree.includes('data-container="'+path+'" open'))throw Error('Missing expanded head declaration: '+path);
      }
      const head=model.rlt_head;
      if(head.critic.input_projection===null){
        if(!tree.includes('data-parameter="rlt_head.critic.input_projection" data-type="null"'))throw Error('The unprojected Critic must retain explicit null');
      }else if(!tree.includes('data-container="rlt_head.critic.input_projection" open'))throw Error('Missing expanded Critic projection');
      if(!svg.includes('data-group="rlt-head"')||!svg.includes(head.actor.output_activation)||!svg.includes('Q 头数 · '+head.critic.num_q_heads))throw Error('The head graph must render the nested declaration');
      const withoutHead={...model};delete withoutHead.rlt_head;
      const stage1=ConfigGraph.compile(state.schema,'models',{model:withoutHead});
      if(stage1.groups.some(group=>group.id==='rlt-head')||!stage1.nodes.some(node=>node.id==='rlt-representation'))throw Error('An RLT representation alone must not imply an Actor–Critic head');
      pullForm({dataset:{path:'rlt_head'},value:JSON.stringify({...head,actor:{...head.actor,hidden_dims:[128,64]}}),type:'textarea'});
      const edited=JSON.parse(document.querySelector('#raw-json').value).model;
      if(!ConfigGraph.render(state.view).includes('[128,64]')||edited.rlt_head.actor.hidden_dims[1]!==64||edited.model_type!=='layerwise'||!edited.rlt)throw Error('Editing the head must preserve the full Model');
    }
    if(example.scope==='models'&&hasNode('rlt-representation')!==Boolean(model.generator_core==='action_flow'&&model.rlt))throw Error('The RLT representation branch must follow the Model, not the dataset or Runtime');
    const expected={layerwise:['understander-stack','generator-stack'],conditioned:['understander-stack','generator-stack'],understander:['understander-stack'],generator:['generator-stack']}[model.model_type];
    if(example.scope==='models'&&expected){
      const frames=graph.groups.map(group=>group.id).filter(id=>['understander-stack','generator-stack'].includes(id));
      if(expected.length!==frames.length||expected.some(id=>!frames.includes(id)))throw Error(example.name+': incorrect stream frames');
      for(const id of expected){
        if(!svg.includes('data-group="'+id+'"'))throw Error(example.name+': stream frame was not rendered');
      }
    }
  }`,context);
  vm.runInContext(`{
    const modelEntries=examples.filter(entry=>entry.scope==='models');
    const stage1=modelEntries.find(entry=>entry.aliases?.includes('pi05-rlt'));
    const stage2=modelEntries.find(entry=>entry.aliases?.includes('pi05-rlt-actor-critic'));
    const custom={...stage2,name:'custom',path:'outputs/config_studio/models/custom.yaml',aliases:[],source:'exports'};
    const episode=examples.find(entry=>entry.scope==='rl'&&entry.config.env.backend==='arx');
    state.catalog.models=[...modelEntries,custom];
    state.kind='rl'; state.config=normalize(episode.config); updateForm();
    const list=document.querySelector('#structured-panel').innerHTML.split('<datalist id="choices-model.config">')[1].split('</datalist>')[0];
    const options=Array.from(list.matchAll(/value="([^"]+)"/g),item=>item[1]);
    if(!options.includes(custom.path)||!options.includes(stage2.path)||!options.includes('pi05-rlt-actor-critic')||!options.includes('pi05-rlt-actor-critic-eager')||options.includes(stage1.path)||options.includes('pi05-rlt'))throw Error('Stage 2 suggestions must follow the declared head across aliases and saved Models');
    pullForm({dataset:{path:'model.config'},value:custom.path,type:'text'});
    pullForm({dataset:{path:'training.component_init_dir'},value:'../offline-fit/model',type:'text'});
    const source=JSON.parse(document.querySelector('#raw-json').value);
    if(source.model.config!==custom.path||source.training.component_init_dir!=='../offline-fit/model'||'actor_init_dir' in source.training)throw Error('Editing the episode must retain its selected Model and artifact kind');
    source.runtime='../runtime/precision.yaml';
    document.querySelector('#raw-json').value=JSON.stringify(source);
    applyRaw();previewYAML();
    const preview=document.querySelector('#yaml-preview').value;
    if(!preview.includes(custom.path)||!preview.includes(source.runtime)||!preview.includes('../offline-fit/model'))throw Error('YAML preview must preserve real job references');
  }`,context);
  // Start with no preset or checkpoint: selector controls must not require an existing graph.
  vm.runInContext(`
    const change=(path,value,type='select-one')=>pullForm({dataset:{path},value:String(value),type});
    resetConfig('offline_actor_critic',true);
    const runtimeDraft=state.config.runtime;
    change('runtime.objectives.behavior_cloning.weight',30.6,'number');change('runtime.objectives.monte_carlo_return.weight',1,'number');
    if(state.view.id!==runtimeDraft.recipe||runtimeDraft.objectives.behavior_cloning.weight!==30.6||runtimeDraft.objectives.monte_carlo_return.weight!==1||['actor','critic','bc_mc'].some(key=>key in runtimeDraft))throw Error('New offline drafts must only write the canonical objective paths');
    resetConfig('models',true);
    change('model_type','tiny');
    const tinyWidth=state.controls.fields.find(field=>field.path==='action_dim');
    if(tinyWidth?.default!==4||!document.querySelector('#structured-panel').innerHTML.includes('data-path="action_dim"'))throw Error('Unannotated model fields must reach the rendered inspector');
    if('action_dim' in state.config.model)throw Error('A displayed default was written into a blank draft');
    change('action_dim',6,'number');
    if(state.config.model.action_dim!==6)throw Error('A generated numeric field must write a number');
    resetConfig('models',true);change('model_type','generator');
    const patchPath='generator_init_config.generator_cfg.config.diffusion_model_cfg.patch_size';
    const framePath='generator_init_config.generator_cfg.config.diffusion_model_cfg.frame_seqlen';
    const heightPath='generator_init_config.generator_cfg.config.target_video_height';
    if(!state.controls.fields.some(field=>field.path===framePath))throw Error('Native-size Generator needs a frame token count');
    change(heightPath,160,'number');
    if(state.controls.fields.some(field=>field.path===framePath))throw Error('Sized Generator must derive its frame token count');
    change(heightPath,'','number');
    change(patchPath,'[1, 4, 4]','textarea');
    if(JSON.stringify(readPath(activeConfig(),patchPath))!=='[1,4,4]')throw Error('A generated list must remain a YAML sequence');
    resetConfig('models',true);
    change('model_type','layerwise');
    const cores=state.controls.fields.find(field=>field.path==='generator_core');
    if(!cores?.options.includes('action_flow')||!cores.options.includes('video_action_flow'))throw Error('A blank layerwise config must expose both generator cores');
    for(const core of cores.options){
      change('generator_core',core);
      if(!state.view.nodes.length)throw Error('Core selection must unlock the graph without checkpoint');
      if(!state.controls.fields.some(field=>field.path==='understander_backend'))throw Error('VLM choices must be configurable');
    }
    for(const family of ['conditioned','understander','generator']){
      resetConfig('models',true);change('model_type',family);
      if(!state.view.nodes.length||state.config.model.model_name_or_path)throw Error('Blank architecture cannot require a checkpoint');
      if(family!=='generator'){
        const field=state.controls.fields.find(field=>field.path==='understander_backend');
        if(!field||field.options.length<2)throw Error('Supported VLM alternatives must be exposed');
        for(const backend of field.options.filter(option=>option!=='auto')){change('understander_backend',backend);if(!state.view.nodes.length)throw Error('Backend edit lost the graph')}
      }
      if(state.controls.fields.some(field=>['model_name_or_path','vlm_path'].includes(field.path)))throw Error('Model editor exposes a checkpoint source');
    }
    resetConfig('models',true);change('model_type','layerwise');change('generator_core','video_action_flow');
    for(const path of ['generator_hidden_size','generator_intermediate_size','latent_action.enabled','action_factorization.enabled','generator_memory.type']){
      if(!state.controls.fields.some(field=>field.path===path))throw Error('Missing independent video field: '+path);
    }
    change('generator_hidden_size',768,'number');change('generator_intermediate_size',2048,'number');
    if(!ConfigGraph.render(state.view).includes('hidden 768'))throw Error('Diagram must reflect configured generator width');
    change('understander_vit_enabled',false);
    if(state.config.model.understander_vit_enabled!==false)throw Error('Boolean settings must stay boolean');
    change('action_dim',12,'number');
    if(state.config.model.action_dim!==12)throw Error('Dimensions must stay numeric');
    change('action_dim','','number');
    if('action_dim' in state.config.model)throw Error('Clearing an optional number must not serialize an empty string');
    resetConfig('models',true);change('model_type','conditioned');change('conditioned_action_core','joint_attention_dit');
    change('dit_config.generator_cfg.joint_hidden_dim',512,'number');
    change('bridge_config.q_former_num_layers',3,'number');change('num_latent_tokens',8,'number');
    if(state.config.model.dit_config.generator_cfg.joint_hidden_dim!==512||state.config.model.num_latent_tokens!==8)throw Error('Structure dimensions must be typed nested YAML fields');
    resetConfig('runtime',true);
    for(const path of ['runtime.reduction_precision','runtime.export_precision']){
      if(!state.controls.fields.some(field=>field.path===path))throw Error('Missing independent precision field: '+path);
    }
    if(!ConfigGraph.render(state.view).includes('export ·'))throw Error('Default runtime graph must show all precision axes');
    change('runtime.compute_precision','bf16');change('runtime.optimizer_precision','fp32');
    change('runtime.reduction_precision','bf16');change('runtime.export_precision','fp16');
    if(state.config.runtime.compute_precision!=='bf16'||state.config.runtime.optimizer_precision!=='fp32')throw Error('Reduction/export edits must not alter compute or optimizer precision');
    const precisionGraph=ConfigGraph.render(state.view);
    if(!precisionGraph.includes('reduce · bf16')||!precisionGraph.includes('export · fp16'))throw Error('Runtime graph must show configured reduction/export precision');
    change('runtime.reduction_precision','');change('runtime.export_precision','');
    if('reduction_precision' in state.config.runtime||'export_precision' in state.config.runtime)throw Error('Clearing optional precision must restore defaults without empty strings');
    resetConfig('models',true);
  `,context);
  // Options are server-owned; the renderer only applies generic disabled states and reasons.
  vm.runInContext(`
    state.config={model:{model_type:'layerwise',generator_core:'action_flow',generator_memory:{type:'ttt'}}};updateForm();
    state.choicesKey=choiceKey();
    state.choices={fields:{generator_attention_layout:[
      {value:'full',enabled:true,reasons:[]},
      {value:'match_understander',enabled:false,reasons:['Memory requires full attention']}
    ]},errors:[]};renderInspector();
  `,context);
  assert.match(element('#structured-panel').innerHTML, /value="match_understander"[^>]*disabled/);
  assert.match(element('#structured-panel').innerHTML, /Memory requires full attention/);
  assert.equal(element('#validate-training').classList.contains('hidden'),false);
  assert.match(element('#validation-scope').textContent,/无需 checkpoint/);
  vm.runInContext(`change('model_type','conditioned')`,context);
  assert.equal(vm.runInContext('state.config.model.generator_memory.type',context),'ttt');
  assert.equal(vm.runInContext('hiddenConfiguredFields().find(field=>field.path==="generator_memory.type").clearPath',context),'generator_memory');
  assert.match(element('#structured-panel').innerHTML,/data-clear-hidden="generator_memory"/);
  assert.match(element('#structured-panel').innerHTML,/仍保存在草稿中/);
  vm.runInContext(`removePath(activeConfig(),hiddenConfiguredFields().find(field=>field.path==='generator_memory.type').clearPath);setDirty();updateForm()`,context);
  assert.equal(vm.runInContext('Object.hasOwn(state.config.model,"generator_memory")',context),false);
  context.config={model:{model_type:'generator',generator_init_config:{generator_cfg:{config:{diffusion_model_cfg:{num_layers:30,dim:3072}}}}}};
  vm.runInContext('state.config=config;updateForm()', context);
  const generatorGraph=element('#canvas').innerHTML;
  assert.match(generatorGraph,/× 30/);
  assert.match(generatorGraph,/视频潜变量/);
  assert.doesNotMatch(generatorGraph,/Identity|理解器|Auto|bridge-box/);
  const nodes=new Set([...generatorGraph.matchAll(/data-node="([^"]+)"/g)].map(match=>match[1]));
  const edges=[...generatorGraph.matchAll(/data-from="([^"]+)" data-to="([^"]+)"/g)].map(match=>[match[1],match[2]]);
  for(const [from,to] of edges){assert(nodes.has(from),from);assert(nodes.has(to),to)}
  for(const [from,to] of [['instruction','text-encoder'],['images','image-encoder'],['images','vae'],['state','state-encoder'],['text-encoder','dit'],['image-encoder','dit'],['vae','dit'],['state-encoder','dit'],['noise','dit'],['dit','action-head'],['dit','video-head'],['video-head','video-output'],['action-head','action-output']]){
    assert(edges.some(edge=>edge[0]===from&&edge[1]===to),`${from} → ${to}`);
  }
  assert.equal([...generatorGraph.matchAll(/marker-end=/g)].length,edges.length);
  // Check architectural meaning, including paths that share no dedicated renderer.
  vm.runInContext(`
    const hasEdge=(graph,from,to)=>graph.edges.some(edge=>edge.from===from&&edge.to===to);
    for(const core of ['cross_attention_dit','joint_attention_dit']){
      for(const source of ['understander_hidden_states','latent_tokens']){
        for(const projector of ['identity','mlp','qformer']){
          const config={model:{model_type:'conditioned',understander_backend:'qwen3_vl',conditioned_action_core:core,conditioned_condition_source:source,conditioned_condition_projector:projector}};
          const graph=ConfigGraph.compile(state.schema,'models',config);
          const understanding=graph.groups.find(group=>group.id==='understander-stack');
          const generation=graph.groups.find(group=>group.id==='generator-stack');
          if(!understanding?.members.includes('understander')||!generation?.members.includes('conditioned-core'))throw Error('Both model streams need ownership frames');
          if(understanding.members.includes('conditioned-core')||generation.members.includes('understander')||generation.members.includes('projector'))throw Error('A stream frame contains another owner');
          if(graph.nodes.filter(node=>node.title.includes('qwen3_vl')).length!==1)throw Error('VLM must be one complete model');
          if(graph.nodes.some(node=>node.id==='decoder'||node.id==='condition-source'))throw Error('Model or selection duplicated as a network');
          if(graph.nodes.some(node=>node.id==='projector')!==(projector!=='identity'))throw Error('Identity is not a projection network');
          if(hasEdge(graph,'images','generator-vision')!==(core==='cross_attention_dit'))throw Error('Wrong independent vision route');
          if(hasEdge(graph,'latent-tokens','understander')!==(source==='latent_tokens'))throw Error('Learned tokens must enter the VLM');
          if(!hasEdge(graph,'noise','action-encoder')||!hasEdge(graph,'velocity-head','action-output'))throw Error('Action projection and velocity head must be shown');
          if(graph.nodes.some(node=>node.id==='scheduler')||graph.edges.some(edge=>edge.kind==='feedback'))throw Error('Architecture figures must show model structure instead of a sampling workflow');
          if(graph.presentation!=='paper'||!graph.nodes.some(node=>node.kind==='stack'))throw Error('Model architecture needs explicit repeated-layer primitives');
          ConfigGraph.render(graph);
        }
      }
    }
    for(const stateMode of ['gen','both','und']){
      const video=ConfigGraph.compile(state.schema,'models',{model:{model_type:'layerwise',generator_core:'video_action_flow',state_input_mode:stateMode}});
      const projection=video.nodes.find(node=>node.id==='state-projection');
      if(Boolean(projection)!==(stateMode!=='und'))throw Error('Video generator state projection does not match state route');
      for(const [from,to] of [['state','state-projection'],['state-projection','g-first']]){
        if(hasEdge(video,from,to)!==(stateMode!=='und'))throw Error('Video generator state edge does not match state route');
      }
      if(hasEdge(video,'state','understander')!==(stateMode!=='gen'))throw Error('Video understander state edge does not match state route');
      if(projection){
        const vae=video.nodes.find(node=>node.id==='video-vae');
        if(projection.x<vae.x+vae.width&&projection.x+projection.width>vae.x&&projection.y<vae.y+vae.height&&projection.y+projection.height>vae.y)throw Error('State projection overlaps video encoder');
      }
      ConfigGraph.render(video);
    }
    const nano=ConfigGraph.compile(state.schema,'models',{model:{model_type:'layerwise',generator_core:'video_action_flow',understander_vit_enabled:false,state_input_mode:'und'}});
    if(hasEdge(nano,'images','understander')||nano.nodes.some(node=>['video-output','state-projection'].includes(node.id)))throw Error('Nano policy must not invent visual VLM/state/video-output paths');
    if(!hasEdge(nano,'images','video-vae'))throw Error('Nano observations enter the video encoder');
    const direct=ConfigGraph.compile(state.schema,'models',{model:{model_type:'understander',understander_backend:'paligemma'}});
    if(!hasEdge(direct,'understander','lm-head')||!hasEdge(direct,'lm-head','action-codes')||!direct.groups.find(group=>group.id==='understander-stack').members.includes('lm-head'))throw Error('The VLM backbone and vocabulary head must belong to one Understander');
    const unknown=ConfigGraph.compile(state.schema,'models',{model:{gr00t_checkpoint:'groot',depth_anything_checkpoint:'depth'}});
    if(unknown.nodes.length||unknown.fields.some(field=>field.path==='component_type'))throw Error('Standalone assets are not model architectures');
    const headOnly=ConfigGraph.compile(state.schema,'models',{model:{component_type:'rlt_actor_critic',component_version:1}});
    if(headOnly.id||headOnly.nodes.length||!headOnly.fields.some(field=>field.path==='model_type'))throw Error('A standalone component must not be presented as a Model');
  `,context);
  // A new architecture supplies only data, with no renderer/controller edits.
  vm.runInContext(`state.schema.recipes.push({
    id:'future-test',scope:'models',when:{path:'model_type',equals:'future_test'},
    title:'Future architecture',fragments:[],
    nodes:[{id:'input',title:'{{custom.label}}',column:0,row:0},{id:'output',title:'Result',column:1,row:0}],
    edges:[{from:'input',to:'output'}],groups:[{id:'owner',label:'Custom owner',members:['input']}],
    fields:[{label:'Custom setting',path:'custom.label'}]
  });state.config={model:{model_type:'future_test',custom:{label:'<script>alert(1)</script>'}}};updateForm()`,context);
  assert.match(element('#canvas').innerHTML,/data-node="input"/);
  assert.match(element('#canvas').innerHTML,/&lt;script&gt;/);
  assert.doesNotMatch(element('#canvas').innerHTML,/<script>/);
  assert.match(element('#structured-panel').innerHTML,/data-path="custom.label"/);
  vm.runInContext(`pullForm({dataset:{path:'custom.label'},type:'text',value:'Edited'});`,context);
  assert.equal(vm.runInContext('state.config.model.custom.label',context),'Edited');
  assert.match(element('#canvas').innerHTML,/Edited/);
  vm.runInContext(`state.schema.recipes.at(-1).edges[0].to='missing'`,context);
  assert.throws(()=>vm.runInContext('ConfigGraph.compile(state.schema,state.kind,state.config)',context),/连线端点不存在/);
  vm.runInContext(`state.config={model:{model_type:'unknown'}};updateForm()`,context);
  assert.match(element('#canvas').innerHTML,/尚无匹配的架构描述/);
  assert.doesNotMatch(element('#canvas').innerHTML,/<svg/);
  vm.runInContext(`state.kind='data';state.config={};updateForm();pullForm({dataset:{path:'datasets.0.path'},type:'text',value:'new/source'})`,context);
  assert.equal(vm.runInContext('Array.isArray(state.config.datasets)',context),true);
  assert.equal(vm.runInContext('state.config.datasets[0].path',context),'new/source');
  await element('#new-config').onclick();
  assert.equal(vm.runInContext('state.dirty',context),true);
  context.fetch=async()=>({ok:false,status:403,json:async()=>({error:'read-only'})});
  await vm.runInContext('save()',context);
  assert.equal(vm.runInContext('state.dirty',context),true);
  assert.match(element('#toast').textContent,/保存失败/);
  assert.equal(blobs.length,0);
  const draft={datasets:[{adapter:'joint_position',path:'x: "y"',values:[1,false,null,'true','a\nb']}],action_horizon:16};
  context.draft=draft;
  vm.runInContext('state.kind="data";state.config=draft;updateForm();setDirty()',context);
  vm.runInContext('download("arrays")',context);
  assert.equal(vm.runInContext('state.dirty',context),true);
  assert.match(blobs[0].content,/^datasets:\n/);
  vm.runInContext('previewYAML()',context);
  assert.equal(element('#yaml-dialog').open,true);
  assert.equal(element('#yaml-preview').value,blobs[0].content);
  let sent;
  context.fetch=async(url, options)=>{
    sent=JSON.parse(options.body);
    return {ok:true,json:async()=>({ok:true,kind:sent.kind,name:'arrays',source:'exports',path:'outputs/config_studio/data/arrays.yaml',config:sent.config})};
  };
  element('#raw-panel').classList.remove('hidden');
  element('#raw-json').value=JSON.stringify({...draft,action_horizon:24});
  await vm.runInContext('save()',context);
  assert.equal(sent.config.action_horizon,24);
  assert.equal(vm.runInContext('state.dirty',context),false);
  assert.equal(vm.runInContext('state.catalog.data[0].source',context),'exports');
  const report={ok:true,error_count:0,warning_count:1,issues:[{severity:'warning',location:'model',message:'component artifact'}]};
  context.fetch=async(url,options)=>{sent=JSON.parse(options.body);return {ok:true,json:async()=>report}};
  await vm.runInContext('validate()',context);
  assert.equal(sent.purpose,'structure');
  assert.match(element('#inspector-validation-status').textContent,/当前配置检查通过/);
  assert.match(element('#validation-results').textContent,/component artifact/);
  vm.runInContext('state.kind="models";state.config={model:{model_type:"conditioned"}};$("#raw-panel").classList.add("hidden");updateForm()',context);
  await vm.runInContext('validate("training")',context);
  assert.equal(sent.purpose,'training');
  assert.match(element('#inspector-validation-status').textContent,/训练入口静态/);
  vm.runInContext('setDirty();renderGraph()',context);
  assert.equal(element('#inspector-validation-status').textContent,'');
  element('#raw-json').value='[]';
  assert.throws(()=>vm.runInContext('applyRaw()',context),/JSON 对象/);
  const preset={kind:'models',source:'presets',name:'architecture',path:'scripts/configs/models/architecture.yaml',aliases:['demo-primary','demo-secondary'],config:{model:{model_type:'tiny'}}};
  const plain={...preset,name:'plain',path:'scripts/configs/models/plain.yaml',aliases:[]};
  context.modelEntries=[preset,plain];
  context.fetch=async url=>({ok:true,json:async()=>url.includes('load?')?preset:{fields:{}}});
  vm.runInContext('state.catalog.models=modelEntries',context);
  await vm.runInContext('loadConfig("models","architecture")',context);
  assert.equal(element('#inspector-aliases').hidden,false);
  assert.match(element('#inspector-aliases').textContent,/demo-primary.*demo-secondary/);
  assert.match(element('#inspector-title').textContent,/architecture\.yaml/);
  assert.equal(element('#config-name').value,'architecture');
  assert.match(element('#structure-template').innerHTML,/value="scripts\/configs\/models\/architecture.yaml">demo-primary.*demo-secondary — architecture\.yaml</);
  element('#filter').value='DEMO_SECONDARY';
  element('#filter').oninput();
  assert.match(element('#config-list').innerHTML,/data-name="architecture"[^>]*>.*demo-primary.*demo-secondary.*architecture\.yaml/);
  assert.doesNotMatch(element('#config-list').innerHTML,/plain/);
  element('#filter').value='plain.yaml';
  element('#filter').oninput();
  assert.match(element('#config-list').innerHTML,/plain\.yaml/);
  assert.doesNotMatch(element('#config-list').innerHTML,/CLI 别名/);
  element('#structure-template').value=preset.path;
  element('#use-template').onclick();
  assert.equal(element('#inspector-aliases').hidden,true);
  assert.deepEqual(JSON.parse(element('#raw-json').value),preset.config);
  process.stdout.write(JSON.stringify({yaml:blobs[0].content,expected:draft}));
})().catch(error=>{console.error(error);process.exitCode=1});
'''
    result = subprocess.run(
        [node, "-e", harness, str(script), str(script.with_name("config-graph.js")),
         str(architecture), str(fixtures)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    exported = json.loads(result.stdout)
    assert yaml.safe_load(exported["yaml"]) == exported["expected"]
