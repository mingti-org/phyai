from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.common.joint_action import JointPositionActionContract
from enactive.data.adapters import validate_dataset_source
from enactive.data.trajectory.joint_position import (
    LeRobotV3JointPositionDataset,
    build_joint_position_trajectory_data,
)
from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
from enactive.data.common.metadata import build_vla_metadata
from enactive.data.vla import build_vla_data
from enactive.modeling.models.layerwise.action_flow.runtime import (
    Pi05TrainingFeatureAdapter,
    decode_pi05_policy_actions,
)


def _write_video(
    path: Path, values: list[int | np.ndarray], *, fps: int = 10, shape: tuple[int, int] = (8, 8),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=fps)
        stream.width = shape[1]
        stream.height = shape[0]
        stream.pix_fmt = "yuv420p"
        for value in values:
            array = value if isinstance(value, np.ndarray) else np.full((*shape, 3), value, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def _write_v3_fixture(
    root: Path, *, image_shape: tuple[int, int] = (8, 8),
    episode_timestamps: tuple[tuple[float, ...], tuple[float, ...]] = ((0.0, 0.1, 0.2), (0.0, 0.1)),
) -> None:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    names = [f"joint{index}" for index in range(14)]
    features = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": [names]},
        "action": {"dtype": "float32", "shape": [14], "names": [names]},
    }
    for key in ("front", "left", "right"):
        features[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": [3, *image_shape],
        }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test_bimanual",
        "total_episodes": 2,
        "total_frames": sum(map(len, episode_timestamps)),
        "total_tasks": 2,
        "chunks_size": 1000,
        "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"task_index": 0, "task": "task zero"},
                {"task_index": 1, "task": "task one"},
            ]
        ),
        root / "meta/tasks.parquet",
    )

    rows = []
    episode_rows = []
    video_frames = 0
    for episode_index, timestamps in enumerate(episode_timestamps):
        start, length = len(rows), len(timestamps)
        for frame_index, timestamp in enumerate(timestamps):
            global_index = start + frame_index
            rows.append(
                {
                    "observation.state": [float(global_index + dim) for dim in range(14)],
                    "action": [float(global_index * 10 + dim) for dim in range(14)],
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "episode_index": episode_index,
                    "index": global_index,
                    "task_index": episode_index,
                }
            )
        episode_video_frames = round(timestamps[-1] * 10) + 1
        row = {
            "episode_index": episode_index,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": start,
            "dataset_to_index": start + length,
            "tasks": ["task zero" if episode_index == 0 else "task one"],
            "length": length,
        }
        for key in ("front", "left", "right"):
            prefix = f"videos/observation.images.{key}"
            row[f"{prefix}/chunk_index"] = 0
            row[f"{prefix}/file_index"] = 0
            row[f"{prefix}/from_timestamp"] = video_frames / 10.0
            row[f"{prefix}/to_timestamp"] = (video_frames + episode_video_frames) / 10.0
        episode_rows.append(row)
        video_frames += episode_video_frames
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pylist(episode_rows),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    for key, offset in (("front", 10), ("left", 40), ("right", 70)):
        _write_video(
            root / f"videos/observation.images.{key}/chunk-000/file-000.mp4",
            [offset + index for index in range(video_frames)],
            shape=image_shape,
        )


def _config(root: Path) -> dict:
    return {
        "action_horizon": 10,
        "trajectory_representation": "chunk_anchor",
        "shuffle": True,
        "seed": 42,
        "distributed_sampler_seed": 0,
        "datasets": [
            {
                "adapter": "joint_position",
                "path": str(root),
                "image_views": {
                    "base": "observation.images.front",
                    "left_wrist": "observation.images.left",
                    "right_wrist": "observation.images.right",
                },
                "require_all_episodes": True,
                "video_decode_threads": 1,
            }
        ],
    }


@pytest.mark.parametrize("swap_sources", [False, True])
def test_joint_camera_source_mapping_preserves_decoded_pixels_and_history(tmp_path, swap_sources) -> None:
    root = tmp_path / "cameras"
    _write_v3_fixture(root)
    rows, cols, channels = np.indices((8, 8, 3))
    decoded = {}
    for index, source in enumerate(("front", "left", "right")):
        image = (rows * 13 + cols * 7 + channels * 29 + index * 61).astype(np.uint8)
        path = root / f"videos/observation.images.{source}/chunk-000/file-000.mp4"
        _write_video(path, [image + offset for offset in range(5)])
        # Compare with the actual video codec's output, not the pre-encoding
        # array: codec loss is unrelated to camera identity or orientation.
        with av.open(str(path)) as container:
            decoded[f"observation.images.{source}"] = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    image_views = _config(root)["datasets"][0]["image_views"]
    if swap_sources:
        image_views["left_wrist"], image_views["right_wrist"] = image_views["right_wrist"], image_views["left_wrist"]
    dataset = LeRobotV3JointPositionDataset(
        root, image_views=dict(reversed(list(image_views.items()))), action_horizon=2, valid_action_dim=14,
        visual_memory={"type": "video_vit", "history": {"num_frames": 2, "interval_seconds": 0.1, "views": "all"}},
    )
    try:
        sample = dataset[1]
        for view, source in image_views.items():
            np.testing.assert_array_equal(sample["rgb_views"][view], decoded[source][1])
            np.testing.assert_array_equal(sample["visual_memory_frames"][view], decoded[source][:2])
    finally:
        dataset.clear_runtime_caches()


def test_joint_history_uses_episode_timestamps_and_aligned_physical_rows(tmp_path, monkeypatch) -> None:
    root = tmp_path / "history"
    _write_v3_fixture(root)
    data_path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(data_path).to_pylist()
    rows[1]["timestamp"] = 0.04
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    options = {"image_views": _config(root)["datasets"][0]["image_views"], "action_horizon": 4, "valid_action_dim": 14}
    baseline = LeRobotV3JointPositionDataset(root, **options)
    dataset = LeRobotV3JointPositionDataset(
        root, **options,
        visual_memory={
            "type": "video_vit",
            "history": {"num_frames": 4, "interval_seconds": 0.1, "views": "all"},
        },
    )
    decoded = []
    original_decode = dataset._decode_video_frame

    def decode(source, timestamp):
        decoded.append((source.path, timestamp))
        return original_decode(source, timestamp)

    monkeypatch.setattr(dataset, "_decode_video_frame", decode)
    sample = dataset[2]
    current = baseline[2]
    assert "visual_memory_frames" not in current
    assert len(dataset) == len(baseline) == 5
    assert dataset.norm_stats == baseline.norm_stats
    np.testing.assert_array_equal(sample["actions"], current["actions"])
    np.testing.assert_array_equal(sample["state"], current["state"])
    np.testing.assert_array_equal(sample["sample_meta"]["visual_memory_indices"], [0, 0, 1, 2])
    np.testing.assert_allclose(sample["visual_memory_frame_gaps"], [-2.0, -2.0, -1.6, 0.0])
    assert list(sample["visual_memory_frames"]) == ["base", "left_wrist", "right_wrist"]
    assert sample["sample_meta"]["visual_memory_view_names"] == list(sample["visual_memory_frames"])
    assert "visual_memory_states" not in sample
    for view, frames in sample["visual_memory_frames"].items():
        assert len(frames) == 4
        assert all(frame.shape == (8, 8, 3) for frame in frames)
        np.testing.assert_array_equal(frames[-1], current["rgb_views"][view])
    assert len(decoded) == 9  # Three unique source rows per camera, including current.
    assert len(set(decoded)) == 9

    next_episode = dataset[3]
    np.testing.assert_array_equal(next_episode["sample_meta"]["visual_memory_indices"], [0, 0, 0, 0])
    assert "visual_memory_states" not in next_episode
    np.testing.assert_array_equal(next_episode["visual_memory_frame_gaps"], [0, 0, 0, 0])


_IRREGULAR_HISTORY_TIMESTAMPS = (0.0, 0.1, 0.4, 0.5, 0.9, 1.1, 1.6, 1.7, 2.2, 2.5, 2.7, 3.0)


@pytest.mark.parametrize("sampling, expected_indices", [
    ({"mode": "timestamp"}, [4, 5, 7, 9]),
    ({"mode": "frame_ebbinghaus", "k": 0}, [0, 3, 6, 9]),
    ({"mode": "latest", "include_start": False}, [6, 7, 8, 9]),
    ({"mode": "replan_sparse", "stride": 2, "include_start": False}, [3, 5, 7, 9]),
], ids=["timestamp", "uniform", "latest", "stride"])
def test_joint_history_selects_physical_rows_with_real_time_gaps_and_episode_boundaries(
    tmp_path, sampling, expected_indices,
) -> None:
    root = tmp_path / "irregular-history"
    episode_times = (_IRREGULAR_HISTORY_TIMESTAMPS, (0.0, 0.2, 0.3))
    _write_v3_fixture(root, episode_timestamps=episode_times)
    options = dict(image_views=_config(root)["datasets"][0]["image_views"], action_horizon=2, valid_action_dim=14)
    baseline = LeRobotV3JointPositionDataset(root, **options)
    dataset = LeRobotV3JointPositionDataset(root, **options, visual_memory={
        "type": "video_vit", "history": {
            "num_frames": 4, "interval_seconds": 0.5, "views": "all",
            "sampling": sampling,
        },
    })
    try:
        np.testing.assert_array_equal(dataset[9]["sample_meta"]["visual_memory_indices"], expected_indices)
        boundary = len(episode_times[0])
        for index, start, times in ((9, 0, episode_times[0]), (boundary, boundary, episode_times[1]),
                                    (boundary + 1, boundary, episode_times[1])):
            sample = dataset[index]
            indices = sample["sample_meta"]["visual_memory_indices"]
            assert indices[-1] == index - start
            assert np.all(np.diff(indices) >= 0) and np.all(indices >= 0)
            expected_rows = [baseline[start + int(i)] for i in indices]
            assert "visual_memory_states" not in sample
            for view, frames in sample["visual_memory_frames"].items():
                np.testing.assert_array_equal(frames, [row["rgb_views"][view] for row in expected_rows])
                np.testing.assert_array_equal(frames[-1], sample["rgb_views"][view])
            np.testing.assert_allclose(
                sample["visual_memory_frame_gaps"], (np.asarray(times)[indices] - times[index - start]) / 0.5,
            )
        assert len({float(frames[0].mean()) for frames in dataset[9]["visual_memory_frames"].values()}) == 3
    finally:
        dataset.clear_runtime_caches()
        baseline.clear_runtime_caches()


@pytest.mark.parametrize("sampling", [
    {"mode": "random_global", "seed": 17},
    {"mode": "temporal_decay", "gamma": 0.2, "seed": 7},
    {"mode": "weighted_mixed", "seed": 23, "choices": [
        {"mode": "random_global", "seed": 17, "weight": 1},
        {"mode": "frame_ebbinghaus", "k": 0, "weight": 1},
    ]},
], ids=["random", "decay", "weighted"])
def test_joint_random_history_is_repeatable_and_ignores_unseen_episode_tail(tmp_path, sampling) -> None:
    memory = {"type": "video_vit", "history": {
        "num_frames": 4, "interval_seconds": 0.5, "views": "all",
        "sampling": sampling,
    }}
    datasets = []
    try:
        for name, timestamps in (("short", _IRREGULAR_HISTORY_TIMESTAMPS[:10]),
                                 ("long", _IRREGULAR_HISTORY_TIMESTAMPS)):
            root = tmp_path / name
            _write_v3_fixture(root, episode_timestamps=(timestamps, (0.0, 0.2, 0.3)))
            datasets.append(LeRobotV3JointPositionDataset(
                root, image_views=_config(root)["datasets"][0]["image_views"],
                action_horizon=2, valid_action_dim=14, visual_memory=memory,
            ))
        expected = datasets[0][9]
        for dataset in datasets:
            # Access order and reopening the video/data files cannot alter a sample.
            dataset[len(dataset) - 1]
            dataset.clear_runtime_caches()
            for _ in range(2):
                actual = dataset[9]
                np.testing.assert_array_equal(
                    actual["sample_meta"]["visual_memory_indices"], expected["sample_meta"]["visual_memory_indices"],
                )
                np.testing.assert_array_equal(actual["visual_memory_frame_gaps"], expected["visual_memory_frame_gaps"])
                for view, frames in actual["visual_memory_frames"].items():
                    np.testing.assert_array_equal(frames, expected["visual_memory_frames"][view])
    finally:
        for dataset in datasets:
            dataset.clear_runtime_caches()


@pytest.mark.parametrize("memory, error", [
    ({"type": "video_vit", "history": {"sampling": {"mode": "arc_eqfar"}}}, "Cartesian XY"),
    ({"type": "video_vit", "history": {"sampling": {"mode": "arc_ebbinghaus"}}}, "Cartesian XY"),
    ({"type": "video_vit", "history": {"sampling": {
        "mode": "weighted_mixed", "choices": [
            {"mode": "latest", "weight": 1},
            {"mode": "weighted_mixed", "weight": 0, "choices": [{"mode": "arc_eqfar", "weight": 1}]},
        ],
    }}}, "Cartesian XY"),
    ({"type": "video_vit", "history": {"sampling": {"mode": "latest", "include_current": False}}}, "include_current"),
    ({"type": "native", "history": {"num_frames": 4, "sampling": {"mode": "latest"}}}, "type=video_vit"),
    ({"type": "native", "history": {"include_proprio": True}}, "include_proprio"),
    ({"type": "video_vit", "output_mode": "full_tokens", "history": {"num_frames": 4}}, "output_mode=current_only"),
], ids=["arc-distance", "arc-ebbinghaus", "nested-arc", "missing-current", "native-frames", "retired-proprio", "full-tokens"])
def test_joint_history_rejects_unsupported_contract_before_reading_episodes(tmp_path, monkeypatch, memory, error) -> None:
    root = tmp_path / "invalid-history"
    _write_v3_fixture(root)

    def unexpected_episode_read(self):
        pytest.fail("Invalid history must fail before reading episode data")

    monkeypatch.setattr(LeRobotV3JointPositionDataset, "_load_episodes", unexpected_episode_read)
    with pytest.raises(ValueError, match=error):
        LeRobotV3JointPositionDataset(
            root, image_views=_config(root)["datasets"][0]["image_views"],
            action_horizon=2, valid_action_dim=14, visual_memory=memory,
        )


@pytest.mark.parametrize("views", ["all", ["left_wrist", "base"]])
def test_joint_history_preserves_requested_camera_order_without_fabricating_views(tmp_path, views) -> None:
    root = tmp_path / "two-cameras"
    _write_v3_fixture(root)
    image_views = _config(root)["datasets"][0]["image_views"]
    image_views.pop("right_wrist")
    _write_video(
        root / "videos/observation.images.left/chunk-000/file-000.mp4",
        [40 + i for i in range(5)], shape=(12, 16),
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.left"]["shape"] = [3, 12, 16]
    info_path.write_text(json.dumps(info))
    dataset = LeRobotV3JointPositionDataset(
        root, image_views=dict(reversed(list(image_views.items()))), action_horizon=2, valid_action_dim=14,
        visual_memory={"type": "video_vit", "history": {"num_frames": 2, "views": views}},
    )
    sample = dataset[1]
    assert list(sample["visual_memory_frames"]) == (["base", "left_wrist"] if views == "all" else views)
    assert "visual_memory_states" not in sample
    for view, frames in sample["visual_memory_frames"].items():
        assert len(frames) == 2
        expected_shape = (8, 8, 3) if view == "base" else (12, 16, 3)
        assert all(frame.shape == expected_shape for frame in frames)
        np.testing.assert_array_equal(frames[-1], sample["rgb_views"][view])
    with pytest.raises(ValueError, match="no current image slot"):
        LeRobotV3JointPositionDataset(
            root, image_views=image_views, action_horizon=2, valid_action_dim=14,
            visual_memory={"type": "video_vit", "history": {"num_frames": 2, "views": ["right_wrist"]}},
        )


def test_joint_native_trivial_history_is_noop(tmp_path) -> None:
    root = tmp_path / "native"
    _write_v3_fixture(root)
    dataset = LeRobotV3JointPositionDataset(
        root, image_views=_config(root)["datasets"][0]["image_views"], action_horizon=2, valid_action_dim=14,
        visual_memory={"type": "native", "history": {}},
    )
    assert not any(key.startswith("visual_memory") for key in dataset[1])


def test_joint_builder_consumes_model_owned_history_without_changing_data_config(tmp_path) -> None:
    root = tmp_path / "builder-history"
    _write_v3_fixture(root)
    config = _config(root)
    result = build_joint_position_trajectory_data(
        config=config, training_args=SimpleNamespace(seed=42), action_horizon=10,
        world_size=1, rank=0, is_main_process=False, traj_repr="chunk_anchor",
        data_args=SimpleNamespace(visual_memory_config={
            "type": "video_vit", "history": {"num_frames": 1},
        }),
    )
    sample = result.train_dataset[0]
    assert list(sample["visual_memory_frames"]) == ["base"]
    assert len(sample["visual_memory_frames"]["base"]) == 1
    assert sample["visual_memory_frames"]["base"][0].shape == (8, 8, 3)
    assert "visual_memory_states" not in sample
    assert "visual_memory" not in config


def test_frame_blocks_preserve_joint_source_fraction_and_row_rng(tmp_path: Path) -> None:
    from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD
    from enactive.data.common.frame_sampling import FrameBlockSampler

    _write_v3_fixture(tmp_path)
    config = _config(tmp_path)
    config["datasets"].append({**config["datasets"][0], "sample_fraction": 0.6})

    def build():
        return build_joint_position_trajectory_data(
            config=config, training_args=SimpleNamespace(seed=42, dataloader_drop_last=False),
            action_horizon=4, world_size=1, rank=0, is_main_process=False, traj_repr="chunk_anchor",
        )

    original = build().train_dataset
    for entry in config["datasets"]:
        entry["shuffle_block_frames"] = 3
    blocked = build()
    assert isinstance(blocked.train_sampler, FrameBlockSampler)
    for epoch in (0, 2):
        original.set_epoch(epoch)
        blocked.train_dataset.set_epoch(epoch)
        blocked.train_sampler.set_epoch(epoch)
        def identity(sample):
            meta = sample["sample_meta"]
            return (meta["mixture_component_index"], meta["episode_index"], meta["frame_index"],
                    json.dumps(meta[TRAINING_RNG_KEY_FIELD], sort_keys=True))

        expected = [identity(original[position]) for position in range(len(original))]
        actual = [identity(blocked.train_dataset[position]) for position in blocked.train_sampler]
        assert len(actual) == len(set(actual)) == 8
        assert sorted(actual) == sorted(expected)
        assert [identity(blocked.train_dataset[index])[:3] for index in range(5)] == [
            (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1)
        ]


@pytest.mark.parametrize("representation", ["chunk_anchor", "absolute_target"])
def test_joint_position_mixture_stats_pool_valid_rows(tmp_path: Path, representation: str) -> None:
    short_root = tmp_path / "short"
    long_root = tmp_path / "long"
    _write_v3_fixture(short_root)
    _write_v3_fixture(
        long_root,
        episode_timestamps=((0.0, 0.1, 0.2, 0.3, 0.4), (0.0, 0.1, 0.2, 0.3)),
    )
    config = _config(short_root)
    config.update(action_horizon=4, trajectory_representation=representation)
    config["datasets"].append({**config["datasets"][0], "path": str(long_root)})
    result = build_vla_data(
        config_path=tmp_path / "data.yaml",
        config_data=config,
        data_args=SimpleNamespace(),
        training_args=SimpleNamespace(seed=42, per_device_train_batch_size=1),
        traj_repr=representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=False,
    )
    dataset = result.train_dataset
    states = []
    actions = []
    try:
        for index in range(len(dataset)):
            sample = dataset[index]
            states.append(sample["state"][None, :])
            if representation == "absolute_target":
                actions.append(sample["actions"][:1])
            else:
                actions.append(sample["actions"][~sample["sample_meta"]["action_is_pad"]])
    finally:
        dataset.clear_runtime_caches()

    assert len(states) == 14
    assert sum(map(len, actions)) == (33 if representation == "chunk_anchor" else 14)
    for field, rows in (("state", states), ("action", actions)):
        values = np.concatenate(rows).astype(np.float64)
        stats = result.norm_stats[field]
        valid_dim = stats["valid_dim"]
        np.testing.assert_allclose(stats["mean"][:valid_dim], values.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(stats["std"][:valid_dim], values.std(axis=0), rtol=1e-6)


def test_lerobot_v3_joint_position_sample_stats_and_sampler(tmp_path: Path) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    training_args = SimpleNamespace(
        seed=42,
        output_dir=str(tmp_path / "output"),
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=2,
        process_index=0,
    )
    data_args = SimpleNamespace(
        memory_size=None,
        understander_memory_size=None,
        group_by_vla_length=False,
    )

    def build(rank: int):
        return build_vla_data(
            config_path="unused.yaml",
            config_data=_config(root),
            data_args=data_args,
            training_args=training_args,
            traj_repr="chunk_anchor",
            resolved_inject_rel_pose_generator=False,
            world_size=2,
            rank=rank,
            is_main_process=False,
            inspect_sample=True,
        )

    rank0 = build(0)
    rank1 = build(1)
    assert rank0.sample_contract == "joint_position_physical_v1"
    assert len(rank0.train_dataset) == 5
    assert rank0.norm_stats["state"]["valid_dim"] == 14
    assert rank0.norm_stats["action"]["valid_dim"] == 14
    assert len(rank0.norm_stats["action"]["q01"]) == 32
    assert rank0.norm_stats["action"]["q01"][14:] == [0.0] * 18
    assert set(rank0.checkpoint_metadata) == {"joint_position"}
    physical_metadata = rank0.checkpoint_metadata["joint_position"]
    assert physical_metadata["modalities"]["state"]["joint_position"]["shape"] == [14]
    assert physical_metadata["modalities"]["action"]["joint_position"]["shape"] == [14]
    assert physical_metadata["modalities"]["action"]["joint_position"]["absolute"] is False
    assert physical_metadata["modalities"]["action"]["joint_position"]["representation"] == "chunk_anchor"
    assert physical_metadata["modalities"]["action"]["joint_position"]["delta_mask"] == [
        *([True] * 6),
        False,
        *([True] * 6),
        False,
    ]
    assert physical_metadata["modalities"]["state"]["joint_position"]["dimension_names"] == [
        f"joint{index}" for index in range(14)
    ]
    assert physical_metadata["modalities"]["action"]["joint_position"]["dimension_names"] == [
        f"joint{index}" for index in range(14)
    ]
    assert set(physical_metadata["modalities"]["video"]) == {
        "base",
        "left_wrist",
        "right_wrist",
    }
    checkpoint_payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=rank0, trajectory_representation="chunk_anchor",
        ),
        reduce_action_horizon_stats=rank0.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=rank0.canonical_history_target_path_length_m,
        data_args=SimpleNamespace(
            valid_action_dim=14,
            action_horizon=10,
            memory_size=None,
            understander_memory_size=3,
            memory_step=1,
            goal_step=1,
            key_action_horizon=None,
            understander_sampling=None,
            understander_image_resolution=224,
        ),
        runtime_args=SimpleNamespace(
            online_policy_contract="manipulation",
            precision="bf16",
        ),
        model_family="layerwise",
        trajectory_representation="chunk_anchor",
    )
    assert checkpoint_payload["manifest"]["runtime"]["trajectory_representation"] == "chunk_anchor"
    assert checkpoint_payload["metadata"]["joint_position"]["modalities"]["action"][
        "joint_position"
    ]["absolute"] is False

    # Inspect a fixed physical frame directly; the finite mixture intentionally
    # permutes public indices each epoch.
    physical_dataset = rank0.train_dataset.components[0][0]
    sample = physical_dataset[2]
    assert set(sample["rgb_views"]) == {"base", "left_wrist", "right_wrist"}
    assert sample["rgb_views"]["base"].shape == (8, 8, 3)
    assert sample["rgb_views"]["base"].mean() < sample["rgb_views"]["left_wrist"].mean()
    assert sample["rgb_views"]["left_wrist"].mean() < sample["rgb_views"]["right_wrist"].mean()
    np.testing.assert_array_equal(
        sample["actions"],
        np.repeat(
            np.asarray([*([18.0] * 6), 26.0, *([18.0] * 6), 33.0], dtype=np.float32)[
                None, :
            ],
            10,
            axis=0,
        ),
    )
    np.testing.assert_array_equal(
        sample["sample_meta"]["action_is_pad"],
        np.asarray([False, True, True, True, True, True, True, True, True, True]),
    )
    assert sample["instruction"] == "task zero"
    assert sample["cot"] == "task zero"
    assert sample["sample_meta"]["subtask"] == "task zero"
    assert sample["sample_meta"]["subtask_source"] == "task_index"
    assert sample["sample_meta"]["trajectory_representation"] == "chunk_anchor"
    assert physical_dataset.video_decode_threads == 1
    assert physical_dataset._video_cache
    assert all(
        stream.codec_context.thread_count == 1
        for _, stream in physical_dataset._video_cache.values()
    )
    assert rank0.norm_stats["action"]["min"][0] == 0.0
    assert rank0.norm_stats["action"]["max"][0] == 37.0
    assert rank0.norm_stats["action"]["min"][6] == 6.0
    assert rank0.norm_stats["action"]["max"][6] == 46.0
    assert list(iter(rank0.train_sampler)) == [4, 1]
    assert list(iter(rank1.train_sampler)) == [0, 3]


def test_joint_position_absolute_target_preserves_raw_targets(tmp_path: Path) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    dataset = LeRobotV3JointPositionDataset(
        root,
        image_views={
            "base": "observation.images.front",
            "left_wrist": "observation.images.left",
            "right_wrist": "observation.images.right",
        },
        action_horizon=10,
        valid_action_dim=14,
        trajectory_representation="absolute_target",
    )

    np.testing.assert_array_equal(
        dataset[2]["actions"],
        np.repeat(np.arange(20, 34, dtype=np.float32)[None, :], 10, axis=0),
    )
    assert dataset.action_contract.is_absolute_target
    assert dataset.norm_stats["action"]["min"][0] == 0.0
    assert dataset.norm_stats["action"]["max"][0] == 40.0


@pytest.mark.parametrize(
    ("episode_task", "instruction_override", "expected_instruction"),
    [
        ("  Stack both cubes.  ", None, "Stack both cubes."),
        ("  ", None, "task zero"),
        ("Stack both cubes.", "Place the blue cube on the green cube.", "Place the blue cube on the green cube."),
    ],
    ids=["explicit-task", "blank-task", "source-override"],
)
def test_joint_position_episode_instruction_preserves_frame_subtask(
    tmp_path: Path, episode_task: str, instruction_override: str | None, expected_instruction: str,
) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    episode_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.read_table(episode_path).append_column("task", pa.array([episode_task, None]))
    pq.write_table(episodes, episode_path)
    dataset = LeRobotV3JointPositionDataset(
        root,
        image_views={
            "base": "observation.images.front",
            "left_wrist": "observation.images.left",
            "right_wrist": "observation.images.right",
        },
        action_horizon=10,
        valid_action_dim=14,
        instruction_override=instruction_override,
    )

    sample = dataset[0]

    assert sample["instruction"] == expected_instruction
    assert sample["cot"] == "task zero"
    assert sample["sample_meta"]["instruction"] == sample["instruction"]
    assert sample["sample_meta"]["subtask"] == "task zero"
    assert sample["sample_meta"]["subtask_source"] == "task_index"
    assert validate_dataset_source(
        {
            "adapter": "joint_position",
            "path": str(root),
            "instruction_override": sample["instruction"],
        }
    ).name == "joint_position"


def test_joint_position_configures_video_decoder_before_first_decode(tmp_path: Path) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    dataset = LeRobotV3JointPositionDataset(
        root,
        image_views={
            "base": "observation.images.front",
            "left_wrist": "observation.images.left",
            "right_wrist": "observation.images.right",
        },
        action_horizon=10,
        valid_action_dim=14,
        video_decode_threads=1,
    )

    source = dataset._episodes[0].videos["base"]
    _, stream = dataset._video_reader(source.path)
    assert stream.codec_context.thread_count == 1
    assert stream.codec_context.thread_type == av.codec.context.ThreadType.NONE
    dataset.clear_runtime_caches()


def test_pi05_joint_adapter_uses_right_wrist_and_masks_horizon_padding(tmp_path: Path) -> None:
    tokenizer = tmp_path / "policy_tokenizer.model"
    tokenizer.write_bytes(b"not-used-by-this-test")
    stats = {
        "state": {
            "q01": [-1.0] * 14 + [0.0] * 18,
            "q99": [1.0] * 14 + [0.0] * 18,
            "valid_dim": 14,
        },
        "action": {
            "q01": [-1.0] * 14 + [0.0] * 18,
            "q99": [1.0] * 14 + [0.0] * 18,
            "valid_dim": 14,
        },
    }
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=tokenizer,
        norm_stats=stats,
        image_token_id=257152,
        image_seq_len=4,
        max_token_len=6,
    )
    adapter._tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [2, 7])
    feature = {
        "rgb_views": {
            "base": np.full((12, 16, 3), 20, dtype=np.uint8),
            "left_wrist": np.full((12, 16, 3), 80, dtype=np.uint8),
            "right_wrist": np.full((12, 16, 3), 140, dtype=np.uint8),
        },
        "state": np.zeros(14, dtype=np.float32),
        "actions": np.zeros((10, 14), dtype=np.float32),
        "instruction": "place cube",
        "sample_meta": {"action_is_pad": [False, False, *([True] * 8)]},
    }
    adapted = adapter(feature)

    assert adapted["pixel_values"].shape == (3, 3, 224, 224)
    assert adapted["pixel_values"][0].mean() < adapted["pixel_values"][1].mean()
    assert adapted["pixel_values"][1].mean() < adapted["pixel_values"][2].mean()
    assert adapted["attention_mask"][:12].all()
    assert adapted["action_mask"][:2, :14].all()
    assert not adapted["action_mask"][2:].any()
    assert not adapted["action_mask"][:, 14:].any()

    context_adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=tokenizer,
        norm_stats=stats,
        image_token_id=257152,
        image_seq_len=4,
        max_token_len=6,
        prompt_collator_enabled=True,
        prompt_collator_requires_cot=True,
    )
    context_feature = {
        **feature,
        "cot": "grasp cube",
        "sample_meta": {
            **feature["sample_meta"],
            "subtask_source": "task_index",
        },
    }
    context_adapted = context_adapter(context_feature)
    assert not context_adapter.model_ready_batch
    assert context_adapted["instruction"] == "place cube"
    assert context_adapted["cot"] == "grasp cube"
    assert context_adapted["understander_images"].shape == (1, 3, 3, 224, 224)
    assert context_adapted["action_input"]["state"].shape == (1, 1, 32)
    assert context_adapted["action_input"]["action"].shape == (1, 10, 32)
    assert context_adapted["action_input"]["action_mask"][:, :2, :14].all()
    assert not context_adapted["action_input"]["action_mask"][:, 2:].any()

    with pytest.raises(ValueError, match="frame-level task_index label"):
        context_adapter(
            {
                **context_feature,
                "sample_meta": {
                    **context_feature["sample_meta"],
                    "subtask_source": "episode_instruction_fallback",
                },
            }
        )

    none_context_adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=tokenizer,
        norm_stats=stats,
        image_token_id=257152,
        image_seq_len=4,
        max_token_len=6,
        prompt_collator_enabled=True,
        prompt_collator_requires_cot=False,
    )
    none_adapted = none_context_adapter(
        {
            **feature,
            "sample_meta": {
                **feature["sample_meta"],
                "subtask_source": "episode_instruction_fallback",
            },
        }
    )
    assert not none_context_adapter.model_ready_batch
    assert none_adapted["instruction"] == "place cube"
    assert none_adapted["cot"] == ""
    assert none_adapted["understander_images"].shape == (1, 3, 3, 224, 224)

    normalizer = PolicyNormalizer(
        {"state": stats["state"], "actions": stats["action"]}
    )
    assert normalizer.action_dim == 14
    assert normalizer.normalize_state(np.zeros(14, dtype=np.float32)).shape == (14,)
    assert normalizer.denormalize_actions(np.zeros((10, 32), dtype=np.float32)).shape == (10, 14)


def test_pi05_chunk_anchor_decode_restores_absolute_arm_targets() -> None:
    delta_mask = (*([True] * 6), False, *([True] * 6), False)
    contract = JointPositionActionContract(
        action_dim=14,
        representation="chunk_anchor",
        delta_mask=delta_mask,
    )
    model = SimpleNamespace(
        _pi05_policy_normalizer=SimpleNamespace(
            denormalize_actions=lambda value: np.asarray(value, dtype=np.float32)[:, :14]
        ),
        _pi05_joint_position_action_contract=contract,
    )
    state = np.arange(14, dtype=np.float32)
    model_actions = np.repeat(np.arange(14, dtype=np.float32)[None, :], 3, axis=0)
    decoded = decode_pi05_policy_actions(
        model,
        {"action_pred_full": torch.from_numpy(model_actions[None])},
        proprio_state=state,
    )

    expected = model_actions.copy()
    mask = np.asarray(delta_mask, dtype=np.bool_)
    expected[:, mask] += state[None, mask]
    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(contract.to_model_space(decoded, state), model_actions)


def test_joint_position_rejects_action_width_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    with pytest.raises(ValueError, match="valid_action_dim"):
        LeRobotV3JointPositionDataset(
            root,
            image_views={
                "base": "observation.images.front",
                "left_wrist": "observation.images.left",
            },
            action_horizon=10,
            valid_action_dim=7,
        )


def test_joint_position_rejects_non_positive_video_decode_threads(tmp_path: Path) -> None:
    root = tmp_path / "joint-position"
    _write_v3_fixture(root)
    config = _config(root)
    config["datasets"][0]["video_decode_threads"] = 0
    with pytest.raises(ValueError, match="video_decode_threads must be positive"):
        build_joint_position_trajectory_data(
            config=config,
            training_args=SimpleNamespace(seed=42),
            action_horizon=10,
            world_size=1,
            rank=0,
            is_main_process=False,
            traj_repr="chunk_anchor",
            inspect_sample=False,
        )
