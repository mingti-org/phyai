import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cli.core.presets import PresetResolver
from enactive.core.common.training_rng import require_training_rng_key, training_rng_seed
from enactive.data.adapters import get_dataset_adapter
from enactive.data.vla import build_vla_data, read_dataset_config


ACTION_NAMES = ["x", "y", "z", "rx", "ry", "rz", "gripper"]
STATE_NAMES = [*ACTION_NAMES, "fx", "fy", "fz", "tx", "ty", "tz"]
CAMERAS = {"base": ("view1", 10), "left_wrist": ("hand", 15), "right_wrist": ("view2", 30)}
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _write_video(path, rate, levels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
        for level in levels:
            pixels = np.full((16, 32, 3), level, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def _write_release(root, release_index, family, instruction, lengths, *, parquet_task_index):
    release = root / f"Facet0-{release_index}"
    meta = release / "meta"
    meta.mkdir(parents=True)
    (release / "data/chunk-000").mkdir(parents=True)
    features = {
        key: {"dtype": "float32", "shape": [len(names)], "names": names}
        for key, names in (("action", ACTION_NAMES), ("observation.state", STATE_NAMES))
    }
    episodes, vectors = [], []
    for episode_index, length in enumerate(lengths):
        location = {"episode_chunk": 0, "episode_index": episode_index}
        frames = np.arange(length)
        base = (100 * release_index + 30 * episode_index + frames[:, None]) / 256
        states = (base + np.arange(13) / 16).astype(np.float32)
        actions = (base / 4 - np.arange(7) / 8).astype(np.float32)
        states[:, 6] = frames / 32
        actions[:, 6] = 1 - frames / 32
        vectors.append((states, actions))
        pq.write_table(pa.table({
            "observation.state": states.astype(np.float64).tolist(), "action": actions.astype(np.float64).tolist(),
            "frame_index": frames, "index": frames + sum(lengths[:episode_index]),
            "episode_index": np.full(length, episode_index), "task_index": np.full(length, parquet_task_index),
            "timestamp": (frames / 15).astype(np.float32), "subtask": np.ones(length, dtype=np.int64),
        }), release / DATA_PATH.format(**location))
        for camera_index, (name, rate) in enumerate(CAMERAS.values()):
            key = f"observation.images.{name}"
            features[key] = {
                "dtype": "video", "shape": [16, 32, 3], "names": ["height", "width", "channels"],
                "info": {"video.fps": 10.0, "video.channels": 3, "video.height": 16, "video.width": 32},
            }
            levels = 16 + ((release_index - 1) * 30 + episode_index * 20 + camera_index * 70 + frames * 13) % 220
            _write_video(release / VIDEO_PATH.format(**location, video_key=key), rate, levels)
        episodes.append({
            "episode_index": episode_index, "length": length, "task_index": 0, "tasks": [family],
            "language_instruction": instruction, "task_family": family, "task_mode": "overall",
            "demo_timestamp": f"202604{release_index:02d}{episode_index:06d}",
        })
    info = {
        "codebase_version": "v2.1", "robot_type": "ur", "fps": 10.0, "chunks_size": 1000,
        "total_episodes": len(episodes), "total_frames": sum(lengths), "total_tasks": 1, "features": features,
        "data_path": DATA_PATH, "video_path": VIDEO_PATH,
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": instruction}) + "\n")
    (meta / "release_manifest.json").write_text(json.dumps({
        "release_id": f"facet0_{release_index}_10hz_v1", "episodes": len(episodes), "frames": sum(lengths),
    }))
    return vectors


def test_manufacet_preset_builds_release_scoped_physical_h16(tmp_path, monkeypatch):
    first_prompt, second_prompt = "Install the CPU in its socket.", "Press the RAM into the slot."
    first, short = _write_release(tmp_path, 1, "cpu", first_prompt, (18, 3), parquet_task_index=0)
    second, = _write_release(tmp_path, 2, "ram", second_prompt, (5,), parquet_task_index=0)
    stats = {}
    for field, parts in zip(("state", "actions"), zip(first, short, second)):
        values = np.concatenate(parts)
        lower, upper = np.quantile(values, [0.01, 0.99], axis=0)
        stats[field] = {"q01": lower.tolist(), "q99": upper.tolist()}
    stats_path = tmp_path / "training-stats.json"
    stats_path.write_text(json.dumps({"norm_stats": stats}))

    monkeypatch.setenv("ENACTIVE_MANUFACET_ROOT", str(tmp_path))
    repo = Path(__file__).resolve().parents[2]
    preset = PresetResolver(repo).resolve("data", "manufacet-h16")
    config = read_dataset_config(preset.path)
    source, = config["datasets"]
    assert preset.source == "preset" and config["action_horizon"] == 16
    assert source["adapter"] == "manufacet_eef_action"
    assert (repo / source["norm_stats_path"]).is_file()
    adapter = get_dataset_adapter(source["adapter"])
    assert (adapter.builder, adapter.action_dim, adapter.action_contract) == ("physical_map", 7, "control_command")
    assert config["trajectory_representation"] == "absolute_target"
    source["norm_stats_path"] = str(stats_path)
    result = build_vla_data(
        config_path=preset.path, config_data=config, data_args=SimpleNamespace(visual_memory_config=None),
        training_args=SimpleNamespace(seed=42, dataloader_drop_last=False), traj_repr=config["trajectory_representation"],
        resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=False,
    )
    dataset = result.train_dataset
    assert result.sample_contract == "control_action_physical_v1"
    assert result.state_prompt_width() == 13
    assert len(dataset) == 26 and sorted(result.train_sampler) == list(range(26))
    metadata = result.checkpoint_metadata["control_action"]
    for field, name, width in (("state", "state", 13), ("action", "actions", 7)):
        assert metadata["modalities"][field][name]["shape"] == [width]
        assert result.norm_stats[field]["valid_dim"] == width
        for quantile in ("q01", "q99"):
            np.testing.assert_allclose(result.norm_stats[field][quantile], stats[name][quantile])
            np.testing.assert_allclose(metadata["statistics"][field][name][quantile], stats[name][quantile])

    np.testing.assert_array_equal(dataset[1]["actions"], first[1][1:17])
    anchor = dataset[5]
    assert anchor["actions"].dtype == anchor["state"].dtype == np.float32
    np.testing.assert_array_equal(anchor["state"], first[0][5])
    assert set(anchor["rgb_views"]) == set(CAMERAS)
    for camera_index, view in enumerate(CAMERAS):
        pixels = anchor["rgb_views"][view]
        assert pixels.shape == (16, 32, 3) and pixels.dtype == np.uint8
        np.testing.assert_allclose(pixels, 16 + (camera_index * 70 + 5 * 13) % 220, atol=3, rtol=0)

    for dataset_index, actions, frame in ((16, first[1], 16), (18, short[1], 0), (20, short[1], 2)):
        sample = dataset[dataset_index]
        indices = frame + np.arange(16)
        np.testing.assert_array_equal(sample["actions"], actions[np.minimum(indices, len(actions) - 1)])
        np.testing.assert_array_equal(sample["sample_meta"]["action_is_pad"], indices >= len(actions))
        assert not sample["sample_meta"].get("supervise_repeated_action_tail", False)

    starts = (dataset[0], dataset[21])
    assert [sample["instruction"] for sample in starts] == [first_prompt, second_prompt]
    assert [sample["sample_meta"]["task_index"] for sample in starts] == [0, 0]
    np.testing.assert_allclose(starts[1]["rgb_views"]["base"], 46, atol=3, rtol=0)
    np.testing.assert_array_equal(starts[1]["state"], second[0][0])
    seeds = [training_rng_seed(require_training_rng_key(sample["sample_meta"]), domain="flow_noise") for sample in starts]
    assert seeds[0] != seeds[1]
    assert seeds[0] == training_rng_seed(require_training_rng_key(dataset[0]["sample_meta"]), domain="flow_noise")

    dataset.clear_runtime_caches()
    path = tmp_path / "Facet0-1/data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    column = table.schema.get_field_index("task_index")
    pq.write_table(table.set_column(column, "task_index", pa.array([8] * len(table))), path)
    with pytest.raises(ValueError, match="task_index disagrees"):
        dataset[0]


@pytest.mark.parametrize("block_frames", [1, 4])
@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("shuffle", [True, False])
def test_frame_block_sampler_distributes_one_epoch(block_frames, drop_last, shuffle):
    from enactive.data.common.frame_sampling import FrameBlockSampler

    length, world_size = 19, 3
    settings = dict(block_frames=block_frames, shuffle=shuffle, seed=42, drop_last=drop_last)
    serial = FrameBlockSampler(length, world_size=1, rank=0, **settings)
    ranks = [FrameBlockSampler(length, world_size=world_size, rank=rank, **settings) for rank in range(world_size)]
    rank_size = length // world_size if drop_last else (length + world_size - 1) // world_size
    orders = []
    for epoch in (0, 1):
        serial.set_epoch(epoch)
        order = list(serial)
        orders.append(order)
        assert sorted(order) == list(range(length))
        if block_frames > 1:
            adjacent = sum(after == (before + 1) % length for before, after in zip(order, order[1:]))
            assert adjacent >= length - (length + block_frames - 1) // block_frames
        expected = (order * 2)[:rank_size * world_size]
        for rank, sampler in enumerate(ranks):
            sampler.set_epoch(epoch)
            assert len(sampler) == rank_size
            shard = list(sampler)
            assert shard == expected[rank * rank_size:(rank + 1) * rank_size]
            assert list(sampler) == shard
    if shuffle:
        assert orders[0] != orders[1]
    else:
        assert orders == [list(range(length))] * 2
