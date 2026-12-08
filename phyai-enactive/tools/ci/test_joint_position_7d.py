from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata, load_joint_position_action_contract
from enactive.data.adapters import get_adapter_implementation, get_dataset_adapter
from enactive.data.common.metadata import build_vla_metadata
from enactive.data.trajectory.joint_position import LeRobotV3JointPositionDataset
from enactive.data.vla import (
    normalize_dataset_config,
    resolve_trajectory_representation_from_config,
    resolve_valid_action_dim_from_config,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWS = {
    "base": "observation.images.teleop_camera_spacecraft_overview",
    "left_wrist": "observation.images.teleop_camera_sarm_wrist_cam",
}


def _fixture(root: Path, *, width: int = 7, layout: str = "hwc", episode_length: int = 3) -> dict:
    """Small real v3 parquet/video export, including non-model telemetry."""
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    names = [f"joint_{i + 1}_rad" for i in range(width - 1)] + ["gripper_opening_normalized"]
    features = {
        key: {"dtype": "float32", "shape": [width], "names": names}
        for key in ("observation.state", "action")
    }
    features["observation.wrist_wrench"] = {"dtype": "float32", "shape": [6]}
    for source in VIEWS.values():
        features[source] = {
            "dtype": "video", "shape": [8, 16, 3] if layout == "hwc" else [3, 8, 16],
        }
        if layout == "hwc":
            features[source]["info"] = {
                "video.width": 16, "video.height": 8, "video.channels": 3, "video.fps": 10,
            }
    info = {
        "codebase_version": "v3.0", "robot_type": "single_arm_fixture", "fps": 10,
        "total_frames": 2 * episode_length, "total_episodes": 2, "features": features,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(pa.Table.from_pylist([{"task_index": 0, "task": "move arm"}]), root / "meta/tasks.parquet")
    rows = [
        {
            "observation.state": [i * 0.1 + d * 0.01 for d in range(width - 1)] + [i / (2 * episode_length - 1)],
            "action": [1 + i * 0.1 + d * 0.01 for d in range(width - 1)] + [1 - i / (2 * episode_length - 1)],
            "observation.wrist_wrench": [99.0] * 6,
            "timestamp": (i % episode_length) / 10, "frame_index": i % episode_length,
            "episode_index": i // episode_length, "index": i, "task_index": 0,
        }
        for i in range(2 * episode_length)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    episodes = []
    for index in range(2):
        row = {
            "episode_index": index, "length": episode_length, "tasks": ["move arm"],
            "data/chunk_index": 0, "data/file_index": 0,
            "dataset_from_index": index * episode_length, "dataset_to_index": (index + 1) * episode_length,
        }
        for source in VIEWS.values():
            row.update({
                f"videos/{source}/chunk_index": 0, f"videos/{source}/file_index": 0,
                f"videos/{source}/from_timestamp": index * episode_length / 10,
            })
        episodes.append(row)
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    for view_index, source in enumerate(VIEWS.values()):
        path = root / f"videos/{source}/chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 16, 8, "yuv420p"
            for i in range(2 * episode_length):
                frame = av.VideoFrame.from_ndarray(
                    np.full((8, 16, 3), 30 + view_index * 80 + i * 10, dtype=np.uint8), format="rgb24",
                )
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
    return _config(root)


def _config(root: Path) -> dict:
    return {
        "action_horizon": 4, "trajectory_representation": "absolute_target", "shuffle": False,
        "datasets": [{"adapter": "joint_position_7d", "path": str(root), "image_views": dict(VIEWS)}],
    }


def _build(config: dict):
    builder = get_adapter_implementation(config["datasets"][0]["adapter"], builder="physical_map")
    return builder(
        config=config, training_args=SimpleNamespace(seed=42),
        action_horizon=config["action_horizon"], traj_repr=config["trajectory_representation"],
        world_size=1, rank=0, is_main_process=False,
    )


def _stationary_fixture(root, *, state_order=tuple(range(7)), action_order=tuple(range(7))):
    config = _fixture(root)
    positions = np.array([0., 1., .2, .3, .4, .5, .6], dtype=np.float32)
    header = root / "meta/info.json"
    info = json.loads(header.read_text())
    path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    for key, order in (("observation.state", state_order), ("action", action_order)):
        names = info["features"][key]["names"]
        info["features"][key]["names"] = [names[index] for index in order]
        for row in rows:
            row[key] = positions[list(order)].tolist()
    header.write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist(rows), path)
    return config, positions


def test_stationary_joint_targets_require_aligned_state_axes_before_stats(tmp_path, monkeypatch):
    for swapped in (False, True):
        root = tmp_path / ("swapped" if swapped else "ordered")
        order = (1, 0, 2, 3, 4, 5, 6) if swapped else tuple(range(7))
        data, positions = _stationary_fixture(root, state_order=order)
        data.update(trajectory_representation="chunk_anchor")
        data["datasets"][0]["delta_action_mask"] = [True] * 6 + [False]
        if swapped:
            monkeypatch.setattr(LeRobotV3JointPositionDataset, "_compute_norm_stats", lambda *_: pytest.fail("read rows before admission"))
            with pytest.raises(ValueError, match="axis 0 requires matching named state/action axes"):
                _build(data)
        else:
            result = _build(data)
            sample = result.train_dataset[0]
            expected = np.r_[np.zeros(6), positions[-1]]
            np.testing.assert_array_equal(sample["actions"], np.tile(expected, (4, 1)))
            for statistic in ("mean", "q01", "q99"):
                np.testing.assert_allclose(result.norm_stats["action"][statistic][:7], expected)
            np.testing.assert_array_equal(result.train_dataset.action_contract.to_absolute(sample["actions"], sample["state"]),
                                          np.tile(positions, (4, 1)))
            result.train_dataset.clear_runtime_caches()


@pytest.mark.parametrize("mismatch,error", [("missing", "matching named"), ("duplicate", "unique"),
                                            ("units", "axis 0 units"), ("coordinates", "axis 0 units"),
                                            ("gripper", "gripper_convention")])
def test_chunk_anchor_refuses_ambiguous_physical_axes(tmp_path, mismatch, error):
    root = tmp_path / "data"
    data = _fixture(root)
    data["trajectory_representation"] = "chunk_anchor"
    data["datasets"][0]["delta_action_mask"] = [True] * 7
    header = root / "meta/info.json"
    info = json.loads(header.read_text())
    state, action = (info["features"][key] for key in ("observation.state", "action"))
    if mismatch == "missing":
        del state["names"]
    elif mismatch == "duplicate":
        action["names"][0] = action["names"][1]
    elif mismatch in {"units", "coordinates"}:
        state["names"][0] = action["names"][0] = "shoulder"
        state["units"] = ["rad"] * 6 + ["normalized"]
        if mismatch == "units":
            action["units"] = ["m", *state["units"][1:]]
        else:
            data["joint_action_coordinates"] = {"lower": [-1.] * 7, "upper": [1.] * 7, "delta_mask": [True] * 7,
                                                "axis_units": ["m", *state["units"][1:]]}
    else:
        state["names"][-1] = action["names"][-1] = "axis6"
        state["gripper_convention"], action["gripper_convention"] = "positive_opens", "positive_closes"
    header.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=error):
        _build(data)


@pytest.mark.parametrize("representation", ["absolute_target", "chunk_anchor"])
def test_unsubtracted_joint_axes_can_have_distinct_names(tmp_path, representation):
    root = tmp_path / "data"
    data, positions = _stationary_fixture(root)
    header = root / "meta/info.json"
    info = json.loads(header.read_text())
    action = info["features"]["action"]
    data["trajectory_representation"] = representation
    if representation == "absolute_target":
        data["datasets"][0]["action_reference_frame"] = "master"
        action["names"] = [f"master_{name}" for name in action["names"]]
    else:
        data["datasets"][0]["delta_action_mask"] = [True] * 6 + [False]
        action["names"][-1] = "commanded_gripper_normalized"
    header.write_text(json.dumps(info))
    built = _build(data)
    contract = built.train_dataset.action_contract
    assert contract.reference_frame == ("master" if representation == "absolute_target" else "robot")
    sample = built.train_dataset[0]
    np.testing.assert_array_equal(contract.to_absolute(sample["actions"], sample["state"]), np.tile(positions, (4, 1)))
    built.train_dataset.clear_runtime_caches()


def test_single_arm_registration_reuses_loader_and_preserves_bimanual_contract():
    single = get_dataset_adapter("joint_position_7d")
    bimanual = get_dataset_adapter("joint_position")
    assert (single.action_dim, bimanual.action_dim) == (7, 14)
    assert single.action_contract == bimanual.action_contract == "joint_position"
    assert single.action_representations == {"chunk_anchor", "absolute_target"}
    assert bimanual.action_representations == {"chunk_anchor", "absolute_target"}
    assert get_adapter_implementation(single.name, builder="physical_map") is get_adapter_implementation(
        bimanual.name, builder="physical_map",
    )
    assert resolve_valid_action_dim_from_config(_config(Path("dataset"))) == 7


@pytest.mark.parametrize("layout", ["hwc", "chw"])
def test_single_arm_real_files_absolute_padding_stats_and_checkpoint(tmp_path, layout):
    config = _fixture(tmp_path / "data", layout=layout)
    result = _build(config)
    dataset = result.train_dataset
    sample = dataset.components[0][0][2]
    assert result.sample_contract == "joint_position_physical_v1"
    assert dataset.state_dim == dataset.action_dim == 7
    assert sample["state"].shape == (7,)
    expected = np.array([1.2 + i * 0.01 for i in range(6)] + [0.6], dtype=np.float32)
    np.testing.assert_allclose(sample["actions"], np.repeat(expected[None], 4, axis=0))
    np.testing.assert_array_equal(sample["sample_meta"]["action_is_pad"], [False, True, True, True])
    assert set(sample["rgb_views"]) == {"base", "left_wrist"}
    assert all(image.shape == (8, 16, 3) for image in sample["rgb_views"].values())
    assert sample["rgb_views"]["left_wrist"].mean() > sample["rgb_views"]["base"].mean() + 60
    assert not any("wrench" in key or "force" in key for key in sample)
    for field in ("state", "action"):
        assert result.norm_stats[field]["valid_dim"] == 7
        assert len(result.norm_stats[field]["q99"]) == 32
        assert result.norm_stats[field]["q99"][7:] == [0.0] * 25
    assert result.norm_stats["action"]["mean"][0] == pytest.approx(1.25)
    metadata = build_vla_metadata(vla_build=result, trajectory_representation="absolute_target")
    action = metadata["joint_position"]["modalities"]["action"]["joint_position"]
    assert action["shape"] == [7] and action["absolute"] is True
    assert action["representation"] == "absolute_target"
    assert action["dimension_names"][-1] == "gripper_opening_normalized"
    for video in metadata["joint_position"]["modalities"]["video"].values():
        assert video["resolution"] == [16, 8] and video["channels"] == 3
    payload = build_vla_checkpoint_metadata(
        metadata_payload=metadata, data_args=SimpleNamespace(action_horizon=4, valid_action_dim=7),
        reduce_action_horizon_stats=False, canonical_history_target_path_length_m=None,
        trajectory_representation="absolute_target",
    )
    manifest = payload["manifest"]
    assert manifest["runtime"]["action_horizon"] == 4
    assert manifest["runtime"]["valid_action_dim"] == 7
    (tmp_path / manifest["metadata_file"]).write_text(json.dumps(payload["metadata"]), encoding="utf-8")
    contract = load_joint_position_action_contract(tmp_path, manifest)
    assert contract is not None and contract.action_dim == 7 and contract.delta_mask == (False,) * 7
    np.testing.assert_array_equal(contract.to_absolute(sample["actions"], sample["state"]), sample["actions"])
    dataset.clear_runtime_caches()


@pytest.mark.parametrize("representation", ["absolute_target", "chunk_anchor"])
def test_joint_loader_rejects_unequal_state_action_width_even_for_absolute(tmp_path, representation):
    config = _fixture(tmp_path / "data")
    info_path = Path(config["datasets"][0]["path"]) / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.state"]["shape"] = [13]
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="equal state/action widths"):
        LeRobotV3JointPositionDataset(
            info_path.parent.parent, image_views=VIEWS, action_horizon=4,
            valid_action_dim=7, trajectory_representation=representation,
        )


def test_single_arm_builder_rejects_step_delta_without_config_validator():
    config = _config(Path("unused"))
    config["trajectory_representation"] = "step_delta"
    with pytest.raises(ValueError, match="allows only.*absolute_target"):
        _build(config)


def test_single_arm_rejects_bimanual_data(tmp_path):
    config = _fixture(tmp_path / "data", width=14)
    with pytest.raises(ValueError, match="action width 14.*valid_action_dim=7"):
        _build(config)


@pytest.mark.parametrize("field", ["observation.state", "action"])
def test_single_arm_rejects_short_parquet_vectors_before_gripper_validation(tmp_path, field):
    config = _fixture(tmp_path / "data")
    path = tmp_path / "data/data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row[field] = row[field][:6]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="metadata does not match parquet values"):
        _build(config)


@pytest.mark.parametrize("field", ["observation.state", "action"])
@pytest.mark.parametrize("gripper", [-0.01, 1.01, float("nan")])
@pytest.mark.parametrize("representation", ["absolute_target", "chunk_anchor"])
def test_single_arm_rejects_invalid_gripper_instead_of_clipping(tmp_path, field, gripper, representation):
    config = _fixture(tmp_path / "data")
    config["trajectory_representation"] = representation
    if representation == "chunk_anchor":
        config["datasets"][0]["delta_action_mask"] = [True] * 7
    data_path = Path(config["datasets"][0]["path"]) / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(data_path).to_pylist()
    rows[0][field][6] = gripper
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    with pytest.raises(ValueError, match=r"gripper values must be in \[0, 1\]|values must be finite"):
        _build(config)


@pytest.mark.parametrize("representation", [None, "step_delta"])
def test_single_arm_config_requires_explicit_joint_representation(representation):
    from enactive.core.config.validation import validate_data_config

    config = _config(Path("dataset"))
    if representation is None:
        config.pop("trajectory_representation")
    else:
        config["trajectory_representation"] = representation
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code in {"data.joint_position_representation", "data.trajectory_representation"}
               for issue in report.errors)
    with pytest.raises(ValueError, match="trajectory_representation"):
        resolve_trajectory_representation_from_config(config)


@pytest.mark.parametrize("mask", [None, [False] * 7])
def test_single_arm_chunk_anchor_requires_explicit_active_delta_mask(tmp_path, mask):
    from enactive.core.config.validation import validate_data_config

    config = _fixture(tmp_path / "data")
    config["trajectory_representation"] = "chunk_anchor"
    if mask is not None:
        config["datasets"][0]["delta_action_mask"] = mask
    assert any(issue.code == "data.joint_position_delta_mask" for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match=r"set datasets\[\].delta_action_mask explicitly|at least one delta dimension"):
        _build(config)


@pytest.mark.parametrize("delta_gripper", [False, True])
def test_single_arm_chunk_anchor_roundtrip_stats_features_and_policy_decode(tmp_path, delta_gripper):
    from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
    from enactive.core.config.validation import validate_data_config
    from enactive.data.vla import build_vla_data
    from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter, decode_pi05_policy_actions

    config = _fixture(tmp_path / "data")
    config["trajectory_representation"] = "chunk_anchor"
    mask = [True] * 6 + [delta_gripper]
    config["datasets"][0]["delta_action_mask"] = mask
    assert validate_data_config(config).ok
    result = build_vla_data(
        config_path="unused.yaml", config_data=config,
        data_args=SimpleNamespace(memory_size=None, understander_memory_size=None, group_by_vla_length=False),
        training_args=SimpleNamespace(seed=42, eval_strategy="no"), traj_repr="chunk_anchor",
        resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=False,
    )
    dataset = result.train_dataset.components[0][0]
    rows = pq.read_table(tmp_path / "data/data/chunk-000/file-000.parquet").to_pylist()
    valid_targets = []
    for index, row in enumerate(rows):
        sample = dataset[index]
        end = (index // 3 + 1) * 3
        absolute = np.asarray([rows[min(index + step, end - 1)]["action"] for step in range(4)], dtype=np.float32)
        expected = absolute.copy()
        expected[:, mask] -= np.asarray(row["observation.state"], dtype=np.float32)[mask]
        np.testing.assert_allclose(sample["actions"], expected, atol=1e-6)
        valid_targets.extend(expected[:end - index])
    valid_targets = np.asarray(valid_targets)
    np.testing.assert_allclose(result.norm_stats["action"]["mean"][:7], valid_targets.mean(0), atol=1e-6)
    np.testing.assert_allclose(result.norm_stats["action"]["q01"][:7], np.quantile(valid_targets, .01, axis=0), atol=1e-6)
    np.testing.assert_allclose(result.norm_stats["action"]["q99"][:7], np.quantile(valid_targets, .99, axis=0), atol=1e-6)
    if delta_gripper:
        assert valid_targets[:, 6].min() < 0  # Normalized raw grippers may have negative model-space deltas.
    metadata = build_vla_metadata(vla_build=result, trajectory_representation="chunk_anchor")
    payload = build_vla_checkpoint_metadata(
        metadata_payload=metadata, data_args=SimpleNamespace(action_horizon=4, valid_action_dim=7),
        reduce_action_horizon_stats=False, canonical_history_target_path_length_m=None,
        trajectory_representation="chunk_anchor",
    )
    (tmp_path / payload["manifest"]["metadata_file"]).write_text(json.dumps(payload["metadata"]), encoding="utf-8")
    contract = load_joint_position_action_contract(tmp_path, payload["manifest"])
    assert contract.delta_mask == tuple(mask) and contract.representation == "chunk_anchor"
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None, norm_stats=result.norm_stats, image_token_id=0, image_seq_len=1,
        image_size=16, prompt_collator_enabled=True,
    )
    model = SimpleNamespace(
        _pi05_policy_normalizer=PolicyNormalizer({"state": result.norm_stats["state"], "actions": result.norm_stats["action"]}),
        _pi05_joint_position_action_contract=contract,
    )
    sample = dataset[4]
    adapted = adapter(sample)["action_input"]
    decoded = decode_pi05_policy_actions(model, {"action_pred_full": adapted["action"]}, proprio_state=sample["state"])
    expected = np.asarray([rows[min(4 + step, 5)]["action"] for step in range(4)], dtype=np.float32)
    np.testing.assert_allclose(decoded, expected, atol=1e-5)
    assert adapted["action_mask"][0, :2, :7].all()
    assert not adapted["action_mask"][0, 2:].any() and not adapted["action_mask"][..., 7:].any()
    result.train_dataset.clear_runtime_caches()


@pytest.mark.parametrize("width,adapter_name", [
    (7, "joint_position_7d"), (14, "joint_position"), (20, "joint_position_20d"),
])
def test_absolute_joint_statistics_exclude_unavailable_episodes_sharing_one_parquet(tmp_path, width, adapter_name):
    config = _fixture(tmp_path / "data", width=width)
    config["datasets"][0].update(adapter=adapter_name, require_all_episodes=False)
    metadata_path = tmp_path / "data/meta/episodes/chunk-000/file-000.parquet"
    metadata = pq.read_table(metadata_path).to_pylist()
    metadata[1][f"videos/{VIEWS['base']}/file_index"] = 999
    pq.write_table(pa.Table.from_pylist(metadata), metadata_path)
    data_path = tmp_path / "data/data/chunk-000/file-000.parquet"
    rows = pq.read_table(data_path).to_pylist()
    for row in rows[3:]:
        row["action"] = [100.0] * width
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    result = _build(config)
    assert len(result.train_dataset) == 3
    np.testing.assert_allclose(
        result.norm_stats["action"]["mean"][:width], np.mean([row["action"] for row in rows[:3]], axis=0), atol=1e-6,
    )
    result.train_dataset.clear_runtime_caches()


def test_20d_joint_metadata_round_trip_and_manifest_width_conflict(tmp_path):
    config = _fixture(tmp_path / "data", width=20)
    config["datasets"][0]["adapter"] = "joint_position_20d"
    width = resolve_valid_action_dim_from_config(config)
    result = _build(config)
    metadata = build_vla_metadata(vla_build=result, trajectory_representation="absolute_target")
    payload = build_vla_checkpoint_metadata(
        metadata_payload=metadata, data_args=SimpleNamespace(action_horizon=4, valid_action_dim=width),
        reduce_action_horizon_stats=False, canonical_history_target_path_length_m=None,
        trajectory_representation="absolute_target",
    )
    manifest = payload["manifest"]
    (tmp_path / manifest["metadata_file"]).write_text(json.dumps(payload["metadata"]), encoding="utf-8")
    contract = load_joint_position_action_contract(tmp_path, manifest)
    assert contract.action_dim == width == 20
    assert contract.dimension_names == tuple(
        metadata["joint_position"]["modalities"]["state"]["joint_position"]["dimension_names"]
    )
    assert result.norm_stats["action"]["valid_dim"] == width
    manifest["runtime"]["valid_action_dim"] = 14
    with pytest.raises(ValueError, match="valid_action_dim=14.*width 20"):
        load_joint_position_action_contract(tmp_path, manifest)
    del manifest["runtime"]["valid_action_dim"]
    assert load_joint_position_action_contract(tmp_path, manifest) == contract
    result.train_dataset.clear_runtime_caches()


@pytest.mark.parametrize("sampling", [
    {"mode": "frame_ebbinghaus", "k": 0}, {"mode": "frame_ebbinghaus", "k": 3},
    {"mode": "replan_sparse", "stride": 2, "include_start": False},
], ids=["uniform", "ebbinghaus", "stride"])
def test_single_arm_history_aligns_real_camera_rows(tmp_path, sampling):
    from enactive.data.vla import build_vla_data

    config = _fixture(tmp_path / "data", episode_length=7)
    memory = {"type": "video_vit", "history": {
        "num_frames": 3, "interval_seconds": 0.1, "views": "all", "sampling": sampling,
    }}
    result = build_vla_data(
        config_path="unused.yaml", config_data=config,
        data_args=SimpleNamespace(memory_size=None, understander_memory_size=None, group_by_vla_length=False,
                                  visual_memory_config=memory),
        training_args=SimpleNamespace(seed=42, eval_strategy="no"), traj_repr="absolute_target",
        resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=False,
    )
    dataset = result.train_dataset.components[0][0]
    for index, start in ((6, 0), (7, 7)):
        sample = dataset[index]
        indices = sample["sample_meta"]["visual_memory_indices"]
        assert indices[-1] == index - start
        expected = [dataset[start + int(frame)] for frame in indices]
        assert "visual_memory_states" not in sample
        np.testing.assert_allclose(sample["visual_memory_frame_gaps"], indices - indices[-1])
        for view, frames in sample["visual_memory_frames"].items():
            np.testing.assert_array_equal(frames, [row["rgb_views"][view] for row in expected])
        if index == 7:
            np.testing.assert_array_equal(indices, [0, 0, 0])
    result.train_dataset.clear_runtime_caches()


@pytest.mark.parametrize("mask", [[False] * 6, [False] * 14, [0] * 7, [True] + [False] * 6])
def test_single_arm_config_applies_joint_mask_contract(mask):
    from enactive.core.config.validation import validate_data_config

    config = _config(Path("dataset"))
    config["datasets"][0]["delta_action_mask"] = mask
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.joint_position_delta_mask" for issue in report.errors)


@pytest.mark.parametrize("environment_reference", [False, True])
def test_single_arm_config_checkpoint_horizon_compatibility(tmp_path, monkeypatch, environment_reference):
    from enactive.core.config.validation import validate_data_config
    from enactive.core.config.environment import expand_config_environment

    config = _fixture(tmp_path / "data")
    config["datasets"][0]["delta_action_mask"] = [False] * 7
    assert not validate_data_config(config, repo=REPO_ROOT).errors
    from enactive.core.checkpoint.training_init import validate_training_init
    checkpoint = REPO_ROOT / "enactive/evaluation/diagnostics/fixtures/smoke/checkpoint"
    monkeypatch.setenv("ENACTIVE_SARM_INIT_CHECKPOINT", str(checkpoint))
    path = expand_config_environment("${ENACTIVE_SARM_INIT_CHECKPOINT}") if environment_reference else str(checkpoint)
    validate_training_init(path, {"model_type": "tiny"}, config)
    with pytest.raises(ValueError, match="action_horizon"):
        validate_training_init(path, {"model_type": "tiny"}, {**config, "action_horizon": 8})
    assert not validate_data_config(config, repo=REPO_ROOT, strict_paths=True).errors
    normalized, kind = normalize_dataset_config(config)
    assert kind == "trajectory"
    assert normalized["action_horizon"] == config["action_horizon"]
    assert resolve_valid_action_dim_from_config(normalized) == 7
    assert normalized["datasets"][0]["image_views"] == VIEWS


def test_single_arm_shared_features_preserve_physical_and_padding_masks(tmp_path):
    from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter

    result = _build(_fixture(tmp_path / "data"))
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None, norm_stats=result.norm_stats, image_token_id=0, image_seq_len=1,
        image_size=16, prompt_collator_enabled=True,
    )
    adapted = adapter(result.train_dataset.components[0][0][2])
    mask = adapted["action_input"]["action_mask"].numpy()
    assert mask.shape == (1, 4, 32)
    assert mask[0, 0, :7].all()
    assert not mask[0, 1:].any() and not mask[..., 7:].any()
    assert adapted["action_input"]["state"].shape[-1] == 32
    result.train_dataset.clear_runtime_caches()


def test_joint_validation_follows_declared_contract_for_another_adapter_name(monkeypatch):
    from dataclasses import replace
    from enactive.core.config.validation import validate_data_config
    from enactive.data import adapters

    monkeypatch.setattr(adapters, "_ADAPTERS", dict(adapters._ADAPTERS))
    adapters.register_dataset_adapter(replace(get_dataset_adapter("joint_position_7d"), name="another_joint_layout"))
    config = _config(Path("dataset"))
    config.pop("trajectory_representation")
    config["datasets"][0].update(adapter="another_joint_layout", delta_action_mask=[False] * 14)
    codes = {issue.code for issue in validate_data_config(config, repo=REPO_ROOT).errors}
    assert {"data.joint_position_representation", "data.joint_position_delta_mask"}.issubset(codes)


def test_single_arm_absolute_and_environment_paths_are_checked(tmp_path, monkeypatch):
    from enactive.core.config.validation import validate_data_config

    missing = tmp_path / "missing_episode"
    monkeypatch.setenv("ENACTIVE_SARM_LEROBOT_DATASET", str(missing))
    for path in (str(missing), "${ENACTIVE_SARM_LEROBOT_DATASET}"):
        config = _config(Path("unused"))
        config["datasets"][0]["path"] = path
        report = validate_data_config(config, repo=REPO_ROOT, strict_paths=True)
        assert any(issue.code == "path.missing" for issue in report.errors)


def test_single_arm_public_facade_builds_registered_physical_reader(tmp_path):
    from enactive.data.vla import build_vla_data

    config = _fixture(tmp_path / "data")
    result = build_vla_data(
        config_path="unused.yaml", config_data=config,
        data_args=SimpleNamespace(memory_size=None, understander_memory_size=None, group_by_vla_length=False),
        training_args=SimpleNamespace(seed=42, eval_strategy="no"),
        traj_repr="absolute_target", resolved_inject_rel_pose_generator=False,
        world_size=1, rank=0, is_main_process=False,
    )
    sample = result.train_dataset[0]
    assert result.sample_contract == "joint_position_physical_v1"
    assert sample["state"].shape == (7,) and sample["actions"].shape == (4, 7)
    assert set(sample["rgb_views"]) == {"base", "left_wrist"}
    result.train_dataset.clear_runtime_caches()
