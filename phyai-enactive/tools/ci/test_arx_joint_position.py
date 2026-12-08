"""Exercise the shipped ARX training profile through LeRobot and back to ROS targets."""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cli.core.config import load_yaml
from enactive.core.common.joint_action import joint_position_action_contract_from_metadata
from enactive.data.vla import build_vla_data
from enactive.runtime.simulator.arx_worker import build_joint_control_message
from tools.ci.test_joint_position_trajectory import _write_v3_fixture


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("image_layout", ["chw", "hwc", "nested_axes", "video_info", "unnamed_hwc"])
def test_arx_training_profile_preserves_negative_grippers_through_chunk_anchor(tmp_path, monkeypatch, image_layout):
    root = tmp_path / "arx_lerobot_v3"
    _write_v3_fixture(root, image_shape=(8, 12))
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["robot_type"] = "arx_x5_2025_bimanual"
    for feature in info["features"].values():
        if feature.get("dtype") != "video":
            continue
        if image_layout != "chw":
            feature["shape"] = [8, 12, 3]
            feature["names"] = ["height", "width", "channels"] if image_layout == "hwc" else None
        if image_layout == "nested_axes":
            feature["names"] = {"axes": [["height", "width", "channels"]]}
        if image_layout == "video_info":
            # Encoded video dimensions override stale shape and named axes.
            feature["shape"] = [3, 99, 101]
            feature["names"] = ["channels", "height", "width"]
            feature["info"] = {"video.width": 12, "video.height": 8, "video.channels": 3}
    names = [
        f"{arm}.{joint}"
        for arm in ("left", "right")
        for joint in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
    ]
    for key in ("observation.state", "action"):
        info["features"][key]["names"] = [names]
    info_path.write_text(json.dumps(info))
    state = np.full(14, 0.1, dtype=np.float32)
    state[[6, 13]] = [-1.0, -2.0]
    target = np.full(14, 0.12, dtype=np.float32)
    target[[6, 13]] = [-1.1, -2.1]
    for path in (root / "data").rglob("*.parquet"):
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row["observation.state"] = state.tolist()
            row["action"] = target.tolist()
        pq.write_table(pa.Table.from_pylist(rows), path)

    monkeypatch.setenv("ENACTIVE_ARX_DATASET", str(root))
    config = load_yaml(ROOT / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml")
    built = build_vla_data(
        config_path="unused.yaml",
        config_data=config,
        data_args=SimpleNamespace(memory_size=None, understander_memory_size=None, group_by_vla_length=False),
        training_args=SimpleNamespace(
            seed=42,
            output_dir=str(tmp_path / "output"),
            eval_strategy="no",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            world_size=1,
            process_index=0,
        ),
        traj_repr=config["trajectory_representation"],
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=False,
        inspect_sample=True,
    )
    assert built.sample_contract == "joint_position_physical_v1"
    assert built.checkpoint_metadata["joint_position"]["robot_type"] == "arx_x5_2025_bimanual"
    for view in built.checkpoint_metadata["joint_position"]["modalities"]["video"].values():
        assert view["resolution"] == [12, 8]
        assert view["channels"] == 3
    assert built.norm_stats["action"]["valid_dim"] == 14
    np.testing.assert_allclose(np.asarray(built.norm_stats["action"]["q01"])[[6, 13]], target[[6, 13]])
    sample = built.train_dataset[0]
    assert all(image.shape == (8, 12, 3) for image in sample["rgb_views"].values())
    assert sample["actions"].shape == (50, 14)
    np.testing.assert_allclose(sample["actions"][0, [0, 7]], [0.02, 0.02], atol=1e-7)
    np.testing.assert_array_equal(sample["actions"][0, [6, 13]], target[[6, 13]])
    contract = joint_position_action_contract_from_metadata(built.checkpoint_metadata)
    decoded = contract.to_absolute(sample["actions"], sample["state"])
    np.testing.assert_allclose(decoded, np.tile(target, (50, 1)), atol=1e-7)
    left = build_joint_control_message(decoded[0, :7], SimpleNamespace, np)
    right = build_joint_control_message(decoded[0, 7:], SimpleNamespace, np)
    assert left.joint_pos[6] == float(target[6])
    assert right.joint_pos[6] == float(target[13])
