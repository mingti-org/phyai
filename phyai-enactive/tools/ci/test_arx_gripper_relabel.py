"""Offline gripper relabeling: preserve release timing and the source dataset."""

from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tools.data.relabel_arx_gripper_closure import PhaseParameters, grasp_phases, relabel, sha256


def trajectory():
    return np.concatenate([
        np.full(15, -.06), np.linspace(-.06, -1.3, 15), np.full(20, -1.3),
        np.linspace(-1.3, -.7, 12), np.full(45, -.7),
        np.linspace(-.7, -.76, 8), np.full(25, -.76),
        np.linspace(-.76, -1.3, 15), np.full(20, -1.3),
        np.linspace(-1.3, -.06, 12), np.full(15, -.06),
    ]).astype(np.float32)


def test_phase_detector_keeps_grip_through_small_adjustment_and_preserves_release():
    x = trajectory()
    phases = grasp_phases(x, 30, PhaseParameters())
    mask = np.zeros(len(x), dtype=bool)
    for start, stop in phases:
        mask[start:stop] = True
    assert len(phases) == 1
    assert mask[70:140].all()
    assert not mask[:50].any()  # Rest, approach, and opening remain unchanged.
    assert not mask[150:].any()  # Release and empty closing tail remain unchanged.


def test_phase_detector_handles_cropped_open_start_and_repeated_regrasp():
    x = np.concatenate([
        np.full(15, -1.2), np.linspace(-1.2, -.7, 10), np.full(35, -.7),
        np.linspace(-.7, -1.2, 12), np.full(15, -1.2),
        np.linspace(-1.2, -.75, 10), np.full(35, -.75),
        np.linspace(-.75, -1.2, 12), np.full(15, -1.2),
    ])
    phases = grasp_phases(x, 30, PhaseParameters())
    assert len(phases) == 2
    assert phases[0][0] <= 25 < 50 < phases[0][1]
    assert phases[0][1] < 72 < phases[1][0]
    assert phases[1][0] <= 100 < 125 < phases[1][1]


@pytest.mark.parametrize("position", [-.06, -.7, -1.2])
def test_static_feedback_does_not_invent_a_grasp(position):
    assert grasp_phases(np.full(101, position), 30, PhaseParameters()) == []


def test_empty_close_does_not_borrow_a_later_unrelated_holding_plateau():
    x = np.concatenate([
        np.full(15, -.06), np.linspace(-.06, -1.2, 10), np.full(15, -1.2),
        np.linspace(-1.2, -.06, 8), np.full(60, -.06),
        np.linspace(-.06, -.7, 8), np.full(45, -.7),
        np.linspace(-.7, -1.2, 12), np.full(15, -1.2),
    ])
    assert grasp_phases(x, 30, PhaseParameters()) == []


def stats(x):
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "q01": np.quantile(x, .01, axis=0).tolist(),
            "q99": np.quantile(x, .99, axis=0).tolist(), "count": [len(x)]}


def make_source(root: Path, *, dtype=np.float32, include_eef: bool = True):
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "videos/observation.images.head/chunk-000").mkdir(parents=True)
    q = trajectory()
    values = np.tile(np.arange(14, dtype=dtype), (len(q), 1))
    # Non-integer joint labels expose accidental FP64 -> FP32 conversion.
    values[:, 0] = 0.123456789012345 + np.arange(len(q)) * 1.0e-9
    values[:, 6] = q
    values[:, 13] = q
    eef = values.copy() + 100
    eef[:, [6, 13]] = values[:, [6, 13]]
    action_values = {"action": values, **({"action_eef": eef} if include_eef else {})}
    vectors = {**action_values, "observation.state": values, "observation.effort": values * .01}
    vector_type = pa.list_(pa.from_numpy_dtype(dtype), 14)
    table = pa.table({
        **{key: pa.array(value.tolist(), type=vector_type) for key, value in vectors.items()},
        "episode_index": np.zeros(len(q), dtype=np.int64),
        "frame_index": np.arange(len(q), dtype=np.int64), "index": np.arange(len(q), dtype=np.int64),
    })
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")
    original_stats = {key: stats(value.astype(np.float64)) for key, value in action_values.items()}
    (root / "meta/stats.json").write_text(json.dumps(original_stats))
    (root / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 30, "total_frames": len(q), "total_episodes": 1,
        "features": {
            key: {"shape": [14], "dtype": np.dtype(dtype).name, "names": [[
                f"{arm}.{joint}" for arm in ("left", "right")
                for joint in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
            ]]} for key in vectors
        },
    }))
    row = {"episode_index": 0, "length": len(q), "tasks": ["Unscrew the screw."]}
    for feature, data in original_stats.items():
        row.update({f"stats/{feature}/{key}": value for key, value in data.items()})
    pq.write_table(pa.Table.from_pylist([row]), root / "meta/episodes/chunk-000/file-000.parquet")
    (root / "videos/observation.images.head/chunk-000/file-000.mp4").write_bytes(b"opaque-video-bytes")
    return table


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("include_eef", [False, True])
def test_copy_relabels_only_gripper_targets_and_refreshes_both_stat_tables(tmp_path, dtype, include_eef):
    source, output = tmp_path / "source", tmp_path / "new_dataset"
    old = make_source(source, dtype=dtype, include_eef=include_eef)
    old_stats = json.loads((source / "meta/stats.json").read_text())
    fingerprints = {p.relative_to(source): sha256(p) for p in source.rglob("*") if p.is_file()}
    manifest = relabel(source, output)
    new = pq.read_table(output / "data/chunk-000/file-000.parquet")
    for path, digest in fingerprints.items():
        assert sha256(source / path) == digest
    for key in ("observation.state", "observation.effort", "episode_index", "frame_index", "index"):
        assert new[key].equals(old[key])
    other = [i for i in range(14) if i not in (6, 13)]
    global_stats = json.loads((output / "meta/stats.json").read_text())
    row = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet").to_pylist()[0]
    for key in old_stats:
        assert new.schema.field(key) == old.schema.field(key)
        a, b = np.asarray(old[key].to_pylist()), np.asarray(new[key].to_pylist())
        np.testing.assert_array_equal(a[:, other], b[:, other])
        assert np.all(b[70:140, [6, 13]] == 0)
        np.testing.assert_array_equal(a[150:], b[150:])
        for stat, result in stats(b).items():
            np.testing.assert_allclose(global_stats[key][stat], result)
            np.testing.assert_allclose(row[f"stats/{key}/{stat}"], result)
            if stat != "count":
                np.testing.assert_array_equal(
                    np.asarray(global_stats[key][stat])[other], np.asarray(old_stats[key][stat])[other],
                )
    video = Path("videos/observation.images.head/chunk-000/file-000.mp4")
    assert sha256(output / video) == fingerprints[video]
    assert (output / video).stat().st_ino != (source / video).stat().st_ino
    assert manifest["changed_frames_any_arm"] > 0
    assert manifest["action_dtypes"] == {key: np.dtype(dtype).name for key in old_stats}
    assert all(manifest["validation"].values())
    assert not output.with_name(output.name + ".incomplete").exists()
    with pytest.raises(FileExistsError):
        relabel(source, output)
    with pytest.raises(ValueError, match="separate"):
        relabel(source, source / "nested")


@pytest.mark.parametrize("key", ["observation.state", "action", "action_eef"])
def test_relabel_rejects_wrong_named_gripper_axes_before_copying(tmp_path, key):
    source, output = tmp_path / "source", tmp_path / "new_dataset"
    make_source(source)
    path = source / "meta/info.json"
    info = json.loads(path.read_text())
    names = info["features"][key]["names"][0]
    names[6], names[13] = names[13], names[6]
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="left/right grippers"):
        relabel(source, output)
    assert not output.with_name(output.name + ".incomplete").exists()


@pytest.mark.parametrize("key", ["observation.state", "action", "action_eef"])
def test_relabel_rejects_integer_physical_vectors_before_copying(tmp_path, key):
    source, output = tmp_path / "source", tmp_path / "new_dataset"
    table = make_source(source)
    values = np.asarray(table[key].to_pylist(), dtype=np.int32)
    index = table.schema.get_field_index(key)
    table = table.set_column(index, key, pa.array(values.tolist(), type=pa.list_(pa.int32(), 14)))
    pq.write_table(table, source / "data/chunk-000/file-000.parquet")
    with pytest.raises(ValueError, match="float32 or float64"):
        relabel(source, output)
    assert not output.with_name(output.name + ".incomplete").exists()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("shape", [13], r"shape \[14\]"), ("dtype", "float64", "metadata dtype")],
)
def test_relabel_rejects_inconsistent_feature_metadata_before_copying(tmp_path, field, value, error):
    source, output = tmp_path / "source", tmp_path / "new_dataset"
    make_source(source)
    path = source / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"]["action"][field] = value
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=error):
        relabel(source, output)
    assert not output.with_name(output.name + ".incomplete").exists()


def test_relabel_preserves_float32_storage_for_a_fractional_close_target(tmp_path):
    source, output = tmp_path / "source", tmp_path / "new_dataset"
    make_source(source)
    relabel(source, output, close_target=-0.1)
    result = pq.read_table(output / "data/chunk-000/file-000.parquet")
    assert result.schema.field("action").type.value_type == pa.float32()
    values = np.asarray(result["action"].to_pylist())
    np.testing.assert_array_equal(values[70:140, [6, 13]], np.float32(-0.1))
