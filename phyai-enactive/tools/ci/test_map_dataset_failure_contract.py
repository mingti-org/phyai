from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from enactive.data.trajectory.map import dataset as dataset_module
from enactive.data.trajectory.map.dataset import (
    LeRobotSingleDataset,
    _normalized_task_progress,
    _require_absolute_pose_stats,
)


def _bare_dataset(tmp_path: Path) -> LeRobotSingleDataset:
    dataset = object.__new__(LeRobotSingleDataset)
    dataset._dataset_path = tmp_path
    dataset._data_path_pattern = "episode.parquet"
    dataset._deltas = {}
    dataset.curr_traj_id = 1
    dataset.curr_traj_data = pd.DataFrame({"marker": ["old"]})
    dataset.get_episode_chunk = lambda _: 0
    (tmp_path / "episode.parquet").touch()
    return dataset


def test_failed_parquet_read_does_not_commit_partial_cache_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _bare_dataset(tmp_path)
    calls = 0

    def fail_read(_path: Path) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise OSError("transient read failure")

    monkeypatch.setattr(dataset_module.pd, "read_parquet", fail_read)

    with pytest.raises(OSError, match="transient"):
        dataset.get_trajectory_data(2)
    with pytest.raises(OSError, match="transient"):
        dataset.get_trajectory_data(2)

    assert calls == 2
    assert dataset.curr_traj_id == 1
    assert dataset.curr_traj_data.iloc[0]["marker"] == "old"


def test_enabled_discrete_action_target_propagates_invalid_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _bare_dataset(tmp_path)
    dataset._emit_discrete_action_target = True
    dataset._modality_keys = {}
    dataset.curr_traj_data = pd.DataFrame({"other": [[0.0, 0.0, 0.0, 0.0]]})
    dataset.get_trajectory_data = lambda _: dataset.curr_traj_data
    monkeypatch.setenv("ENACTIVE_EMIT_DISCRETE_ACTION_TARGET", "0")

    with pytest.raises(KeyError, match="observation.state"):
        dataset.get_step_data(1, 0)


def test_task_progress_reaches_one_at_the_final_frame() -> None:
    progress = _normalized_task_progress(
        dataset_module.np.asarray([0, 1, 3, 4, 8]),
        max_length=5,
    )

    dataset_module.np.testing.assert_allclose(progress, [0.0, 0.25, 0.75, 1.0, 1.0])
    dataset_module.np.testing.assert_allclose(
        _normalized_task_progress(dataset_module.np.asarray([0]), max_length=1),
        [1.0],
    )


def test_abs_pose_stats_never_fall_back_to_delta_pose(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="delta_pose statistics are not a valid substitute"):
        _require_absolute_pose_stats(None, tmp_path)
