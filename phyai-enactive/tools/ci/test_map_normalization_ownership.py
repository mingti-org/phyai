"""Resolved map transforms own statistics, independent of old/shared caches."""
from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from torch.utils.data import Dataset

from enactive.data import adapters
from enactive.data.trajectory.map import builder, norm_stats
from enactive.data.trajectory.map.post_transform_action_stats import (
    canonical_post_transform_action_stats_path,
    get_or_compute_canonical_post_transform_action_stats,
)
from enactive.data.trajectory.map.schema import DatasetMetadata


def _metadata():
    stats = {"min": [-1.] * 4, "max": [1.] * 4, "q01": [-1.] * 4, "q99": [1.] * 4,
             "mean": [0.] * 4, "std": [1.] * 4}
    modality = {"absolute": False, "shape": [4], "continuous": True}
    return DatasetMetadata.model_validate({
        "embodiment_tag": "drone",
        "statistics": {"action": {"delta_pose": stats}, "state": {"drone": stats}},
        "modalities": {
            "video": {"ego_view": {"resolution": [480, 270], "channels": 3, "fps": 20}},
            "action": {"delta_pose": modality, "farthest_point": modality},
            "state": {"drone": modality},
        },
    })


@pytest.fixture
def trajectory(tmp_path):
    (tmp_path / "meta").mkdir()
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    poses = np.zeros((24, 4), dtype=np.float64)
    poses[:, 0] = np.arange(24) * .25
    actions = np.zeros_like(poses)
    actions[:, 0] = .25
    pd.DataFrame({"observation.state": list(poses), "action": list(actions)}).to_parquet(data / "episode_000000.parquet")
    (tmp_path / "meta" / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 24}) + "\n")
    (tmp_path / "meta" / "info.json").write_text(json.dumps({
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", "chunks_size": 1000,
    }))
    return tmp_path


class _MetadataDataset(Dataset):
    """Skip image decoding while exercising the real transform/statistics preparation."""
    def __init__(self, *, dataset_path, transforms, emit_discrete_action_target=False, **kwargs):
        self.dataset_path = Path(dataset_path)
        self.metadata = _metadata()
        self.tag = "drone"
        self.transforms = transforms
        self.emit_discrete_action_target = emit_discrete_action_target
        for transform in transforms.transforms:
            prepare = getattr(transform, "prepare_dataset", None)
            if prepare is not None:
                prepare(self)
        self.set_transforms_metadata(self.metadata)

    def set_transforms_metadata(self, metadata):
        self.transforms.set_metadata(metadata)

    def __len__(self):
        return 24

    def __getitem__(self, index):
        return {"index": index}


def _build(monkeypatch, trajectory, *, horizon, global_target, sources, emit_discrete_action_target=False):
    monkeypatch.setattr(builder, "LeRobotSingleDataset", _MetadataDataset)
    monkeypatch.setattr(norm_stats, "_get_traj_stats_for_dataset", lambda _: {"min": [0.] * 4, "max": [1.] * 4})
    return builder.build_map_trajectory_data(
        raw_dataset_list=[{"path": str(trajectory), "config": "enactive_n1_minti", **source} for source in sources],
        data_args=SimpleNamespace(understander_memory_size=1, memory_size=1, memory_step=1, goal_step=1, group_by_vla_length=False),
        training_args=SimpleNamespace(seed=42, eval_strategy="no"),
        traj_repr="step_delta", action_horizon=horizon, world_size=1, rank=0,
        is_main_process=False, inspect_sample=False, emit_discrete_action_target=emit_discrete_action_target,
        canonical_action_config=None if global_target is None else {"enabled": True, "target_path_length_m": global_target},
    )


def test_stale_canonical_sidecar_does_not_override_disabled_transform(monkeypatch, trajectory):
    stale = trajectory / "meta" / "post_transform_action_stats_canonical.json"
    stale.write_text(json.dumps({"version": 1, "action": {"delta_pose": {"min": [-9.] * 4, "max": [9.] * 4}}}))
    get_or_compute_canonical_post_transform_action_stats(trajectory, action_horizon=2, target_path_length_m=3.)
    result = _build(monkeypatch, trajectory, horizon=2, global_target=2., sources=[{"traj_align_length_m": -1}])
    assert result.norm_stats["action"]["max"] == [1.] * 4
    assert result.norm_stats["action"]["q99"] == [1.] * 4


def test_source_specific_targets_survive_builder_aggregation(monkeypatch, trajectory):
    # Different online history targets cannot share one policy checkpoint, but
    # data preparation and aggregation must retain each resolved source's stats.
    sources = [
        _build(monkeypatch, trajectory, horizon=2, global_target=1.5,
               sources=[{"traj_align_length_m": target}]).train_dataset
        for target in (1., 3.)
    ]
    merged = norm_stats.build_norm_stats_from_dataset(SimpleNamespace(datasets=sources))
    assert [float(source.metadata.statistics.action["delta_pose"].max[0]) for source in sources] == pytest.approx([.5, 1.5])
    assert merged["action"]["max"][0] == pytest.approx(1.5)
    assert not canonical_post_transform_action_stats_path(trajectory, action_horizon=2, target_path_length_m=1.5).exists()


def test_mixture_uses_source_override_stats_instead_of_global_default(monkeypatch, trajectory):
    result = _build(monkeypatch, trajectory, horizon=2, global_target=1.5, sources=[
        {"traj_align_length_m": 1.}, {"traj_align_length_m": 1.},
    ])
    assert len(result.train_dataset.datasets) == 2
    assert result.norm_stats["action"]["max"][0] == pytest.approx(.5)
    assert result.canonical_history_target_path_length_m == 1.


def test_source_can_enable_canonical_without_a_global_target(monkeypatch, trajectory):
    result = _build(monkeypatch, trajectory, horizon=4, global_target=None, sources=[{"traj_align_length_m": 2.}])
    assert result.norm_stats["action"]["max"][0] == pytest.approx(.5)


def test_canonical_horizons_have_independent_caches_and_rank_readers(monkeypatch, trajectory):
    first = get_or_compute_canonical_post_transform_action_stats(trajectory, action_horizon=2, target_path_length_m=2.)
    second = get_or_compute_canonical_post_transform_action_stats(trajectory, action_horizon=4, target_path_length_m=2.)
    assert first["action"]["delta_pose"]["max"][0] == pytest.approx(1.)
    assert second["action"]["delta_pose"]["max"][0] == pytest.approx(.5)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    # Rank 0 can finish both recipes before rank 1 reaches the first one.
    again = get_or_compute_canonical_post_transform_action_stats(
        trajectory, action_horizon=2, target_path_length_m=2., wait_timeout_sec=0,
    )
    assert again == first


@pytest.mark.parametrize("requested, supported", [(True, True), (True, False), (False, True)])
def test_registered_adapter_capability_controls_discrete_targets(monkeypatch, trajectory, requested, supported):
    name = "registered_pose_source"
    spec = replace(adapters.get_dataset_adapter("enactive_n1_minti"), name=name, supports_discrete_action_target=supported)
    monkeypatch.setitem(adapters._ADAPTERS, name, spec)
    result = _build(monkeypatch, trajectory, horizon=2, global_target=None, sources=[{"config": name}],
                    emit_discrete_action_target=requested)
    assert result.train_dataset.emit_discrete_action_target is (requested and supported)


def test_state_stats_use_prepared_metadata_and_preserve_optional_state(monkeypatch, trajectory):
    metadata = _metadata()
    dataset = SimpleNamespace(dataset_path=trajectory, metadata=metadata)
    (trajectory / "meta" / "stats.json").write_text(json.dumps({"state": {"min": [-9.], "max": [9.]}}))
    assert norm_stats._load_state_stats_for_dataset(dataset) == ([-1.] * 4, [1.] * 4)
    metadata.statistics.state.clear()
    monkeypatch.setattr(norm_stats, "_get_traj_stats_for_dataset", lambda _: {"min": [0.] * 4, "max": [1.] * 4})
    assert norm_stats.build_norm_stats_from_dataset(dataset) is None
    assert "state" not in norm_stats.build_norm_stats_from_dataset(dataset, require_state=False)


def test_concurrent_canonical_cache_misses_compute_once(monkeypatch, trajectory):
    from enactive.data.trajectory.map import post_transform_action_stats as cache
    compute = cache.compute_canonical_post_transform_action_stats
    calls = []
    barrier = Barrier(2)

    def tracked_compute(**kwargs):
        calls.append(kwargs)
        return compute(**kwargs)

    def read():
        barrier.wait(timeout=5)
        return cache.get_or_compute_canonical_post_transform_action_stats(
            trajectory, action_horizon=2, target_path_length_m=2.,
        )

    monkeypatch.setattr(cache, "compute_canonical_post_transform_action_stats", tracked_compute)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = list(workers.map(lambda _: read(), range(2)))
    assert first == second
    assert len(calls) == 1


def test_ce_cache_separates_action_and_key_action_horizons(monkeypatch, trajectory):
    from enactive.data.trajectory.map.transform import post_transform_stats as cache
    calls = []

    def compute(**kwargs):
        calls.append((kwargs["action_horizon"], kwargs["key_action_horizon"]))
        return {"version": 1, "transform": "ce_action_interpolate_v1", "action": {}, "path_xy": {},
                "window_size": kwargs["action_horizon"], "key_action_horizon": kwargs["key_action_horizon"]}

    monkeypatch.setattr(cache, "compute_post_transform_action_stats_for_ce", compute)
    for horizon, key_horizon in ((2, 2), (4, 2), (2, 3)):
        cache.get_or_compute_post_transform_action_stats_for_ce(trajectory, horizon, key_horizon)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    cached = cache.get_or_compute_post_transform_action_stats_for_ce(trajectory, 2, 2, wait_timeout_sec=0)
    assert cached["window_size"] == 2
    assert cached["key_action_horizon"] == 2
    assert calls == [(2, 2), (4, 2), (2, 3)]


def test_ce_statistics_reader_uses_requested_raw_key_horizon(monkeypatch, trajectory):
    from enactive.data.trajectory.map.transform import post_transform_stats as stats
    monkeypatch.setattr(stats, "LeRobotSingleDataset", lambda **kwargs: SimpleNamespace(**kwargs))
    dataset = stats._build_action_only_ce_dataset(trajectory, False, action_horizon=4, key_action_horizon=3)
    indices = dataset.modality_configs["action"].delta_indices.get_indices("action", "delta_pose", 12, 24)
    assert indices[:6].tolist() == [9, 10, 11, 12, 13, 14]
    assert len(indices) == 7  # three history, three future, one goal anchor


def test_auto_canonical_target_uses_registered_config_key_horizon(monkeypatch, trajectory):
    from enactive.data.trajectory.map import post_transform_action_stats as stats
    from enactive.data.trajectory.map.transform import post_transform_stats as ce
    calls = []
    monkeypatch.setattr(ce, "get_or_compute_post_transform_action_stats_for_ce", lambda **kwargs: calls.append(kwargs) or {})
    stats.get_or_compute_post_transform_action_stats_for_config(
        dataset_path=trajectory, config_name="enactive_ce", action_horizon=16,
    )
    assert calls[0]["key_action_horizon"] == 8


def test_identity_window_cache_keeps_different_horizons(monkeypatch, trajectory):
    from enactive.data.trajectory.map import post_transform_action_stats as stats
    first = stats.get_or_compute_identity_window_post_transform_action_stats(trajectory, action_horizon=2)
    second = stats.get_or_compute_identity_window_post_transform_action_stats(trajectory, action_horizon=4)
    assert first["path_xy"]["p50"] == pytest.approx(.5)
    assert second["path_xy"]["p50"] == pytest.approx(1.)
    monkeypatch.setattr(stats, "compute_identity_window_post_transform_action_stats", lambda **kwargs: pytest.fail("cache was overwritten"))
    assert stats.get_or_compute_identity_window_post_transform_action_stats(trajectory, action_horizon=2) == first


def test_metadata_export_uses_resolved_source_transform_and_replaces_stale_output(monkeypatch, trajectory):
    from tools.data.save_metadata import export_metadata
    monkeypatch.setattr(builder, "LeRobotSingleDataset", _MetadataDataset)
    monkeypatch.setattr(norm_stats, "_get_traj_stats_for_dataset", lambda _: {"min": [0.] * 4, "max": [1.] * 4})
    config = trajectory / "data.yaml"
    config.write_text(json.dumps({
        "action_horizon": 2, "traj_align_length_m": 2.,
        "datasets": [{"adapter": "enactive_n1_minti", "path": str(trajectory), "traj_align_length_m": 1.}],
    }))
    model_config = trajectory / "model.yaml"
    model_config.write_text(json.dumps({"model": {"visual_memory": {
        "type": "native", "history": {
            "num_frames": 2, "views": ["front"], "sampling": {"mode": "latest"},
        },
    }}}))
    destination = trajectory / "export"
    destination.mkdir()
    (destination / "metadata.json").write_text(json.dumps({"stale_source": {}}))
    output = export_metadata(config, destination, model_config_path=model_config)
    metadata = json.loads(output.read_text())
    assert "stale_source" not in metadata
    assert metadata["drone"]["statistics"]["action"]["delta_pose"]["max"][0] == pytest.approx(.5)

    model_config.write_text(json.dumps({"model": {"visual_memory": {"type": "native"}}}))
    with pytest.raises(ValueError, match="require explicit model.visual_memory.history"):
        export_metadata(config, destination, model_config_path=model_config)
    assert json.loads(output.read_text()) == metadata
