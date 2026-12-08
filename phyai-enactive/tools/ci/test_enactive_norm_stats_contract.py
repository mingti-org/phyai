from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from enactive.data.trajectory.sharded.builder import (
    _build_expected_enactive_norm_stats_contract,
    _ensure_enactive_norm_stats_files,
    _enactive_norm_stats_from_dataset,
    _prepare_enactive_premerged_runtime_stats,
    _prepare_enactive_transform_metadata,
    _enactive_norm_stats_runtime_config_sha256,
    _enactive_norm_stats_contract_matches,
    _resolve_enactive_norm_stats_path,
    _resolve_enactive_norm_stats_workers,
    _resolve_sharded_trajectory_stats_workers,
    _enactive_stats_shard_count,
    ensure_sharded_trajectory_norm_stats_for_config,
)
from enactive.data.trajectory.sharded import norm_contract as norm_contract_module
from enactive.data.trajectory.sharded.factory import _resolve_dataset_type_config, load_config
from enactive.data.trajectory.sharded.norm_contract import (
    build_enactive_norm_stats_contract,
    norm_stats_contracts_match,
)
from enactive.data.trajectory.sharded.norm_audit import write_enactive_norm_stats_audit
from enactive.data.trajectory.sharded.scheduler import ShardScheduler
from enactive.data.trajectory.sharded.stats import (
    NORM_STATS_CONTRACT_PREFIX_BYTES,
    RunningStats,
    load_norm_stats,
    load_norm_stats_artifact,
    load_norm_stats_contract,
    save_norm_stats,
)
from enactive.data.trajectory.sharded.transforms import CanonicalSpatialTrajectoryTransform


def _write_dataset_metadata(dataset_path, *, episodes: str = '{"episode_index": 0, "length": 16}\n'):
    meta_dir = dataset_path / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "robot_type": "drone",
                "total_episodes": 1,
                "total_frames": 16,
                "fps": 10,
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(episodes, encoding="utf-8")
    return dataset_path


def _contract(dataset_path, **overrides):
    kwargs = {
        "dataset_path": dataset_path,
        "dataset_type": "HABITAT_POSE_ONLY",
        "trajectory_representation": "step_delta",
        "action_horizon": 16,
        "key_action_horizon": 16,
        "valid_action_dim": 4,
        "canonical_action_enabled": True,
        "canonical_target_path_length_m": 1.5,
        "decel_zone_m": 1.5,
        "dynamic_pose_window_enabled": False,
        "dynamic_max_window_frames": None,
        "stats_transform": "RelativePoseStatsTransform",
        "max_steps": 0,
        "seed": 42,
        "stats_shard_size": 256,
    }
    kwargs.update(overrides)
    return build_enactive_norm_stats_contract(**kwargs)


def _minimal_stats(count: int = 2):
    action_running = RunningStats()
    action_running.update(np.zeros((count, 16, 4), dtype=np.float32))
    action = action_running.get_statistics()
    action["_running_state"] = action_running.state_dict()
    state_running = RunningStats()
    state_running.update(np.zeros((count, 7), dtype=np.float32))
    state = state_running.get_statistics()
    state["_running_state"] = state_running.state_dict()
    return {"DRONE": {"action": action, "state": state}}


def _dataset_config(dataset_path, *, norm_stats_path=None):
    return SimpleNamespace(
        path=str(dataset_path),
        dataset_type="HABITAT_POSE_ONLY",
        key_action_horizon=16,
        norm_stats_path=(str(norm_stats_path) if norm_stats_path is not None else None),
        cot_source_key=None,
        decel_zone_m=None,
        traj_align_length_m=None,
        type=None,
        config=None,
    )


def _transform_metadata():
    return {
        "trajectory_representation": "step_delta",
        "action_horizon": 16,
        "valid_action_dim": 4,
        "canonical_action": {
            "enabled": True,
            "target_path_length_m": 1.5,
            "decel_zone_m": 1.5,
        },
    }


def _distributed_norm_stats_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    dataset_path: str,
    source_stats_path: str,
    output_dirs: list[str],
    mismatch_rank1_config: bool,
) -> None:
    os.environ["LOCAL_RANK"] = "0"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ds_cfg = _dataset_config(dataset_path, norm_stats_path=source_stats_path)
        enactive_cfg = SimpleNamespace(
            datasets=[ds_cfg],
            seed=43 if mismatch_rank1_config and rank == 1 else 42,
            shard_size=1,
        )
        kwargs = {
            "enactive_cfg": enactive_cfg,
            "transform_metadata": _transform_metadata(),
            "output_dir": output_dirs[rank],
            "is_main_process": rank == 0,
            "cache_dir": str(Path(output_dirs[rank]) / "cache"),
            "rank": rank,
            "world_size": world_size,
        }
        try:
            if rank == 0:
                audit = _ensure_enactive_norm_stats_files(**kwargs)
            else:
                with mock.patch(
                    "enactive.data.trajectory.sharded.builder._ensure_enactive_norm_stats_files_local",
                    side_effect=AssertionError("nonzero rank scanned source stats"),
                ):
                    audit = _ensure_enactive_norm_stats_files(**kwargs)
        except RuntimeError as exc:
            if not mismatch_rank1_config:
                raise
            assert "runtime config differs across ranks" in str(exc)
        else:
            assert not mismatch_rank1_config
            assert audit["merged_status"] == "published_node_local"
            assert Path(ds_cfg.norm_stats_path).is_relative_to(Path(output_dirs[rank]))
    finally:
        dist.destroy_process_group()


def test_identical_norm_stats_contracts_match(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")

    actual = _contract(dataset_path)
    expected = _contract(dataset_path)

    assert norm_stats_contracts_match(actual, expected) == (True, "ok")


def test_training_refuses_silently_unmerged_source_stats() -> None:
    train_dataset = SimpleNamespace(
        datasets=[
            SimpleNamespace(
                embodiment_id=0,
                _norm_stats=_minimal_stats(count=2)["DRONE"],
            ),
            SimpleNamespace(
                embodiment_id=0,
                _norm_stats=_minimal_stats(count=3)["DRONE"],
            ),
        ]
    )

    with pytest.raises(ValueError, match="silently use only the first dataset"):
        _enactive_norm_stats_from_dataset(train_dataset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trajectory_representation", "chunk_anchor"),
        ("action_horizon", 8),
        ("dataset_type", "POINTNAV_POSE_ONLY"),
        ("key_action_horizon", 8),
        ("canonical_action_enabled", False),
        ("canonical_target_path_length_m", 2.0),
        ("decel_zone_m", 0.0),
        ("dynamic_pose_window_enabled", True),
        ("dynamic_max_window_frames", 128),
        ("max_steps", 1024),
        ("stats_workers", 8),
        ("stats_shard_size", 512),
    ],
)
def test_norm_stats_contract_rejects_transform_or_algorithm_changes(
    tmp_path,
    field,
    value,
):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    actual = _contract(dataset_path)
    expected = _contract(dataset_path, **{field: value})

    matches, reason = norm_stats_contracts_match(actual, expected)

    assert not matches
    assert "digest differs" in reason


def test_norm_stats_contract_rejects_pipeline_version_change(tmp_path, monkeypatch):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    actual = _contract(dataset_path)
    monkeypatch.setattr(
        norm_contract_module,
        "ENACTIVE_NORM_STATS_PIPELINE_VERSION",
        "enactive_post_transform_norm_stats_v2",
    )
    expected = _contract(dataset_path)

    assert not norm_stats_contracts_match(actual, expected)[0]


def test_norm_stats_contract_rejects_source_identity_change(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    actual = _contract(dataset_path)
    (dataset_path / "meta" / "episodes.jsonl").write_text(
        '{"episode_index": 0, "length": 17}\n',
        encoding="utf-8",
    )
    expected = _contract(dataset_path)

    assert not norm_stats_contracts_match(actual, expected)[0]


def test_norm_stats_contract_rejects_parquet_manifest_change(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    parquet_path = dataset_path / "data" / "chunk-000" / "episode_000000.parquet"
    parquet_path.parent.mkdir(parents=True)
    parquet_path.write_bytes(b"pose-v1")
    actual = _contract(dataset_path)
    parquet_path.write_bytes(b"pose-version-two")
    expected = _contract(dataset_path)

    assert not norm_stats_contracts_match(actual, expected)[0]


def test_effective_default_decel_zone_is_recorded(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    metadata = _transform_metadata()
    metadata["canonical_action"].pop("decel_zone_m")

    contract = _build_expected_enactive_norm_stats_contract(
        _dataset_config(dataset_path),
        metadata,
        max_steps=0,
        seed=42,
    )

    assert contract["spec"]["decel_zone_m"] == 1.5
    assert contract["spec"]["canonical_target_path_length_m"] == 1.5


@pytest.mark.parametrize(
    ("source_options", "expected_zone"),
    [({}, 0.4), ({"decel_zone_m": 0.0}, 0.0)],
)
def test_source_enabled_alignment_uses_decel_zone_in_training_and_stats(
    tmp_path, source_options, expected_zone,
):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    raw = {
        "decel_zone_m": 0.4,
        "datasets": [{
            "adapter": "habitat_discrete_pose",
            "path": str(dataset_path),
            "traj_align_length_m": 1.5,
            **source_options,
        }],
    }
    config = load_config(raw)
    metadata = _prepare_enactive_transform_metadata(
        None, dataset_cfg=raw, enactive_cfg=config, traj_repr="step_delta",
        action_horizon=16, is_main_process=False,
    )
    source = config.datasets[0]
    dataset_type = _resolve_dataset_type_config(source, metadata)
    contract = _build_expected_enactive_norm_stats_contract(
        source, metadata, max_steps=0, seed=42,
    )

    assert contract["spec"]["decel_zone_m"] == expected_zone
    for transforms in (dataset_type.train_transforms, dataset_type.stats_transforms):
        (canonical,) = [item for item in transforms if isinstance(item, CanonicalSpatialTrajectoryTransform)]
        assert canonical.decel_zone_m == expected_zone


def test_auto_alignment_measures_unaligned_actions_with_a_source_auto_override(tmp_path):
    import pandas as pd

    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    parquet_path = dataset_path / "data" / "chunk-000" / "episode_000000.parquet"
    parquet_path.parent.mkdir(parents=True)
    poses = np.zeros((16, 7), dtype=np.float32)
    poses[:, 0] = np.arange(16) * 0.25
    poses[:, 6] = 1.0
    pd.DataFrame({"observation.state": list(poses)}).to_parquet(parquet_path)

    raw = {
        "traj_align_length_m": 0,
        "datasets": [{
            "adapter": "continuous_pose",
            "path": str(dataset_path),
            "traj_align_length_m": 0,
        }],
    }
    config = load_config(raw)
    metadata = _prepare_enactive_transform_metadata(
        None, dataset_cfg=raw, enactive_cfg=config, traj_repr="step_delta",
        action_horizon=4, is_main_process=False,
    )

    expected_arc = np.minimum(4, np.arange(16)) * 0.25
    assert metadata["canonical_action"]["target_path_length_m"] == pytest.approx(expected_arc.mean())


def test_enabled_canonical_stats_reject_missing_resolved_target(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    metadata = _transform_metadata()
    metadata["canonical_action"].pop("target_path_length_m")

    with pytest.raises(ValueError, match="must resolve target_path_length_m"):
        _build_expected_enactive_norm_stats_contract(
            _dataset_config(dataset_path),
            metadata,
            max_steps=0,
            seed=42,
        )

    enactive_cfg = SimpleNamespace(
        datasets=[_dataset_config(dataset_path)],
        seed=42,
        shard_size=256,
    )
    with pytest.raises(ValueError, match="must resolve target_path_length_m"):
        _enactive_norm_stats_runtime_config_sha256(
            enactive_cfg,
            metadata,
            max_steps=None,
            workers=None,
        )


def test_dataset_count_guard_fails_before_stats_computation(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "path": str(dataset_path),
                "adapter": "habitat_discrete_pose",
            }
        ],
    }

    with pytest.raises(ValueError, match="expected=2, actual=1"):
        ensure_sharded_trajectory_norm_stats_for_config(
            config,
            cache_dir=tmp_path / "cache",
            expected_datasets=2,
        )

    assert not (tmp_path / "cache").exists()


def test_chunk_anchor_stats_fail_before_cache_or_legacy_fallback(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    enactive_cfg = SimpleNamespace(
        datasets=[_dataset_config(dataset_path)],
        seed=42,
        shard_size=1,
    )
    metadata = _transform_metadata()
    metadata["trajectory_representation"] = "chunk_anchor"

    with pytest.raises(NotImplementedError, match="support only.*step_delta"):
        _ensure_enactive_norm_stats_files(
            enactive_cfg=enactive_cfg,
            transform_metadata=metadata,
            output_dir=tmp_path / "output",
            is_main_process=True,
        )

    assert not (tmp_path / "output").exists()


def test_legacy_stats_remain_loadable_but_have_no_contract(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "legacy.json"
    save_norm_stats(_minimal_stats(), stats_path)

    loaded = load_norm_stats(stats_path)

    assert loaded["DRONE"]["action"]["mean"].shape == (16, 4)
    assert load_norm_stats_contract(stats_path) is None

    expected = _build_expected_enactive_norm_stats_contract(
        _dataset_config(dataset_path),
        _transform_metadata(),
        max_steps=0,
        seed=42,
    )
    matches, reason = _enactive_norm_stats_contract_matches(stats_path, expected)
    assert not matches
    assert reason == "missing contract"


def test_missing_contract_scan_is_bounded_to_file_prefix(tmp_path):
    stats_path = tmp_path / "large-legacy.json"
    stats_path.write_text(
        '{"legacy":"' + ("x" * (NORM_STATS_CONTRACT_PREFIX_BYTES + 1024)) + '"}',
        encoding="utf-8",
    )

    assert load_norm_stats_contract(stats_path) is None


def test_explicit_legacy_stats_path_fails_closed_before_training(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "legacy.json"
    save_norm_stats(_minimal_stats(), stats_path)
    ds_cfg = _dataset_config(dataset_path, norm_stats_path=stats_path)
    enactive_cfg = SimpleNamespace(datasets=[ds_cfg], seed=42, shard_size=1)

    with pytest.raises(
        ValueError,
        match="Explicit norm_stats_path.*refusing to overwrite or continue",
    ):
        _ensure_enactive_norm_stats_files(
            enactive_cfg=enactive_cfg,
            transform_metadata=_transform_metadata(),
            output_dir=tmp_path / "output",
            is_main_process=True,
        )

    assert load_norm_stats(stats_path)["DRONE"]["action"]["count"] == 2


def test_explicit_contract_matched_stats_path_is_reused(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "stats.json"
    ds_cfg = _dataset_config(dataset_path, norm_stats_path=stats_path)
    expected = _build_expected_enactive_norm_stats_contract(
        ds_cfg,
        _transform_metadata(),
        max_steps=0,
        seed=42,
        workers=1,
        shard_size=1,
    )
    save_norm_stats(_minimal_stats(count=16), stats_path, contract=expected)
    enactive_cfg = SimpleNamespace(datasets=[ds_cfg], seed=42, shard_size=1)

    audit = _ensure_enactive_norm_stats_files(
        enactive_cfg=enactive_cfg,
        transform_metadata=_transform_metadata(),
        output_dir=tmp_path / "output",
        is_main_process=True,
    )

    assert audit["counts"]["initial_ready"] == 1
    assert audit["counts"]["existing"] == 1
    assert audit["counts"]["computed"] == 0
    assert audit["datasets"][0]["status"] == "existing"
    merged_path = audit["merged_norm_stats_path"]
    merged = load_norm_stats(merged_path)
    assert ds_cfg.norm_stats_path == merged_path
    assert merged["DRONE"]["action"]["count"] == 16
    assert "_running_state" not in merged["DRONE"]["action"]


def test_contract_match_rejects_partial_full_scan_count(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "stats.json"
    contract = _contract(dataset_path)
    save_norm_stats(_minimal_stats(count=2), stats_path, contract=contract)

    matches, reason = _enactive_norm_stats_contract_matches(
        stats_path,
        contract,
        expected_count=16,
    )

    assert not matches
    assert reason == "artifact action count=2, expected=16"


def test_worker_partition_count_is_independent_of_local_cpu_count(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    monkeypatch.delenv("ENACTIVE_NORM_STATS_WORKERS", raising=False)

    assert _resolve_enactive_norm_stats_workers(None) == 32

    monkeypatch.setenv("ENACTIVE_NORM_STATS_WORKERS", "12")
    assert _resolve_enactive_norm_stats_workers(None) == 12
    assert _resolve_enactive_norm_stats_workers(48) == 48


def test_premerged_checkpoint_stats_are_compacted_for_runtime(tmp_path):
    source = tmp_path / "checkpoint" / "normalization.json"
    save_norm_stats(_minimal_stats(count=16), source)

    compact = _prepare_enactive_premerged_runtime_stats(
        source,
        cache_dir=tmp_path / "cache",
        action_horizon=16,
        valid_action_dim=4,
    )
    loaded = load_norm_stats(compact)

    assert compact != source
    assert load_norm_stats_contract(compact) is not None
    assert "_running_state" not in loaded["DRONE"]["action"]


def test_global_rank0_broadcasts_stats_to_each_node_local_output(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    source_stats_path = tmp_path / "source-stats.json"
    ds_cfg = _dataset_config(dataset_path, norm_stats_path=source_stats_path)
    contract = _build_expected_enactive_norm_stats_contract(
        ds_cfg,
        _transform_metadata(),
        max_steps=0,
        seed=42,
        workers=1,
        shard_size=1,
    )
    save_norm_stats(_minimal_stats(count=16), source_stats_path, contract=contract)

    rendezvous = tmp_path / "norm-stats-rendezvous"
    output_dirs = [str(tmp_path / "node0"), str(tmp_path / "node1")]
    mp.spawn(
        _distributed_norm_stats_worker,
        args=(
            2,
            str(rendezvous),
            str(dataset_path),
            str(source_stats_path),
            output_dirs,
            False,
        ),
        nprocs=2,
        join=True,
    )

    paths = [
        next((Path(output) / "enactive_norm_stats_runtime").rglob("*.json"))
        for output in output_dirs
    ]
    assert paths[0] != paths[1]
    assert json.loads(paths[0].read_text()) == json.loads(paths[1].read_text())
    assert load_norm_stats_contract(paths[0]) == load_norm_stats_contract(paths[1])


def test_distributed_config_mismatch_fails_all_ranks_without_hanging(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    source_stats_path = tmp_path / "source-stats.json"
    ds_cfg = _dataset_config(dataset_path, norm_stats_path=source_stats_path)
    contract = _build_expected_enactive_norm_stats_contract(
        ds_cfg,
        _transform_metadata(),
        max_steps=0,
        seed=42,
        workers=1,
        shard_size=1,
    )
    save_norm_stats(_minimal_stats(count=16), source_stats_path, contract=contract)

    mp.spawn(
        _distributed_norm_stats_worker,
        args=(
            2,
            str(tmp_path / "mismatch-rendezvous"),
            str(dataset_path),
            str(source_stats_path),
            [str(tmp_path / "node0"), str(tmp_path / "node1")],
            True,
        ),
        nprocs=2,
        join=True,
    )


def test_stats_workers_are_capped_to_unique_scheduler_shards(tmp_path):
    lengths = np.asarray([67, 150, 192, 190, 368, 404, 399, 461])
    episodes = "".join(
        json.dumps(
            {
                "episode_index": index + 1,
                "length": int(length),
            }
        )
        + "\n"
        for index, length in enumerate(lengths)
    )
    dataset_path = _write_dataset_metadata(tmp_path / "dataset", episodes=episodes)

    assert _enactive_stats_shard_count(lengths, shard_size=256) == 7
    assert (
        _resolve_sharded_trajectory_stats_workers(
            dataset_path,
            shard_size=256,
            requested_workers=32,
        )
        == 7
    )

    worker_pairs = []
    for rank in range(7):
        scheduler = ShardScheduler(
            lengths,
            shard_size=256,
            shuffle=False,
            rank=rank,
            world_size=7,
        )
        worker_pairs.extend(
            pair for shard in scheduler.worker_shards() for pair in shard
        )
    assert len(worker_pairs) == int(lengths.sum())
    assert len(set(worker_pairs)) == int(lengths.sum())


def test_training_scheduler_pads_only_the_distributed_tail() -> None:
    lengths = np.asarray([3, 4, 5])
    rank_pairs = []
    padding = 0
    for rank in range(5):
        scheduler = ShardScheduler(
            lengths,
            shard_size=4,
            shuffle=False,
            rank=rank,
            world_size=5,
            pad_across_ranks=True,
        )
        pairs = [pair for shard in scheduler.worker_shards() for pair in shard]
        assert len(pairs) == scheduler.rank_epoch_size == 3
        padding += scheduler.padding_size
        rank_pairs.extend(pairs)

    assert padding == 3
    assert len(rank_pairs) == 15
    assert len(set(rank_pairs)) == int(lengths.sum()) == 12


def test_stop_step_selection_shards_each_episode_final_step_once():
    lengths = np.asarray([3, 5, 2, 4])
    pairs = []

    for rank in range(2):
        scheduler = ShardScheduler(
            lengths,
            shard_size=6,
            shuffle=False,
            rank=rank,
            world_size=2,
            step_selection="stop",
        )
        assert scheduler.global_epoch_size == len(lengths)
        pairs.extend(pair for shard in scheduler.worker_shards() for pair in shard)

    assert sorted(pairs) == [(0, 2), (1, 4), (2, 1), (3, 3)]
    assert len(set(pairs)) == len(lengths)


def test_sample_fraction_selects_one_fixed_global_subset_before_rank_sharding():
    lengths = np.asarray([3, 5, 2, 4])
    epoch_sets = []

    for epoch in (0, 3):
        pairs = []
        for rank in range(2):
            scheduler = ShardScheduler(
                lengths,
                shard_size=4,
                shuffle=True,
                seed=17,
                rank=rank,
                world_size=2,
                sample_fraction=0.5,
            )
            scheduler.set_epoch(epoch)
            assert scheduler.raw_global_epoch_size == 14
            assert scheduler.global_epoch_size == 7
            pairs.extend(pair for shard in scheduler.worker_shards() for pair in shard)
        assert len(pairs) == len(set(pairs)) == 7
        epoch_sets.append(set(pairs))

    assert epoch_sets[0] == epoch_sets[1]


def test_automatic_cache_path_is_contract_addressed_and_outside_dataset(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    ds_cfg = _dataset_config(dataset_path)
    cache_dir = tmp_path / "independent-cache"
    current = _contract(dataset_path)
    changed = _contract(dataset_path, decel_zone_m=0.0)

    current_path = _resolve_enactive_norm_stats_path(
        ds_cfg,
        tmp_path / "output",
        16,
        expected_contract=current,
        cache_dir=cache_dir,
    )
    changed_path = _resolve_enactive_norm_stats_path(
        ds_cfg,
        tmp_path / "output",
        16,
        expected_contract=changed,
        cache_dir=cache_dir,
    )

    assert current_path.is_relative_to(cache_dir)
    assert not current_path.is_relative_to(dataset_path)
    assert current["sha256"] in current_path.parts
    assert changed["sha256"] in changed_path.parts
    assert current_path != changed_path


def test_contract_sidecar_round_trip_does_not_leak_into_stats(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "stats.json"
    contract = _contract(dataset_path)
    save_norm_stats(_minimal_stats(), stats_path, contract=contract)

    loaded = load_norm_stats(stats_path)

    assert set(loaded) == {"DRONE"}
    assert load_norm_stats_artifact(stats_path)["complete"] is True
    assert load_norm_stats_contract(stats_path) == contract
    assert norm_stats_contracts_match(load_norm_stats_contract(stats_path), contract)[0]


def test_tampered_contract_is_rejected_even_if_spec_is_unchanged(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    expected = _contract(dataset_path)
    tampered = copy.deepcopy(expected)
    tampered["sha256"] = "0" * 64

    matches, reason = norm_stats_contracts_match(tampered, expected)

    assert not matches
    assert "sha256 mismatch" in reason


def test_contract_match_rejects_missing_trailing_completion_marker(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "stats.json"
    contract = _contract(dataset_path)
    save_norm_stats(_minimal_stats(), stats_path, contract=contract)
    payload = stats_path.read_bytes()
    marker = b'"__enactive_norm_stats_artifact__"'
    stats_path.write_bytes(payload[: payload.rfind(marker)])

    matches, reason = _enactive_norm_stats_contract_matches(stats_path, contract)

    assert not matches
    assert reason == "missing trailing artifact marker"


def test_contract_match_rejects_wrong_action_payload_shape(tmp_path):
    dataset_path = _write_dataset_metadata(tmp_path / "dataset")
    stats_path = tmp_path / "stats.json"
    contract = _contract(dataset_path)
    running = RunningStats()
    running.update(np.zeros((2, 8, 4), dtype=np.float32))
    action = running.get_statistics()
    action["_running_state"] = running.state_dict()
    save_norm_stats({"DRONE": {"action": action}}, stats_path, contract=contract)

    matches, reason = _enactive_norm_stats_contract_matches(stats_path, contract)

    assert not matches
    assert "action shape=[8, 4], expected=[16, 4]" in reason


def _running_action_stats(yaw_values):
    values = np.zeros((len(yaw_values), 16, 4), dtype=np.float64)
    values[:, :, 3] = np.asarray(yaw_values, dtype=np.float64)[:, None]
    running = RunningStats()
    running.update(values)
    result = running.get_statistics()
    result["_running_state"] = running.state_dict()
    return {"DRONE": {"action": result}}


def test_audit_merges_training_stats_and_reports_pointnav_count_mismatch(tmp_path):
    habitat_path = _write_dataset_metadata(tmp_path / "habitat")
    pointnav_path = _write_dataset_metadata(tmp_path / "pointnav")
    habitat_stats = tmp_path / "cache" / "habitat.json"
    pointnav_stats = tmp_path / "cache" / "pointnav.json"
    habitat_contract = _contract(habitat_path)
    pointnav_contract = _contract(
        pointnav_path,
        dataset_type="POINT_NAV_POSE_ONLY",
    )
    save_norm_stats(
        _running_action_stats([-2.0, 2.0]),
        habitat_stats,
        contract=habitat_contract,
    )
    save_norm_stats(
        _running_action_stats([-10.0, 0.0, 10.0]),
        pointnav_stats,
        contract=pointnav_contract,
    )
    audit = {
        "cache_dir": str(tmp_path / "cache"),
        "action_horizon": 16,
        "max_steps": 0,
        "counts": {"datasets": 2, "computed": 2, "existing": 0},
        "datasets": [
            {
                "dataset_path": str(habitat_path),
                "dataset_type": "HABITAT_POSE_ONLY",
                "expected_count": 16,
                "norm_stats_path": str(habitat_stats),
                "contract_sha256": habitat_contract["sha256"],
                "contract": habitat_contract,
                "status": "computed",
                "processed_steps": 2,
            },
            {
                "dataset_path": str(pointnav_path),
                "dataset_type": "POINT_NAV_POSE_ONLY",
                "expected_count": 16,
                "norm_stats_path": str(pointnav_stats),
                "contract_sha256": pointnav_contract["sha256"],
                "contract": pointnav_contract,
                "status": "computed",
                "processed_steps": 3,
            },
        ],
    }

    summary = write_enactive_norm_stats_audit(
        audit,
        tmp_path / "audit",
        config_path="mixed.yaml",
    )

    assert summary["merged_action_count"] == 5
    assert len(summary["yaw_by_horizon"]) == 16
    assert summary["yaw_across_horizons"]["q01_min_deg"] < 0
    assert summary["yaw_across_horizons"]["q99_max_deg"] > 0
    assert summary["pointnav_dataset_count"] == 1
    assert summary["pointnav_count_anomaly_count"] == 1
    assert set(summary["pointnav_count_anomalies"][0]["abnormal_reasons"]) == {
        "expected_count",
        "episode_length_sum",
        "info_total_frames",
    }
    assert (tmp_path / "audit" / "manifest.json").is_file()
    assert (tmp_path / "audit" / "summary.json").is_file()
    assert (tmp_path / "audit" / "merged_enactive_norm_stats.json").is_file()
