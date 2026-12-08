"""Explicit anchors select samples without truncating raw episode context."""

from __future__ import annotations

import json
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from accelerate import skip_first_batches
from torch.utils.data import DataLoader

from enactive.core.config.validation import validate_data_config
from enactive.data.adapters import validate_dataset_source
from enactive.data.trajectory.sharded import builder, traj_stats
from enactive.data.trajectory.sharded.data_types._pose_common import dynamic_pose_window_indices
from enactive.data.trajectory.sharded.dataset import MixtureDataset, ShardedEpisodeDataset
from enactive.data.trajectory.sharded.embodiments import EmbodimentId
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.factory import load_config
from enactive.data.trajectory.sharded.scheduler import ShardScheduler
from enactive.data.trajectory.sharded.stats import RunningStats
from enactive.data.trajectory.sharded.step_extractor import (
    FieldExtractor,
    FieldSpec,
    ebbinghaus,
    offset,
    understander_sampling_indices,
)
from enactive.data.trajectory.sharded.step_index import load_step_index, selected_step_count, step_index_identity
from tools.ci.test_batch_mixing_memory import RecordingLoader, RecordingTransform, extract
from tools.ci.test_fast_resume import build as resume_loader


def save_index(path, lengths, pairs):
    np.savez(path, anchors=np.asarray(pairs), episode_lengths=np.asarray(lengths))
    return str(path)


def dataset_fixture(tmp_path, lengths=(12, 11)):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "chunks_size": 1000, "fps": 10,
            "total_episodes": len(lengths), "total_frames": sum(lengths),
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": i, "length": n}) + "\n" for i, n in enumerate(lengths)))
    (root / "data/chunk-000").mkdir(parents=True)
    for i, n in enumerate(lengths):
        states = np.zeros((n, 4), dtype=np.float32)
        states[:, 0] = 100 * i + np.arange(n)
        pd.DataFrame({"observation.state": list(states)}).to_parquet(
            root / f"data/chunk-000/episode_{i:06d}.parquet")
    return root


def test_rank_and_worker_partitions_cover_exact_anchors_across_epochs(tmp_path, monkeypatch):
    lengths = np.array([9, 12, 5, 19, 8])
    pairs = [(e, t) for e, n in enumerate(lengths) for t in range(n // 2, n)]
    path = save_index(tmp_path / "anchors.npz", lengths, pairs)
    for epoch in (0, 3):
        seen = []
        for rank in range(3):
            scheduler = ShardScheduler(lengths, shard_size=5, rank=rank, world_size=3,
                                       step_index_path=path, pad_across_ranks=False)
            scheduler.set_epoch(epoch)
            assert scheduler.raw_global_epoch_size == scheduler.global_epoch_size == len(pairs)
            for worker in range(2):
                monkeypatch.setattr("enactive.data.trajectory.sharded.scheduler.get_worker_info",
                                    lambda worker=worker: SimpleNamespace(id=worker, num_workers=2))
                seen.extend(pair for shard in scheduler.worker_shards() for pair in shard)
        assert sorted(seen) == pairs


@pytest.mark.parametrize("pairs", [
    [], [[0, 1, 2]], [[0.0, 1.0]], [[True, False]], [[-1, 0]], [[1, 0]],
    [[0, -1]], [[0, 3]], [[0, 1], [0, 1]], [[0, 2], [0, 1]],
])
def test_invalid_anchor_shape_type_bounds_or_order_is_rejected(tmp_path, pairs):
    path = save_index(tmp_path / "invalid.npz", [3], pairs)
    with pytest.raises(ValueError, match="step_index"):
        load_step_index(path, np.array([3]))


def test_index_binds_integer_source_lengths_and_exact_arrays(tmp_path):
    for lengths in ([4], [3.0], [[3]]):
        path = save_index(tmp_path / "invalid.npz", lengths, [[0, 1]])
        with pytest.raises(ValueError, match="episode lengths"):
            load_step_index(path, np.array([3]))
    path = tmp_path / "extra.npz"
    np.savez(path, anchors=[[0, 1]], episode_lengths=[3], ignored=[1])
    with pytest.raises(ValueError, match="requires anchors and episode_lengths"):
        load_step_index(path, np.array([3]))


def test_public_source_and_factory_accept_only_explicit_anchor_selection(tmp_path):
    path = save_index(tmp_path / "anchors.npz", [3], [[0, 1]])
    source = {"adapter": "habitat_discrete_pose", "path": str(tmp_path), "step_index_path": path}
    assert validate_dataset_source(source).builder == "canonical_sharded"
    config = load_config({"datasets": [source]})
    assert config.datasets[0].step_index_path == path
    report = validate_data_config({"datasets": [source]}, repo=tmp_path)
    assert not any(issue.code in {"data.source", "data.step_index_path", "path.missing"} for issue in report.errors)
    for changes in ({"sample_fraction": .5}, {"step_selection": "stop"}, {"step_index_path": " "},
                    {"step_index_path": False}, {"step_index_path": None}):
        with pytest.raises(ValueError, match="step_index"):
            load_config({"datasets": [{**source, **changes}]})
    for kwargs in ({"sample_fraction": .5}, {"step_selection": "stop"}):
        with pytest.raises(ValueError, match="step_index"):
            ShardScheduler(np.array([3]), step_index_path=path, **kwargs)


@pytest.mark.parametrize(
    ("callback", "expected"),
    [
        (offset([-4, 0, 11]), [-1, 3, 14]),
        (ebbinghaus(4, k=1.0), [0, 1, 2, 3]),
        (understander_sampling_indices(3, config="latest"), [0, 2, 3]),
    ],
    ids=["offset", "ebbinghaus", "understander"],
)
def test_sharded_index_callback_survives_worker_serialization(callback, expected):
    restored = ForkingPickler.loads(ForkingPickler.dumps(callback))
    assert restored(step_index=3, L=12) == expected


@pytest.mark.parametrize("workers", [0, 1])
def test_selected_anchor_reads_unselected_history_and_future(tmp_path, workers):
    root = dataset_fixture(tmp_path)
    path = save_index(tmp_path / "anchors.npz", [12, 11], [[0, 3], [1, 7]])
    history = understander_sampling_indices(3, config={"mode": "arc_ebbinghaus", "k": 0.0})
    extractor = FieldExtractor(
        [
            FieldSpec("context", "observation.state", offset([-2, 0, 3])),
            FieldSpec("history", "observation.state", history),
        ],
        index_fields={"context_indices": offset([-2, 0, 3]), "history_indices": history},
    )
    dataset = ShardedEpisodeDataset(LeRobotEpisodeLoader(root), extractor, transforms=[],
                                    step_index_path=path, shuffle=False, pad_across_ranks=False)
    samples = list(DataLoader(
        dataset, batch_size=None, num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    ))
    assert [s["step_index"] for s in samples] == [3, 7]
    assert [s["episode_length"] for s in samples] == [12, 11]
    np.testing.assert_array_equal(samples[0]["context"][:, 0], [1, 3, 6])
    np.testing.assert_array_equal(samples[1]["context"][:, 0], [105, 107, 110])
    np.testing.assert_array_equal(samples[0]["context_indices"], [1, 3, 6])
    np.testing.assert_array_equal(samples[1]["context_indices"], [5, 7, 10])
    np.testing.assert_array_equal(samples[0]["history_indices"], [0, 1, 3])
    np.testing.assert_array_equal(samples[1]["history_indices"], [0, 3, 7])
    np.testing.assert_array_equal(samples[0]["history"][:, 0], [0, 1, 3])
    np.testing.assert_array_equal(samples[1]["history"][:, 0], [100, 103, 107])
    np.testing.assert_array_equal(dataset.loader.episode_lengths, [12, 11])


@pytest.mark.parametrize("workers", [0, 1])
def test_dynamic_pose_windows_read_episode_inside_spawn_worker(tmp_path, workers):
    root = dataset_fixture(tmp_path, lengths=(12,))
    path = save_index(tmp_path / "anchors.npz", [12], [[0, 0], [0, 4], [0, 11]])
    extractor = FieldExtractor([
        FieldSpec(direction, "observation.state", dynamic_pose_window_indices(
            direction=direction, target_path_length_m=2.5, max_window_frames=5,
        ))
        for direction in ("future", "history")
    ])
    dataset = ShardedEpisodeDataset(LeRobotEpisodeLoader(root), extractor, transforms=[],
                                    step_index_path=path, shuffle=False, pad_across_ranks=False)
    samples = list(DataLoader(
        dataset, batch_size=None, num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    ))
    assert [sample["step_index"] for sample in samples] == [0, 4, 11]
    assert [sample["future"][:, 0].tolist() for sample in samples] == [[0, 1, 2, 3], [4, 5, 6, 7], [11]]
    assert [sample["history"][:, 0].tolist() for sample in samples] == [[0], [1, 2, 3, 4], [8, 9, 10, 11]]


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("rank", [0, 1])
def test_selected_anchor_fast_resume_preserves_order_rng_and_next_epoch(tmp_path, workers, rank):
    lengths = (49, 53, 65, 70)
    pairs = [(e, t) for e, n in enumerate(lengths) for t in range(1, n, 2)]
    path = save_index(tmp_path / "anchors.npz", lengths, pairs)

    def mixture():
        children = [ShardedEpisodeDataset(
            RecordingLoader(f"source-{i}", lengths), extract, transforms=[RecordingTransform()],
            shard_size=16, step_index_path=path, rank=rank, world_size=2, local_batch_size=4,
        ) for i in range(2)]
        return MixtureDataset(children, batch_mixing=True, local_batch_size=4)

    slow = resume_loader(mixture(), tmp_path, workers)
    fast = resume_loader(mixture(), tmp_path, workers, step=3)
    slow.set_epoch(0)
    fast.set_epoch(0)
    assert list(skip_first_batches(fast, 6)) == list(skip_first_batches(slow, 6))
    slow.set_epoch(1)
    fast.set_epoch(1)
    assert list(fast) == list(slow)


def test_both_statistics_pipelines_consume_selected_population(tmp_path, monkeypatch):
    root = dataset_fixture(tmp_path)
    pairs = [[0, 2], [0, 6], [0, 9], [1, 1], [1, 4], [1, 8]]
    path = save_index(tmp_path / "anchors.npz", [12, 11], pairs)
    cfg = load_config({"datasets": [{"adapter": "habitat_discrete_pose", "path": str(root),
                                     "step_index_path": path}]}).datasets[0]
    extractor = FieldExtractor([
        FieldSpec("state", "observation.state"),
        FieldSpec("action", "observation.state", offset(list(range(16)))),
    ])
    kind = SimpleNamespace(stats_extractor=extractor, stats_transforms=[], embodiment_id=EmbodimentId.DRONE)
    monkeypatch.setattr(builder, "_resolve_dataset_type_config", lambda *_: kind)
    monkeypatch.setattr(traj_stats, "_resolve_dataset_type_config", lambda *_: kind)
    counts, states, trajectory_states = [], [], []
    for rank in range(2):
        count, result = builder._compute_enactive_norm_stats_worker(cfg, {}, 4, 42, rank, 2, 0)
        counts.append(count)
        states.append(RunningStats.from_state_dict(result["state"]))
        traj_count, trajectory = traj_stats._compute_source_worker(cfg, {}, 4, 42, rank, 2, 16)
        assert traj_count == count
        trajectory_states.append(RunningStats.from_state_dict(trajectory))
    expected = np.array([e * 100 + step for e, step in pairs])
    assert sum(counts) == selected_step_count(path, np.array([12, 11])) == 6
    state = RunningStats.merge(*states).state_dict()
    assert state["mean"][0] == pytest.approx(expected.mean())
    assert state["min"][0] == expected.min()
    assert state["max"][0] == expected.max()
    # First integrated waypoint is the actual selected anchor in this fixture.
    trajectory = RunningStats.merge(*trajectory_states).state_dict()
    assert trajectory["mean"][0][0] == pytest.approx(expected.mean())


def test_same_count_anchor_change_invalidates_stats_and_runtime_digests(tmp_path):
    root = dataset_fixture(tmp_path)
    path = save_index(tmp_path / "anchors.npz", [12, 11], [[0, 2], [1, 4]])
    cfg = load_config({"datasets": [{"adapter": "habitat_discrete_pose", "path": str(root),
                                     "step_index_path": path}]})
    metadata = {"action_horizon": 16, "valid_action_dim": 4, "trajectory_representation": "step_delta"}

    def identities():
        contract = builder._build_expected_enactive_norm_stats_contract(
            cfg.datasets[0], metadata, max_steps=0, seed=42, workers=1)
        plans = builder._build_enactive_trajectory_stats_plans(enactive_cfg=cfg, transform_metadata=metadata)
        assert plans[0]["raw_count"] == plans[0]["expected_count"] == 2
        return (step_index_identity(path), contract["sha256"], plans[0]["contract_sha256"],
                builder._enactive_norm_stats_runtime_config_sha256(cfg, metadata, max_steps=0, workers=1))

    old = identities()
    save_index(tmp_path / "anchors.npz", [12, 11], [[0, 3], [1, 5]])
    assert all(a != b for a, b in zip(old, identities()))


def test_anchor_audit_expects_selected_count_without_masking_missing_samples(tmp_path):
    from enactive.data.trajectory.sharded.norm_audit import write_enactive_norm_stats_audit
    from enactive.data.trajectory.sharded.stats import save_norm_stats

    root = dataset_fixture(tmp_path)
    path = save_index(tmp_path / "anchors.npz", [12, 11], [[0, 2], [1, 4]])
    cfg = load_config({"datasets": [{"adapter": "habitat_discrete_pose", "path": str(root),
                                     "step_index_path": path}]}).datasets[0]
    contract = builder._build_expected_enactive_norm_stats_contract(
        cfg, {"action_horizon": 16}, max_steps=0, seed=42, workers=1)
    running = RunningStats()
    running.update(np.zeros((2, 16, 4), dtype=np.float32))
    stats = {**running.get_statistics(), "_running_state": running.state_dict()}
    stats_path = tmp_path / "stats.json"
    save_norm_stats({"DRONE": {"action": stats}}, stats_path, contract=contract)
    source = {"dataset_path": str(root), "dataset_type": cfg.dataset_type,
              "expected_count": 2, "processed_steps": 2, "status": "computed",
              "norm_stats_path": str(stats_path), "contract": contract,
              "contract_sha256": contract["sha256"]}
    audit = {"action_horizon": 16, "max_steps": 0, "datasets": [source]}
    summary = write_enactive_norm_stats_audit(audit, tmp_path / "audit")
    assert summary["count_anomaly_count"] == 0
    source["expected_count"] = 3
    summary = write_enactive_norm_stats_audit(audit, tmp_path / "missing")
    assert summary["count_anomaly_count"] == 1
    assert summary["count_anomaly_reason_counts"] == {"expected_count": 1}
