"""Contracts for run-local sharded trajectory statistics."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from enactive.core.common.trajectory_ops import (
    relative_deltas_to_absolute,
    torch_relative_deltas_to_absolute,
)
from enactive.data.trajectory.sharded.traj_stats import (
    build_trajectory_stats_identity,
    ensure_distributed_trajectory_stats,
    load_trajectory_stats,
    save_trajectory_stats,
    validate_trajectory_stats_payload,
)
from enactive.data.trajectory.sharded.scheduler import ShardScheduler


def _identity(*, horizon: int = 2) -> dict:
    return build_trajectory_stats_identity(
        action_horizon=horizon,
        trajectory_representation="step_delta",
        source_plans=[
            {
                "path": "/datasets/r2r",
                "adapter": "habitat_discrete_pose",
                "dataset_type": "habitat_vln",
                "contract_sha256": "source-contract",
                "raw_count": 4,
                "sample_fraction": 0.5,
                "selection_seed": 42,
                "expected_count": 2,
            }
        ],
    )


def _stats_block(horizon: int) -> dict:
    return {
        "min": [[-2.0] * 4 for _ in range(horizon)],
        "max": [[2.0] * 4 for _ in range(horizon)],
        "q01": [[-1.0] * 4 for _ in range(horizon)],
        "q99": [[1.0] * 4 for _ in range(horizon)],
        "mean": [[0.0] * 4 for _ in range(horizon)],
        "std": [[0.5] * 4 for _ in range(horizon)],
    }


def _payload(identity: dict) -> dict:
    horizon = int(identity["action_horizon"])
    source = identity["sources"][0]
    return {
        "fingerprint": identity["fingerprint"],
        "pipeline": identity["pipeline"],
        "action_horizon": horizon,
        "trajectory_representation": identity["trajectory_representation"],
        "coordinate_frame": identity["coordinate_frame"],
        "sources": [
            {
                "path": source["path"],
                "adapter": source["adapter"],
                "dataset_type": source["dataset_type"],
                "contract_sha256": source["contract_sha256"],
                "raw_count": source["raw_count"],
                "sample_fraction": source["sample_fraction"],
                "selection_seed": source["selection_seed"],
                "count": source["expected_count"],
                "stats": _stats_block(horizon),
            }
        ],
        "global": {
            "count": source["expected_count"],
            "stats": _stats_block(horizon),
        },
    }


def _distributed_stats_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    output_dirs: list[str],
) -> None:
    os.environ["LOCAL_RANK"] = "0"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        identity = _identity()
        payload = ensure_distributed_trajectory_stats(
            output_dir=output_dirs[rank],
            expected_identity=identity,
            compute_payload=lambda: _payload(identity),
            rank=rank,
            world_size=world_size,
            timeout_seconds=60,
        )
        assert payload == _payload(identity)
    finally:
        dist.destroy_process_group()


def test_numpy_and_torch_relative_integration_share_batched_geometry() -> None:
    actions = np.asarray(
        [
            [[1.0, 0.0, 0.0, 90.0], [1.0, 0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.5, -90.0], [1.0, 0.0, 0.5, 45.0]],
        ],
        dtype=np.float32,
    )

    numpy_result = relative_deltas_to_absolute(actions)
    torch_result = torch_relative_deltas_to_absolute(torch.from_numpy(actions))

    np.testing.assert_allclose(numpy_result, torch_result.numpy(), atol=1e-6)
    np.testing.assert_allclose(numpy_result[0, 1], [1.0, 1.0, 0.0, 90.0], atol=1e-6)


def test_run_local_stats_round_trip_has_strict_identity_and_no_schema(tmp_path: Path) -> None:
    identity = _identity()
    payload = _payload(identity)
    output = tmp_path / "traj_stats.json"

    validate_trajectory_stats_payload(payload, expected_identity=identity)
    save_trajectory_stats(output, payload)

    assert "schema_version" not in json.loads(output.read_text(encoding="utf-8"))
    assert load_trajectory_stats(output, expected_identity=identity) == payload


def test_run_local_stats_reject_stale_or_invalid_payload() -> None:
    identity = _identity()
    stale = _payload(identity)
    stale["fingerprint"] = "stale"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_trajectory_stats_payload(stale, expected_identity=identity)

    invalid = _payload(identity)
    invalid["global"]["stats"]["q99"][0][0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_trajectory_stats_payload(invalid, expected_identity=identity)


def test_stats_scan_selects_the_same_fixed_subset_as_training() -> None:
    lengths = np.asarray([3, 5, 2, 4], dtype=np.int64)

    training_pairs: list[tuple[int, int]] = []
    for rank in range(3):
        scheduler = ShardScheduler(
            lengths,
            shard_size=4,
            shuffle=True,
            seed=17,
            rank=rank,
            world_size=3,
            pad_across_ranks=True,
            sample_fraction=0.5,
        )
        training_pairs.extend(
            pair for shard in scheduler.worker_shards() for pair in shard
        )

    stats_pairs: list[tuple[int, int]] = []
    for worker_rank in range(2):
        scheduler = ShardScheduler(
            lengths,
            shard_size=4,
            shuffle=False,
            seed=17,
            rank=worker_rank,
            world_size=2,
            pad_across_ranks=False,
            sample_fraction=0.5,
        )
        stats_pairs.extend(pair for shard in scheduler.worker_shards() for pair in shard)

    assert len(stats_pairs) == len(set(stats_pairs)) == 7
    assert set(training_pairs) == set(stats_pairs)


def test_two_node_gloo_broadcast_publishes_each_node_local_copy(tmp_path: Path) -> None:
    rendezvous = tmp_path / "gloo-rendezvous"
    output_dirs = [str(tmp_path / "node0"), str(tmp_path / "node1")]

    mp.spawn(
        _distributed_stats_worker,
        args=(2, str(rendezvous), output_dirs),
        nprocs=2,
        join=True,
    )

    left = json.loads((Path(output_dirs[0]) / "traj_stats.json").read_text(encoding="utf-8"))
    right = json.loads((Path(output_dirs[1]) / "traj_stats.json").read_text(encoding="utf-8"))
    assert left == right == _payload(_identity())
