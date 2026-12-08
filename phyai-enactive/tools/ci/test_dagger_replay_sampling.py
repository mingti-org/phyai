from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from torch.utils.data import DataLoader, Dataset, IterableDataset

from enactive.core.config.validation import validate_data_config
from enactive.data.dagger.dataset import load_dagger_normalization_stats
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    FiniteMixtureDataset,
    IterableMixtureDataset,
    effective_sample_count,
)
from enactive.data.trajectory import builder as trajectory_builder
from enactive.data.trajectory.map import builder as map_builder
from enactive.data.trajectory.sharded import builder as sharded_builder
from enactive.data.vla import normalize_dataset_config


class _IndexDataset(Dataset):
    def __init__(self, length: int, *, offset: int = 0):
        self.length = int(length)
        self.offset = int(offset)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        return {"index": self.offset + int(index)}


class _BaseDataset(IterableDataset):
    def __init__(self, length: int):
        self.length = int(length)
        self.epoch = 0

    def __len__(self) -> int:
        return self.length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        for index in range(self.length):
            yield {"base": index, "epoch": self.epoch}


def test_normalize_dataset_config_rejects_data_batch_memory_budget() -> None:
    with pytest.raises(ValueError, match="not part of the data contract"):
        normalize_dataset_config(
            {
                "action_horizon": 16,
                "batch_memory_budget": {"vqa": 1},
                "datasets": [
                    {
                        "adapter": "habitat_discrete_pose",
                        "path": "datasets/example",
                    }
                ],
            }
        )


def test_map_replay_mixture_uses_each_component_sample_once_per_epoch() -> None:
    dataset = FiniteMixtureDataset(
        [
            (_IndexDataset(8), "base"),
            (_IndexDataset(5), "replay"),
        ],
        seed=5,
    )

    identities = [
        (
            dataset[index]["sample_meta"]["mixture_component"],
            dataset[index]["sample_meta"]["mixture_sample_index"],
        )
        for index in range(len(dataset))
    ]

    assert len(dataset) == 13
    assert len(set(identities)) == 13
    assert {index for name, index in identities if name == "base"} == set(range(8))
    assert {index for name, index in identities if name == "replay"} == set(range(5))


def test_fixed_fraction_dataset_is_exact_and_stable_across_epochs() -> None:
    dataset = DeterministicFractionDataset(
        _IndexDataset(11),
        sample_fraction=0.5,
        seed=17,
    )

    first = [dataset[index]["index"] for index in range(len(dataset))]
    dataset.set_epoch(3)
    second = [dataset[index]["index"] for index in range(len(dataset))]

    assert len(dataset) == 5
    assert len(set(first)) == len(first)
    assert first == second
    assert effective_sample_count(7_310_202, 0.5) == 3_655_101


@pytest.mark.parametrize("source_size,fraction", [(1, 1.0), (11, 0.5), (11, 1.0), (7, 0.01)])
def test_fixed_fraction_inverse_preserves_membership_without_reading_samples(
    source_size: int, fraction: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = DeterministicFractionDataset(
        _IndexDataset(source_size), sample_fraction=fraction, seed=17,
    )
    selected = {dataset[index]["index"]: index for index in range(len(dataset))}

    def reject_read(*_):
        pytest.fail("inverse lookup must not read source samples")

    monkeypatch.setattr(_IndexDataset, "__getitem__", reject_read)
    for epoch in (0, 3):
        dataset.set_epoch(epoch)
        assert {
            source: dataset.index_for_source(source) for source in range(source_size)
        } == {source: selected.get(source) for source in range(source_size)}
    for source in (-1, source_size):
        with pytest.raises(IndexError):
            dataset.index_for_source(source)


@pytest.mark.parametrize("component_lengths", [(1,), (1, 1), (8, 5, 1)])
def test_finite_mixture_inverse_tracks_epoch_without_reading_samples(
    component_lengths: tuple[int, ...], monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = FiniteMixtureDataset(
        [(_IndexDataset(length), f"source-{idx}") for idx, length in enumerate(component_lengths)],
        seed=5,
    )

    def reject_read(*_):
        pytest.fail("inverse lookup must not read component samples")

    for epoch in (0, 3, 11):
        # Also cover the shared epoch update observed by persistent workers.
        dataset._shared_epoch.fill_(epoch)
        with monkeypatch.context() as patch:
            patch.setattr(_IndexDataset, "__getitem__", reject_read)
            inverse = {
                (component, sample): dataset.index_for_component(component, sample)
                for component, length in enumerate(component_lengths)
                for sample in range(length)
            }
        assert dataset.epoch == epoch
        assert set(inverse.values()) == set(range(len(dataset)))
        for identity, index in inverse.items():
            meta = dataset[index]["sample_meta"]
            assert (meta["mixture_component_index"], meta["mixture_sample_index"]) == identity
            assert meta["mixture_sampling_cycle"] == 0

    for component, sample in ((-1, 0), (len(component_lengths), 0), (0, -1), (0, component_lengths[0])):
        with pytest.raises(IndexError):
            dataset.index_for_component(component, sample)


def test_finite_mixture_inverse_composes_with_fixed_fraction() -> None:
    subset = DeterministicFractionDataset(
        _IndexDataset(11, offset=100), sample_fraction=0.5, seed=17,
    )
    dataset = FiniteMixtureDataset(
        [(_IndexDataset(1), "singleton"), (subset, "subset")], seed=5,
    )
    selected = {subset[index]["index"] - 100 for index in range(len(subset))}
    for epoch in (0, 7):
        dataset.set_epoch(epoch)
        recovered = []
        for source in range(subset.source_size):
            subset_index = subset.index_for_source(source)
            if subset_index is None:
                assert source not in selected
                continue
            mixture_index = dataset.index_for_component(1, subset_index)
            sample = dataset[mixture_index]
            assert sample["index"] == source + 100
            assert sample["sample_meta"]["mixture_component"] == "subset"
            recovered.append(source)
        assert set(recovered) == selected


def test_iterable_mixture_partitions_rank_workers_exhaustively() -> None:
    outputs = []
    for rank in range(2):
        dataset = IterableMixtureDataset(
            [
                (_IndexDataset(40), "base"),
                (_IndexDataset(8), "dagger"),
            ],
            seed=23,
            rank=rank,
            world_size=2,
            local_batch_size=4,
        )
        loader = DataLoader(dataset, batch_size=None, num_workers=2)
        records = [sample["sample_meta"] for sample in loader]
        assert len(records) == len(dataset) == 24
        assert dataset.sampling_contract()["components"][0]["epoch_samples"] == 20
        assert dataset.sampling_contract()["components"][1]["epoch_samples"] == 4
        outputs.extend(records)

    assert len(outputs) == 48
    for component, size in (("base", 40), ("dagger", 8)):
        indices = [
            meta["data_mixture_sample_index"]
            for meta in outputs
            if meta["data_mixture_component"] == component
        ]
        assert sorted(indices) == list(range(size))

    repeat = []
    for rank in range(2):
        dataset = IterableMixtureDataset(
            [
                (_IndexDataset(40), "base"),
                (_IndexDataset(8), "dagger"),
            ],
            seed=23,
            rank=rank,
            world_size=2,
            local_batch_size=4,
        )
        loader = DataLoader(dataset, batch_size=None, num_workers=2)
        repeat.extend(sample["sample_meta"] for sample in loader)
    assert [
        (meta["data_mixture_component"], meta["data_mixture_sample_index"])
        for meta in repeat
    ] == [
        (meta["data_mixture_component"], meta["data_mixture_sample_index"])
        for meta in outputs
    ]


def test_iterable_mixture_map_sources_do_not_repeat_odd_tail_across_ranks() -> None:
    outputs = []
    lengths = []
    for rank in range(2):
        dataset = IterableMixtureDataset(
            [(_IndexDataset(5), "base")],
            seed=23,
            rank=rank,
            world_size=2,
        )
        lengths.append(len(dataset))
        outputs.extend(
            sample["sample_meta"]["data_mixture_sample_index"]
            for sample in dataset
        )

    assert lengths == [3, 2]
    assert sorted(outputs) == list(range(5))
    assert len(outputs) == len(set(outputs)) == 5


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.filterwarnings("error:invalid value encountered in divide:RuntimeWarning")
def test_iterable_mixture_map_partition_survives_rank_local_empty_child(num_workers) -> None:
    vqa_by_rank = []
    for rank in range(2):
        trajectory = IterableMixtureDataset(
            [(_IndexDataset(1), "replay")], rank=rank, world_size=2, local_batch_size=1,
        )
        dataset = IterableMixtureDataset(
            [(trajectory, "trajectory"), (_IndexDataset(6), "vqa")],
            seed=17, rank=rank, world_size=2, local_batch_size=1,
        )
        loader = DataLoader(dataset, batch_size=None, num_workers=num_workers)
        samples = list(loader)
        assert len(samples) == 4 - rank
        if num_workers:
            assert sum(sample["sample_meta"]["data_mixture_worker_index"] == 0 for sample in samples) == num_workers
        vqa = [sample["sample_meta"] for sample in samples if sample["sample_meta"]["data_mixture_component"] == "vqa"]
        assert len(vqa) == 3
        assert {meta["data_mixture_component_index"] for meta in vqa} == {1}
        vqa_by_rank.append({meta["data_mixture_sample_index"] for meta in vqa})

    assert vqa_by_rank[0].isdisjoint(vqa_by_rank[1])
    assert vqa_by_rank[0] | vqa_by_rank[1] == set(range(6))


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("vqa_length", [0, 5], ids=["empty-rank", "zero-weight-tail"])
@pytest.mark.filterwarnings("error:invalid value encountered in divide:RuntimeWarning")
def test_iterable_mixture_exhausts_zero_weight_components(num_workers, vqa_length) -> None:
    dataset = IterableMixtureDataset(
        [(_IndexDataset(1), "replay"), (_IndexDataset(vqa_length), "vqa")],
        seed=17, rank=1, world_size=2, local_batch_size=2,
    )
    expected_count = 3 if vqa_length else 0
    assert dataset.worker_epoch_sample_count() == len(dataset) == expected_count

    loader = DataLoader(dataset, batch_size=None, num_workers=num_workers)
    meta = [sample["sample_meta"] for sample in loader]
    assert [sample["data_mixture_component"] for sample in meta] == ["vqa"] * expected_count
    assert [sample["data_mixture_worker_index"] for sample in meta] == list(range(expected_count))


def test_global_empty_map_source_keeps_the_existing_permutation() -> None:
    for world_size in (1, 2):
        for rank in range(world_size):
            sources = [(_IndexDataset(5), "first"), (_IndexDataset(6, offset=5), "second")]
            baseline = IterableMixtureDataset(sources, seed=17, rank=rank, world_size=world_size)
            with_empty = IterableMixtureDataset(
                [(_IndexDataset(0), "empty"), *sources], seed=17, rank=rank, world_size=world_size,
            )
            assert list(with_empty) == list(baseline)


def test_iterable_mixture_preserves_nested_worker_partitions() -> None:
    trajectory = IterableMixtureDataset(
        [
            (_IndexDataset(13), "trajectory-a"),
            (_IndexDataset(13, offset=13), "trajectory-b"),
        ],
        seed=17,
        rank=0,
        world_size=1,
        local_batch_size=4,
    )
    dataset = IterableMixtureDataset(
        [
            (trajectory, "trajectory"),
            (_IndexDataset(8, offset=26), "vqa"),
        ],
        seed=23,
        rank=0,
        world_size=1,
        local_batch_size=4,
    )

    loader = DataLoader(dataset, batch_size=4, num_workers=2, drop_last=False)
    indices = [int(index) for batch in loader for index in batch["index"]]

    assert len(indices) == len(dataset) == 34
    assert sorted(indices) == list(range(34))


def _normalization_payload() -> dict:
    action = np.tile(np.array([[-1.0, -2.0, -3.0, -4.0]], dtype=np.float32), (16, 1))
    state = np.array([-5.0, -6.0, -7.0, -8.0, -9.0], dtype=np.float32)
    return {
        "DRONE": {
            "action": {"q01": action.tolist(), "q99": (-action).tolist()},
            "state": {"min": state.tolist(), "max": (-state).tolist()},
        },
        "__normalization_contract__": {"sha256": "audit-only"},
        "__normalization_artifact__": {"schema_version": 1},
    }


def _runtime_norm_stats() -> dict:
    return {
        "action": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
        "state": {"min": [-1.0] * 4, "max": [1.0] * 4},
    }


def _write_dagger_replay_fixture(tmp_path: Path, *, action_horizon: int = 16) -> Path:
    image_path = tmp_path / "front.png"
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
    replay_path = tmp_path / "replay.jsonl"
    record = {
        "schema": "enactive_dagger_v1",
        "image_path": str(image_path),
        "understander_image_paths": [str(image_path)],
        "understander_indices": [0],
        "understander_states_xyzyaw": [[0.0, 0.0, 0.0, 0.0]],
        "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
        "teacher_action_chunk": [[0.1, 0.0, 0.0, 0.0]] * action_horizon,
        "intervene_flags": [True] * action_horizon,
        "loss_weights": [1.0] * action_horizon,
        "correction_weight": 1.0,
    }
    replay_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return replay_path


def _dagger_component_sample(dataset) -> dict:
    matches = [
        component
        for component, name in dataset.components
        if str(name).startswith("dagger_jsonl:")
    ]
    assert len(matches) == 1
    return matches[0][0]


def test_dagger_normalization_loader_accepts_sharded_and_checkpoint_shapes(tmp_path) -> None:
    sharded_path = tmp_path / "sharded.json"
    sharded_path.write_text(json.dumps(_normalization_payload()), encoding="utf-8")

    runtime, checkpoint = load_dagger_normalization_stats(sharded_path)

    assert runtime["action"]["q01"] == [-1.0, -2.0, -3.0, -4.0]
    assert runtime["state"]["max"] == [5.0, 6.0, 7.0, 8.0]
    assert checkpoint == {"DRONE": _normalization_payload()["DRONE"]}

    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps(runtime), encoding="utf-8")
    flat_runtime, flat_checkpoint = load_dagger_normalization_stats(flat_path)
    assert flat_runtime == runtime
    assert flat_checkpoint == runtime


def test_dagger_only_config_requires_explicit_normalization(tmp_path) -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "dagger_replay",
                "path": "datasets/dagger.jsonl",
            }
        ],
    }

    report = validate_data_config(config, repo=tmp_path)

    assert "data.dagger_normalization" in {issue.code for issue in report.errors}


def test_trajectory_builder_constructs_dagger_only_through_unified_path(
    tmp_path,
) -> None:
    normalization_path = tmp_path / "normalization.json"
    normalization_path.write_text(json.dumps(_normalization_payload()), encoding="utf-8")
    replay_path = _write_dagger_replay_fixture(tmp_path)
    config = {
        "action_horizon": 16,
        "seed": 7,
        "premerged_norm_stats_path": str(normalization_path),
        "datasets": [
            {
                "adapter": "dagger_replay",
                "path": str(replay_path),
            }
        ],
    }
    config, _ = normalize_dataset_config(config)
    data_args = SimpleNamespace(
        memory_size=8,
        generator_memory_size=8,
        understander_memory_size=10,
        visual_memory_config={"type": "native", "history": {
            "num_frames": 10, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3},
        }},
    )
    training_args = SimpleNamespace(seed=7)

    result = trajectory_builder.build_trajectory_data(
        config=config,
        data_args=data_args,
        training_args=training_args,
        traj_repr="step_delta",
        action_horizon=16,
        resolved_inject_rel_pose_generator=False,
        world_size=2,
        rank=1,
        is_main_process=False,
        inspect_sample=False,
    )

    assert result.data_kind == "trajectory"
    assert result.eval_dataset is None
    assert result.norm_stats["action"]["q99"] == [1.0, 2.0, 3.0, 4.0]
    assert isinstance(result.train_dataset, FiniteMixtureDataset)
    assert result.train_sampler is not None
    assert len(result.train_dataset) == 1
    assert "generator_images" not in _dagger_component_sample(result.train_dataset)


@pytest.mark.parametrize("exclude_base_trajectory", [False, True])
def test_map_builder_constructs_real_only_dagger_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exclude_base_trajectory: bool,
) -> None:
    base_path = tmp_path / "map-base"
    base_path.mkdir()
    replay_path = _write_dagger_replay_fixture(tmp_path)

    class _MapConfig:
        modality_configs = {}
        transforms = []

        def set_metadata(self, metadata) -> None:
            self.metadata = dict(metadata)

    monkeypatch.setattr(map_builder, "get_adapter_implementation", lambda *_, **__: _MapConfig)
    monkeypatch.setattr(map_builder, "LeRobotSingleDataset", lambda **_: _IndexDataset(2))
    monkeypatch.setattr(map_builder, "build_norm_stats_from_dataset", lambda *_, **__: _runtime_norm_stats())

    config, _ = normalize_dataset_config(
        {
            "action_horizon": 16,
            "sampling": {"mode": "exhaustive"},
            "dagger_exclude_base_trajectory": exclude_base_trajectory,
            "datasets": [
                {
                    "adapter": "enactive_ce",
                    "path": str(base_path),
                },
                {
                    "adapter": "dagger_replay",
                    "path": str(replay_path),
                },
            ],
        }
    )
    result = trajectory_builder.build_trajectory_data(
        config=config,
        data_args=SimpleNamespace(
            memory_size=8,
            generator_memory_size=8,
            understander_memory_size=10,
            visual_memory_config={"type": "native", "history": {
                "num_frames": 10, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3},
            }},
            memory_step=1,
            goal_step=1,
            group_by_vla_length=False,
        ),
        training_args=SimpleNamespace(
            seed=7,
            output_dir=str(tmp_path / "output"),
            eval_strategy="no",
            per_device_train_batch_size=1,
            world_size=1,
            process_index=0,
        ),
        traj_repr="step_delta",
        action_horizon=16,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=False,
        inspect_sample=False,
    )

    assert isinstance(result.train_dataset, FiniteMixtureDataset)
    assert result.train_dataset.sampling_mode == "exhaustive"
    assert result.train_dataset.component_epoch_counts.tolist() == ([1] if exclude_base_trajectory else [2, 1])
    assert result.norm_stats["action"] == _runtime_norm_stats()["action"]
    assert "generator_images" not in _dagger_component_sample(result.train_dataset)


@pytest.mark.parametrize("require_trajectory_stats", [False, True])
@pytest.mark.parametrize("exclude_base_trajectory", [False, True])
def test_sharded_builder_constructs_real_only_dagger_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    require_trajectory_stats: bool,
    exclude_base_trajectory: bool,
) -> None:
    base_path = tmp_path / "sharded-base"
    base_path.mkdir()
    replay_path = _write_dagger_replay_fixture(tmp_path)
    base_dataset_config = SimpleNamespace(
        path=str(base_path),
        cot_source_key=None,
        decel_zone_m=None,
        traj_align_length_m=None,
    )
    sharded_config = SimpleNamespace(
        datasets=[base_dataset_config],
        sequence=None,
        seed=7,
        shard_size=2,
        group_by_length=False,
        length_group_bucket_count=1,
    )
    base_dataset = _BaseDataset(2)
    trajectory_stats_calls: list[str] = []
    monkeypatch.setattr(sharded_builder, "load_sharded_dataset_config", lambda _: sharded_config)
    monkeypatch.setattr(
        sharded_builder,
        "_prepare_enactive_transform_metadata",
        lambda *_, **__: {"valid_action_dim": 4},
    )
    monkeypatch.setattr(sharded_builder, "_ensure_enactive_norm_stats_files", lambda **_: None)
    monkeypatch.setattr(sharded_builder, "build_sharded_dataset", lambda *_, **__: base_dataset)
    monkeypatch.setattr(
        sharded_builder,
        "_enactive_norm_stats_from_dataset",
        lambda _: (_runtime_norm_stats(), {"DRONE": _runtime_norm_stats()}),
    )
    monkeypatch.setattr(
        sharded_builder,
        "_build_enactive_trajectory_stats_plans",
        lambda **_: trajectory_stats_calls.append("plans") or [{"expected_count": 2}],
    )
    monkeypatch.setattr(
        sharded_builder,
        "build_trajectory_stats_identity",
        lambda **_: {"fingerprint": "fixture"},
    )
    monkeypatch.setattr(
        sharded_builder,
        "ensure_distributed_trajectory_stats",
        lambda **_: trajectory_stats_calls.append("ensure") or {
            "global": {
                "stats": {
                    "min": [[-2.0] * 4] * 16,
                    "max": [[2.0] * 4] * 16,
                    "q01": [[-1.0] * 4] * 16,
                    "q99": [[1.0] * 4] * 16,
                    "mean": [[0.0] * 4] * 16,
                    "std": [[1.0] * 4] * 16,
                }
            }
        },
    )
    monkeypatch.setattr(sharded_builder, "align_norm_stats_to_action_horizon", lambda stats, _: stats)
    monkeypatch.setattr(sharded_builder, "_resolve_action_horizon_stats_reduction", lambda _: False)

    config, _ = normalize_dataset_config(
        {
            "action_horizon": 16,
            "sampling": {"mode": "exhaustive"},
            "dagger_exclude_base_trajectory": exclude_base_trajectory,
            "datasets": [
                {
                    "adapter": "habitat_discrete_pose",
                    "path": str(base_path),
                },
                {
                    "adapter": "dagger_replay",
                    "path": str(replay_path),
                },
            ],
        }
    )
    result = trajectory_builder.build_trajectory_data(
        config=config,
        data_args=SimpleNamespace(
            memory_size=8,
            understander_memory_size=10,
            visual_memory_config={"type": "native", "history": {
                "num_frames": 10, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3},
            }},
        ),
        training_args=SimpleNamespace(
            seed=7,
            output_dir=str(tmp_path / "output"),
            per_device_train_batch_size=1,
        ),
        traj_repr="step_delta",
        action_horizon=16,
        resolved_inject_rel_pose_generator=False,
        require_trajectory_stats=require_trajectory_stats,
        world_size=1,
        rank=0,
        is_main_process=False,
        inspect_sample=False,
    )

    assert isinstance(result.train_dataset, IterableMixtureDataset)
    assert result.train_dataset.sampling_mode == "exhaustive"
    assert result.train_dataset.component_epoch_counts.tolist() == ([1] if exclude_base_trajectory else [2, 1])
    assert result.norm_stats["action"] == _runtime_norm_stats()["action"]
    assert "generator_images" not in _dagger_component_sample(result.train_dataset)
    assert trajectory_stats_calls == (["plans", "ensure"] if require_trajectory_stats else [])
    assert ("traj" in result.norm_stats) is require_trajectory_stats


def test_dagger_only_sharded_epoch_partitions_ranks_and_workers() -> None:
    outputs = []
    for rank in range(2):
        dataset = IterableMixtureDataset(
            [(_IndexDataset(12), "dagger")],
            seed=7,
            rank=rank,
            world_size=2,
            local_batch_size=4,
        )
        loader = DataLoader(dataset, batch_size=4, num_workers=2, drop_last=False)
        batches = list(loader)
        samples = [
            {
                "sample_meta": {
                    "data_mixture_sample_index": int(sample_index),
                }
            }
            for batch in batches
            for sample_index in batch["sample_meta"]["data_mixture_sample_index"]
        ]
        assert len(loader) == len(batches) == 2
        assert len(samples) == len(dataset) == 6
        outputs.append(
            [sample["sample_meta"]["data_mixture_sample_index"] for sample in samples]
        )

    assert set(outputs[0]).isdisjoint(outputs[1])
    assert set(outputs[0]) | set(outputs[1]) == set(range(12))
