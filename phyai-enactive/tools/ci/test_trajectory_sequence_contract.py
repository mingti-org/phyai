from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchFeature

from enactive.core.common.trajectory_sequence_collator import TrajectorySequenceCollator
from enactive.data.trajectory.sharded import scheduler as scheduler_module
from enactive.data.trajectory.sharded.dataset import ShardedEpisodeDataset
from enactive.data.trajectory.sharded.factory import load_config
from enactive.data.trajectory.sharded.scheduler import ShardScheduler, plan_shards
from enactive.data.trajectory.sharded.sequence import (
    TrajectorySequenceConfig,
    parse_sequence_config,
)


class _Episode:
    _video_keys: list[str] = []

    def close(self) -> None:
        return None


class _Loader:
    def __init__(self, lengths: list[int]) -> None:
        self.episode_lengths = np.asarray(lengths, dtype=np.int64)
        self._root = None

    def load_episode(self, _episode_index: int, *, video_size=None) -> _Episode:
        return _Episode()

    def metadata(self) -> dict:
        return {}


def test_sequence_window_planning_is_contiguous_and_never_crosses_episode() -> None:
    config = TrajectorySequenceConfig(length=3, stride=2, pad_tail=True)
    lengths = np.asarray([4, 2, 0], dtype=np.int64)

    shards = plan_shards(
        lengths,
        shard_size=2,
        rng=np.random.default_rng(0),
        shuffle=False,
        sequence_config=config,
    )

    assert [window for shard in shards for window in shard] == [(0, 0), (0, 2), (1, 0)]
    assert config.valid_length(4, 0) == 3
    assert config.valid_length(4, 2) == 2
    assert config.valid_length(2, 0) == 2


def test_sequence_scheduler_shards_whole_windows_across_ranks() -> None:
    config = TrajectorySequenceConfig(length=2, stride=2, pad_tail=True)
    lengths = np.asarray([5, 3], dtype=np.int64)
    windows: list[tuple[int, int]] = []
    for rank in range(2):
        scheduler = ShardScheduler(
            lengths,
            shard_size=2,
            shuffle=False,
            rank=rank,
            world_size=2,
            sequence_config=config,
        )
        windows.extend(window for shard in scheduler.worker_shards() for window in shard)

    assert sorted(windows) == [(0, 0), (0, 2), (0, 4), (1, 0), (1, 2)]


def test_sequence_scheduler_shuffle_is_reproducible_and_worker_partition_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = ShardScheduler(
        np.asarray([8, 6, 4], dtype=np.int64),
        shard_size=2,
        shuffle=True,
        seed=17,
        sequence_config=TrajectorySequenceConfig(length=2, stride=2),
    )

    epoch_zero = [window for shard in scheduler.worker_shards() for window in shard]
    scheduler.set_epoch(0)
    assert [window for shard in scheduler.worker_shards() for window in shard] == epoch_zero
    scheduler.set_epoch(1)
    epoch_one = [window for shard in scheduler.worker_shards() for window in shard]
    assert epoch_one != epoch_zero
    assert sorted(epoch_one) == sorted(epoch_zero)

    worker_windows: list[tuple[int, int]] = []
    for worker_id in range(2):
        monkeypatch.setattr(
            scheduler_module,
            "get_worker_info",
            lambda worker_id=worker_id: SimpleNamespace(id=worker_id, num_workers=2),
        )
        worker_windows.extend(window for shard in scheduler.worker_shards() for window in shard)
    assert sorted(worker_windows) == sorted(epoch_one)


def test_sequence_mode_rejects_step_or_forward_subsampling() -> None:
    config = TrajectorySequenceConfig(length=2, stride=2)
    with pytest.raises(ValueError, match="step_selection='all'"):
        plan_shards(
            np.asarray([2], dtype=np.int64),
            shard_size=2,
            rng=np.random.default_rng(0),
            shuffle=False,
            step_selection="stop",
            sequence_config=config,
        )

    with pytest.raises(ValueError, match="forward_keep_rate=1.0"):
        ShardedEpisodeDataset(
            loader=_Loader([2]),
            step_extractor=lambda _episode, step: {"value": step},
            transforms=[],
            forward_keep_rate=0.5,
            sequence_config=config,
        )


def test_dataset_transforms_valid_steps_then_clones_padding_carrier() -> None:
    dataset = object.__new__(ShardedEpisodeDataset)
    dataset.loader = _Loader([4])
    dataset.step_extractor = lambda _episode, step: {
        "value": step,
        "episode_length": 4,
    }
    dataset._meta = {"dataset_name": "fixture"}
    dataset.embodiment_id = 0
    dataset._decode_video_size = None
    dataset._preload_video_keys = set()
    dataset.sequence_config = TrajectorySequenceConfig(length=3, stride=2, pad_tail=True)
    dataset.transforms = [lambda step: {**step, "value": step["value"] + 10}]

    raw = dataset._load_shard_raw([(0, 2)])[0]
    sample = dataset._transform_sample(raw)

    assert [step["value"] for step in sample["sequence_steps"]] == [12, 13, 13]
    assert sample["step_mask"] == [True, True, False]
    assert sample["action_loss_mask"] == sample["step_mask"]
    assert sample["sample_meta"]["window_start"] == 2
    assert sample["sample_meta"]["valid_length"] == 2


def test_dataset_sequence_accepts_model_ready_batch_feature_steps() -> None:
    dataset = object.__new__(ShardedEpisodeDataset)
    dataset.loader = _Loader([4])
    dataset.step_extractor = lambda _episode, step: {
        "value": step,
        "episode_length": 4,
    }
    dataset._meta = {"dataset_name": "fixture"}
    dataset.embodiment_id = 0
    dataset._decode_video_size = None
    dataset._preload_video_keys = set()
    dataset.sequence_config = TrajectorySequenceConfig(length=3, stride=2, pad_tail=True)
    dataset.transforms = [lambda step: BatchFeature({"value": torch.tensor([step["value"]])})]

    raw = dataset._load_shard_raw([(0, 2)])[0]
    sample = dataset._transform_sample(raw)

    assert all(isinstance(step, BatchFeature) for step in sample["sequence_steps"])
    assert [step["value"].item() for step in sample["sequence_steps"]] == [2, 3, 3]
    assert [step["sample_meta"]["step_index"] for step in sample["sequence_steps"]] == [2, 3, 3]


def _sequence_feature(episode: int, valid_length: int = 2) -> dict:
    steps = []
    for step in range(3):
        carrier_step = min(step, valid_length - 1)
        steps.append(
            {
                "sample_meta": {
                    "source": "fixture",
                    "dataset_path": "/fixture",
                    "episode_index": episode,
                    "step_index": carrier_step,
                },
                "value": torch.tensor([carrier_step]),
            }
        )
    step_mask = [step < valid_length for step in range(3)]
    return {
        "sequence_steps": steps,
        "step_mask": step_mask,
        "action_loss_mask": list(step_mask),
        "sample_meta": {
            "kind": "trajectory_sequence",
            "source": "fixture",
            "dataset_path": "/fixture",
            "episode_index": episode,
            "step_index": 0,
            "window_start": 0,
            "valid_length": valid_length,
            "sequence_length": 3,
        },
    }


def _base_collator(features: list[dict]) -> dict:
    return {
        "sample_meta": [dict(feature["sample_meta"]) for feature in features],
        "action_input": BatchFeature({"action": torch.stack([feature["value"] for feature in features])}),
    }


def test_sequence_collator_transposes_bt_and_preserves_row_identity() -> None:
    collator = TrajectorySequenceCollator(_base_collator, tbptt_segment_length=2)

    batch = collator([_sequence_feature(1, 3), _sequence_feature(2, 2)])

    assert len(batch["sequence_steps"]) == 3
    assert batch["step_mask"].shape == (2, 3)
    assert batch["sequence_steps"][1]["action_input"].action.tolist() == [[1], [1]]
    assert batch["sequence_tbptt_segment_length"] == 2


def test_sequence_collator_rejects_timestep_row_drop() -> None:
    def dropping_collator(features: list[dict]) -> dict:
        batch = _base_collator(features[:-1])
        batch["long_sample_dropped_indices"] = torch.tensor([len(features) - 1])
        return batch

    collator = TrajectorySequenceCollator(dropping_collator, tbptt_segment_length=2)

    with pytest.raises(RuntimeError, match="cannot drop rows"):
        collator([_sequence_feature(1), _sequence_feature(2)])


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (
            lambda feature: feature["sequence_steps"][1]["sample_meta"].update(episode_index=99),
            "crosses source, dataset, or episode",
        ),
        (
            lambda feature: feature["sequence_steps"][1]["sample_meta"].update(step_index=9),
            "contiguous step_index=1",
        ),
        (
            lambda feature: feature.update(
                step_mask=[True, False, True],
                action_loss_mask=[True, False, True],
            ),
            "non-empty contiguous prefix",
        ),
        (
            lambda feature: feature["sample_meta"].update(dataset_path="/other"),
            "crosses source, dataset, or episode",
        ),
        (
            lambda feature: feature["sequence_steps"][2]["sample_meta"].update(step_index=99),
            "padding must reuse final valid identity",
        ),
    ),
)
def test_sequence_collator_rejects_identity_continuity_or_padding_drift(mutate, message) -> None:
    feature = _sequence_feature(1)
    mutate(feature)

    with pytest.raises(ValueError, match=message):
        TrajectorySequenceCollator(_base_collator, tbptt_segment_length=2)([feature])


def test_sequence_config_rejects_nonpositive_or_unknown_fields() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TrajectorySequenceConfig(length=0, stride=1)
    with pytest.raises(ValueError, match="unsupported fields"):
        TrajectorySequenceConfig.from_value({"length": 2, "stride": 2, "jitter": 1})


def test_single_step_data_result_defaults_to_single_step_collation() -> None:
    from enactive.data.common.result import VLADataBuildResult

    result = VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=SimpleNamespace(),
        eval_dataset=None,
        norm_stats=None,
    )

    assert result.collation_contract == "single_step"



def _full_episode_feature(episode: int, length: int) -> dict:
    feature = _sequence_feature(episode, min(length, 3))
    template = feature["sequence_steps"][0]
    feature["sequence_steps"] = [
        {**template, "sample_meta": {**template["sample_meta"], "step_index": index},
         "value": torch.tensor([index])}
        for index in range(length)
    ]
    feature["step_mask"] = [True] * length
    feature["action_loss_mask"] = [True] * length
    feature["sample_meta"].update(
        sequence_mode="full_episode", episode_length=length,
        valid_length=length, sequence_length=length,
    )
    return feature


def test_full_episode_schema_and_scheduling() -> None:
    config = parse_sequence_config({"mode": "full_episode"})
    assert config.mode == "full_episode"
    assert config.length is None
    assert config.window_starts(0) == ()
    assert config.window_starts(101) == (0,)
    assert config.valid_length(101, 0) == 101
    with pytest.raises(ValueError, match="step zero"):
        config.valid_length(101, 1)
    for field in ("length", "stride", "pad_tail"):
        with pytest.raises(ValueError, match="unsupported"):
            parse_sequence_config({"mode": "full_episode", field: 1})
    shards = plan_shards(
        np.array([2, 0, 5]), shard_size=1, rng=np.random.default_rng(3),
        shuffle=False, sequence_config=config,
    )
    assert [item for shard in shards for item in shard] == [(0, 0), (2, 0)]


def test_full_episode_dataset_reads_all_steps_from_zero() -> None:
    dataset = ShardedEpisodeDataset(
        loader=_Loader([2, 5]), step_extractor=lambda _episode, step: {"value": step},
        transforms=[], shuffle=False,
        sequence_config=TrajectorySequenceConfig(mode="full_episode"),
    )
    samples = list(dataset)
    assert len(samples) == 2
    for sample, length in zip(samples, (2, 5)):
        assert [step["value"] for step in sample["sequence_steps"]] == list(range(length))
        assert sample["sample_meta"]["window_start"] == 0
        assert sample["sample_meta"]["episode_length"] == length
        assert sample["sample_meta"]["sequence_mode"] == "full_episode"
        assert sample["step_mask"] == sample["action_loss_mask"] == [True] * length
        assert set(sample) == {"sequence_steps", "step_mask", "action_loss_mask", "sample_meta"}


def test_full_episode_collation_pads_only_tail_and_does_not_mutate_features() -> None:
    features = [_full_episode_feature(1, 2), _full_episode_feature(2, 5)]
    batch = TrajectorySequenceCollator(_base_collator, tbptt_segment_length=3)(features)
    assert len(batch["sequence_steps"]) == 5
    assert batch["step_mask"].tolist() == [[True, True, False, False, False], [True] * 5]
    assert torch.equal(batch["step_mask"], batch["action_loss_mask"])
    assert len(features[0]["sequence_steps"]) == 2
    for index, step in enumerate(batch["sequence_steps"]):
        assert [meta["episode_index"] for meta in step["sample_meta"]] == [1, 2]
        assert step["action_input"].action.tolist() == [[min(index, 1)], [index]]
        assert step["action_input"].action.device.type == "cpu"
    assert set(batch) == {
        "sequence_steps", "step_mask", "action_loss_mask",
        "sequence_tbptt_segment_length", "sequence_sample_meta",
    }


@pytest.mark.parametrize("field,value", [("window_start", 1), ("episode_length", 6)])
def test_full_episode_collator_rejects_partial_episode(field, value) -> None:
    feature = _full_episode_feature(1, 5)
    feature["sample_meta"][field] = value
    with pytest.raises(ValueError):
        TrajectorySequenceCollator(_base_collator, tbptt_segment_length=8)([feature])


def test_full_episode_supervises_every_valid_step_and_preserves_loss_mask_contract() -> None:
    feature = _full_episode_feature(1, 2)
    feature["action_loss_mask"][0] = False
    with pytest.raises(ValueError, match="every valid timestep"):
        TrajectorySequenceCollator(_base_collator, tbptt_segment_length=1)([feature])
    window = _sequence_feature(1, 2)
    window["action_loss_mask"][2] = True
    with pytest.raises(ValueError, match="subset"):
        TrajectorySequenceCollator(_base_collator, tbptt_segment_length=1)([window])


def test_factory_parses_full_episode_and_rejects_invalid_window() -> None:
    data = {
        "sequence": {"mode": "full_episode"},
        "datasets": [{"adapter": "habitat_discrete_pose", "path": "datasets/example"}],
    }
    assert load_config(data).sequence == TrajectorySequenceConfig(mode="full_episode")
    with pytest.raises(ValueError, match="unsupported"):
        parse_sequence_config({"demo_length": 2, "query_length": 2})


@pytest.mark.parametrize('options', [
    {'step_index_path': 'selected.npz'}, {'step_selection': 'stop'}, {'forward_keep_rate': .5},
])
def test_sequence_rejects_sparse_source_contracts_before_loading(options):
    with pytest.raises(ValueError, match='trajectory sequence'):
        ShardedEpisodeDataset(
            loader=_Loader([4]), step_extractor=lambda episode, step: {}, transforms=[],
            sequence_config=TrajectorySequenceConfig(mode='full_episode'), **options,
        )


def test_full_episode_sampling_rng_and_payload_free_resume_across_ranks(tmp_path):
    from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD
    from enactive.data.common.resume import SkippedSample
    from enactive.data.trajectory.sharded.dataset import MixtureDataset

    calls = []

    def make(rank=0, world_size=1):
        child = ShardedEpisodeDataset(
            loader=_Loader([2, 3, 4, 5]),
            step_extractor=lambda episode, step: calls.append(step) or {'value': step},
            transforms=[], shuffle=False, shard_size=1, rank=rank, world_size=world_size,
            sequence_config=TrajectorySequenceConfig(mode='full_episode'),
        )
        return MixtureDataset([child], batch_mixing=False)

    def keys(samples):
        return {(step['sample_meta']['episode_index'], step['sample_meta']['step_index']):
                step['sample_meta'][TRAINING_RNG_KEY_FIELD]
                for episode in samples for step in episode['sequence_steps']}

    reference = make()
    samples = list(reference)
    expected = keys(samples)
    assert len(expected) == 14
    actual = {}
    for rank in range(2):
        actual.update(keys(list(make(rank, 2))))
    assert actual == expected
    calls.clear()
    resumed = make()
    import json
    from enactive.data.common.dataloaders import build_vla_dataloaders
    (tmp_path / 'trainer_state.json').write_text(json.dumps({'global_step': 2}))
    args = SimpleNamespace(dataloader_num_workers=0, dataloader_pin_memory=False,
        dataloader_persistent_workers=False, dataloader_prefetch_factor=2,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        resume_from_checkpoint=str(tmp_path), ignore_data_skip=False)
    data = SimpleNamespace(train_dataset=resumed, eval_dataset=None, train_sampler=None, train_batch_sampler=None)
    build_vla_dataloaders(vla_build=data, vla_collator=lambda features: features, training_args=args)
    remaining = list(resumed)
    assert all(isinstance(sample, SkippedSample) for sample in remaining[:2])
    assert len(calls) == 9
    assert keys(remaining[2:]) == keys(samples[2:])


def test_full_episode_task_statistics_and_canonical_steps_match_ordinary_training(tmp_path, monkeypatch):
    from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeData
    from enactive.data.trajectory.sharded.navigation_stats import prepare_task_statistics
    from enactive.data.vla import with_resolved_navigation_config
    from enactive.training.sft.navigation_normalization import resolve_training_normalization
    from tools.ci.test_task_navigation_pipeline import write_raw, build

    config = {'action_horizon': 16, 'traj_align_length_m': 1.5, 'shuffle': False,
              'datasets': [write_raw(tmp_path / 'raw', flying=True)]}
    table, sources = resolve_training_normalization(config, checkpoint=None, prepare=lambda task: prepare_task_statistics(
        config, task, cache_dir=tmp_path / 'cache', workers=1,
    ))
    monkeypatch.setattr(LeRobotEpisodeData, '_get_video', lambda self, key, indices: np.zeros((len(indices), 6, 8, 3), dtype=np.uint8))
    ordinary = build(with_resolved_navigation_config(config, table=table.to_dict(), sources=sources), tmp_path)
    sequence_config = {**config, 'sequence': {'mode': 'full_episode'}}
    sequence = build(with_resolved_navigation_config(sequence_config, table=table.to_dict(), sources=sources), tmp_path)
    assert sequence.collation_contract == 'trajectory_sequence'
    assert ordinary.collation_contract == 'single_step'
    episodes = list(sequence.train_dataset)
    assert len(episodes) == 1
    assert episodes[0]['step_mask'] == [True] * 6
    for left, right in zip(list(ordinary.train_dataset), episodes[0]['sequence_steps'], strict=True):
        for field in ('action', 'state', 'action_mask'):
            torch.testing.assert_close(left['action_input'][field], right['action_input'][field])
        assert right['action_input']['navigation_task'] == ['vln']
        assert right['action_input']['normalization_task'] == ['vln']
    assert sequence.checkpoint_norm_stats == ordinary.checkpoint_norm_stats == table.to_dict()


@pytest.mark.parametrize('length', [0, -1, True, 1.5])
def test_sequence_collator_does_not_coerce_invalid_segment_lengths(length):
    with pytest.raises(ValueError, match='positive integer'):
        TrajectorySequenceCollator(_base_collator, tbptt_segment_length=length)
