"""Reference-only lookahead and worker-local, bounded episode lifetime."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest

from enactive.data.trajectory.sharded.dataset import MixtureDataset, ShardedEpisodeDataset
from enactive.data.trajectory.sharded.episode_loader import EpisodeCache, EpisodeDataError
from enactive.data.common.dataloaders import EpochAwareDataLoader, build_vla_dataloaders


class RecordingLoader:
    def __init__(self, name="source", lengths=(96, 96, 96, 96)):
        self._root = Path(name)
        self.episode_lengths = np.array(lengths)
        self.num_episodes = len(lengths)
        self.loaded = []
        self.closed = []

    def metadata(self):
        return {"fps": 20}

    def load_episode(self, episode_index, *, video_size=None):
        self.loaded.append((episode_index, video_size))
        return SimpleNamespace(
            episode_index=episode_index, length=int(self.episode_lengths[episode_index]),
            _video_keys=[], close=lambda: self.closed.append(episode_index),
        )


def extract(episode, step):
    return {"episode_index": episode.episode_index, "step_index": step,
            "episode_length": episode.length, "actions": np.array([episode.episode_index, step]),
            "action_mask": np.array([True, step < episode.length - 1])}


class RecordingTransform:
    def __init__(self):
        self.calls = 0

    def __call__(self, sample):
        self.calls += 1
        return {key: sample[key] for key in ("actions", "action_mask")}


def make_mixture(*, sources=4, lengths=(96, 96, 96, 96), interleave=True,
                 rank=0, world_size=1, fraction=1.0, active=4, segment=32):
    children = [ShardedEpisodeDataset(
        RecordingLoader(f"source-{index}", lengths), extract, transforms=[RecordingTransform()],
        shard_size=128, rank=rank, world_size=world_size, local_batch_size=4,
        sample_fraction=fraction,
    ) for index in range(sources)]
    return MixtureDataset(children, local_batch_size=4, batch_mixing={
        "active_datasets": active, "samples_per_dataset": segment,
        "episode_interleave": interleave,
    })


def test_lookahead_does_not_materialize_samples_and_close_releases_cache():
    mixture = make_mixture()
    iterator = iter(mixture)
    first = next(iterator)
    assert "sample_ref" not in first
    assert sum(ds.transforms[0].calls for ds in mixture.datasets) == 1
    assert sum(len(ds.loader.loaded) for ds in mixture.datasets) == 1
    iterator.close()
    assert sum(len(ds.loader.closed) for ds in mixture.datasets) == 1


def test_episode_cache_survives_32_sample_segment_boundaries():
    mixture = make_mixture(sources=1, lengths=(128,), interleave=False)
    samples = list(mixture)
    assert len(samples) == 128
    loader = mixture.datasets[0].loader
    assert loader.loaded == [(0, None)]
    assert loader.closed == [0]


def test_episode_length_identity_keeps_original_interleave_order():
    mixture = make_mixture(sources=1, lengths=(80, 81))
    mixture.local_batch_size = 2
    mixture.batch_mixing["episode_interleave"].update(
        buffer_size=128, identity_fields=("source", "episode_length"),
    )
    samples = list(mixture)
    # Captured from the pre-repair implementation during independent Review.
    assert [sample["sample_meta"]["episode_index"] for sample in samples[:8]] == [1, 0] * 4
    assert [sample["sample_meta"]["batch_mixing_episode_key"] for sample in samples[:8]] == [
        "source-0::81", "source-0::80",
    ] * 4
    assert len(samples) == 161


def test_exhaustive_interleave_bounds_active_sources_and_covers_all_samples():
    mixture = make_mixture(sources=5, lengths=(6,), interleave=False, active=2, segment=2)
    iterator = iter(mixture)
    prefix = [next(iterator) for _ in range(2)]
    assert sum(bool(ds.loader.loaded) for ds in mixture.datasets) <= 2
    samples = prefix + list(iterator)
    identities = {(sample["sample_meta"]["source"], sample["sample_meta"]["step_index"]) for sample in samples}
    assert len(samples) == len(identities) == 30


@pytest.mark.parametrize(
    "batch_mixing",
    [True, {"episode_interleave": False}, False],
    ids=["strict", "no-episode-interleave", "no-mixing"],
)
def test_sharded_training_full_batches_are_rank_equal_and_inspection_independent(monkeypatch, batch_mixing):
    from enactive.data.trajectory.sharded import builder, factory
    from enactive.data.trajectory.sharded.embodiments import EmbodimentId

    lengths = {"source-0": (6, 5, 6), "source-1": (5, 6, 5)}
    monkeypatch.setattr(factory, "LeRobotEpisodeLoader", lambda path: RecordingLoader(path, lengths[path]))
    monkeypatch.setattr(
        factory, "_resolve_dataset_type_config",
        lambda *args, **kwargs: SimpleNamespace(
            train_extractor=extract, train_transforms=[RecordingTransform()], embodiment_id=EmbodimentId.DRONE,
        ),
    )
    monkeypatch.setattr(builder, "_ensure_enactive_norm_stats_files", lambda **kwargs: None)
    monkeypatch.setattr(builder, "_enactive_norm_stats_from_dataset", lambda dataset: ({}, None))
    config = {
        "seed": 73, "shard_size": 4, "batch_mixing": batch_mixing,
        "datasets": [
            {"adapter": "continuous_pose", "path": "source-0", "sample_fraction": 0.60},
            {"adapter": "continuous_pose", "path": "source-1", "sample_fraction": 0.45},
        ],
    }
    training_args = SimpleNamespace(
        per_device_train_batch_size=3, dataloader_num_workers=2,
        dataloader_pin_memory=False, dataloader_drop_last=True,
    )
    schedules = {}
    for rank, inspect in ((0, True), (0, False), (1, True)):
        build = builder.build_sharded_trajectory_data(
            config=config, world_size=2, rank=rank, is_main_process=rank == 0,
            traj_repr="step_delta", action_horizon=4,
            local_batch_size=training_args.per_device_train_batch_size, inspect_sample=inspect,
        )
        loader, _ = build_vla_dataloaders(vla_build=build, vla_collator=_identity, training_args=training_args)
        loader.set_epoch(1)
        batches = [[sample["sample_meta"] for sample in batch] for batch in loader]
        assert len(batches) == len(loader) == 3
        assert all(len(batch) == 3 for batch in batches)
        assert all(
            ("batch_mixing_episode_interleave" in meta) is (batch_mixing is True)
            for batch in batches for meta in batch
        )
        schedules[rank, inspect] = batches
    assert schedules[0, True] == schedules[0, False]


@pytest.mark.parametrize("workers", [0, 2])
def test_non_strict_episode_interleave_gives_partial_tail_to_dataloader(workers):
    mixture = make_mixture(sources=1, lengths=(10,))
    mixture.batch_mixing["episode_interleave"]["strict"] = False
    loader = EpochAwareDataLoader(mixture, batch_size=4, num_workers=workers, collate_fn=_identity)
    batches = list(loader)
    assert [len(batch) for batch in batches] == [4, 4, 2]
    assert sorted(sample["sample_meta"]["step_index"] for batch in batches for sample in batch) == list(range(10))


def test_episode_lru_evicts_and_closes_and_keeps_loaders_separate():
    a, b = RecordingLoader(), RecordingLoader()
    with EpisodeCache(capacity=2) as cache:
        first = cache.get(a, 0, (480, 270))
        cache.get(b, 0, (480, 270))
        assert cache.get(a, 0, (480, 270)) is first
        cache.get(a, 1, None)
        assert b.closed == [0]
        assert not a.closed
    assert a.closed == [0, 1]


def test_raw_chunks_reuse_cache_and_release_before_limited_final_chunk():
    child = make_mixture(sources=1).datasets[0]
    cursor = child._iter_shard_raw_chunks([(0, 0), (1, 0), (0, 1), (1, 1)], chunk_size=1)
    assert len(list(cursor)) == 4
    assert child.loader.loaded == [(0, None), (1, None)]
    assert sorted(child.loader.closed) == [0, 1]
    cursor = child._iter_shard_raw_chunks([(2, 0), (2, 1)], chunk_size=8, max_samples=1)
    assert next(cursor)[0]["step_index"] == 0
    assert child.loader.closed[-1] == 2
    cursor.close()


def test_failed_extraction_is_not_skipped_and_releases_cache():
    mixture = make_mixture(sources=1, interleave=False)
    def fail(episode, step):
        raise EpisodeDataError("broken frame")
    mixture.datasets[0].step_extractor = fail
    with pytest.raises(EpisodeDataError, match="cannot skip a broken sample"):
        next(iter(mixture))
    loader = mixture.datasets[0].loader
    assert len(loader.closed) == len(loader.loaded) == 1


def test_failed_transform_releases_cache():
    mixture = make_mixture(sources=1, interleave=False)
    def fail(sample):
        raise RuntimeError("transform failed")
    mixture.datasets[0].transforms = [fail]
    with pytest.raises(RuntimeError, match="transform failed"):
        next(iter(mixture))
    loader = mixture.datasets[0].loader
    assert len(loader.closed) == len(loader.loaded) == 1


def test_worker_epoch_sample_count_preserves_per_source_batch_rounding(monkeypatch):
    mixture = object.__new__(MixtureDataset)
    mixture.datasets = [SimpleNamespace(scheduler=SimpleNamespace(local_batch_size=4))] * 2
    mixture.component_epoch_counts = np.array([13, 13])
    counts = []
    for worker in range(2):
        monkeypatch.setattr("enactive.data.trajectory.sharded.dataset.get_worker_info",
                            lambda worker=worker: SimpleNamespace(id=worker, num_workers=2))
        counts.append(mixture.worker_epoch_sample_count())
    assert counts == [18, 8]
    assert sum(counts) == len(mixture) == 26


@pytest.mark.parametrize("options, field", [
    ({"raw_buffer_size": 32}, "raw_buffer_size"),
    ({"block_size": 32}, "block_size"),
    ({"mode": "interleave_samples"}, "mode"),
    ({"episode_interleave": {"local_batch_size": 2}}, "local_batch_size"),
])
def test_removed_batch_mixing_fields_are_rejected(options, field):
    from enactive.core.config.validation import validate_data_config
    from enactive.data.common.mixtures import validate_batch_mixing_config

    with pytest.raises(ValueError, match=field):
        validate_batch_mixing_config(options)
    config = {"action_horizon": 16, "datasets": [{"adapter": "continuous_pose", "path": "unused"}]}
    report = validate_data_config({**config, "batch_mixing": options})
    assert any(issue.location == "data.batch_mixing" and field in issue.message for issue in report.errors)


# Captured from 412f2f96's actual dataset.py with these same fixtures. Covers
# full metadata/RNG, order, actions and masks, not merely source row counts.
@pytest.mark.parametrize("workers,world_size,fraction,epoch,digest", [
    (0, 1, 1., 0, "766d25f02084247e4be9e33bd241b5892a838e40a12fbec446a4af17746616cf"),
    (0, 1, 1., 3, "d6ced4e93876822c071b97be60f84ef877e97230829b9b3548ffec1d74b904fb"),
    (0, 2, .5, 0, "55c0f84ed9eaa698207cf942ada385d20b71c29db5e20f48add2e7a8dfe7eaea"),
    (0, 2, .5, 3, "bf23042bdd1e7984361c62c1024b398975a1ec06661d1f17cec43531a58e577e"),
    (2, 1, 1., 0, "2f1ddd428147142308c839415490073baf8dce8ecb32c788c761c4bf42fd6f98"),
    (2, 1, 1., 3, "396e86888e7f99e1690d9f9574b66ad6cacb233aa96f1fcdf1d02e27715b4560"),
    (2, 2, .5, 0, "0f387a5ec3d6a62117032cf96879bb1d3f0037a4f2f16f23ea7c2df9a2131f9d"),
    (2, 2, .5, 3, "a40e74046d5f4c92dc62db32846e2e417b0e3ea1fdb0ddb3dfff132303bce3c6"),
])
def test_stream_matches_pre_repair_sample_contract(workers, world_size, fraction, epoch, digest):
    records = []
    for rank in range(world_size):
        dataset = make_mixture(lengths=(17, 21, 19, 23), rank=rank, world_size=world_size,
                               fraction=fraction, active=3, segment=7)
        loader = EpochAwareDataLoader(dataset, batch_size=None, num_workers=workers, collate_fn=_identity)
        loader.set_epoch(epoch)
        for item in loader:
            records.append({"rank": rank, "meta": item["sample_meta"],
                            "actions": item["actions"].tolist(), "mask": item["action_mask"].tolist()})
    assert hashlib.sha256(json.dumps(records, sort_keys=True, default=int).encode()).hexdigest() == digest


def _identity(sample):
    return sample
