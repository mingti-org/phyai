"""Native trajectory producers retain stable keys through workers and composers.

Only disk decoding/metadata setup is replaced by tiny fixtures; sampling,
getitem/iteration, collation and Pi batch adaptation use production code.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import Subset

from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key, training_rng_seed
from enactive.data.common.dataloaders import EpochAwareDataLoader
from enactive.data.common.mixtures import FiniteMixtureDataset, IterableMixtureDataset, sampling_cycle_epoch
from enactive.data.trajectory.map.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from enactive.data.trajectory.sharded.dataset import MixtureDataset, ShardedEpisodeDataset
from enactive.data.trajectory.sharded.scheduler import ShardScheduler
from enactive.modeling.models.layerwise.action_flow.runtime import adapt_pi_training_batch
from enactive.training.sft.collator_model_ready import collate_model_ready_features


def _feature():
    return dict(input_ids=np.array([1, 2]), attention_mask=np.ones(2, dtype=bool),
                state=np.zeros(2, dtype=np.float32), actions=np.zeros((2, 2), dtype=np.float32),
                action_mask=np.ones((2, 2), dtype=bool))


def _transform(raw, **kwargs):
    return _feature()  # Deliberately drops metadata: native producer must restore it.


class _Map(LeRobotSingleDataset):
    def __init__(self, name="original"):
        self.seed = 42
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.epoch = 0
        self._dataset_path = Path(name)
        self._dataset_name = name
        self._all_steps = [(episode, step) for episode in range(4) for step in range(4)]
        self._metadata = SimpleNamespace(modalities=SimpleNamespace(video={}))
        self.tag = "test"
        self._episode_extras = None
        self.transforms = _transform

    def get_step_data(self, trajectory_id, base_index):
        return {}


class _Shard(ShardedEpisodeDataset):
    def __init__(self, name="original", rank=0, world_size=1):
        self.name = name
        self._seed = 42
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._forward_subsample = False
        self.sequence_config = None
        self._norm_stats = None
        self._transform_metadata = {}
        self.transforms = [_transform]
        self.scheduler = ShardScheduler(np.array([4] * 4), shard_size=4, seed=42, rank=rank, world_size=world_size)

    def _iter_shard_raw_chunks(self, plan, *, chunk_size, max_samples=None):
        for episode, step in plan[:max_samples]:
            yield [self._load_sample(episode, step, None)]

    def _build_sample_meta(self, episode, step, episode_length=None):
        return {"source": self.name, "dataset_name": self.name, "dataset_path": self.name,
                "episode_index": episode, "step_index": step}

    def _load_sample(self, episode, step, cache):
        return {"sample_meta": self._build_sample_meta(episode, step)}


def _native(kind, monkeypatch, *, rank=0, world_size=1, annotate=True, interleave=False,
            names=("original", "original2")):
    if kind == "map":
        return _Map(names[0])
    if kind == "map_mixture":
        monkeypatch.setattr(LeRobotMixtureDataset, "update_metadata", lambda *args: None)
        return LeRobotMixtureDataset([_Map(name) for name in names], mode="train", seed=42)
    if kind == "shard":
        return _Shard(names[0], rank=rank, world_size=world_size)
    return MixtureDataset([_Shard(name, rank, world_size) for name in names], seed=42,
                          batch_mixing={"annotate_sample_meta": annotate, "episode_interleave": interleave})


def test_ordered_map_mixture_retains_fixed_fraction_and_epoch_keys(monkeypatch):
    monkeypatch.setattr(LeRobotMixtureDataset, "update_metadata", lambda *args: None)
    sources = [_Map("full"), _Map("subset")]
    default = LeRobotMixtureDataset(sources, mode="train", seed=42, sample_fractions=[1., 0.5])
    blocked = LeRobotMixtureDataset(sources, mode="train", seed=42, sample_fractions=[1., 0.5], shuffle_indices=False)
    for epoch in (0, 3):
        default.set_epoch(epoch)
        blocked.set_epoch(epoch)
        assert _records([default[index] for index in range(24)]) == _records([blocked[index] for index in range(24)])
        assert [blocked.sample_step(index)[1:3] for index in range(16)] == sources[0].all_steps


def _records(samples):
    records = {}
    for sample in samples:
        meta = sample["sample_meta"]
        identity = (meta["dataset_path"], meta.get("trajectory_id", meta.get("episode_index")),
                    meta.get("base_index", meta.get("step_index")))
        assert identity not in records
        records[identity] = meta[TRAINING_RNG_KEY_FIELD]
        batch = collate_model_ready_features([sample], target_dtype=torch.float32,
                                             batch_adapter=adapt_pi_training_batch)
        for domain in ("flow_noise", "flow_rtc_prefix", "flow_time"):
            assert batch[f"{domain}_seeds"].item() == training_rng_seed(records[identity], domain=domain)
    return records


@pytest.mark.parametrize("kind,subset_depth", [("map", 0), ("map_mixture", 0), ("shard", 0),
                                               ("shard_mixture", 0), ("map", 2), ("map_mixture", 2)])
def test_native_keys_persist_across_workers_epochs_and_nested_subsets(monkeypatch, kind, subset_depth):
    by_workers = []
    for workers in (0, 2):
        dataset = _native(kind, monkeypatch)
        size = len(dataset)
        for _ in range(subset_depth):
            dataset = Subset(dataset, list(range(size)))
        loader = EpochAwareDataLoader(dataset, batch_size=None, num_workers=workers, persistent_workers=bool(workers))
        epochs = []
        for epoch in (0, 3):
            loader.set_epoch(epoch)
            records = _records(loader)
            assert len(records) == size
            assert {key["logical_epoch"] for key in records.values()} == {epoch}
            epochs.append(records)
        assert epochs[0].keys() == epochs[1].keys()
        assert all(epochs[0][identity] != epochs[1][identity] for identity in epochs[0])
        by_workers.append(epochs)
        if workers:
            loader._iterator._shutdown_workers()
    assert by_workers[0] == by_workers[1]


@pytest.mark.parametrize("annotate", [False, True])
@pytest.mark.parametrize("interleave", [False, True])
def test_native_shards_keep_keys_across_rank_partition_and_diagnostics(monkeypatch, annotate, interleave):
    reference = None
    for world_size in (1, 2):
        combined = {}
        for rank in range(world_size):
            dataset = _native("shard_mixture", monkeypatch, rank=rank, world_size=world_size,
                              annotate=annotate, interleave=interleave)
            records = _records(dataset.iter_sampling_cycle(2, 1))
            assert not combined.keys() & records.keys()
            combined.update(records)
            assert {key["logical_epoch"] for key in records.values()} == {2}
            assert {key["sampling_cycle"] for key in records.values()} == {1}
        assert len(combined) == 32
        if reference is None:
            reference = combined
        else:
            assert reference == combined


@pytest.mark.parametrize("kind", ["map", "map_mixture", "shard", "shard_mixture"])
@pytest.mark.parametrize("nested", [False, True])
def test_composer_keys_retain_path_free_child_component_identity(monkeypatch, kind, nested):
    native = _native(kind, monkeypatch)
    # Map DAgger's composer identity is its index; this checks the same producer route.
    mixed = IterableMixtureDataset([(native, "original"), (_Map("dagger"), "dagger")],
                                   seed=23, local_batch_size=0)
    dataset = IterableMixtureDataset([(mixed, "outer")], seed=17, local_batch_size=0) if nested else mixed
    for epoch, cycle in ((0, 0), (0, 1), (2, 0), (2, 1)):
        samples = list(dataset.iter_sampling_cycle(epoch, cycle))
        assert len(samples) == len(native) + 16
        for sample in samples:
            meta = sample["sample_meta"]
            is_dagger = meta["dataset_path"] == "dagger"
            if is_dagger or kind.startswith("map"):
                identity = f"sample-index:{meta['data_mixture_sample_index']}"
            else:
                position = json.dumps({field: meta[field] for field in (
                    "episode_index", "step_index",
                )}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                mixed_epoch = sampling_cycle_epoch(epoch, cycle) if nested else epoch
                child_epoch = (sampling_cycle_epoch(mixed_epoch, 0 if nested else cycle)
                               if kind == "shard_mixture" else mixed_epoch)
                child_key = make_training_rng_key(
                    training_seed=42, logical_epoch=child_epoch, component_name="trajectory",
                    component_index=int(meta["dataset_path"] == "original2"),
                    source_identity=position, sampling_cycle=0,
                )
                identity = json.dumps(child_key, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            expected = make_training_rng_key(training_seed=23,
                                             logical_epoch=sampling_cycle_epoch(epoch, cycle) if nested else epoch,
                                             component_name="mixture",
                                             component_index=1 if is_dagger else 0,
                                             source_identity=identity,
                                             sampling_cycle=(0 if nested else cycle * 1_000_003
                                                             if is_dagger or kind.startswith("map") else cycle))
            if nested:
                expected = make_training_rng_key(training_seed=17, logical_epoch=epoch,
                                                 component_name="mixture", component_index=0,
                                                 source_identity=json.dumps(expected, sort_keys=True, ensure_ascii=False,
                                                                            separators=(",", ":")),
                                                 sampling_cycle=cycle)
            assert meta[TRAINING_RNG_KEY_FIELD] == expected
            for domain in ("context", "flow_noise", "flow_rtc_prefix", "flow_time"):
                assert training_rng_seed(meta[TRAINING_RNG_KEY_FIELD], domain=domain) == training_rng_seed(expected, domain=domain)


@pytest.mark.parametrize("kind", ["map", "map_mixture", "shard", "shard_mixture"])
@pytest.mark.parametrize("wrapper", ["native", "mixture", "nested"])
@pytest.mark.parametrize("annotate", [False, True])
def test_native_and_nested_keys_ignore_storage_and_display_names(monkeypatch, kind, wrapper, annotate):
    snapshots = []
    for names in (("/old/data-one", "/old/data-two"), ("/new/renamed-A", "/new/renamed-B")):
        dataset = _native(kind, monkeypatch, names=names, annotate=annotate)
        if wrapper != "native":
            dataset = IterableMixtureDataset([(dataset, names[0])], seed=23, local_batch_size=0)
        if wrapper == "nested":
            dataset = IterableMixtureDataset([(dataset, names[1])], seed=17, local_batch_size=0)
        epochs = []
        for epoch in (0, 2):
            dataset.set_epoch(epoch)
            records = _records(dataset)
            normalized = {(names.index(path), episode, step): key
                          for (path, episode, step), key in records.items()}
            assert len({training_rng_seed(key, domain="flow_noise") for key in normalized.values()}) == len(records)
            assert "/old/" not in json.dumps(normalized.values(), default=list)
            assert "/new/" not in json.dumps(normalized.values(), default=list)
            epochs.append(normalized)
        snapshots.append(epochs)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("kind", ["map_mixture", "shard_mixture"])
def test_identical_source_paths_do_not_collapse_component_identity(monkeypatch, kind):
    native = _native(kind, monkeypatch, names=("/same/source", "/same/source"), annotate=False)
    mixed = IterableMixtureDataset([(native, "/same/outer")], local_batch_size=0)
    nested = IterableMixtureDataset([(mixed, "/same/outer")], local_batch_size=0)
    samples = list(nested)
    assert len(samples) == 32
    seeds = [training_rng_seed(sample["sample_meta"][TRAINING_RNG_KEY_FIELD], domain="flow_noise")
             for sample in samples]
    assert len(set(seeds)) == 32


def test_finite_nested_subset_identity_is_independent_of_component_labels(monkeypatch):
    results = []
    for prefix in ("/old", "/moved/renamed"):
        native = _native("map_mixture", monkeypatch, names=(f"{prefix}/A", f"{prefix}/B"))
        subset = Subset(Subset(native, list(range(32))), list(range(0, 32, 2)))
        inner = FiniteMixtureDataset([(subset, f"{prefix}/inner")], seed=7)
        outer = FiniteMixtureDataset([(inner, f"{prefix}/outer")], seed=17)
        outer.set_epoch(2)
        samples = [outer[index] for index in range(len(outer))]
        results.append([sample["sample_meta"][TRAINING_RNG_KEY_FIELD] for sample in samples])
    assert len(results[0]) == 16
    assert results[0] == results[1]


def test_nested_original_and_dagger_keys_survive_rank_worker_epoch_changes(monkeypatch):
    reference = None
    for world_size, workers in ((1, 0), (1, 2), (2, 0), (2, 2)):
        epochs = {0: {}, 3: {}}
        for rank in range(world_size):
            native = _native("shard_mixture", monkeypatch, rank=rank, world_size=world_size, annotate=False)
            mixed = IterableMixtureDataset([(native, "/base/display"), (_Map("dagger"), "/dagger/replay.jsonl")],
                                           seed=23, rank=rank, world_size=world_size, local_batch_size=0)
            outer = IterableMixtureDataset([(mixed, "/outer/name")], seed=17, rank=rank,
                                           world_size=world_size, local_batch_size=0)
            loader = EpochAwareDataLoader(outer, batch_size=None, num_workers=workers,
                                         persistent_workers=bool(workers))
            try:
                for epoch in epochs:
                    loader.set_epoch(epoch)
                    records = _records(loader)
                    assert not epochs[epoch].keys() & records.keys()
                    epochs[epoch].update(records)
            finally:
                if workers:
                    loader._iterator._shutdown_workers()
        assert len(epochs[0]) == len(epochs[3]) == 48
        if reference is None:
            reference = epochs
        else:
            assert reference == epochs
