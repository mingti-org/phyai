"""Real LIBERO producer -> feature adapter -> collator owns stable training draws."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, training_rng_seed
from enactive.data.common.dataloaders import EpochAwareDataLoader
from enactive.data.trajectory.libero import OpenPILiberoDataset, build_libero_trajectory_data
from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter, adapt_pi_training_batch
from enactive.training.sft.collator_model_ready import collate_model_ready_features
from tools.ci.test_libero_visual_history import _write_fixture
from tools.ci.test_openpi_libero_policy import _Tokenizer


def _collate(features, *, adapter):
    return collate_model_ready_features([adapter(feature) for feature in features],
                                       target_dtype=torch.float32, batch_adapter=adapt_pi_training_batch)


def test_libero_episode_iteration_orders_metadata_without_changing_map_indices(tmp_path):
    _write_fixture(tmp_path)
    episodes = tmp_path / 'meta/episodes.jsonl'
    episodes.write_text('\n'.join(reversed(episodes.read_text().splitlines())) + '\n')
    dataset = OpenPILiberoDataset(tmp_path, action_horizon=3)
    assert dataset[0]['sample_meta']['episode_index'] == 1
    assert dataset._episode_cache
    dataset.clear_runtime_caches()
    assert not dataset._episode_cache
    indices = list(dataset.iter_episode_indices(step=2))
    assert indices == [3, 5, 7, 0, 2]
    assert not dataset._episode_cache  # Traversal reads catalogue metadata only.
    identities = [(dataset[index]['sample_meta']['episode_index'], dataset[index]['sample_meta']['frame_index'])
                  for index in indices]
    assert identities == [(0, 0), (0, 2), (0, 4), (1, 0), (1, 2)]
    with pytest.raises(ValueError, match='positive integer'):
        list(dataset.iter_episode_indices(step=0))


def test_libero_training_keys_and_flow_draws_match_across_rank_workers_and_resume(tmp_path):
    source = tmp_path / "source"
    _write_fixture(source)
    tokenizer = tmp_path / "policy_tokenizer.model"
    tokenizer.write_bytes(b"Tokenizer is replaced; all data and collation paths are production code")
    expected = None
    for world_size, workers in ((1, 0), (2, 0), (1, 2), (2, 2)):
        observed = {0: {}, 3: {}}
        for rank in range(world_size):
            built = build_libero_trajectory_data(
                config={"shuffle": False, "datasets": [{"path": str(source)}]},
                training_args=SimpleNamespace(seed=19, dataloader_drop_last=False),
                action_horizon=2, world_size=world_size, rank=rank, is_main_process=False,
            )
            adapter = Pi05TrainingFeatureAdapter(tokenizer_path=tokenizer, norm_stats=built.norm_stats,
                                                image_token_id=1, image_seq_len=4, image_size=8)
            adapter._tokenizer = _Tokenizer()
            loader = EpochAwareDataLoader(
                built.train_dataset, batch_size=1, sampler=built.train_sampler,
                collate_fn=partial(_collate, adapter=adapter), num_workers=workers,
                persistent_workers=bool(workers),
            )
            try:
                for epoch in observed:
                    loader.set_epoch(epoch)
                    for batch in loader:
                        meta, = batch["sample_meta"]
                        identity = meta["episode_index"], meta["frame_index"]
                        assert identity not in observed[epoch]
                        key = meta[TRAINING_RNG_KEY_FIELD]
                        assert key["training_seed"] == 19
                        assert key["logical_epoch"] == epoch
                        assert key["source_identity"] == dict(zip(("episode_index", "frame_index"), identity))
                        seeds = {domain: batch[f"{domain}_seeds"].item()
                                 for domain in ("flow_noise", "flow_time", "flow_rtc_prefix")}
                        assert seeds == {domain: training_rng_seed(key, domain=domain) for domain in seeds}
                        observed[epoch][identity] = seeds
            finally:
                if workers and loader._iterator is not None:
                    loader._iterator._shutdown_workers()
        assert len(observed[0]) == len(observed[3]) == 8
        assert all(observed[0][identity] != observed[3][identity] for identity in observed[0])
        if expected is None:
            expected = observed
        else:
            assert observed == expected

    # Reopening a moved dataset at the saved epoch yields identical draws.
    moved = tmp_path / "renamed"
    _write_fixture(moved)
    restored = OpenPILiberoDataset(moved, seed=19)
    restored.set_epoch(3)
    for index in range(len(restored)):
        meta = restored[index]["sample_meta"]
        identity = meta["episode_index"], meta["frame_index"]
        assert expected[3][identity] == {
            domain: training_rng_seed(meta[TRAINING_RNG_KEY_FIELD], domain=domain)
            for domain in ("flow_noise", "flow_time", "flow_rtc_prefix")
        }


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_libero_explicit_seed_and_fraction_preserve_physical_sample_identity(tmp_path, fraction):
    _write_fixture(tmp_path)
    def build(seed):
        return build_libero_trajectory_data(
            config={"seed": seed, "shuffle": False,
                    "datasets": [{"path": str(tmp_path), "sample_fraction": fraction}]},
            training_args=SimpleNamespace(seed=99), action_horizon=2,
            world_size=1, rank=0, is_main_process=False,
        ).train_dataset

    dataset = build(7)
    loader = EpochAwareDataLoader(dataset, batch_size=None)
    loader.set_epoch(2)
    native = OpenPILiberoDataset(tmp_path, seed=7)
    native.set_epoch(2)
    native_keys = {(sample["sample_meta"]["episode_index"], sample["sample_meta"]["frame_index"]):
                   sample["sample_meta"][TRAINING_RNG_KEY_FIELD] for sample in native}
    for sample in loader:
        meta = sample["sample_meta"]
        assert meta[TRAINING_RNG_KEY_FIELD] == native_keys[(meta["episode_index"], meta["frame_index"])]
    first = build(7)[0]["sample_meta"][TRAINING_RNG_KEY_FIELD]
    other = build(8)[0]["sample_meta"][TRAINING_RNG_KEY_FIELD]
    assert first["training_seed"] == 7 and other["training_seed"] == 8
    assert training_rng_seed(first, domain="flow_noise") != training_rng_seed(other, domain="flow_noise")
