"""Contracts for topology-independent context and Pi flow random draws."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from enactive.core.common.training_rng import (
    TRAINING_RNG_KEY_FIELD,
    make_training_rng_key,
    require_training_rng_key,
    training_rng_seed,
    training_rng_uniform,
)
from enactive.data.common.mixtures import FiniteMixtureDataset, IterableMixtureDataset
from enactive.modeling.models.common.rtc_training import sample_rtc_training_prefix_lengths
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.training.sft.collator_helpers import sample_from_cumprobs


class _IndexDataset(torch.utils.data.Dataset):
    def __init__(self, length: int) -> None:
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        return {"index": int(index)}


def _key(sample_index: int, *, epoch: int = 0, cycle: int = 0) -> dict:
    return make_training_rng_key(
        training_seed=42,
        logical_epoch=epoch,
        component_name="dagger",
        component_index=0,
        source_identity=f"sample-index:{sample_index}",
        sampling_cycle=cycle,
    )


def test_rng_domains_are_stable_and_semantically_separated() -> None:
    key = _key(7)

    assert training_rng_seed(key, domain="context") == training_rng_seed(
        dict(reversed(list(key.items()))),
        domain="context",
    )
    assert len(
        {
            training_rng_seed(key, domain="context"),
            training_rng_seed(key, domain="flow_noise"),
            training_rng_seed(key, domain="flow_rtc_prefix"),
            training_rng_seed(key, domain="flow_time"),
        }
    ) == 4
    assert training_rng_seed(_key(7, epoch=1), domain="context") != training_rng_seed(
        key,
        domain="context",
    )
    assert training_rng_seed(_key(7, cycle=1), domain="context") != training_rng_seed(
        key,
        domain="context",
    )


def test_iterable_mixture_key_does_not_depend_on_world_size_or_rank() -> None:
    by_world_size = {}
    for world_size in (1, 2, 4):
        records = {}
        for rank in range(world_size):
            dataset = IterableMixtureDataset(
                [(_IndexDataset(32), "dagger")],
                seed=42,
                rank=rank,
                world_size=world_size,
                local_batch_size=4,
            )
            for sample in dataset:
                records[int(sample["index"])] = sample["sample_meta"][TRAINING_RNG_KEY_FIELD]
        assert sorted(records) == list(range(32))
        by_world_size[world_size] = records

    assert by_world_size[1] == by_world_size[2] == by_world_size[4]


@pytest.mark.parametrize("mixture_type", [FiniteMixtureDataset, IterableMixtureDataset])
def test_mixed_sequence_rng_follows_outer_draw_without_mutating_source(mixture_type) -> None:
    original_key = _key(5)
    source = [{
        "sample_meta": {"episode_index": 5},
        "sequence_steps": [
            {"sample_meta": {"step_index": step, TRAINING_RNG_KEY_FIELD: original_key}}
            for step in range(2)
        ],
    }]
    mixture = mixture_type([(source, "sequence")], seed=17)

    def draw(epoch):
        mixture.set_epoch(epoch)
        sample = mixture[0] if mixture_type is FiniteMixtureDataset else next(iter(mixture))
        return [require_training_rng_key(step["sample_meta"]) for step in sample["sequence_steps"]]

    initial = draw(0)
    assert draw(0) == initial
    assert initial[0] != initial[1]
    assert all(key["training_seed"] == 17 and key["logical_epoch"] == 1 for key in draw(1))
    assert all(require_training_rng_key(step["sample_meta"]) == original_key for step in source[0]["sequence_steps"])


def test_context_noise_time_and_rtc_prefix_match_after_batch_partitioning() -> None:
    keys = [_key(index) for index in range(32)]
    cumprobs = [(0.25, "none"), (0.75, "future"), (1.0, "cot")]
    reference_context = {
        index: sample_from_cumprobs(
            cumprobs,
            value=training_rng_uniform(key, domain="context"),
        )
        for index, key in enumerate(keys)
    }

    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(flow)
    flow.config = SimpleNamespace(noise_beta_alpha=1.5, noise_beta_beta=1.0)

    def draw_batches(batch_size: int):
        context = {}
        noise = {}
        rtc_prefix = {}
        time = {}
        for start in range(0, len(keys), batch_size):
            batch_keys = keys[start : start + batch_size]
            noise_seeds = torch.tensor(
                [training_rng_seed(key, domain="flow_noise") for key in batch_keys]
            )
            time_seeds = torch.tensor(
                [training_rng_seed(key, domain="flow_time") for key in batch_keys]
            )
            rtc_prefix_seeds = torch.tensor(
                [
                    training_rng_seed(key, domain="flow_rtc_prefix")
                    for key in batch_keys
                ]
            )
            batch_noise = flow.sample_noise(
                noise_seeds,
                shape=torch.Size((len(batch_keys), 8, 4)),
                device=torch.device("cpu"),
            )
            batch_time = flow.sample_time(
                time_seeds,
                batch_size=len(batch_keys),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            batch_rtc_prefix = sample_rtc_training_prefix_lengths(
                torch.ones((len(batch_keys), 8, 4), dtype=torch.bool),
                max_delay_steps=5,
                seeds=rtc_prefix_seeds,
            )
            for offset, key in enumerate(batch_keys):
                index = start + offset
                context[index] = sample_from_cumprobs(
                    cumprobs,
                    value=training_rng_uniform(key, domain="context"),
                )
                noise[index] = batch_noise[offset]
                rtc_prefix[index] = batch_rtc_prefix[offset]
                time[index] = batch_time[offset]
        return context, noise, rtc_prefix, time

    batch8 = draw_batches(8)
    batch4 = draw_batches(4)
    assert batch8[0] == batch4[0] == reference_context
    for index in range(len(keys)):
        torch.testing.assert_close(batch8[1][index], batch4[1][index], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch8[2][index], batch4[2][index], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch8[3][index], batch4[3][index], rtol=0.0, atol=0.0)


def test_missing_training_rng_key_fails_before_sampling() -> None:
    with pytest.raises(KeyError, match=TRAINING_RNG_KEY_FIELD):
        require_training_rng_key({"source": "dagger"})
