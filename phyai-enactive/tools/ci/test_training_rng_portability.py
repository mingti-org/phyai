"""Path relocation changes I/O only, including real DAgger image decoding."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, training_rng_seed, training_rng_uniform
from enactive.data.dagger.dataset import DaggerVLADataset
from enactive.data.dagger.record_io import append_record
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    FiniteMixtureDataset,
    IterableMixtureDataset,
)
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.training.sft.collator_helpers import sample_from_cumprobs
from tools.ci.test_trajectory_training_rng import _native


def _draw_snapshot(samples, *, batch_size):
    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(flow)
    flow.config = SimpleNamespace(noise_beta_alpha=1.5, noise_beta_beta=1.0)
    result = {}
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        keys = [sample["sample_meta"][TRAINING_RNG_KEY_FIELD] for sample in batch]
        seeds = {domain: torch.tensor([training_rng_seed(key, domain=domain) for key in keys])
                 for domain in ("flow_noise", "flow_time")}
        noise = flow.sample_noise(seeds["flow_noise"], shape=torch.Size((len(batch), 2, 4)),
                                  device=torch.device("cpu"))
        time = flow.sample_time(seeds["flow_time"], batch_size=len(batch),
                                device=torch.device("cpu"), dtype=torch.float32)
        for index, (sample, key) in enumerate(zip(batch, keys)):
            encoded = json.dumps(key, sort_keys=True)
            assert encoded not in result, "different source positions must not share an RNG identity"
            context = sample_from_cumprobs([(0.25, "none"), (0.75, "future"), (1.0, "cot")],
                                           value=training_rng_uniform(key, domain="context"))
            images = sample.get("understander_images")
            result[encoded] = (context, noise[index].tolist(), time[index].item(),
                               None if images is None else images.tolist())
    return result


@pytest.mark.parametrize("kind", ["map", "map_mixture", "shard", "shard_mixture"])
def test_native_relocation_preserves_actual_context_noise_time(monkeypatch, kind):
    before = _native(kind, monkeypatch, names=("/old/A", "/old/B"))
    after = _native(kind, monkeypatch, names=("/moved/renamed-X", "/moved/renamed-Y"))
    before.set_epoch(3)
    after.set_epoch(3)
    assert _draw_snapshot(list(before), batch_size=5) == _draw_snapshot(list(after)[::-1], batch_size=3)


@pytest.mark.parametrize("execution", ["map", "sharded"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("subset_nested", [False, True])
def test_dagger_relocation_and_index_rename_preserve_images_and_draws(
    tmp_path, monkeypatch, execution, mixed, subset_nested,
):
    original = tmp_path / "original-collection"
    frames = original / "shards/g32/node1/workers/gpu_7/frames"
    frames.mkdir(parents=True)
    image = frames / "front.png"
    Image.new("RGB", (8, 6), (20, 40, 60)).save(image)
    replay = original / "all_samples.relative.jsonl"
    for step in range(8):
        append_record(replay, {
            "schema": "enactive_dagger_v1", "image_path": str(image),
            "understander_image_paths": [str(image)], "understander_indices": [step],
            "understander_states_xyzyaw": [[0.0, 0.0, 0.0, 0.0]],
            "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
            "teacher_action_chunk": [[0.1, 0.0, 0.0, 0.0]] * 2,
            "intervene_flags": [True] * 2,
            "loss_weights": [1.0] * 2, "correction_weight": 1.0,
            "instruction": f"sample-{step}",
        })

    def snapshots(path, *, moved):
        dagger = DaggerVLADataset(
            path, action_stats={"q01": [-1.0] * 4, "q99": [1.0] * 4},
            state_stats={"min": [-1.0] * 4, "max": [1.0] * 4},
            action_horizon=2, understander_memory_size=2, understander_image_size=(8, 6),
        )
        if subset_nested:
            dagger = DeterministicFractionDataset(dagger, sample_fraction=0.5, seed=17)
        components = []
        if mixed:
            kind = "map_mixture" if execution == "map" else "shard_mixture"
            native = _native(kind, monkeypatch, annotate=False,
                             names=(str(path.parent / "base-A"), str(path.parent / "base-B")))
            components.append((native, "map_base" if execution == "map" else "sharded_base"))
        components.append((dagger, f"dagger_jsonl:{path}"))
        dataset = (FiniteMixtureDataset(components, seed=7) if execution == "map"
                   else IterableMixtureDataset(components, seed=7, local_batch_size=0))
        if subset_nested:
            dataset = IterableMixtureDataset([(dataset, str(path.parent))], seed=23, local_batch_size=0)
        expected_size = (32 if mixed else 0) + (4 if subset_nested else 8)
        results = []
        for epoch in (0, 2):
            dataset.set_epoch(epoch)
            cycles = (0, 1) if isinstance(dataset, IterableMixtureDataset) else (0,)
            for cycle in cycles:
                samples = (list(dataset.iter_sampling_cycle(epoch, cycle))
                           if isinstance(dataset, IterableMixtureDataset) else list(dataset))
                assert len(samples) == expected_size
                results.append(_draw_snapshot(samples[::-1] if moved else samples, batch_size=3 if moved else 5))
        assert all(results[0].keys().isdisjoint(result) for result in results[1:])
        return results

    before = snapshots(replay, moved=False)
    relocated = tmp_path / "other-server-renamed-collection"
    original.rename(relocated)
    renamed_replay = relocated / "all_samples.jsonl"
    (relocated / replay.name).rename(renamed_replay)
    monkeypatch.chdir(tmp_path.parent)
    assert snapshots(renamed_replay, moved=True) == before
