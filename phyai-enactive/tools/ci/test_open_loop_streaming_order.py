"""Open-loop positions identify the same sharded samples across loader topologies."""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from enactive.data.trajectory.sharded.dataset import MixtureDataset, ShardedEpisodeDataset
from enactive.evaluation.open_loop.batch import build_batch_worker_dataloader
from enactive.evaluation.open_loop.single.runtime import _single_select_test_loader


class _Episode:
    def __init__(self, index):
        self.episode_index = index

    def close(self):
        pass


class _Source:
    episode_lengths = np.array([4, 4])

    def metadata(self):
        return {"dataset_name": "two-shards"}

    def load_episode(self, episode_index, *, video_size=None):
        return _Episode(episode_index)


def _extract(episode, step):
    return {"action": np.array([episode.episode_index, step], dtype=np.float32)}


def _keep_rows(rows):
    return rows


class _Collator:
    def __init__(self, *args, **kwargs):
        pass

    def for_worker(self):
        return _keep_rows


def _make_mixture():
    source = ShardedEpisodeDataset(
        _Source(),
        _extract,
        transforms=[],
        shard_size=4,
        shuffle=False,
        local_batch_size=1,
    )
    return MixtureDataset([source], batch_mixing=False, local_batch_size=1)


def _identities(batches):
    result = []
    for batch in batches:
        identities = []
        for sample in batch:
            meta = sample["sample_meta"]
            identity = (meta["episode_index"], meta["step_index"])
            assert sample["action"].tolist() == list(identity)
            identities.append(identity)
        result.append(identities)
    return result


@pytest.mark.parametrize("workers", [0, 1, 2])
def test_single_sharded_prefix_uses_logical_positions(workers):
    settings = SimpleNamespace(num_test_samples=5, sample_indices=None, seed=42, num_workers=workers, device="cpu")
    loader = DataLoader(_make_mixture(), batch_size=1, num_workers=workers, collate_fn=_keep_rows)
    labels, selected = _single_select_test_loader(settings, loader)

    assert labels == list(range(5))
    assert _identities(selected) == [[(0, 0)], [(0, 1)], [(0, 2)], [(0, 3)], [(1, 0)]]


@pytest.fixture
def batch_loader_factory(monkeypatch, tmp_path):
    from enactive.core.prompt.config import load_prompt_adapter
    from enactive.data import vla
    from enactive.evaluation.open_loop import collator

    monkeypatch.setattr(
        vla,
        "build_vla_data",
        lambda **kwargs: SimpleNamespace(
            train_dataset=_make_mixture(),
            data_kind="trajectory",
        ),
    )
    monkeypatch.setattr(vla, "load_vla_transform_metadata", lambda _path: None)
    monkeypatch.setattr(collator, "OpenLoopCollator", _Collator)
    prompt = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/nothink.py"

    def make_loader(workers, rank, labels):
        config = dict(
            model_path=str(tmp_path),
            metadata_path=str(tmp_path / "metadata.json"),
            metadata_config_path=str(tmp_path / "data.yaml"),
            dataset_backend="auto",
            streaming_dataset=True,
            seed=42,
            resolved_dataset_config={"action_horizon": 4},
            batch_size_per_gpu=2,
            dataloader_num_workers=workers,
            keep_gt_goal_texts=False,
            prompt_path=str(prompt),
        )
        runtime = SimpleNamespace(
            logger=logging.getLogger(__name__),
            model=SimpleNamespace(config=SimpleNamespace()),
            processor=None,
            normalizer=None,
            resolved_understander_memory_size=2,
            trajectory_representation="step_delta",
            inject_rel_pose_generator=False,
            prompt_adapter=load_prompt_adapter(prompt),
            generator_prompt_only=False,
            runtime_context_mix="none=1.0",
            state_input_mode="gen",
        )
        loader, _ = build_batch_worker_dataloader(
            config,
            runtime,
            rank,
            2,
            labels[rank::2],
            torch_dtype=torch.float32,
            memory_size=2,
            memory_step=1,
            goal_step=4,
        )
        return loader

    return make_loader


@pytest.mark.parametrize("workers", [0, 1, 2])
def test_batch_sharded_projects_logical_positions_and_keeps_the_tail(batch_loader_factory, workers):
    for rank, expected in enumerate([[[(0, 0), (0, 2)], [(1, 0)]], [[(0, 1), (0, 3)]]]):
        loader = batch_loader_factory(workers, rank, list(range(5)))
        assert _identities(loader) == expected
        assert loader.num_workers == workers


def test_batch_sharded_allows_an_empty_rank(batch_loader_factory):
    loader = batch_loader_factory(2, 1, [0])

    assert _identities(loader) == []
    assert loader.num_workers == 0
