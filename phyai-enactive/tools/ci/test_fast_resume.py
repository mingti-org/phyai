import json
from types import SimpleNamespace

import numpy as np
import pytest
from accelerate import skip_first_batches
from torch.utils.data import IterableDataset

from enactive.data.common.dataloaders import build_vla_dataloaders
from enactive.data.common.mixtures import IterableMixtureDataset
from enactive.data.common.resume import ResumeCollator, SkippedSample
from tools.ci.test_batch_mixing_memory import make_mixture


def records(features):
    return [(f['sample_meta'], f['actions'].tolist(), f['action_mask'].tolist()) for f in features]


def build(dataset, tmp_path, workers, step=None, persistent=False, *, drop_last=False, collator=records):
    resume = None
    if step is not None:
        resume = str(tmp_path)
        (tmp_path / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
    args = SimpleNamespace(dataloader_num_workers=workers, dataloader_pin_memory=False,
        dataloader_persistent_workers=persistent, dataloader_prefetch_factor=2,
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        resume_from_checkpoint=resume, ignore_data_skip=False)
    data = SimpleNamespace(train_dataset=dataset, eval_dataset=None,
                           train_sampler=None, train_batch_sampler=None)
    return build_vla_dataloaders(
        vla_build=data, vla_collator=collator, training_args=args, train_drop_last=drop_last,
    )[0]


class CountingMapDataset:
    def __init__(self, length):
        self.length = length
        self.calls = 0

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self.calls += 1
        return {
            'sample_meta': {'sample_index': index},
            'actions': np.asarray([index]),
            'action_mask': np.asarray([False]),
        }


def make_mixed(rank=0, world_size=1, *, nested=False):
    navigation = make_mixture(sources=3, lengths=(49, 53, 65, 70), rank=rank, world_size=world_size)
    mixed = IterableMixtureDataset(
        [(navigation, 'navigation'), (CountingMapDataset(37), 'vqa')],
        rank=rank, world_size=world_size, local_batch_size=4,
    )
    if nested:
        mixed = IterableMixtureDataset(
            [(mixed, 'inner'), (CountingMapDataset(13), 'replay')],
            rank=rank, world_size=world_size, local_batch_size=4,
        )
    return mixed


@pytest.mark.parametrize('workers', [0, 1, 2, 3])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('step', [1, 7, 35])
def test_suffix_matches_native_skip(tmp_path, workers, rank, step):
    kwargs = dict(sources=3, lengths=(49, 53, 65, 70), world_size=2, rank=rank)
    slow = build(make_mixture(**kwargs), tmp_path, workers)
    fast = build(make_mixture(**kwargs), tmp_path, workers, step)
    slow.set_epoch(0)
    fast.set_epoch(0)
    expected = list(skip_first_batches(slow, step * 2))
    actual = list(skip_first_batches(fast, step * 2))
    assert actual == expected
    assert len(fast) == len(slow)
    # Prefix is epoch-specific; next epoch must not contain placeholders.
    fast.set_epoch(1)
    slow.set_epoch(1)
    assert list(fast) == list(slow)


def test_skipped_prefix_does_not_load_or_transform(tmp_path):
    mixture = make_mixture()
    build(mixture, tmp_path, 0, 7)
    it = iter(mixture)
    for _ in range(7 * 2 * 4):
        assert isinstance(next(it), SkippedSample)
    assert sum(len(d.loader.loaded) for d in mixture.datasets) == 0
    assert sum(d.transforms[0].calls for d in mixture.datasets) == 0
    assert not isinstance(next(it), SkippedSample)
    assert sum(d.transforms[0].calls for d in mixture.datasets) == 1
    it.close()


def test_mixed_placeholder_batch_is_rejected():
    with pytest.raises(RuntimeError, match='inside a batch'):
        ResumeCollator(records)([SkippedSample(), {}])


def test_resume_second_epoch(tmp_path):
    slow = build(make_mixture(), tmp_path, 2)
    updates = (len(slow) + 1) // 2
    fast = build(make_mixture(), tmp_path, 2, updates + 7, persistent=True)
    slow.set_epoch(1)
    fast.set_epoch(1)
    assert list(skip_first_batches(fast, 14)) == list(skip_first_batches(slow, 14))
    fast.set_epoch(2)
    slow.set_epoch(2)
    assert list(fast) == list(slow)


@pytest.mark.parametrize('workers', [0, 1, 2, 3])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('step', [1, 7, 35])
def test_mixed_suffix_matches_native_skip(tmp_path, workers, rank, step):
    slow = build(make_mixed(rank, world_size=2), tmp_path, workers)
    fast = build(make_mixed(rank, world_size=2), tmp_path, workers, step)
    assert list(skip_first_batches(fast, step * 2)) == list(skip_first_batches(slow, step * 2))
    assert len(fast) == len(slow)


def test_nested_mixed_prefix_avoids_payloads_and_worker_collation(tmp_path, capsys):
    def worker_collator(features):
        return records(features)

    class Collator:
        def for_worker(self):
            return worker_collator

        def __call__(self, features):
            pytest.fail('The training loader must use the worker collator')

    mixed = make_mixed(nested=True)
    loader = build(mixed, tmp_path, 0, 7, collator=Collator())
    with_prefix = iter(loader)
    for _ in range(14):
        assert next(with_prefix) == {}
    inner, replay = (dataset for dataset, _ in mixed.components)
    navigation, vqa = (dataset for dataset, _ in inner.components)
    assert vqa.calls == replay.calls == 0
    assert sum(len(dataset.loader.loaded) for dataset in navigation.datasets) == 0
    assert sum(dataset.transforms[0].calls for dataset in navigation.datasets) == 0
    assert 'references=56/56' in capsys.readouterr().out
    assert next(with_prefix)


def test_nested_mixed_resume_second_epoch_persistent(tmp_path):
    slow = build(make_mixed(world_size=2, nested=True), tmp_path, 2, persistent=True)
    updates = (len(slow) + 1) // 2
    fast = build(make_mixed(world_size=2, nested=True), tmp_path, 2, updates + 7, persistent=True)
    fast.set_epoch(1)
    slow.set_epoch(1)
    fast_batches = list(fast)
    slow_batches = list(slow)
    assert fast_batches[:14] == [{}] * 14
    assert fast_batches[14:] == slow_batches[14:]
    fast.set_epoch(2)
    slow.set_epoch(2)
    assert list(fast) == list(slow)


@pytest.mark.parametrize('workers', [0, 2])
@pytest.mark.parametrize('drop_last', [False, True])
@pytest.mark.parametrize('local_batch_size', [0, 4])
def test_map_only_iterable_mixture_resume_tail(tmp_path, workers, drop_last, local_batch_size):
    def fixture():
        return IterableMixtureDataset(
            [(CountingMapDataset(37), 'first'), (CountingMapDataset(13), 'second')],
            local_batch_size=local_batch_size,
        )

    slow = build(fixture(), tmp_path, workers, drop_last=drop_last)
    step = 5 if drop_last else 6
    fast = build(fixture(), tmp_path, workers, step=step, drop_last=drop_last)
    fast_batches = list(fast)
    assert fast_batches[:2 * step] == [{}] * (2 * step)
    assert fast_batches[2 * step:] == list(skip_first_batches(slow, 2 * step))


def test_standalone_map_loader_keeps_native_skip(tmp_path):
    dataset = CountingMapDataset(37)
    loader = build(dataset, tmp_path, 0, step=3)
    batches = list(skip_first_batches(loader, 6))
    assert dataset.calls == 37 - 24
    assert batches[0][0][0]['sample_index'] == 24


def test_unsupported_iterable_child_is_rejected_before_replay(tmp_path):
    class UnsupportedStream(IterableDataset):
        def __len__(self):
            return 37

        def __iter__(self):
            pytest.fail('An unsupported stream must be rejected before iteration')

    mixed = IterableMixtureDataset([(UnsupportedStream(), 'unsupported')])
    with pytest.raises(TypeError, match='UnsupportedStream'):
        build(mixed, tmp_path, 0, step=2)


@pytest.mark.parametrize('value', [None, False, 'false', 'none', 'off', 'no', ''])
def test_disabled_resume_is_normalized_before_builder(tmp_path, monkeypatch, value):
    from enactive.training.sft import train_builder

    args = SimpleNamespace(seed=42, output_dir=str(tmp_path), resume_from_checkpoint=value)
    monkeypatch.setattr(train_builder, 'remove_training_completion_record', lambda _: None)

    class BuilderReached(Exception):
        pass

    def capture(*unused, **kwargs):
        assert args.resume_from_checkpoint is None
        raise BuilderReached

    monkeypatch.setattr(train_builder, 'build_enactive_trainer', capture)
    with pytest.raises(BuilderReached):
        train_builder.run_enactive_training(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), args, SimpleNamespace())


def tensor_collator(features):
    import torch
    return {'x': torch.tensor([float(f['actions'][0]) / 100 for f in features]).reshape(-1, 1)}


@pytest.mark.parametrize('accumulation', [1, 2, 3])
@pytest.mark.parametrize('mixed', [False, True])
def test_cpu_trainer_resume_update_equivalence(tmp_path, accumulation, mixed):
    """Real Trainer checkpoint restore and updates, with no GPU/model assets."""
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x):
            return {'loss': (self.linear(x) - 0.3).square().mean()}

    class LoaderTrainer(Trainer):
        def get_train_dataloader(self):
            return self.explicit_loader

    def run(name, checkpoint=None, fast=False):
        set_seed(17)
        args = TrainingArguments(output_dir=str(tmp_path / name), use_cpu=True,
            per_device_train_batch_size=4, gradient_accumulation_steps=accumulation,
            max_steps=4, save_steps=2, save_strategy='steps', report_to=[],
            disable_tqdm=True, learning_rate=0.01, seed=17, dataloader_num_workers=0)
        args.resume_from_checkpoint = str(checkpoint) if fast else None
        dataset = make_mixed() if mixed else make_mixture(sources=1, lengths=(64,))
        data = SimpleNamespace(train_dataset=dataset,
                               eval_dataset=None, train_sampler=None, train_batch_sampler=None)
        loader, _ = build_vla_dataloaders(vla_build=data, vla_collator=tensor_collator, training_args=args)
        trainer = LoaderTrainer(model=TinyModel(), args=args)
        trainer.explicit_loader = loader
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        return trainer

    full = run('full')
    checkpoint = tmp_path / 'full' / 'checkpoint-2'
    slow = run('slow', checkpoint)
    fast = run('fast', checkpoint, fast=True)
    for other in (slow, fast):
        assert other.state.global_step == full.state.global_step == 4
        assert other.lr_scheduler.state_dict() == full.lr_scheduler.state_dict()
        for a, b in zip(full.model.parameters(), other.model.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        expected = full.optimizer.state_dict()
        actual = other.optimizer.state_dict()
        assert expected['param_groups'] == actual['param_groups']
        for key, state in expected['state'].items():
            for field, value in state.items():
                torch.testing.assert_close(value, actual['state'][key][field], rtol=0, atol=0)
