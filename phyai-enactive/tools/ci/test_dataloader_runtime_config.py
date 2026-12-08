from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Sampler, TensorDataset
from transformers import Trainer, TrainingArguments

from enactive.data.common.dataloaders import (
    build_vla_dataloaders,
    optimizer_steps_per_epoch,
)
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.runtime_config import TrainerRuntimeConfig


def _build_args(
    *,
    num_workers: int,
    persistent_workers: bool,
    prefetch_factor: int | None,
    dataloader_drop_last: bool = False,
):
    return SimpleNamespace(
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=persistent_workers,
        dataloader_prefetch_factor=prefetch_factor,
        dataloader_drop_last=dataloader_drop_last,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
    )


def _build_data():
    dataset = TensorDataset(torch.arange(8))
    return SimpleNamespace(
        train_dataset=dataset,
        eval_dataset=dataset,
        train_batch_sampler=None,
        train_sampler=None,
    )


def test_dataloader_honors_worker_runtime_settings():
    train_loader, eval_loader = build_vla_dataloaders(
        vla_build=_build_data(),
        vla_collator=None,
        training_args=_build_args(num_workers=2, persistent_workers=False, prefetch_factor=1),
    )

    assert train_loader.persistent_workers is False
    assert train_loader.prefetch_factor == 1
    assert eval_loader is not None
    assert eval_loader.persistent_workers is False
    assert eval_loader.prefetch_factor == 1


@pytest.mark.parametrize("invalid_split", ["train_dataset", "eval_dataset"])
def test_dataloader_rejects_cpu_only_image_backend_before_constructing_workers(monkeypatch, invalid_split):
    import enactive.data.common.dataloaders as module

    class CPUOnlyTransform:
        def validate_image_device(self, device):
            if device.type == "cuda":
                raise ValueError("CPU-only image backend cannot prepare CUDA inputs")

    build = _build_data()
    setattr(build, invalid_split, SimpleNamespace(transforms=[CPUOnlyTransform()]))
    args = _build_args(num_workers=2, persistent_workers=True, prefetch_factor=2)
    args.device = "cuda:0"

    def unexpected_loader(*args, **kwargs):
        raise AssertionError("DataLoader was constructed before image backend validation")

    monkeypatch.setattr(module, "EpochAwareDataLoader", unexpected_loader)
    with pytest.raises(ValueError, match="CPU-only image backend"):
        build_vla_dataloaders(vla_build=build, vla_collator=None, training_args=args)


def test_dataloader_omits_worker_only_settings_for_main_process_loading():
    train_loader, eval_loader = build_vla_dataloaders(
        vla_build=_build_data(),
        vla_collator=None,
        training_args=_build_args(num_workers=0, persistent_workers=True, prefetch_factor=1),
    )

    assert train_loader.persistent_workers is False
    assert train_loader.prefetch_factor is None
    assert eval_loader is not None
    assert eval_loader.persistent_workers is False
    assert eval_loader.prefetch_factor is None


def test_dataloader_forwards_trainer_epoch_to_sampler() -> None:
    class EpochSampler(Sampler):
        def __init__(self) -> None:
            self.epochs: list[int] = []

        def __iter__(self):
            return iter(range(8))

        def __len__(self) -> int:
            return 8

        def set_epoch(self, epoch: int) -> None:
            self.epochs.append(epoch)

    build = _build_data()
    sampler = EpochSampler()
    build.train_sampler = sampler
    train_loader, _ = build_vla_dataloaders(
        vla_build=build,
        vla_collator=None,
        training_args=_build_args(num_workers=0, persistent_workers=False, prefetch_factor=None),
    )

    train_loader.set_epoch(3)

    assert sampler.epochs == [3]


def test_training_dataloader_keeps_the_epoch_tail_by_default() -> None:
    build = _build_data()
    build.train_dataset = TensorDataset(torch.arange(5))

    train_loader, _ = build_vla_dataloaders(
        vla_build=build,
        vla_collator=None,
        training_args=_build_args(
            num_workers=0,
            persistent_workers=False,
            prefetch_factor=None,
        ),
    )

    batches = list(train_loader)
    assert len(train_loader) == len(batches) == 3
    assert sum(int(batch[0].numel()) for batch in batches) == 5
    assert optimizer_steps_per_epoch(train_loader, gradient_accumulation_steps=2) == 2


@pytest.mark.parametrize(
    ("drop_last", "expected_batches", "expected_samples"),
    [
        (False, 3, 5),
        (True, 2, 4),
    ],
)
def test_training_dataloader_honors_runtime_drop_last(
    drop_last: bool,
    expected_batches: int,
    expected_samples: int,
) -> None:
    build = _build_data()
    build.train_dataset = TensorDataset(torch.arange(5))
    args = _build_args(
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        dataloader_drop_last=drop_last,
    )

    train_loader, _ = build_vla_dataloaders(
        vla_build=build,
        vla_collator=None,
        training_args=args,
    )

    batches = list(train_loader)
    assert train_loader.drop_last is drop_last
    assert len(batches) == expected_batches
    assert sum(int(batch[0].numel()) for batch in batches) == expected_samples


def test_explicit_train_drop_last_override_keeps_eval_tail() -> None:
    build = _build_data()
    build.train_dataset = TensorDataset(torch.arange(5))
    args = _build_args(
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        dataloader_drop_last=True,
    )

    train_loader, _ = build_vla_dataloaders(
        vla_build=build,
        vla_collator=None,
        training_args=args,
        train_drop_last=False,
    )

    assert train_loader.drop_last is False
    assert len(list(train_loader)) == 3


def test_custom_batch_sampler_receives_runtime_drop_last() -> None:
    class BatchSampler(Sampler[list[int]]):
        def __init__(self) -> None:
            self.drop_last = False

        def __iter__(self):
            indices = [[0, 1], [2, 3]]
            if not self.drop_last:
                indices.append([4])
            return iter(indices)

        def __len__(self) -> int:
            return 2 if self.drop_last else 3

    build = _build_data()
    build.train_dataset = TensorDataset(torch.arange(5))
    sampler = BatchSampler()
    build.train_batch_sampler = sampler
    args = _build_args(
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        dataloader_drop_last=True,
    )

    train_loader, _ = build_vla_dataloaders(
        vla_build=build,
        vla_collator=None,
        training_args=args,
    )

    assert sampler.drop_last is True
    assert len(list(train_loader)) == 2


def test_ddp_gradient_as_bucket_view_is_applied_without_static_graph(monkeypatch) -> None:
    """The independent runtime flag must survive Trainer's DDP handler setup."""

    def parent_wrap(self, model, training=True, dataloader=None):
        del training, dataloader
        self.accelerator.ddp_handler = SimpleNamespace(
            static_graph=False,
            gradient_as_bucket_view=False,
        )
        return model

    monkeypatch.setattr(Trainer, "_wrap_model", parent_wrap)
    trainer = object.__new__(VLACoTrainer)
    trainer.trainer_runtime_config = TrainerRuntimeConfig(
        enable_ddp_static_graph=False,
        enable_ddp_gradient_as_bucket_view=True,
    )
    trainer.accelerator = SimpleNamespace(ddp_handler=None)
    trainer.is_world_process_zero = lambda: False

    model = object()
    assert trainer._wrap_model(model) is model
    assert trainer.accelerator.ddp_handler.gradient_as_bucket_view is True
    assert trainer.accelerator.ddp_handler.static_graph is False


def test_trainer_consumes_the_gradient_accumulation_tail(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    seen: list[int] = []

    class CountingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
            seen.extend(int(item) for item in value.reshape(-1))
            return {"loss": (self.scale * (value.float() + 1.0)).square().mean()}

    dataset = TensorDataset(torch.arange(5))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        drop_last=False,
        collate_fn=lambda rows: {"value": torch.stack([row[0] for row in rows])},
    )
    args = TrainingArguments(
        output_dir=tmp_path,
        report_to=[],
        use_cpu=True,
        max_steps=optimizer_steps_per_epoch(loader, 2),
        gradient_accumulation_steps=2,
        disable_tqdm=True,
        remove_unused_columns=False,
    )
    trainer = VLACoTrainer(
        model=CountingModel(),
        args=args,
        train_dataloader=loader,
    )

    result = trainer.train()

    assert result.global_step == 2
    assert seen == [0, 1, 2, 3, 4]
