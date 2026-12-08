from __future__ import annotations

import math
from typing import Any

from torch.utils.data import DataLoader, IterableDataset, Subset

from enactive.data.common.image_processing import validate_device_image_processing


class EpochAwareDataLoader(DataLoader):
    """DataLoader that forwards Trainer epoch changes to owned sampling objects."""

    def set_epoch(self, epoch: int) -> None:
        seen: set[int] = set()
        candidates = [
            getattr(self, "sampler", None),
            getattr(self, "batch_sampler", None),
            getattr(getattr(self, "batch_sampler", None), "sampler", None),
            getattr(self, "dataset", None),
        ]
        for candidate in candidates:
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            if isinstance(candidate, Subset):
                candidates.append(candidate.dataset)
            setter = getattr(candidate, "set_epoch", None)
            if callable(setter):
                setter(int(epoch))


def build_vla_dataloaders(
    *,
    vla_build: Any,
    vla_collator,
    training_args,
    train_drop_last: bool | None = None,
) -> tuple[DataLoader, DataLoader | None]:
    # ``VLACoTrainer`` receives an explicit loader, so Transformers cannot
    # apply ``TrainingArguments.dataloader_drop_last`` for us.  Resolve the
    # standard argument here while retaining an explicit override for eval and
    # other callers that intentionally need to keep every sample.
    if train_drop_last is None:
        train_drop_last = bool(getattr(training_args, "dataloader_drop_last", False))
    else:
        train_drop_last = bool(train_drop_last)

    num_workers = int(training_args.dataloader_num_workers)
    # Validate CPU-only diagnostic transforms before any worker is spawned.
    device = getattr(training_args, "device", "cpu")
    validate_device_image_processing(vla_build.train_dataset, device=device)
    if vla_build.eval_dataset is not None:
        validate_device_image_processing(vla_build.eval_dataset, device=device)
    worker_factory = getattr(vla_collator, "for_worker", None)
    worker_collator = worker_factory() if callable(worker_factory) else vla_collator
    train_loader_kwargs = {
        "dataset": vla_build.train_dataset,
        "collate_fn": worker_collator,
        "num_workers": num_workers,
        "pin_memory": training_args.dataloader_pin_memory,
        "drop_last": train_drop_last,
    }
    if num_workers > 0:
        train_loader_kwargs["persistent_workers"] = bool(getattr(training_args, "dataloader_persistent_workers", False))
        prefetch_factor = getattr(training_args, "dataloader_prefetch_factor", None)
        if prefetch_factor is not None:
            train_loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    if vla_build.train_batch_sampler is not None:
        train_loader_kwargs.pop("drop_last", None)
        batch_sampler = vla_build.train_batch_sampler
        # A batch sampler owns its own tail policy; DataLoader.drop_last is
        # invalid alongside ``batch_sampler``.  Configure the sampler when it
        # exposes the conventional mutable ``drop_last`` contract.  Unknown
        # custom samplers retain their existing behavior for the default false
        # setting, but fail loudly when the user explicitly requests dropping.
        if hasattr(batch_sampler, "drop_last"):
            batch_sampler.drop_last = bool(train_drop_last)
        elif train_drop_last:
            raise ValueError(
                "training.dataloader_drop_last=true requires the custom train "
                "batch sampler to expose a drop_last attribute"
            )
        train_loader_kwargs["batch_sampler"] = batch_sampler
    else:
        train_loader_kwargs.update(
            {
                "batch_size": training_args.per_device_train_batch_size,
                "sampler": vla_build.train_sampler,
                "shuffle": False,
            }
        )

    train_loader = EpochAwareDataLoader(**train_loader_kwargs)
    resume = getattr(training_args, "resume_from_checkpoint", None)
    if resume and not getattr(training_args, "ignore_data_skip", False):
        import json
        from pathlib import Path

        from enactive.data.common.mixtures import IterableMixtureDataset
        from enactive.data.common.resume import ResumeCollator, worker_skip_samples
        from enactive.data.trajectory.sharded.dataset import MixtureDataset

        dataset = train_loader.dataset
        if isinstance(dataset, (MixtureDataset, IterableMixtureDataset)):
            state = json.loads((Path(resume) / "trainer_state.json").read_text())
            accumulation = int(training_args.gradient_accumulation_steps)
            updates = optimizer_steps_per_epoch(train_loader, accumulation)
            epoch, step = divmod(int(state["global_step"]), updates)
            batches = step * accumulation
            if batches:
                workers = max(1, num_workers)
                counts = [dataset.worker_epoch_sample_count(worker=(worker, workers)) for worker in range(workers)]
                skips = worker_skip_samples(counts, int(train_loader.batch_size), batches, drop_last=train_drop_last)
                dataset._resume_prefix = (epoch, skips)
                train_loader.collate_fn = ResumeCollator(worker_collator)
                print(
                    f"[resume-data] epoch={epoch} skip_batches={batches} worker_samples={skips}; "
                    "payload loading disabled only for Trainer's skipped prefix",
                    flush=True,
                )

    eval_loader = None
    if vla_build.eval_dataset is not None:
        eval_loader_kwargs = {
            "dataset": vla_build.eval_dataset,
            "batch_size": training_args.per_device_eval_batch_size or training_args.per_device_train_batch_size,
            "shuffle": False,
            "collate_fn": worker_collator,
            "num_workers": num_workers,
            "pin_memory": training_args.dataloader_pin_memory,
            "drop_last": False,
        }
        if num_workers > 0:
            eval_loader_kwargs["persistent_workers"] = bool(
                getattr(training_args, "dataloader_persistent_workers", False)
            )
            prefetch_factor = getattr(training_args, "dataloader_prefetch_factor", None)
            if prefetch_factor is not None:
                eval_loader_kwargs["prefetch_factor"] = int(prefetch_factor)
        eval_loader = EpochAwareDataLoader(**eval_loader_kwargs)

    return train_loader, eval_loader


def is_streaming_vla_dataset(dataset) -> bool:
    """Return True for iterable training datasets that do not support random Subset."""
    return isinstance(dataset, IterableDataset)


def optimizer_steps_per_epoch(dataloader: DataLoader, gradient_accumulation_steps: int) -> int:
    """Derive optimizer updates from every batch, including the accumulation tail."""
    accumulation = max(1, int(gradient_accumulation_steps))
    return max(1, math.ceil(len(dataloader) / accumulation))


__all__ = [
    "EpochAwareDataLoader",
    "build_vla_dataloaders",
    "is_streaming_vla_dataset",
    "optimizer_steps_per_epoch",
]
