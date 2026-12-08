"""Identify the ordered replay inputs used by SFT data skipping."""

from __future__ import annotations

import hashlib
import json
from struct import Struct

from torch.utils.data import ConcatDataset, Subset

from enactive.data.common.mixtures import DeterministicFractionDataset, FiniteMixtureDataset, IterableMixtureDataset
from enactive.data.dagger.dataset import DaggerVLADataset


def _contains_replay(dataset: object) -> bool:
    if isinstance(dataset, DaggerVLADataset):
        return True
    if isinstance(dataset, (DeterministicFractionDataset, Subset)):
        return _contains_replay(dataset.dataset)
    if isinstance(dataset, IterableMixtureDataset):
        return any(_contains_replay(component) for component, _ in dataset.global_sampling_components)
    if isinstance(dataset, FiniteMixtureDataset):
        return any(_contains_replay(component) for component, _ in dataset.components)
    if isinstance(dataset, ConcatDataset):
        return any(_contains_replay(component) for component in dataset.datasets)
    return False


def _subset_indices_sha256(dataset: Subset) -> str:
    digest = hashlib.sha256()
    encode = Struct("<q").pack
    for index in dataset.indices:
        digest.update(encode(int(index)))
    return digest.hexdigest()


def _sampling_identity(dataset) -> dict:
    if isinstance(dataset, DaggerVLADataset):
        return {
            "kind": "replay",
            "sha256": dataset.records.sha256,
            "correction_only": dataset.records.correction_only,
            "size": len(dataset),
        }
    if isinstance(dataset, DeterministicFractionDataset):
        return {
            "kind": "fraction",
            "selection": dataset.sampling_contract(),
            "dataset": _sampling_identity(dataset.dataset),
        }
    if isinstance(dataset, Subset):
        return {
            "kind": "subset",
            "indices_sha256": _subset_indices_sha256(dataset),
            "dataset": _sampling_identity(dataset.dataset),
        }
    if isinstance(dataset, (FiniteMixtureDataset, IterableMixtureDataset)):
        contract = dataset.sampling_contract()
        schedule = {"mode": contract["mode"], "seed": contract["seed"]}
        if isinstance(dataset, FiniteMixtureDataset):
            components = dataset.components
            schedule.update(
                kind="finite_mixture",
                shuffle_indices=dataset.shuffle_indices,
                epoch_samples=[component["epoch_samples"] for component in contract["components"]],
            )
        else:
            components = dataset.global_sampling_components
            schedule.update(
                kind="iterable_mixture",
                world_size=contract["world_size"],
                local_batch_size=dataset.local_batch_size,
            )
            if "map_permutation_algorithm" in contract:
                schedule["map_permutation_algorithm"] = contract["map_permutation_algorithm"]
        schedule["components"] = [_sampling_identity(component) for component, _ in components]
        return schedule
    if isinstance(dataset, ConcatDataset):
        return {"kind": "concat", "components": [_sampling_identity(component) for component in dataset.datasets]}

    return _component_sampling_identity(dataset)


def _component_sampling_identity(dataset) -> dict:
    """Use global component counts so the shared manifest is the same on every rank."""
    kind = type(dataset).__qualname__
    sampling_contract = getattr(dataset, "sampling_contract", None)
    if not callable(sampling_contract):
        return {"kind": kind, "size": len(dataset)}
    contract = sampling_contract()
    return {
        "kind": kind,
        "mode": contract["mode"],
        "components": [
            {key: component[key] for key in ("source_size", "sample_fraction", "effective_size")}
            for component in contract["components"]
        ],
    }


def dagger_replay_sha256(dataset: object) -> str | None:
    """Fingerprint replay input and the schedule that gives it batch positions."""

    if not _contains_replay(dataset):
        return None
    encoded = json.dumps(_sampling_identity(dataset), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
