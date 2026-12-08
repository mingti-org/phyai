"""Exact ordinary-Trainer model state, separate from converted portable weights."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from enactive.core.checkpoint.schema import TRAINING_MODEL_STATE_FILENAME, training_precision_contract
from enactive.core.common.json_utils import atomic_write_path


def _metadata(runtime: dict, global_step: int) -> dict[str, str]:
    return {
        "schema": "training_model_state_v1",
        "global_step": str(global_step),
        "precision_contract": json.dumps(training_precision_contract(runtime), sort_keys=True),
    }


def _floating_parameters(model) -> list[str]:
    return sorted(name for name, value in model.named_parameters(remove_duplicate=False) if value.is_floating_point())


def save_training_model_state(model, root: Path, *, runtime: dict, global_step: int) -> None:
    """Clone every parameter and persistent buffer without changing live tensors."""
    state = model.state_dict()
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("Exact training model state requires tensor state_dict entries")
    with atomic_write_path(root / TRAINING_MODEL_STATE_FILENAME) as temporary:
        save_file(
            {name: value.detach().cpu().contiguous().clone() for name, value in state.items()},
            str(temporary),
            metadata={
                **_metadata(runtime, global_step),
                "floating_parameters": json.dumps(_floating_parameters(model)),
            },
        )


def _open_training_model_state(root: Path) -> safe_open:
    path = root / TRAINING_MODEL_STATE_FILENAME
    if not path.is_file():
        raise ValueError(f"Exact training resume requires {path.name}")
    return safe_open(str(path), framework="pt", device="cpu")


def _validate_training_model_archive(
    archive: safe_open,
    *,
    runtime: dict,
    global_step: int,
    model,
) -> dict[str, torch.Tensor]:
    metadata = archive.metadata() or {}
    try:
        parameters = json.loads(metadata.pop("floating_parameters"))
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Training model state is missing its parameter inventory") from exc
    if metadata != _metadata(runtime, global_step):
        raise ValueError("Training model step/precision contract mismatch")
    archive_keys = set(archive.keys())
    if (
        not isinstance(parameters, list)
        or any(not isinstance(name, str) for name in parameters)
        or len(parameters) != len(set(parameters))
        or not archive_keys.issuperset(parameters)
    ):
        raise ValueError("Training model parameter inventory is invalid")
    expected_dtype = {"fp32": "F32", "bf16": "BF16", "fp16": "F16"}[
        training_precision_contract(runtime)["optimizer_precision"]
    ]
    for name in parameters:
        if archive.get_slice(name).get_dtype() != expected_dtype:
            raise ValueError(f"Training model parameter dtype differs from optimizer precision: {name}")

    if model is None:
        return {}
    if parameters != _floating_parameters(model):
        raise ValueError("Training model parameter inventory does not match the model")
    state = model.state_dict()
    if archive_keys != state.keys():
        raise ValueError("Training model state keys do not match model parameters and buffers")
    for name, expected in state.items():
        value = archive.get_tensor(name)
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Training model state shape/dtype mismatch: {name}")
    return state


def validate_training_model_state(root: Path, *, runtime: dict, global_step: int, model=None) -> None:
    with _open_training_model_state(root) as archive:
        _validate_training_model_archive(archive, runtime=runtime, global_step=global_step, model=model)


def restore_training_model_state(model, root: Path, *, runtime: dict, global_step: int) -> None:
    """Validate and restore from one open archive."""
    with _open_training_model_state(root) as archive:
        state = _validate_training_model_archive(archive, runtime=runtime, global_step=global_step, model=model)
        with torch.no_grad():
            for name, value in state.items():
                value.copy_(archive.get_tensor(name))
