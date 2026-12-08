"""Resume validation must fail before mutating exact training model state."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from enactive.core.checkpoint import training_model_state
from enactive.core.checkpoint.training_model_state import (
    TRAINING_MODEL_STATE_FILENAME,
    restore_training_model_state,
    save_training_model_state,
    validate_training_model_state,
)


_RUNTIME = {
    "training_compute_precision": "bf16", "training_parameter_precision": "bf16",
    "optimizer_precision": "fp32", "reduction_precision": "fp32", "parameter_precision": "bf16",
}


def _model(dtype=torch.float32):
    model = torch.nn.Linear(3, 2).to(dtype)
    model.bias.requires_grad_(False)
    model.register_buffer("running", torch.tensor([0.123456789], dtype=torch.float64))
    model.register_buffer("counter", torch.tensor(7, dtype=torch.int64))
    return model


@pytest.mark.parametrize("corruption", ["missing", "step", "precision", "keys", "shape", "dtype", "buffer_dtype"])
def test_training_state_corruption_is_rejected_before_any_live_tensor_changes(tmp_path: Path, corruption: str):
    model = _model()
    save_training_model_state(model, tmp_path, runtime=_RUNTIME, global_step=4)
    path = tmp_path / TRAINING_MODEL_STATE_FILENAME
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        metadata = archive.metadata()
        tensors = {name: archive.get_tensor(name) for name in archive.keys()}
    if corruption == "missing":
        path.unlink()
    else:
        if corruption == "step":
            metadata["global_step"] = "3"
        elif corruption == "precision":
            metadata["precision_contract"] = "{}"
        elif corruption == "keys":
            tensors["obsolete"] = tensors.pop("bias")
        elif corruption == "shape":
            tensors["weight"] = tensors["weight"].flatten()
        elif corruption == "dtype":
            tensors["weight"] = tensors["weight"].bfloat16()
        elif corruption == "buffer_dtype":
            tensors["counter"] = tensors["counter"].float()
        save_file(tensors, str(path), metadata=metadata)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError):
        restore_training_model_state(model, tmp_path, runtime=_RUNTIME, global_step=4)
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize("optimizer_precision", ["fp32", "bf16", "fp16"])
def test_training_state_preserves_frozen_buffers_aliases_and_optimizer_references(tmp_path: Path, optimizer_precision):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[optimizer_precision]
    model = _model(dtype)
    model.register_parameter("tied", model.weight)
    optimizer = torch.optim.AdamW(model.parameters())
    reference = optimizer.param_groups[0]["params"][0]
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    runtime = {
        "training_compute_precision": optimizer_precision,
        "training_parameter_precision": optimizer_precision,
        "optimizer_precision": optimizer_precision,
        "reduction_precision": optimizer_precision,
        "parameter_precision": "fp16" if optimizer_precision != "fp16" else "bf16",
    }
    save_training_model_state(model, tmp_path, runtime=runtime, global_step=9)
    with safe_open(str(tmp_path / TRAINING_MODEL_STATE_FILENAME), framework="pt", device="cpu") as archive:
        assert set(archive.keys()) == set(expected)
    validate_training_model_state(tmp_path, runtime=runtime, global_step=9, model=model)
    with torch.no_grad():
        for value in model.state_dict().values():
            value.add_(1)
    # A new export target does not change the original training restore contract.
    runtime["parameter_precision"] = optimizer_precision
    restore_training_model_state(model, tmp_path, runtime=runtime, global_step=9)
    assert reference is model.weight is model.tied
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


def test_checkpoint_inspection_rejects_rounded_training_parameters_without_loading_model(tmp_path):
    model = _model()
    save_training_model_state(model, tmp_path, runtime=_RUNTIME, global_step=4)
    path = tmp_path / TRAINING_MODEL_STATE_FILENAME
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        metadata = archive.metadata()
        tensors = {name: archive.get_tensor(name) for name in archive.keys()}
    tensors["bias"] = tensors["bias"].bfloat16()
    save_file(tensors, str(path), metadata=metadata)
    with pytest.raises(ValueError, match="parameter dtype differs from optimizer precision"):
        validate_training_model_state(tmp_path, runtime=_RUNTIME, global_step=4)


def test_restore_reads_the_same_archive_it_validated(tmp_path, monkeypatch):
    model = _model()
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    save_training_model_state(model, tmp_path, runtime=_RUNTIME, global_step=4)
    original_path = tmp_path / TRAINING_MODEL_STATE_FILENAME
    replacement_dir = tmp_path / "replacement"
    with torch.no_grad():
        model.weight.add_(1)
    save_training_model_state(model, replacement_dir, runtime=_RUNTIME, global_step=5)
    replacement_path = replacement_dir / TRAINING_MODEL_STATE_FILENAME

    def open_archive(filename, **kwargs):
        archive = safe_open(filename, **kwargs)
        if replacement_path.exists():
            replacement_path.replace(original_path)
        return archive

    monkeypatch.setattr(training_model_state, "safe_open", open_archive)

    restore_training_model_state(model, tmp_path, runtime=_RUNTIME, global_step=4)

    assert not replacement_path.exists()
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    validate_training_model_state(tmp_path, runtime=_RUNTIME, global_step=5)


def test_parallel_training_state_writes_have_independent_staging(tmp_path, monkeypatch):
    model = _model()
    both_staged = Barrier(2)

    def save_before_replacement(tensors, filename, *, metadata):
        save_file(tensors, filename, metadata=metadata)
        both_staged.wait(timeout=10)

    monkeypatch.setattr(training_model_state, "save_file", save_before_replacement)

    with ThreadPoolExecutor(max_workers=2) as executor:
        saves = [
            executor.submit(save_training_model_state, model, tmp_path, runtime=_RUNTIME, global_step=4)
            for _ in range(2)
        ]
        for save in saves:
            save.result(timeout=15)

    validate_training_model_state(tmp_path, runtime=_RUNTIME, global_step=4, model=model)
    assert {path.name for path in tmp_path.iterdir()} == {TRAINING_MODEL_STATE_FILENAME}
