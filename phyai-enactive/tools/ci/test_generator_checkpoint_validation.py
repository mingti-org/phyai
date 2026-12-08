from __future__ import annotations

import json

import pytest


torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from enactive.modeling.models.generator.checkpoint_validation import validate_checkpoint_weights


class _TinyPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        self.register_buffer("counter", torch.tensor([7], dtype=torch.int64))


def _write_shards(model: _TinyPolicy, output_dir) -> None:
    output_dir.mkdir()
    state = model.state_dict()
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    safetensors_torch.save_file({"weight": state["weight"]}, str(output_dir / first))
    safetensors_torch.save_file({"counter": state["counter"]}, str(output_dir / second))
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": first, "counter": second}}),
        encoding="utf-8",
    )


def test_validation_checks_every_tensor_across_shards(tmp_path) -> None:
    model = _TinyPolicy()
    output_dir = tmp_path / "checkpoint"
    _write_shards(model, output_dir)

    result = validate_checkpoint_weights(model, output_dir)

    assert result == {"tensor_count": 2, "shard_count": 2}


def test_validation_rejects_value_mismatch_not_just_parameter_count(tmp_path) -> None:
    model = _TinyPolicy()
    output_dir = tmp_path / "checkpoint"
    _write_shards(model, output_dir)
    shard = output_dir / "model-00001-of-00002.safetensors"
    safetensors_torch.save_file(
        {"weight": model.weight.detach() + 1},
        str(shard),
    )

    with pytest.raises(RuntimeError, match="tensor value mismatch for weight"):
        validate_checkpoint_weights(model, output_dir)


def test_validation_rejects_stale_weight_shards(tmp_path) -> None:
    model = _TinyPolicy()
    output_dir = tmp_path / "checkpoint"
    _write_shards(model, output_dir)
    safetensors_torch.save_file(
        {"stale": torch.zeros(1)},
        str(output_dir / "model-00003-of-00003.safetensors"),
    )

    with pytest.raises(RuntimeError, match="unreferenced weight shards"):
        validate_checkpoint_weights(model, output_dir)
