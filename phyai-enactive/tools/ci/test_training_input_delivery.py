"""CPU contract for native recursive H2D scheduling and precision ownership."""
from types import SimpleNamespace

import pytest
import torch

from enactive.training.sft.vla_trainer import VLACoTrainer


@pytest.mark.parametrize("deepspeed", [False, True])
def test_h2d_keeps_recursive_fields_dtype_and_only_changes_transfer_scheduling(monkeypatch, deepspeed):
    trainer = object.__new__(VLACoTrainer)
    trainer.args = SimpleNamespace(device=torch.device("cuda"))
    trainer.is_deepspeed_enabled = deepspeed
    trainer.accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(
        hf_ds_config=SimpleNamespace(dtype=lambda: torch.float32))))
    calls = []
    def transfer(tensor, **kwargs):
        calls.append((tensor, kwargs))
        return tensor
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    labels = torch.tensor([1, -100], dtype=torch.int64)
    pixels = torch.ones(2, dtype=torch.float32)
    batch = {"labels": labels, "nested": (pixels, ["text", None]), "meta": 3}
    state = torch.get_rng_state().clone()
    out = trainer._prepare_input(batch)
    assert out["labels"] is labels and out["nested"][0] is pixels
    assert out["nested"][1] == ["text", None] and out["meta"] == 3
    assert all(k["device"] == torch.device("cuda") and k["non_blocking"] for _, k in calls)
    assert "dtype" not in calls[0][1]
    assert calls[1][1].get("dtype") == (torch.float32 if deepspeed else None)
    assert torch.equal(state, torch.get_rng_state())
