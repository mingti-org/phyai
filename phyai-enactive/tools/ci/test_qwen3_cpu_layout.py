"""Backend-owned CPU layout fields bypass only the redundant H2D."""
from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLBackend
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.training.sft.vla_trainer import VLACoTrainer


@pytest.mark.parametrize("backend", [VLMBackend, Qwen3VLBackend])
def test_only_declared_qwen_layout_bypasses_h2d_and_dtype_policy(monkeypatch, backend):
    trainer = object.__new__(VLACoTrainer)
    trainer._cpu_input_names = backend.cpu_input_names | ActionFlowCore.cpu_input_names
    trainer.args = SimpleNamespace(device=torch.device("cuda"), past_index=-1)
    trainer.is_deepspeed_enabled = True
    trainer.accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(
        hf_ds_config=SimpleNamespace(dtype=lambda: torch.bfloat16))))
    calls = []
    def transfer(tensor, **kwargs):
        calls.append((id(tensor), kwargs))
        return tensor
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    batch = {name: torch.ones(2, 3, dtype=torch.long) for name in Qwen3VLBackend.cpu_input_names}
    batch.update({name: torch.tensor([123, 456], dtype=torch.long) for name in ActionFlowCore.cpu_input_names})
    batch.update(pixel_values=torch.randn(4, 24), labels=torch.tensor([1, -100]),
                 visual_memory_pose_delta=torch.randn(1, 2, 4), action_input={"state": torch.randn(1, 4)})
    result = trainer._prepare_inputs(batch)
    assert result.keys() == batch.keys()
    moved = dict(calls)
    for name in Qwen3VLBackend.cpu_input_names:
        assert (id(batch[name]) not in moved) == (backend is Qwen3VLBackend)
        assert result[name] is batch[name]
    for name in ActionFlowCore.cpu_input_names:
        assert id(batch[name]) not in moved
        assert result[name] is batch[name]
    assert moved[id(batch["pixel_values"])]["dtype"] == torch.bfloat16
    assert moved[id(batch["visual_memory_pose_delta"])]["non_blocking"]
    assert "dtype" not in moved[id(batch["labels"])]
    assert id(batch["action_input"]["state"]) in moved
