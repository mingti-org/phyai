"""Self-contained loading must preserve requested FP32 updates in the VLM."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file

from enactive.modeling.models.conditioned.config import ConditionedConfig
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.rlt_test_support import tiny_rlt_config


def _model(family):
    config = tiny_rlt_config(dtype=torch.bfloat16)
    config.rlt = None
    if family == "action_flow":
        return LayerwiseModel(config)
    config = ConditionedConfig(
        dtype="float32",
        understander_backend="qwen3_vl",
        vlm_config=config.vlm_config,
        conditioned_action_core="joint_attention_dit",
        conditioned_condition_source="understander_hidden_states",
        conditioned_condition_projector="identity",
        bridge_config={"vlm_hidden_dim": 8},
        num_latent_tokens=2,
        action_horizon=3,
        dit_config={
            "generator_cfg": {
                "action_dim": 2,
                "action_horizon": 3,
                "max_state_dim": 2,
                "und_embedding_dim": 8,
                "model_dtype": "float32",
                "state_input_mode": "gen",
                "num_inference_timesteps": 2,
                "joint_hidden_dim": 8,
                "joint_num_blocks": 2,
                "joint_num_attention_heads": 2,
                "joint_attention_head_dim": 4,
                "joint_time_dim": 8,
            }
        },
    )
    return ConditionedModel(config)


@pytest.mark.parametrize("family", ["action_flow", "conditioned"])
@pytest.mark.parametrize("load_dtype", ["auto", torch.float32])
def test_saved_fp32_understander_retains_updates_below_bf16_resolution(family, load_dtype, tmp_path):
    model = _model(family).float().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.000123)
    model.save_pretrained(tmp_path)
    archive = load_file(str(tmp_path / "model.safetensors"))
    restored = type(model).from_pretrained(tmp_path, torch_dtype=load_dtype).eval()
    for name, expected in model.understander.state_dict().items():
        actual = restored.understander.state_dict()[name]
        if expected.is_floating_point():
            assert archive[f"understander.{name}"].dtype == torch.float32
            assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = model.understander(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        actual = restored.understander(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    # Nonpersistent rotary buffers are regenerated at the new construction dtype.
    # Persisted parameters above must be exact; logits agree to FP32 tolerance.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("family", ["action_flow", "conditioned"])
def test_bootstrap_keeps_its_declared_dtype_and_explicit_load_can_cast(family, tmp_path):
    model = _model(family)
    assert next(model.understander.parameters()).dtype == torch.bfloat16
    model.float().save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path, torch_dtype=torch.bfloat16)
    assert next(restored.understander.parameters()).dtype == torch.bfloat16
