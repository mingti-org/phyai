"""Optional numerical choices survive actual model checkpoint construction."""

from __future__ import annotations

import json

import pytest
import torch

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER, RMS_NORM_PROVIDER_INHERIT
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


@pytest.mark.parametrize(
    "normalization,execution",
    [
        (RMS_NORM_PROVIDER_INHERIT, "split"),
        (RMS_NORM_FP32_EAGER, "joint"),
        (RMS_NORM_FP32_EAGER, "joint_rotary"),
    ],
)
def test_actual_checkpoint_retains_operator_choices(tmp_path, normalization, execution):
    model = tiny_joint_model(mixed=False)
    model.config.apply_operators_override({"rms_norm": normalization})
    model.config.apply_training_attention_override(execution)
    # Reconstruct through the same model constructor used by checkpoint loading.
    configured = LayerwiseModel(model.config).float()
    configured.load_state_dict(model.state_dict(), strict=True)
    configured.set_knowledge_insulation(False)
    configured.configure_representation_training(enabled=True)
    configured.save_pretrained(tmp_path)
    if execution == "joint_rotary":
        # Exercise a real old model checkpoint, including the nested legacy spelling.
        path = tmp_path / "config.json"
        payload = json.loads(path.read_text())
        payload["training_attention_execution"] = execution
        payload.setdefault("dit_config", {}).setdefault("generator_cfg", {})["training_attention_execution"] = "joint"
        path.write_text(json.dumps(payload))
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    restored.set_knowledge_insulation(False)
    restored.configure_representation_training(enabled=True)
    assert restored.config.operator("rms_norm") == normalization
    expected_execution = "joint" if execution == "joint_rotary" else execution
    assert restored.config.training_attention_execution == expected_execution
    assert restored.generator.flow_model.config.training_attention_execution == expected_execution
    assert configured.state_dict().keys() == restored.state_dict().keys()
    batch = joint_batch()
    results = []
    for instance in (configured, restored):
        instance.train()
        output = instance(**batch)
        output["loss"].backward()
        results.append(
            (
                output["loss"].detach(),
                {name: None if p.grad is None else p.grad.detach().clone() for name, p in instance.named_parameters()},
            )
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, expected in results[0][1].items():
        actual = results[1][1][name]
        if expected is None:
            assert actual is None, name
        else:
            rtol, atol = (1e-5, 1e-6) if name.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=name)

    if execution == "joint_rotary":
        restored.save_pretrained(tmp_path / "canonical")
        assert "joint_rotary" not in (tmp_path / "canonical" / "config.json").read_text()
