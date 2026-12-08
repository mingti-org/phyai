"""Reduction selection persists through the actual action-flow configuration owners."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from enactive.training.sft.args import ComponentExportArguments
import yaml

from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.models.common.flow_matching_config import (
    FlowmatchingGeneratorConfig,
    flow_matching_loss_reduction_from_model_config,
)
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.args import ModelArguments
from tools.ci.test_operator_public_contract import _model
from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model


@pytest.mark.parametrize("reduction", ["masked_mean", "dense_mean"])
def test_loss_reduction_public_and_serialized_contract(tmp_path, reduction):
    config = ActionFlowConfig(flow_matching_loss_reduction=reduction)
    assert config.dit_config["generator_cfg"]["flow_matching_loss_reduction"] == reduction
    assert FlowmatchingGeneratorConfig(**config.dit_config["generator_cfg"]).flow_matching_loss_reduction == reduction
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["flow_matching_loss_reduction"] == reduction
    assert "flow_matching_loss_reduction" not in saved["dit_config"]["generator_cfg"]
    assert flow_matching_loss_reduction_from_model_config(saved) == reduction
    assert ActionFlowConfig.from_pretrained(tmp_path).flow_matching_loss_reduction == reduction
    assert _checkpoint_summary(tmp_path)["flow_matching_loss_reduction"] == reduction
    payload = _model(flow_matching_loss_reduction=reduction)
    assert not validate_config_bundle(model_config=payload).errors
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    assert _summarize_yaml("models", path)["flow_matching_loss_reduction"] == reduction


def test_omission_preserves_checkpoint_and_legacy_default(tmp_path):
    assert ModelArguments().flow_matching_loss_reduction is None
    ActionFlowConfig(flow_matching_loss_reduction="dense_mean").save_pretrained(tmp_path)
    kept = LayerwiseModel.prepare_training_load_config(str(tmp_path), ModelArguments())
    assert kept.flow_matching_loss_reduction == "dense_mean"
    changed = LayerwiseModel.prepare_training_load_config(
        str(tmp_path), ModelArguments(flow_matching_loss_reduction="masked_mean")
    )
    assert changed.flow_matching_loss_reduction == "masked_mean"
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved.pop("flow_matching_loss_reduction")
    path.write_text(json.dumps(saved))
    assert ActionFlowConfig.from_pretrained(tmp_path).flow_matching_loss_reduction == "masked_mean"
    assert _checkpoint_summary(tmp_path)["flow_matching_loss_reduction"] == "masked_mean"
    nested = {"dit_config": {"generator_cfg": {"flow_matching_loss_reduction": "dense_mean"}}}
    assert flow_matching_loss_reduction_from_model_config(nested) == "dense_mean"
    assert ActionFlowConfig(**nested).flow_matching_loss_reduction == "dense_mean"
    with pytest.raises(ValueError, match="Conflicting"):
        ActionFlowConfig(flow_matching_loss_reduction="masked_mean", **nested)


@pytest.mark.parametrize("requested", [None, "masked_mean"])
def test_source_export_preserves_or_applies_reduction(tmp_path, monkeypatch, requested):
    from enactive.modeling.models.layerwise import init_export

    source = tmp_path / "source"
    ActionFlowConfig(flow_matching_loss_reduction="dense_mean").save_pretrained(source)
    args = SimpleNamespace(**vars(ModelArguments(generator_core="action_flow", flow_matching_loss_reduction=requested)), **vars(ComponentExportArguments(source_checkpoint=str(source))))
    export, validation = LayerwiseModel.prepare_init_export_contract(
        args, SimpleNamespace(prompt_path=None), action_dim=2, action_horizon=3, torch_dtype=torch.float32
    )
    if requested is not None:
        assert export["flow_matching_loss_reduction"] == requested
        assert validation["expected_config_values"]["flow_matching_loss_reduction"] == requested
    monkeypatch.setattr(init_export, "export_layerwise_source_init", lambda **kwargs: kwargs["config"])
    result = LayerwiseModel.export_init_checkpoint(**export, output_dir=str(tmp_path / "out"), device="cpu")
    assert result.flow_matching_loss_reduction == (requested or "dense_mean")


def test_loss_reduction_scope_and_invalid_values():
    report = validate_config_bundle(model_config=_model(flow_matching_loss_reduction="invalid"))
    assert any(issue.code == "model.flow_matching_loss_reduction" for issue in report.errors)
    for scope in ["data", "runtime"]:
        report = validate_config_bundle(
            **{
                "model_config": _model(),
                f"{scope}_config": {scope: {"flow_matching_loss_reduction": "dense_mean"}},
            }
        )
        assert any(
            "flow_matching_loss_reduction" in item.location or "flow_matching_loss_reduction" in item.message
            for item in report.errors
        )
    payload = _model(flow_matching_loss_reduction="dense_mean")
    payload["model"]["generator_core"] = "video_action_flow"
    assert any("flow_matching_loss_reduction" in error for error in model_composition_errors(payload))


def test_real_model_owner_receives_reduction_without_parameter_changes():
    model = tiny_joint_model(mixed=True, layers=1)
    before = {name: (id(p), p.dtype, p._version) for name, p in model.named_parameters()}
    assert model.generator.flow_model.config.flow_matching_loss_reduction == "masked_mean"
    model.config.apply_flow_matching_loss_reduction_override("dense_mean")
    model._configure_pi_model_numerics()
    assert model.generator.flow_model.config.flow_matching_loss_reduction == "dense_mean"
    assert model.shape_invariant_checkpoint_contract()["flow_matching_loss_reduction"] == "dense_mean"
    assert before == {name: (id(p), p.dtype, p._version) for name, p in model.named_parameters()}


def test_real_dense_mean_checkpoint_restores_loss_and_full_gradients(tmp_path):
    from tools.ci.test_pi_mixed_precision_contract import joint_batch

    model = tiny_joint_model(mixed=False, layers=2)
    model.config.apply_flow_matching_loss_reduction_override("dense_mean")
    model._configure_pi_model_numerics()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    restored.set_knowledge_insulation(False)
    restored.configure_representation_training(enabled=True)
    batch = joint_batch()
    results = []
    for instance in (model, restored):
        instance.train()
        assert instance.generator.flow_model.config.flow_matching_loss_reduction == "dense_mean"
        result = instance(**batch)
        result["loss"].backward()
        results.append(result)
    for key in ("loss", "loss_action", "loss_representation"):
        torch.testing.assert_close(results[0][key], results[1][key], rtol=0, atol=0)
    for (name, left), (other, right) in zip(model.named_parameters(), restored.named_parameters(), strict=True):
        assert name == other
        assert (left.grad is None) == (right.grad is None), name
        if left.grad is not None:
            rtol, atol = (1e-5, 1e-6) if name.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(left.grad, right.grad, rtol=rtol, atol=atol, msg=name)
