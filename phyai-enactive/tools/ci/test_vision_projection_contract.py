"""Vision projection choices persist through public configuration and real loading."""

from __future__ import annotations

import json

import pytest
import torch
from enactive.training.sft.args import ComponentExportArguments
import yaml

from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.args import ModelArguments
from tools.ci.test_operator_public_contract import _model
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


@pytest.mark.parametrize("implementation", ["separate", "packed"])
def test_public_config_and_checkpoint_inspection(tmp_path, implementation):
    config = ActionFlowConfig(understander_backend="paligemma", vision_qkv_layout=implementation)
    config.save_pretrained(tmp_path)
    assert ActionFlowConfig.from_pretrained(tmp_path).vision_qkv_layout == implementation
    assert _checkpoint_summary(tmp_path)["vision_qkv_layout"] == implementation
    payload = _model(vision_qkv_layout=implementation)
    assert not validate_config_bundle(model_config=payload).errors
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    assert _summarize_yaml("models", path)["vision_qkv_layout"] == implementation


def test_training_loader_omission_preserves_saved_value_and_explicit_override(tmp_path):
    assert ModelArguments().vision_qkv_layout is None
    ActionFlowConfig(understander_backend="paligemma", vision_qkv_layout="packed").save_pretrained(tmp_path)
    assert (
        LayerwiseModel.prepare_training_load_config(
            str(tmp_path),
            ModelArguments(),
        ).vision_qkv_layout
        == "packed"
    )
    assert (
        LayerwiseModel.prepare_training_load_config(
            str(tmp_path),
            ModelArguments(vision_qkv_layout="separate"),
        ).vision_qkv_layout
        == "separate"
    )
    path = tmp_path / "config.json"
    payload = json.loads(path.read_text())
    payload.pop("vision_qkv_layout")
    path.write_text(json.dumps(payload))
    assert ActionFlowConfig.from_pretrained(tmp_path).vision_qkv_layout == "separate"
    assert _checkpoint_summary(tmp_path)["vision_qkv_layout"] == "separate"


@pytest.mark.parametrize("implementation", ["auto", "fp32", "fused", "", "packed_mha"])
def test_invalid_implementation_rejected(implementation):
    report = validate_config_bundle(model_config=_model(vision_qkv_layout=implementation))
    assert any(issue.code == "model.vision_qkv_layout" for issue in report.errors)


@pytest.mark.parametrize("scope", ["runtime", "data"])
def test_model_owned_projection_rejects_other_scopes(scope):
    report = validate_config_bundle(
        **{
            "model_config": _model(),
            f"{scope}_config": {scope: {"vision_qkv_layout": "packed"}},
        }
    )
    assert any(
        "vision_qkv_layout" in issue.location or "vision_qkv_layout" in issue.message for issue in report.errors
    )


@pytest.mark.parametrize("implementation", ["packed"])
@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma2", "gemma3"])
def test_packed_rejects_unsupported_backend(backend, implementation):
    assert any(
        "vision_qkv_layout" in error
        for error in model_composition_errors(
            _model(understander_backend=backend, vision_qkv_layout=implementation)
        )
    )
    assert not model_composition_errors(_model(understander_backend=backend, vision_qkv_layout="separate"))


@pytest.mark.parametrize("core", ["video_action_flow", None])
def test_projection_scope_is_action_flow(core):
    payload = _model(vision_qkv_layout="separate")
    if core is None:
        payload["model"]["model_type"] = "understander"
        payload["model"].pop("generator_core")
    else:
        payload["model"]["generator_core"] = core
    assert any("vision_qkv_layout" in error for error in model_composition_errors(payload))


@pytest.mark.parametrize("implementation", ["separate", "packed"])
def test_real_model_save_load_forward_and_full_gradients(tmp_path, implementation):
    from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention

    model = tiny_joint_model(mixed=False, layers=1)
    model.config.apply_vision_qkv_layout_override(implementation)
    configured = LayerwiseModel(model.config).float()
    configured.load_state_dict(model.state_dict(), strict=True)
    configured.set_knowledge_insulation(False)
    configured.configure_representation_training(enabled=True)
    configured.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    restored.set_knowledge_insulation(False)
    restored.configure_representation_training(enabled=True)
    assert restored.config.vision_qkv_layout == implementation
    assert configured.state_dict().keys() == restored.state_dict().keys()
    batch = joint_batch()
    results = []
    for instance in (configured, restored):
        attention = instance.understander.model.vision_tower.vision_model.encoder.layers[0].self_attn
        assert isinstance(attention, PackedSiglipAttention) == (implementation != "separate")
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


@pytest.mark.parametrize("implementation", ["separate", "packed"])
def test_matched_fsdp_wraps_packed_attention_as_single_owner(implementation):
    from enactive.modeling.components.vlm.vision_projection import configure_siglip_qkv_projection
    from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy
    from transformers import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipAttention

    attention = SiglipAttention(SiglipVisionConfig(hidden_size=16, num_attention_heads=2))
    configure_siglip_qkv_projection(attention, implementation=implementation)
    model = torch.nn.Sequential(attention)
    EnactiveSFTPolicy(model)
    if implementation != "separate":
        assert attention._fsdp_wrap_name == "matched_precision_leaf"
        assert all(not hasattr(child, "_fsdp_wrap_name") for child in attention.modules() if child is not attention)
    else:
        assert not hasattr(attention, "_fsdp_wrap_name")
        assert attention.q_proj._fsdp_wrap_name == "matched_precision_leaf"


@pytest.mark.parametrize("requested,expected", [(None, "packed"), ("separate", "separate"), ("packed", "packed")])
def test_source_init_export_preserves_or_overrides_projection(tmp_path, monkeypatch, requested, expected):
    from types import SimpleNamespace
    from enactive.modeling.models.layerwise import init_export as source_export

    ActionFlowConfig(understander_backend="paligemma", vision_qkv_layout="packed").save_pretrained(tmp_path / "source")
    args = SimpleNamespace(**vars(ModelArguments(generator_core="action_flow", vision_qkv_layout=requested)), **vars(ComponentExportArguments(source_checkpoint=str(tmp_path / "source"))))
    export, validation = LayerwiseModel.prepare_init_export_contract(
        args,
        SimpleNamespace(prompt_path=None),
        action_dim=2,
        action_horizon=3,
        torch_dtype=torch.float32,
    )
    assert export["vision_qkv_layout"] == requested
    assert validation["expected_config_values"].get("vision_qkv_layout") == requested
    # Verify the real source exporter receives the resolved checkpoint config;
    # sidecar publication is outside this operator selection contract.
    monkeypatch.setattr(source_export, "export_layerwise_source_init", lambda **kwargs: kwargs["config"])
    result = LayerwiseModel.export_init_checkpoint(**export, output_dir=str(tmp_path / "target"), device="cpu")
    assert result.vision_qkv_layout == expected
