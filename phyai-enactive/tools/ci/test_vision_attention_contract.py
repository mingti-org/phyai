"""Explicit vision backends survive assembly, persistence, and actual dispatch."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.siglip import modeling_siglip

from cli.commands.ckpt import _checkpoint_summary
from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key
from enactive.core.config.composition import model_composition_errors
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.config import LayerwiseConfig
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_EAGER,
    VISION_ATTENTION_PROVIDER_SDPA,
)
from tools.checkpoint.migrate_artifact_schema import _migrate_config, _migrate_vision_attention
from tools.ci.test_operator_public_contract import _model
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


def _choice(name):
    return {"text_config": "eager", "vision_config": name}


def _operator(name, selection):
    return operators_to_dicts({name: selection})


@pytest.mark.parametrize(
    "selection,projection",
    [
        (VISION_ATTENTION_PROVIDER_EAGER, "separate"),
        (VISION_ATTENTION_PROVIDER_EAGER, "packed"),
        (VISION_ATTENTION_PROVIDER_SDPA, "separate"),
        (VISION_ATTENTION_PROVIDER_SDPA, "packed"),
        (VISION_ATTENTION_INPUT_DTYPE_EAGER, "separate"),
        (VISION_ATTENTION_INPUT_DTYPE_EAGER, "packed"),
        (VISION_ATTENTION_PACKED_QKV, "packed"),
    ],
)
def test_assembled_model_reload_respects_backend_and_projection(tmp_path, selection, projection):
    original = tiny_joint_model(mixed=False, layers=1)
    payload = original.config.to_dict()
    payload["vlm_config"]["attn_implementation"] = {"text_config": "eager"}
    payload["operators"].update(_operator("vision_attention", selection))
    payload["operators"].update(
        _operator("vision_attention_scaling", VISION_SCALING_SCALAR_MULTIPLY_EAGER)
    )
    payload["vision_qkv_layout"] = projection
    config = LayerwiseConfig.from_dict(payload)
    model = LayerwiseModel(config).float()
    model.load_state_dict(original.state_dict(), strict=True)
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    summary = _checkpoint_summary(tmp_path)
    assert summary["operators"]["vision_attention"] == selection.to_dict()
    assert summary["vlm_attention_implementation"] == {"text_config": "eager"}
    assert model.state_dict().keys() == restored.state_dict().keys()
    execution_key = vision_attention_execution_key(selection)
    for instance in (model, restored):
        instance.eval()
        attention = instance.understander.model.vision_tower.vision_model.encoder.layers[0].self_attn
        assert attention.config._attn_implementation == execution_key
        identities = {key: id(parameter) for key, parameter in attention.named_parameters()}
        dispatched = []
        if selection in {VISION_ATTENTION_INPUT_DTYPE_EAGER, VISION_ATTENTION_PROVIDER_SDPA}:
            original = ALL_ATTENTION_FUNCTIONS[execution_key]

            def record_dispatch(*args, _dispatched=dispatched, _original=original, **kwargs):
                _dispatched.append(selection)
                return _original(*args, **kwargs)

            dispatch_context = patch.dict(
                ALL_ATTENTION_FUNCTIONS._global_mapping,
                {execution_key: record_dispatch},
            )
        else:
            dispatch_context = nullcontext()
        eager_context = (
            patch(
                (
                    "enactive.modeling.components.vlm.vision_projection.eager_attention_forward"
                    if projection == "packed"
                    else "transformers.models.siglip.modeling_siglip.eager_attention_forward"
                ),
                wraps=modeling_siglip.eager_attention_forward,
            )
            if selection == VISION_ATTENTION_PROVIDER_EAGER
            else nullcontext()
        )
        with (
            patch("torch._native_multi_head_attention", wraps=torch._native_multi_head_attention) as native,
            dispatch_context,
            eager_context as eager,
        ):
            with torch.no_grad():
                attention(torch.randn(2, 4, 16))
            assert native.call_count == int(selection == VISION_ATTENTION_PACKED_QKV)
            assert dispatched == (
                [selection]
                if selection in {VISION_ATTENTION_INPUT_DTYPE_EAGER, VISION_ATTENTION_PROVIDER_SDPA}
                else []
            )
            if selection == VISION_ATTENTION_PROVIDER_EAGER:
                assert eager.call_count == 1
        assert identities == {key: id(parameter) for key, parameter in attention.named_parameters()}
        assert attention.config._attn_implementation == execution_key
    results = []
    for instance in (model, restored):
        instance.train()
        instance.set_knowledge_insulation(False)
        instance.configure_representation_training(enabled=True)
        torch.manual_seed(31)
        loss = instance(**joint_batch())["loss"]
        loss.backward()
        results.append(
            (loss.detach(), {key: None if p.grad is None else p.grad.clone() for key, p in instance.named_parameters()})
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for key, gradient in results[0][1].items():
        if gradient is None:
            assert results[1][1][key] is None
        else:
            rtol, atol = (1e-5, 1e-6) if key.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(gradient, results[1][1][key], rtol=rtol, atol=atol, msg=key)


@pytest.mark.parametrize(
    "selection,projection,scaling",
    [
        (VISION_ATTENTION_PACKED_QKV, "separate", VISION_SCALING_SCALAR_MULTIPLY_EAGER),
        (VISION_ATTENTION_PACKED_QKV, "packed", VISION_SCALING_TENSOR_DIVIDE_EAGER),
    ],
)
def test_invalid_vision_operator_combinations_fail_before_model_loading(selection, projection, scaling):
    fields = dict(
        understander_backend="paligemma",
        operators={
            **_operator("vision_attention", selection),
            **_operator("vision_attention_scaling", scaling),
        },
        vision_qkv_layout=projection,
    )
    with pytest.raises(ValueError):
        ActionFlowConfig(**fields)
    assert model_composition_errors(_model(**fields))


def test_scoped_vision_attention_cannot_disagree_with_model_operator():
    fields = dict(
        understander_backend="paligemma",
        vlm_config={"attn_implementation": _choice("eager")},
        operators={
            **_operator("vision_attention", VISION_ATTENTION_PACKED_QKV),
            **_operator("vision_attention_scaling", VISION_SCALING_SCALAR_MULTIPLY_EAGER),
        },
        vision_qkv_layout="packed",
    )
    with pytest.raises(ValueError, match="Conflicting vision attention"):
        ActionFlowConfig(**fields)
    assert model_composition_errors(_model(**fields))


@pytest.mark.parametrize(
    "projection,scaling,expected",
    [
        ("packed_mha", "scalar_multiply", "native_mha"),
        ("packed_mha", "tensor_divide", "eager_input_dtype"),
        ("packed", "scalar_multiply", "eager_input_dtype"),
        ("separate", "tensor_divide", "eager_input_dtype"),
    ],
)
def test_explicit_offline_migration_preserves_old_effective_operator(tmp_path, projection, scaling, expected):
    source = tmp_path / "source"
    source.mkdir()
    payload = dict(
        model_type="layerwise",
        generator_core="action_flow",
        understander_backend="paligemma",
        vlm_config={"attn_implementation": "sdpa"},
        vision_qkv_layout=projection,
        vision_attention_scaling_implementation=scaling,
    )
    path = source / "config.json"
    path.write_text(json.dumps(payload))
    before = path.read_bytes()
    migrated = _migrate_config(source, model_family="layerwise", migrate_vision_attention=True)
    assert path.read_bytes() == before
    assert migrated["vlm_config"]["attn_implementation"] == {
        "": "sdpa",
        "text_config": "sdpa",
    }
    expected_selection = (
        VISION_ATTENTION_PACKED_QKV if expected == "native_mha" else VISION_ATTENTION_INPUT_DTYPE_EAGER
    )
    assert migrated["operators"]["vision_attention"] == expected_selection.to_dict()
    assert migrated["vision_qkv_layout"] == ("packed" if projection == "packed_mha" else projection)
    ActionFlowConfig(**migrated)
    again = deepcopy(migrated)
    _migrate_vision_attention(again)
    assert again == migrated


def test_retired_projection_is_not_a_runtime_alias():
    with pytest.raises(ValueError, match="retired"):
        ActionFlowConfig(vision_qkv_layout="packed_mha")


@pytest.mark.parametrize("name", ["eager", "sdpa"])
@pytest.mark.parametrize("projection", ["separate", "packed"])
def test_old_attention_labels_cannot_silently_change_checkpoint_arithmetic(tmp_path, name, projection):
    config = ActionFlowConfig(
        understander_backend="paligemma",
        vlm_config={"attn_implementation": _choice(name)},
        vision_qkv_layout=projection,
    ).to_dict()
    assert config["vlm_config"].pop("vision_attention_contract_version") == 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    for codec in (ActionFlowConfig, LayerwiseConfig):
        with pytest.raises(ValueError, match="vision_attention_contract_version"):
            codec.from_pretrained(tmp_path)
        with pytest.raises(ValueError, match="vision_attention_contract_version"):
            codec.from_json_file(path)
        with pytest.raises(ValueError, match="vision_attention_contract_version"):
            codec.from_dict(config, vlm_config={**config["vlm_config"], "vision_attention_contract_version": 1})
    config.pop("operators")
    config["vlm_config"]["attn_implementation"] = _choice(name)
    path.write_text(json.dumps(config))
    migrated = _migrate_config(
        tmp_path, model_family="layerwise", migrate_vision_attention=True, split_operator_selection=True,
    )
    restored = LayerwiseConfig.from_dict(migrated)
    assert restored.vlm_config["attn_implementation"]["vision_config"] == (
        vision_attention_execution_key(VISION_ATTENTION_INPUT_DTYPE_EAGER)
    )
    assert restored.vlm_config["attn_implementation"]["text_config"] == "eager"


@pytest.mark.parametrize("version", [None, True, 0, 2, "1"])
def test_invalid_component_contract_versions_are_rejected(version):
    config = ActionFlowConfig(understander_backend="paligemma").to_dict()
    config["vlm_config"]["vision_attention_contract_version"] = version
    with pytest.raises(ValueError, match="vision_attention_contract_version"):
        ActionFlowConfig.from_dict(config)
    with pytest.raises(ValueError, match="vision_attention_contract_version"):
        _migrate_vision_attention(config)


def test_current_standard_backend_migration_is_idempotent(tmp_path):
    config = ActionFlowConfig(
        understander_backend="paligemma",
        vlm_config={
            "attn_implementation": _choice("sdpa"),
            "vl_config": {"vision_config": {"attention_dropout": 0.5}},
        },
    ).to_dict()
    (tmp_path / "config.json").write_text(json.dumps(config))
    migrated = _migrate_config(
        tmp_path, model_family="layerwise", migrate_vision_attention=True, split_operator_selection=True,
    )
    assert migrated["operators"] == config["operators"]
    assert migrated["vlm_config"] == config["vlm_config"]


def test_checkpoint_override_keeps_saved_vision_selection_when_vlm_settings_change():
    payload = ActionFlowConfig(
        understander_backend="paligemma",
        operators=_operator("vision_attention", VISION_ATTENTION_INPUT_DTYPE_EAGER),
    ).to_dict()
    restored = LayerwiseConfig.from_dict(payload, vlm_config={
        **payload["vlm_config"], "attn_implementation": {"text_config": "eager"},
    })
    assert restored.vlm_config["attn_implementation"] == {
        "text_config": "eager",
        "vision_config": vision_attention_execution_key(VISION_ATTENTION_INPUT_DTYPE_EAGER),
    }
    assert restored.to_dict()["operators"] == payload["operators"]


def test_legacy_migration_preserves_dropout_free_rng_and_output():
    from enactive.modeling.components.vlm.vision_attention import configure_siglip_attention
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipVisionTransformer

    config = dict(
        model_type="layerwise",
        generator_core="action_flow",
        understander_backend="paligemma",
        vlm_config={"attn_implementation": _choice("sdpa"), "vl_config": {"vision_config": {"attention_dropout": 0.5}}},
    )
    _migrate_vision_attention(config)
    assert config["vlm_config"]["vl_config"]["vision_config"]["attention_dropout"] == 0
    vision_config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        image_size=8,
        patch_size=4,
        **config["vlm_config"]["vl_config"]["vision_config"],
    )
    vision_config._attn_implementation = vision_attention_execution_key(
        VISION_ATTENTION_INPUT_DTYPE_EAGER
    )
    vision = SiglipVisionTransformer(vision_config)
    configure_siglip_attention(
        vision,
        projection="separate",
        scaling=VISION_SCALING_TENSOR_DIVIDE_EAGER,
    )
    attention = vision.encoder.layers[0].self_attn.train()
    hidden = torch.randn(2, 4, 16)
    rng_before = torch.get_rng_state().clone()
    training = attention(hidden)[0]
    assert torch.equal(rng_before, torch.get_rng_state())
    attention.eval()
    torch.testing.assert_close(training, attention(hidden)[0], rtol=0, atol=0)


def test_legacy_migration_rejects_external_config_that_bypasses_embedded_dropout():
    config = dict(
        model_type="layerwise",
        generator_core="action_flow",
        understander_backend="paligemma",
        vlm_config={"model_path": "/external/model"},
    )
    with pytest.raises(ValueError, match="external model_path"):
        _migrate_vision_attention(config)


@pytest.mark.parametrize("custom_subclass", [False, True])
def test_decoder_grouped_owner_accepts_registered_backend_only(custom_subclass):
    from enactive.modeling.components.vlm.vision_attention import PackedQKVSiglipAttention
    from tools.ci.test_matched_stage1_fsdp_contract import _PreparedPolicy, _template

    model = _template()
    model.config.vlm_config["attn_implementation"] = {"text_config": "eager"}
    model.config.operators.update(_operator("vision_attention", VISION_ATTENTION_PACKED_QKV))
    model.config.operators.update(
        _operator("vision_attention_scaling", VISION_SCALING_SCALAR_MULTIPLY_EAGER)
    )
    model.config.vision_qkv_layout = "packed"
    vision = model.understander.model.vision_tower.vision_model
    vision.config._attn_implementation = vision_attention_execution_key(VISION_ATTENTION_PACKED_QKV)
    model._configure_pi_model_numerics()
    attention = vision.encoder.layers[0].self_attn
    assert type(attention) is PackedQKVSiglipAttention
    before = {key: id(parameter) for key, parameter in model.named_parameters()}
    if custom_subclass:

        class UnregisteredAttention(PackedQKVSiglipAttention):
            pass

        attention.__class__ = UnregisteredAttention
        with pytest.raises(ValueError, match="admitted packed"):
            _PreparedPolicy(model, fsdp_wrap_strategy="decoder_grouped_preserve_clip")
    else:
        policy = _PreparedPolicy(model, fsdp_wrap_strategy="decoder_grouped_preserve_clip")
        assert policy._matched_fsdp_wrap_receipt["vision_attention_owner"] == "encoder_layer"
        assert attention._enactive_qkv_parent_precision_owner
        assert not hasattr(attention, "_fsdp_wrap_name")
    assert before == {key: id(parameter) for key, parameter in model.named_parameters()}


def test_public_migration_command_publishes_new_artifact_and_preserves_source(tmp_path):
    from tools.ci.test_checkpoint_artifact_migration import _write_minimal_source

    source, output = tmp_path / "source", tmp_path / "converted"
    _write_minimal_source(source, retired="legacy")
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "understander_backend": "paligemma",
                "vlm_config": {"attn_implementation": {"text_config": "eager", "vision_config": "sdpa"}},
                "vision_qkv_layout": "packed_mha",
                "vision_attention_scaling_implementation": "scalar_multiply",
            }
        )
    )
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
    # Fresh CLI imports can exceed a minute on shared filesystems; this checks
    # artifact correctness, not command startup performance.
    cli_timeout = 300
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.checkpoint.migrate_artifact_schema",
            str(source),
            str(output),
            "--model-family",
            "layerwise",
            "--migrate-vision-attention",
        ],
        text=True,
        capture_output=True,
        timeout=cli_timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["vision_attention_migration"]["after"]["vision_attention_contract_version"] == 1
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
    config = ActionFlowConfig.from_pretrained(output)
    assert config.vision_qkv_layout == "packed"
    assert config.vlm_config["attn_implementation"] == {
        "text_config": "eager",
        "vision_config": vision_attention_execution_key(VISION_ATTENTION_PACKED_QKV),
    }
    assert config.operator("vision_attention") == VISION_ATTENTION_PACKED_QKV
    assert receipt["weights_linked"] is False
    assert not (output / "model.safetensors").is_symlink()
    assert (output / "model.safetensors").read_bytes() == (source / "model.safetensors").read_bytes()
    validation = subprocess.run(
        [sys.executable, "-m", "cli", "ckpt", "validate", str(output)],
        text=True,
        capture_output=True,
        timeout=cli_timeout,
    )
    assert validation.returncode == 0, validation.stdout + validation.stderr
