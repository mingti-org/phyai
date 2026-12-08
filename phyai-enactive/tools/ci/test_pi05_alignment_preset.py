"""The reusable numerical recipe reaches existing config owners without changing defaults."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as functional
from transformers import HfArgumentParser

from cli.commands.config import _summarize_yaml
from cli.core.config import apply_overrides, load_yaml
from cli.core.presets import PresetResolver
from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.naming import model_config_filename_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.components.vlm.vision_attention import PackedQKVSiglipAttention
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.cli_config import flatten_config_mapping
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_TRITON_FUSED,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    RMS_NORM_FP32_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_FP32_COMPILE,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_SDPA,
)


REPO = Path(__file__).resolve().parents[2]
PRESET = "layerwise-paligemma-action-native-und-vision-packed-qkv"
REFERENCE = "pi05-openpi"
OPERATORS = operators_to_dicts({
    "mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
    "prefix_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
    "vision_attention": VISION_ATTENTION_PACKED_QKV,
    "gelu": GELU_ERF_TORCH,
    "glu": GLU_PRODUCT_COMPILE,
    "rms_norm": RMS_NORM_FP32_EAGER,
    "rotary_embedding": ROTARY_FP32_COMPILE,
    "gated_residual": GATED_RESIDUAL_COMPILE,
    "pixel_normalization": PIXEL_NORM_FP32_DIVIDE_EAGER,
    "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    "text_embedding_scaling": TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
})
STRUCTURE_SETTINGS = {
    "training_attention_execution": "joint",
    "vision_qkv_layout": "packed",
    "flow_matching_loss_reduction": "dense_mean",
}


def _resolve():
    ref = PresetResolver(REPO).resolve("models", PRESET)
    return ref, load_yaml(ref.path)


def _source_config():
    # Config-only fixture: use Pi05's actual structural dimensions, but no weights.
    return ActionFlowConfig(
        action_horizon=17,
        vlm_config={
            "backend": "paligemma",
            "attn_implementation": {"text_config": "eager"},
            "vl_config": {
                "text_config": {
                    "hidden_size": 2048,
                    "intermediate_size": 16384,
                    "num_hidden_layers": 18,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 1,
                    "head_dim": 256,
                },
                "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27, "patch_size": 14, "image_size": 224},
            },
        },
        dit_config={
            "generator_cfg": {
                "generator_hidden_size": 1024,
                "generator_intermediate_size": 4096,
                "adarms_layout": "split_per_norm",
                "num_inference_timesteps": 7,
            }
        },
        rlt={
            "input_dim": 2048,
            "embed_dim": 2048,
            "num_heads": 8,
            "num_layers": 2,
            "prefix_seq_len": 1024,
            "sdpa_backend": "math",
        },
        visual_memory={"type": "native", "image_batch_size": 16},
    )


@pytest.mark.parametrize(("alias", "canonical"), [
    (REFERENCE, "layerwise-paligemma-action-native-und"),
    ("pi05", "layerwise-paligemma-action-native-und-gelu-tanh-prefix-attention-scaled-dot-product"),
    ("pi05-rlinf", PRESET),
    ("pi05-video-vit", "layerwise-paligemma-action-video-vit-und"),
])
def test_pi05_alias_resolves_canonical_preset(alias: str, canonical: str) -> None:
    resolver = PresetResolver(REPO)
    assert resolver.resolve("models", alias).path == resolver.resolve("models", canonical).path


def test_pi05_rlt_adds_only_representation_and_actor_critic_head_to_manufacet_h50_base():
    resolver = PresetResolver(REPO)
    base = load_yaml(
        REPO / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml"
    )
    stage1_raw = load_yaml(resolver.resolve("models", "pi05-rlt").path)
    recipe = deepcopy(stage1_raw)
    assert recipe["model"].pop("rlt") == {
        "embed_dim": 2048, "prefix_seq_len": 1024, "num_layers": 2,
        "num_heads": 8, "mlp_ratio": 4.0, "dropout_rate": 0.0,
    }
    assert "rlt_head" not in recipe["model"]
    assert recipe == base

    stage2 = load_yaml(resolver.resolve("models", "pi05-rlt-actor-critic").path)
    head = stage2["model"].pop("rlt_head")
    assert stage2 == stage1_raw

    eager_stage1 = load_yaml(resolver.resolve("models", "pi05-rlt-eager").path)
    assert "rlt_head" not in eager_stage1["model"]
    eager_stage2 = load_yaml(resolver.resolve("models", "pi05-rlt-actor-critic-eager").path)
    reference_head = eager_stage2["model"].pop("rlt_head")
    assert eager_stage2 == eager_stage1

    assert head["actor"]["output_activation"] == "identity"
    assert head["critic"]["input_projection"] == {"z_dim": 128, "proprio_dim": 32, "action_dim": 128}
    assert reference_head["actor"]["output_activation"] == "tanh"
    assert reference_head["critic"]["input_projection"] is None
    assert head["component_type"] == "rlt_actor_critic" and head["component_version"] == 1
    assert reference_head["component_type"] == "rlt_actor_critic" and reference_head["component_version"] == 1
    assert "prefix_attention" not in base["model"]["operators"]
    pi05 = load_yaml(resolver.resolve("models", "pi05").path)
    assert pi05["model"]["operators"]["prefix_attention"] == ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict()


def _run_pi05_rlt_cpu_step(model, batch, rlt_settings):
    """Exercise the selected operators at tiny widths with a real H50 Stage 1 loss on CPU."""
    model.train()
    model.configure_representation_training(enabled=True)
    model.set_knowledge_insulation(False)
    assert model.config.operator("prefix_attention") == ATTENTION_PROVIDER_DEFAULT_INHERIT
    assert model.config.operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    assert model.config.operator("vision_attention") == VISION_ATTENTION_PROVIDER_SDPA
    rlt = model.rlt_module
    assert rlt.z_dim == rlt_settings["embed_dim"]
    for branch in (rlt.encoder, rlt.decoder):
        assert branch.prefix_seq_len == rlt_settings["prefix_seq_len"]
        assert len(branch.layers) == rlt_settings["num_layers"]
        assert all(layer.self_attn.num_heads == rlt_settings["num_heads"] for layer in branch.layers)
    vision = model.understander.model.vision_tower.vision_model
    assert vision.encoder.layers[0].self_attn.config._attn_implementation == "sdpa"
    with (
        patch.object(functional, "scaled_dot_product_attention", wraps=functional.scaled_dot_product_attention) as sdpa,
        patch.object(functional, "gelu", wraps=functional.gelu) as gelu,
    ):
        output = model(**batch)

    batch_size, prefix = batch["input_ids"].shape
    horizon = batch["noise"].shape[1]
    assert horizon == model.config.action_horizon == 50
    views, patches = batch["pixel_values"].shape[0], vision.embeddings.num_patches
    attention_shapes = {
        (call.args[0].shape[0], call.args[0].shape[-2], call.args[1].shape[-2]) for call in sdpa.call_args_list
    }
    assert (views, patches, patches) in attention_shapes
    assert (batch_size, horizon, prefix + horizon) in attention_shapes
    tanh_shapes = {
        call.args[0].shape[:2] for call in gelu.call_args_list if call.kwargs.get("approximate") == "tanh"
    }
    assert {(views, patches), (batch_size, prefix), (batch_size, horizon)} <= tanh_shapes
    for stack in (model.understander.model.language_model, model.generator.flow_model.generator_model):
        execution = stack.layers[0].mlp.act_fn._enactive_glu_execution
        assert execution["requested"] == GLU_PRODUCT_TRITON_FUSED.key
        assert execution["forward"] == "torch_eager"
        assert execution["fallback_reason"] == "requires_cuda"

    losses = torch.stack((output["loss_action"], output["loss_representation"]))
    assert losses.isfinite().all() and output["loss_representation"] > 0
    torch.testing.assert_close(output["loss"], losses.sum())
    output["loss"].backward()
    for parameter in (rlt.encoder.rl_token_embed, rlt.decoder.output_proj.weight):
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.count_nonzero()
    return losses.detach()


def test_pi05_rlt_executes_after_training_load_and_checkpoint_reload(tmp_path):
    from enactive.core.checkpoint.training_init import validate_training_init
    from enactive.training.sft.model_wiring import load_enactive_checkpoint_model
    from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

    horizon = 50
    config = tiny_joint_model(mixed=False, layers=1).config
    config.rlt = None
    config.apply_action_horizon_override(horizon)
    config.apply_operators_override({
        "mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
        "vision_attention": VISION_ATTENTION_INPUT_DTYPE_EAGER,
        "gelu": GELU_ERF_TORCH,
    })
    source = LayerwiseModel(config)
    assert source.rlt_module is None
    source_path = tmp_path / "source"
    source.save_pretrained(source_path)

    recipe = load_yaml(PresetResolver(REPO).resolve("models", "pi05-rlt").path)
    settings = recipe["model"]
    settings.update(action_dim=2, generator_hidden_size=16, generator_intermediate_size=32)
    for stack, dimensions in settings["understander_architecture"].items():
        dimensions.update({name: config.vlm_config["vl_config"][stack][name] for name in dimensions})
    settings["rlt"]["embed_dim"] = 16
    (args,) = HfArgumentParser(ModelArguments).parse_dict(flatten_config_mapping(recipe))
    selected = load_enactive_checkpoint_model(
        validate_training_init(source_path, settings),
        model_type=args.model_type,
        model_args=args,
        torch_dtype=torch.float32,
    )
    selected.apply_training_overrides(args)
    batch = joint_batch()
    for field in ("action", "action_mask"):
        batch["action_input"][field] = batch["action_input"][field][:, :1].repeat(1, horizon, 1)
    batch["noise"] = batch["noise"][:, :1].repeat(1, horizon, 1)
    expected = _run_pi05_rlt_cpu_step(selected, batch, settings["rlt"])

    selected.save_pretrained(tmp_path / "selected")
    restored = load_enactive_model(str(tmp_path / "selected"), torch_dtype=torch.float32)
    actual = _run_pi05_rlt_cpu_step(restored, batch, settings["rlt"])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_preset_resolves_validates_and_is_model_scoped(tmp_path):
    ref, payload = _resolve()
    assert not model_config_filename_errors(ref.path, payload)
    assert not model_composition_errors(payload)
    _source_config().save_pretrained(tmp_path)
    report = validate_config_bundle(model_config=payload, repo=REPO)
    assert report.ok, report.errors
    summary = _summarize_yaml("models", ref.path)
    assert summary["operators"] == OPERATORS
    assert summary["vlm_attention_implementation"] is None
    for field, value in STRUCTURE_SETTINGS.items():
        assert summary[field] == value
    model = payload["model"]
    assert "vlm_config" not in model
    assert "auto_export_init" not in model
    assert not {
        "action_horizon",
        "normalization_arithmetic",
        "weight_load_semantics",
        "mha_fastpath",
        "compute_precision",
        "parameter_precision",
        "optimizer_precision",
        "reduction_precision",
        "export_precision",
        "rlt",
        "learning_rate",
        "per_device_train_batch_size",
    }.intersection(model)


def test_resolved_arguments_reach_checkpoint_and_preserve_source_structure(tmp_path):
    _, payload = _resolve()
    source = _source_config()
    original = deepcopy(source.to_dict())
    source.save_pretrained(tmp_path / "source")
    (args,) = HfArgumentParser(ModelArguments).parse_dict(flatten_config_mapping(payload))
    loaded = LayerwiseModel.prepare_training_load_config(str(tmp_path / "source"), args)
    assert loaded.operators == OPERATORS
    assert {key: getattr(loaded, key) for key in STRUCTURE_SETTINGS} == STRUCTURE_SETTINGS
    expected_vlm = deepcopy(source.vlm_config)
    expected_vlm["attn_implementation"]["vision_config"] = vision_attention_execution_key(
        VISION_ATTENTION_PACKED_QKV
    )
    assert loaded.vlm_config == expected_vlm
    assert loaded.rlt == source.rlt
    assert loaded.visual_memory == source.visual_memory
    assert loaded.action_horizon == 17  # Horizon comes from Data or the checkpoint.
    generator = loaded.dit_config["generator_cfg"]
    assert generator["num_inference_timesteps"] == 7
    assert generator["generator_hidden_size"] == 1024
    assert generator["generator_intermediate_size"] == 4096
    assert generator["adarms_layout"] == "split_per_norm"
    assert loaded.generator_attention_layout == "match_understander"
    assert generator["generator_attention_layout"] == "match_understander"
    assert ActionFlowConfig.from_pretrained(tmp_path / "source").to_dict() == original
    loaded.save_pretrained(tmp_path / "result")
    restored = ActionFlowConfig.from_pretrained(tmp_path / "result")
    assert restored.operators == OPERATORS
    assert {key: getattr(restored, key) for key in STRUCTURE_SETTINGS} == STRUCTURE_SETTINGS
    assert restored.vlm_config == expected_vlm
    assert restored.rlt == source.rlt
    # A conflicting source is rejected, not silently reshaped by a recipe name.
    source.dit_config["generator_cfg"]["generator_hidden_size"] = 512
    source.save_pretrained(tmp_path / "mismatch")
    with pytest.raises(ValueError, match="generator_hidden_size is checkpoint-owned"):
        LayerwiseModel.prepare_training_load_config(str(tmp_path / "mismatch"), args)


@pytest.mark.parametrize("execution", [None, "split", "joint"])
def test_openpi_reference_and_eager_overrides_reach_checkpoint(tmp_path, execution):
    ref = PresetResolver(REPO).resolve("models", REFERENCE)
    payload = load_yaml(ref.path)
    assert payload["model"]["operators"] == {
        "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict(),
        "gelu": {"numerics": "flax_tanh", "backend": "torch_eager"},
        "glu": {"numerics": "activation_product", "backend": "torch_eager"},
    }
    assert "vlm_config" not in payload["model"]
    if execution is not None:
        payload = apply_overrides(payload, [
            ("model.operators.mot_attention", ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()),
            ("model.training_attention_execution", execution),
        ])
    defaults = _source_config()
    defaults.save_pretrained(tmp_path / "source")
    (recipe_args,) = HfArgumentParser(ModelArguments).parse_dict(flatten_config_mapping(payload))
    loaded = LayerwiseModel.prepare_training_load_config(str(tmp_path / "source"), recipe_args)
    loaded.save_pretrained(tmp_path / "result")
    restored = ActionFlowConfig.from_pretrained(tmp_path / "result")
    for config in (loaded, restored):
        assert config.training_attention_execution == (execution or "split")
        assert config.operator("mot_attention").to_dict() == payload["model"]["operators"]["mot_attention"]
    assert ActionFlowConfig.from_pretrained(tmp_path / "source").training_attention_execution == "split"
    assert defaults.vision_qkv_layout == "separate"
    assert defaults.operator("rms_norm") == RMS_NORM_PROVIDER_INHERIT
    assert defaults.operator("rotary_embedding") == ROTARY_PROVIDER_INHERIT
    assert defaults.flow_matching_loss_reduction == "masked_mean"


@pytest.mark.parametrize("text_override", ["sdpa", {"text_config": "sdpa"}])
def test_text_attention_override_preserves_checkpoint_vision_operator(tmp_path, text_override):
    source = _source_config()
    source.apply_operators_override({"vision_attention": VISION_ATTENTION_INPUT_DTYPE_EAGER})
    source.save_pretrained(tmp_path)
    (args,) = HfArgumentParser(ModelArguments).parse_dict(flatten_config_mapping({
        "model": {"vlm_config": {"attn_implementation": text_override}},
    }))

    loaded = LayerwiseModel.prepare_training_load_config(str(tmp_path), args)

    assert loaded.operator("vision_attention") == source.operator("vision_attention")
    expected_text_scope = "text_config" if isinstance(text_override, dict) else ""
    assert loaded.vlm_config["attn_implementation"][expected_text_scope] == "sdpa"


def test_preset_dispatches_native_vision_after_complete_load_and_reload(tmp_path):
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    _, payload = _resolve()
    source = tiny_joint_model(mixed=False, layers=1)
    source_path = tmp_path / "source"
    source.save_pretrained(source_path)
    source_config_before = (source_path / "config.json").read_bytes()
    # Scale structural dimensions to this real-model CPU fixture. All selected
    # arithmetic and attention fields still come from the resolved preset.
    payload["model"].update(
        action_dim=2,
        generator_hidden_size=16,
        generator_intermediate_size=32,
    )
    (args,) = HfArgumentParser(ModelArguments).parse_dict(flatten_config_mapping(payload))
    config = LayerwiseModel.prepare_training_load_config(str(source_path), args)
    selected = load_enactive_model(str(source_path), config=config, torch_dtype=torch.float32)
    selected.eval().requires_grad_(False)
    selected.save_pretrained(tmp_path / "selected")
    restored = load_enactive_model(str(tmp_path / "selected"), torch_dtype=torch.float32)
    restored.eval().requires_grad_(False)
    assert (source_path / "config.json").read_bytes() == source_config_before
    assert source.state_dict().keys() == selected.state_dict().keys() == restored.state_dict().keys()
    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(selected.state_dict()[name], tensor, rtol=0, atol=0)
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)

    hidden = torch.linspace(-1, 1, 128).reshape(2, 4, 16)
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        for instance in (selected, restored):
            vision = instance.understander.model.vision_tower.vision_model
            attention = vision.encoder.layers[0].self_attn
            assert type(attention) is PackedQKVSiglipAttention
            assert (
                instance.config.vlm_config["attn_implementation"]["vision_config"]
                == vision_attention_execution_key(VISION_ATTENTION_PACKED_QKV)
            )
            assert attention.config._attn_implementation == vision_attention_execution_key(
                VISION_ATTENTION_PACKED_QKV
            )
            parameter_ids = {name: id(value) for name, value in attention.named_parameters()}
            for enabled in (True, False):
                torch.backends.mha.set_fastpath_enabled(enabled)
                with patch("torch._native_multi_head_attention", wraps=torch._native_multi_head_attention) as native:
                    with torch.no_grad():
                        output = attention(hidden)[0]
                assert output.shape == hidden.shape
                assert native.call_count == int(enabled)
                assert attention._enactive_attention_execution == {
                    "requested": VISION_ATTENTION_PACKED_QKV,
                    "executed": (
                        VISION_ATTENTION_PACKED_QKV if enabled else VISION_ATTENTION_INPUT_DTYPE_EAGER
                    ),
                    "fallback_reason": None if enabled else "mha_fastpath_disabled",
                }
            assert parameter_ids == {name: id(value) for name, value in attention.named_parameters()}
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)


def test_explicit_init_checks_paligemma_structure_before_training(tmp_path):
    from enactive.core.checkpoint.training_init import validate_training_init
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    model = tiny_joint_model(mixed=False, layers=1)
    model.save_pretrained(tmp_path)
    recipe = {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "understander_backend": "paligemma",
        "understander_architecture": {"text_config": {"hidden_size": 16}},
        "generator_hidden_size": 16,
    }
    assert validate_training_init(tmp_path, recipe) == str(tmp_path)
    for override, field in (
        ({"understander_architecture": {"text_config": {"hidden_size": 32}}}, "text_config.hidden_size"),
        ({"generator_hidden_size": 32}, "generator_hidden_size"),
        ({"vision_qkv_layout": "packed"}, "vision_qkv_layout"),
    ):
        with pytest.raises(ValueError, match=field):
            validate_training_init(tmp_path, {**recipe, **override})


@pytest.mark.parametrize("requested_mode", [None, "und", "gen"])
def test_training_binds_the_checkpoint_state_route(tmp_path, monkeypatch, requested_mode):
    from types import SimpleNamespace

    from enactive.training.sft import train_builder
    from enactive.training.sft.cli_config import explicit_model_options, training_argument_parser
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    tiny_joint_model(mixed=False, layers=1).save_pretrained(tmp_path)
    argv = ["--model-type", "layerwise", "--generator-core", "action_flow"]
    if requested_mode is not None:
        argv.extend(["--state-input-mode", requested_mode])
    model_args, data_args, runtime_args, training_args = training_argument_parser().parse_args_into_dataclasses(argv)
    monkeypatch.setattr(
        train_builder,
        "_build_conditioned_vla_session",
        lambda model_args, *args, **kwargs: (model_args.state_input_mode, None),
    )

    def build():
        return train_builder.build_enactive_trainer(
            model_args, data_args, runtime_args, training_args, SimpleNamespace(),
            init=str(tmp_path), requested_model=explicit_model_options(model_args, argv),
        )

    if requested_mode == "gen":
        with pytest.raises(ValueError, match="Checkpoint mismatch for state_input_mode"):
            build()
    else:
        state_input_mode, _ = build()
        assert state_input_mode == "und"
