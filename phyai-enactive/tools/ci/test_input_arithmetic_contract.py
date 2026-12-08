"""Checkpoint-owned arithmetic choices preserve defaults and diagnostic equations."""

from __future__ import annotations
from types import SimpleNamespace

import copy
import json
import math
from types import MethodType
from unittest.mock import patch

import pytest
import torch
from enactive.training.sft.args import ComponentExportArguments
import yaml
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from enactive.modeling.components.vlm.vision_attention import (
    INPUT_DTYPE_ATTENTION_EXECUTION_KEY,
    configure_siglip_attention,
    eager_input_dtype_attention_forward,
)
from enactive.modeling.components.vlm.paligemma import (
    PaliGemmaUndContextBuilder,
)
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GATED_RESIDUAL_EAGER,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    RMS_NORM_FP32_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_FP32_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
)
from enactive.training.sft.args import ModelArguments
from tools.ci.test_operator_public_contract import _model
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

OPERATOR_CHOICES = {
    "mot_attention": (ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_QK_SOFTMAX_FP32_EAGER),
    "prefix_attention": (ATTENTION_PROVIDER_DEFAULT_INHERIT, ATTENTION_QK_SOFTMAX_FP32_EAGER),
    "gelu": (GELU_FLAX_TANH_EAGER, GELU_ERF_TORCH),
    "glu": (GLU_PRODUCT_EAGER, GLU_PRODUCT_COMPILE),
    "rms_norm": (RMS_NORM_PROVIDER_INHERIT, RMS_NORM_FP32_EAGER),
    "rotary_embedding": (ROTARY_PROVIDER_INHERIT, ROTARY_FP32_COMPILE),
    "gated_residual": (GATED_RESIDUAL_EAGER, GATED_RESIDUAL_COMPILE),
    "pixel_normalization": (PIXEL_NORM_TENSOR_RESCALE_EAGER, PIXEL_NORM_FP32_DIVIDE_EAGER),
    "vision_attention_scaling": (VISION_SCALING_TENSOR_DIVIDE_EAGER, VISION_SCALING_SCALAR_MULTIPLY_EAGER),
    "text_embedding_scaling": (TEXT_SCALING_TENSOR_MULTIPLY_EAGER, TEXT_SCALING_SCALAR_MULTIPLY_EAGER),
}
INPUT_OPERATOR_CHOICES = ("vision_attention_scaling", "text_embedding_scaling")


def _choices(**fields):
    return {"operators": operators_to_dicts(fields)}


@pytest.mark.parametrize(
    "field,custom",
    [(name, values[1]) for name, values in OPERATOR_CHOICES.items()],
)
def test_public_arithmetic_roundtrip_and_override(tmp_path, field, custom):
    default, _ = OPERATOR_CHOICES[field]
    assert ModelArguments().operators is None
    config = ActionFlowConfig(
        understander_backend="paligemma",
        operators={field: custom},
    )
    config.save_pretrained(tmp_path)
    assert ActionFlowConfig.from_pretrained(tmp_path).operator(field) == custom
    selection = _choices(**{field: custom})
    assert _checkpoint_summary(tmp_path)["operators"][field] == selection["operators"][field]
    assert LayerwiseModel.prepare_training_load_config(str(tmp_path), ModelArguments()).operator(field) == custom
    requested = ModelArguments(**_choices(**{field: default}))
    assert LayerwiseModel.prepare_training_load_config(str(tmp_path), requested).operator(field) == default
    payload = _model(**selection)
    assert not validate_config_bundle(model_config=payload).errors
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    assert _summarize_yaml("models", path)["operators"][field] == selection["operators"][field]
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved["operators"].pop(field)
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Missing saved model.operators entries"):
        ActionFlowConfig.from_pretrained(tmp_path)


@pytest.mark.parametrize("field", OPERATOR_CHOICES)
def test_arithmetic_rejects_invalid_values_and_other_scopes(field):
    invalid = {"operators": {field: {"numerics": "invalid", "backend": "torch_eager"}}}
    report = validate_config_bundle(model_config=_model(**invalid))
    assert any(field in issue.message or field in issue.location for issue in report.errors)
    default, custom = OPERATOR_CHOICES[field]
    for scope in ("data", "runtime"):
        report = validate_config_bundle(
            **{
                "model_config": _model(),
                f"{scope}_config": {scope: _choices(**{field: custom})},
            }
        )
        assert any("operators" in issue.location or "operators" in issue.message for issue in report.errors)
    payload = _model(**_choices(**{field: default}))
    payload["model"]["generator_core"] = "video_action_flow"
    if field != "mot_attention":
        assert any(field in error for error in model_composition_errors(payload))


@pytest.mark.parametrize("layout", ["reference", "channels_last"])
def test_model_yaml_rejects_retired_vision_input_layout(layout):
    report = validate_config_bundle(model_config=_model(vision_input_layout=layout))
    assert any(
        issue.code == "model.structure" and "vision_input_layout" in issue.message
        for issue in report.errors
    )


@pytest.mark.parametrize("backend", ["qwen3_vl", "paligemma2", "gemma3"])
def test_nondefault_paligemma_arithmetic_requires_supported_backend(backend):
    for field in (
        "vision_attention_scaling",
        "text_embedding_scaling",
        "rotary_embedding",
        "pixel_normalization",
    ):
        assert any(
            field in error
            for error in model_composition_errors(
                _model(
                    understander_backend=backend,
                    **_choices(**{field: OPERATOR_CHOICES[field][1]}),
                )
            )
        )
    assert any(
        "operators.gelu" in error
        for error in model_composition_errors(
            _model(
                understander_backend=backend,
                **_choices(gelu=GELU_ERF_TORCH, glu=GLU_PRODUCT_COMPILE),
            )
        )
    )


def test_auto_backend_resolves_before_validating_numerical_capabilities():
    unsupported = _model(understander_backend="auto", **_choices(rms_norm=RMS_NORM_FP32_EAGER))
    assert any("operators.rms_norm" in error for error in model_composition_errors(unsupported))

    explicit_nested = _model(
        understander_backend="auto",
        vlm_config={"backend": "paligemma"},
        **_choices(rms_norm=RMS_NORM_FP32_EAGER),
    )
    assert not model_composition_errors(explicit_nested)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("rotary", ["compiled", "compiled_static"])
@pytest.mark.parametrize("execution", ["joint", "joint_rotary"])
def test_source_initializer_preserves_or_overrides_arithmetic(tmp_path, monkeypatch, requested, rotary, execution):
    from enactive.modeling.models.layerwise import init_export

    source = tmp_path / "source"
    custom_operators = {name: values[1] for name, values in OPERATOR_CHOICES.items()}
    custom_operators["rotary_embedding"] = (
        ROTARY_FP32_COMPILE if rotary == "compiled" else ROTARY_FP32_COMPILE_STATIC
    )
    ActionFlowConfig(
        understander_backend="paligemma",
        operators=custom_operators,
        training_attention_execution=execution,
    ).save_pretrained(source)
    overridden_operators = (
        {
            name: (
                ROTARY_PROVIDER_INHERIT
                if name == "rotary_embedding"
                else values[0]
            )
            for name, values in OPERATOR_CHOICES.items()
        }
        if requested
        else {}
    )
    structural_overrides = {}
    if requested:
        structural_overrides["training_attention_execution"] = "split"
    args = SimpleNamespace(**vars(ModelArguments(generator_core="action_flow", operators=operators_to_dicts(overridden_operators) if overridden_operators else None, **structural_overrides)), **vars(ComponentExportArguments(source_checkpoint=str(source))))
    export, validation = LayerwiseModel.prepare_init_export_contract(
        args,
        SimpleNamespace(prompt_path=None),
        action_dim=2,
        action_horizon=3,
        torch_dtype=torch.float32,
    )
    for name, value in overridden_operators.items():
        assert export["operators"][name] == value.to_dict()
        assert validation["expected_config_values"][f"operators.{name}"] == value.to_dict()
    for field, value in structural_overrides.items():
        assert export[field] == value
        assert validation["expected_config_values"][field] == value
    monkeypatch.setattr(init_export, "export_layerwise_source_init", lambda **kwargs: kwargs["config"])
    restored = LayerwiseModel.export_init_checkpoint(**export, output_dir=str(tmp_path / "out"), device="cpu")
    expected_operators = overridden_operators if requested else custom_operators
    for name, value in expected_operators.items():
        assert restored.operator(name) == value
    assert restored.training_attention_execution == ("split" if requested else "joint")


@pytest.mark.parametrize("execution", ["joint", "joint_rotary"])
def test_direct_source_export_applies_explicit_norm_and_attention_choices(tmp_path, monkeypatch, execution):
    from enactive.modeling.models.layerwise import init_export
    from enactive.modeling.models.layerwise.action_flow.init_export import export_action_flow_init

    source = tmp_path / "source"
    ActionFlowConfig(understander_backend="paligemma").save_pretrained(source)
    requested_operators = {
        "mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
        "rms_norm": RMS_NORM_FP32_EAGER,
    }
    monkeypatch.setattr(init_export, "export_layerwise_source_init", lambda **kwargs: kwargs["config"])
    restored = export_action_flow_init(
        source_checkpoint=str(source),
        output_dir=str(tmp_path / "out"),
        device="cpu",
        operators=operators_to_dicts(requested_operators),
        training_attention_execution=execution,
    )
    restored.save_pretrained(tmp_path / "roundtrip")
    reloaded = ActionFlowConfig.from_pretrained(tmp_path / "roundtrip")
    for name, value in requested_operators.items():
        assert reloaded.operator(name) == value
    assert reloaded.training_attention_execution == "joint"


def _attention_oracle(_module, query, key, value, attention_mask, **_kwargs):
    # Independent equation frozen in the causal intervention: Python reciprocal
    # sqrt multiplication precedes QK; mask and softmax stay at activation dtype.
    logits = (query * math.sqrt(1.0 / float(query.shape[-1]))) @ key.transpose(-1, -2)
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            logits = logits.masked_fill(~attention_mask, torch.finfo(logits.dtype).min)
        else:
            logits = logits + attention_mask.to(logits.dtype)
    probabilities = logits.softmax(-1, dtype=query.dtype)
    return (probabilities @ value).transpose(1, 2).contiguous(), probabilities


def _text_oracle(_self, core_model, inputs_embeds):
    return inputs_embeds * math.sqrt(core_model.config.text_config.hidden_size)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["boolean", "additive"])
def test_scaling_full_forward_and_vjp_match_equations(device, dtype, mask_kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(125)
    qkv = [torch.randn(2, 3, 5, 8, device=device, dtype=dtype) for _ in range(3)]
    mask = torch.ones(2, 1, 5, 5, device=device, dtype=torch.bool)
    mask[:, :, :, -1] = False
    if mask_kind == "additive":
        mask = torch.where(mask, 0.0, float("-inf")).to(dtype)
    for selection in (VISION_SCALING_TENSOR_DIVIDE_EAGER, VISION_SCALING_SCALAR_MULTIPLY_EAGER):
        outputs = []
        for actual in (True, False):
            q, k, v = [t.detach().clone().requires_grad_() for t in qkv]
            if actual:
                module = SimpleNamespace(config=SimpleNamespace(_enactive_vision_attention_scaling=selection))
                result = eager_input_dtype_attention_forward(module, q, k, v, mask)
            elif selection == VISION_SCALING_SCALAR_MULTIPLY_EAGER:
                result = _attention_oracle(None, q, k, v, mask)
            else:
                # Historical default, kept independently of the new selection.
                denominator = torch.sqrt(torch.tensor(q.shape[-1], device=device, dtype=dtype))
                logits = torch.matmul(q / denominator, k.transpose(-1, -2))
                logits = (
                    logits.masked_fill(~mask, torch.finfo(dtype).min) if mask.dtype == torch.bool else logits + mask
                )
                weights = logits.softmax(-1, dtype=dtype)
                result = ((weights @ v).transpose(1, 2).contiguous(), weights)
            cotangent = torch.linspace(-0.7, 0.9, result[0].numel(), device=device).reshape(result[0].shape).to(dtype)
            torch.autograd.backward(result[0], cotangent)
            outputs.append((*result, q.grad, k.grad, v.grad))
        for a, b in zip(*outputs, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    # H=2048 has a non-exact BF16 sqrt, unlike the tiny model's H=16.
    embeddings = torch.linspace(-1, 1, 64, device=device, dtype=dtype).requires_grad_()
    builder = object.__new__(PaliGemmaUndContextBuilder)
    for selection in (TEXT_SCALING_TENSOR_MULTIPLY_EAGER, TEXT_SCALING_SCALAR_MULTIPLY_EAGER):
        core = SimpleNamespace(
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048)),
            _enactive_text_embedding_scaling=selection,
        )
        actual = builder.prepare_text_embeddings(core, embeddings)
        scale = (
            math.sqrt(2048)
            if selection == TEXT_SCALING_SCALAR_MULTIPLY_EAGER
            else torch.tensor(math.sqrt(2048), device=device, dtype=dtype)
        )
        expected = embeddings * scale
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), embeddings)[0],
            torch.autograd.grad(expected.sum(), embeddings)[0],
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mixed", [False, True])
def test_real_model_input_choices_match_diagnostic_two_adam_updates(device, mixed, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    model = tiny_joint_model(mixed=mixed, layers=2).to(device)
    # Nonzero gates/action head exercise a real visual-language-action path.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "adarms_" in name or "action_out_proj" in name:
                parameter.normal_(mean=0.02, std=0.05)
    model.config.apply_operators_override({"vision_attention": VISION_ATTENTION_INPUT_DTYPE_EAGER})
    expected = copy.deepcopy(model)
    before = {name: (id(p), p.dtype) for name, p in model.named_parameters()}
    model.config.apply_operators_override(
        {name: OPERATOR_CHOICES[name][1] for name in INPUT_OPERATOR_CHOICES}
    )
    model._configure_pi_model_numerics()
    assert before == {name: (id(p), p.dtype) for name, p in model.named_parameters()}
    vision_model = model.understander.model.vision_tower.vision_model
    vision_model.config._attn_implementation = INPUT_DTYPE_ATTENTION_EXECUTION_KEY
    configure_siglip_attention(
        vision_model,
        projection=model.config.vision_qkv_layout,
        scaling=model.config.operator("vision_attention_scaling"),
    )
    vision = expected.understander.model.vision_tower.vision_model
    monkeypatch.setitem(
        ALL_ATTENTION_FUNCTIONS._global_mapping,
        "enactive_test_input_scalar_oracle",
        _attention_oracle,
    )
    vision.config._attn_implementation = "enactive_test_input_scalar_oracle"
    builder = expected.understander_runtime.context_builder
    builder.prepare_text_embeddings = MethodType(_text_oracle, builder)
    observed = []
    model.understander.model.vision_tower.vision_model.embeddings.register_forward_pre_hook(
        lambda _module, args: observed.append(args[0].dtype)
    )
    batch = joint_batch()

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if hasattr(value, "items"):
            return {k: move(v) for k, v in value.items()}
        return value

    batch = move(batch)
    # Layerwise's explicit batch contract expects BatchFeature for action data.
    from transformers import BatchFeature

    batch["action_input"] = BatchFeature(batch["action_input"])
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0, foreach=False) for m in (model, expected)]
    # The independent oracle freezes the equations, while the production path
    # reaches them through different matmul/softmax call sites. FP32 differs
    # only at reduction-roundoff scale; selective BF16 needs its activation
    # tolerance.
    output_rtol, output_atol = (5e-3, 5e-4) if mixed else (0, 0)
    gradient_rtol, gradient_atol = (5e-3, 5e-4) if mixed else (1e-5, 5e-7)
    for _step in range(2):
        outputs = []
        for instance, optimizer in zip((model, expected), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            result = instance(**batch)
            result["loss"].backward()
            outputs.append(result["loss"].detach())
        torch.testing.assert_close(*outputs, rtol=output_rtol, atol=output_atol)
        for (name, a), (other, b) in zip(model.named_parameters(), expected.named_parameters(), strict=True):
            assert name == other
            assert (a.grad is None) == (b.grad is None), name
            if a.grad is not None:
                torch.testing.assert_close(
                    a.grad,
                    b.grad,
                    rtol=gradient_rtol,
                    atol=gradient_atol,
                    msg=name,
                )
        for optimizer in optimizers:
            optimizer.step()
        for (name, a), (_, b) in zip(model.named_parameters(), expected.named_parameters(), strict=True):
            torch.testing.assert_close(
                a,
                b,
                rtol=gradient_rtol,
                atol=gradient_atol,
                msg=name,
            )
    assert observed and all(dtype == torch.float32 for dtype in observed)
    assert before == {name: (id(p), p.dtype) for name, p in model.named_parameters()}


@pytest.mark.parametrize("complete_combination", [False, True])
def test_real_input_arithmetic_checkpoint_restores_forward_and_gradients(tmp_path, complete_combination):
    from enactive.modeling.ops.arithmetic import GATED_RESIDUAL, compiled_gated_residual
    from enactive.modeling.ops.arithmetic import fused_rotary_embedding

    model = tiny_joint_model(mixed=False, layers=2)
    input_operators = {name: OPERATOR_CHOICES[name][1] for name in INPUT_OPERATOR_CHOICES}
    model.config.apply_operators_override(input_operators)
    complete_operators = {}
    if complete_combination:
        complete_operators = {name: values[1] for name, values in OPERATOR_CHOICES.items()}
        model.config.apply_operators_override(complete_operators)
        model.config.apply_vision_qkv_layout_override("packed")
        model.config.apply_training_attention_override("joint")
    model._configure_pi_model_numerics()
    model.save_pretrained(tmp_path)
    saved_config_path = tmp_path / "config.json"
    saved_config = json.loads(saved_config_path.read_text())
    assert "vision_input_layout" not in saved_config
    saved_config["vision_input_layout"] = "channels_last"
    saved_config_path.write_text(json.dumps(saved_config))
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    assert "vision_input_layout" not in restored.config.to_dict()
    restored.set_knowledge_insulation(False)
    restored.configure_representation_training(enabled=True)
    batch = joint_batch()
    losses = []
    resolve_residual = GATED_RESIDUAL.resolve
    for instance in (model, restored):
        instance.train()
        with (
            patch(
                "enactive.modeling.ops.arithmetic.fused_rotary_embedding",
                wraps=fused_rotary_embedding,
            ) as rotary,
            patch(
                "enactive.modeling.ops.arithmetic.compiled_gated_residual",
                wraps=compiled_gated_residual,
            ) as residual,
            patch.object(
                GATED_RESIDUAL, "resolve",
                side_effect=lambda selection: (
                    residual if selection == GATED_RESIDUAL_COMPILE else resolve_residual(selection)
                ),
            ),
        ):
            output = instance(**batch)
            output["loss"].backward()
        assert (rotary.call_count > 0) == complete_combination
        assert (residual.call_count > 0) == complete_combination
        losses.append(output["loss"].detach())
        expected_operators = complete_operators if complete_combination else input_operators
        for name, selection in expected_operators.items():
            assert instance.config.operator(name) == selection
        if complete_combination:
            assert instance.config.training_attention_execution == "joint"
    torch.testing.assert_close(*losses, rtol=0, atol=0)
    for (name, a), (_, b) in zip(model.named_parameters(), restored.named_parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            # CPU torch builds can select a different vectorized reduction for
            # this projection after a safetensors reload.
            rtol, atol = (1e-5, 1e-6) if name.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(a.grad, b.grad, rtol=rtol, atol=atol, msg=name)


def test_none_augmentation_preserves_preprocessed_pixels_rng_and_gradient():
    from enactive.modeling.models.layerwise.action_flow.runtime import adapt_openpi_pi05_batch

    # A legacy policy config may still contain this field. Only the explicit
    # training input policy can select the transform.
    config = ActionFlowConfig.from_dict({**ActionFlowConfig().to_dict(), "image_training_augmentation": "random"})
    assert "image_training_augmentation" not in config.to_dict()
    model = SimpleNamespace(config=config, understander_backend=SimpleNamespace(uses_pi_reference_numerics=True))
    pixels = torch.randn(2, 3, 3, 8, 8, requires_grad=True)
    before = torch.random.get_rng_state().clone()
    actual = adapt_openpi_pi05_batch(
        model, {"pixel_values": pixels}, training=True, image_training_augmentation="none"
    )["pixel_values"]
    assert torch.equal(before, torch.random.get_rng_state())
    assert actual.data_ptr() == pixels.data_ptr() and actual.dtype == pixels.dtype
    torch.testing.assert_close(actual, pixels.flatten(0, 1), rtol=0, atol=0)
    actual.sum().backward()
    assert torch.equal(pixels.grad, torch.ones_like(pixels))


def test_prefix_override_preserves_inherit_and_reuses_existing_grouped_kernel():
    from tools.ci.test_mot_attention_contract import _qk_softmax_fp32_reference_attention

    model = tiny_joint_model(mixed=False, layers=1)
    flow = model.generator.flow_model
    inherited = flow._prefix_attention_selection()
    model.config.apply_operators_override({"prefix_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER})
    model._configure_pi_model_numerics()
    assert flow._prefix_attention_selection() == ATTENTION_QK_SOFTMAX_FP32_EAGER
    layer = flow._decoder().und_model.layers[0]
    q = torch.randn(1, 2, 5, 8, requires_grad=True)
    k = torch.randn(1, 1, 5, 8, requires_grad=True)
    v = torch.randn(1, 1, 5, 8, requires_grad=True)
    mask = torch.ones(1, 5, 5, dtype=torch.bool)
    mask[..., -1] = False
    actual = flow._prefix_attention(layer, q, k, v, mask)
    expected = _qk_softmax_fp32_reference_attention(q, k, v, mask, num_key_value_groups=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    for left, right in zip(
        torch.autograd.grad(actual, (q, k, v), upstream),
        torch.autograd.grad(expected, (q, k, v), upstream),
        strict=True,
    ):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    model.config.apply_operators_override({"prefix_attention": ATTENTION_PROVIDER_DEFAULT_INHERIT})
    model._configure_pi_model_numerics()
    assert flow._prefix_attention_selection() == inherited
