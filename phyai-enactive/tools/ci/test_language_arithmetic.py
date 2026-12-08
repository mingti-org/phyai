"""Operator ownership, dtype and parameter contracts for optional language fusion."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import GemmaConfig, GemmaModel
from transformers.models.gemma.modeling_gemma import GemmaMLP

from enactive.modeling.components.vlm.language_arithmetic import (
    CompiledGLUGemmaMLP,
    RotaryEmbeddingWithPositions,
    configure_gemma_glu,
)
from enactive.modeling.components.vlm.paligemma import (
    _configure_pi_gemma_gelu,
    _configure_pi_gemma_glu,
    _pi_gelu_class,
)
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.arithmetic_spec import GATED_RESIDUAL_EAGER, ROTARY_PROVIDER_INHERIT
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.ops.arithmetic import GLU, compiled_glu_product
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
    ROTARY_FP32_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
)


def _gemma():
    return GemmaModel(
        GemmaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    )


def test_language_operator_normalizers_and_generator_config_preserve_defaults():
    assert normalize_optional_operator_selection("rotary_embedding", None, default=ROTARY_PROVIDER_INHERIT) == ROTARY_PROVIDER_INHERIT
    assert normalize_optional_operator_selection("gated_residual", None, default=GATED_RESIDUAL_EAGER) == GATED_RESIDUAL_EAGER
    assert normalize_optional_operator_selection("rotary_embedding", ROTARY_FP32_COMPILE_STATIC.to_dict()) == ROTARY_FP32_COMPILE_STATIC
    with pytest.raises(ValueError):
        normalize_optional_operator_selection("gated_residual", ROTARY_FP32_COMPILE_STATIC.to_dict())
    for selection in (GATED_RESIDUAL_EAGER, GATED_RESIDUAL_COMPILE):
        config = FlowmatchingGeneratorConfig(operators={"gated_residual": selection})
        assert FlowmatchingGeneratorConfig(**config.to_dict()).operators["gated_residual"] == selection.to_dict()
    for op_name in ("rotary_embedding", "gated_residual"):
        with pytest.raises(ValueError, match="Unsupported operators"):
            normalize_optional_operator_selection(op_name, {"numerics": "automatic", "backend": "torch_eager"})


@pytest.mark.parametrize("gelu", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
def test_full_glu_selection_preserves_parameter_identity_state_rng_and_instance_scope(gelu):
    language = _gemma()
    other = copy.deepcopy(language)
    _configure_pi_gemma_gelu(language, selection=gelu)
    assert not hasattr(language, "_enactive_pi05_jax_numerics")
    assert not hasattr(language.layers[0].self_attn, "_enactive_pi05_jax_numerics")
    activation = language.layers[0].mlp.act_fn
    before = [(n, id(p), p.dtype, p._version) for n, p in language.named_parameters()]
    state = {n: p.clone() for n, p in language.state_dict().items()}
    rng = torch.get_rng_state().clone()
    _configure_pi_gemma_glu(language, selection=GLU_PRODUCT_COMPILE)
    assert isinstance(language.layers[0].mlp, CompiledGLUGemmaMLP)
    assert language.layers[0].mlp.act_fn is activation
    assert type(other.layers[0].mlp) is GemmaMLP
    assert [(n, id(p), p.dtype, p._version) for n, p in language.named_parameters()] == before
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in language.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    _configure_pi_gemma_gelu(language, selection=GELU_TANH_TORCH)
    assert isinstance(language.layers[0].mlp, CompiledGLUGemmaMLP)
    activation = language.layers[0].mlp.act_fn
    _configure_pi_gemma_glu(language, selection=GLU_PRODUCT_EAGER)
    assert type(language.layers[0].mlp) is GemmaMLP
    assert language.layers[0].mlp.act_fn is activation
    assert [(n, id(p), p.dtype, p._version) for n, p in language.named_parameters()] == before


def test_full_glu_rejects_an_existing_forward_override():
    mlp = _gemma().layers[0].mlp
    mlp.forward = lambda hidden: hidden
    with pytest.raises(ValueError, match="custom forward"):
        configure_gemma_glu(mlp, selection=GLU_PRODUCT_COMPILE)


@pytest.mark.parametrize("gelu", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
def test_compiled_glu_uses_selected_activation_formula_and_complete_gradients(gelu, device="cpu"):
    gate = torch.linspace(-3, 3, 17, dtype=torch.float64, device=device).requires_grad_()
    value = torch.linspace(-0.7, 1.3, 17, dtype=torch.float64, device=device).requires_grad_()
    actual = compiled_glu_product(gate, value, _pi_gelu_class(gelu)())
    if gelu == GELU_FLAX_TANH_EAGER:
        activated = gate * (0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate.pow(3)))))
    else:
        activated = torch.nn.functional.gelu(gate, approximate="tanh" if gelu == GELU_TANH_TORCH else "none")
    expected = activated * value
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
    for left, right in zip(
        torch.autograd.grad(actual.sum(), (gate, value)),
        torch.autograd.grad(expected.sum(), (gate, value)),
        strict=True,
    ):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("rotary", [ROTARY_FP32_COMPILE, ROTARY_FP32_COMPILE_STATIC])
def test_rotary_position_envelope_keeps_pair_contract_and_rejects_missing_positions(rotary):
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    model = tiny_joint_model(mixed=False, layers=1)
    language = model.understander.model.language_model
    adapter = model.decoder_adapter
    positions = torch.tensor([[0, 2, 5]])
    hidden = torch.randn(1, 3, 16)
    original = tuple(adapter.rotary_embeddings(language, hidden, positions))
    model.config.apply_operators_override({"rotary_embedding": rotary})
    model._configure_pi_model_numerics()
    envelope = adapter.rotary_embeddings(language, hidden, positions)
    assert isinstance(envelope, RotaryEmbeddingWithPositions) and len(envelope) == 2
    assert envelope.position_ids is positions
    for actual, expected in zip(envelope, original, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    layer = language.layers[0]
    with pytest.raises(ValueError, match="original position IDs"):
        adapter.apply_rotary(layer, torch.randn(1, 2, 3, 8), torch.randn(1, 1, 3, 8), original)


def test_rotary_positions_survive_fsdp_recursive_activation_cast_and_copy():
    from torch.distributed.utils import _apply_to_tensors

    positions = torch.tensor([[0, 2, 5]])
    envelope = RotaryEmbeddingWithPositions((torch.ones(1, 3, 8), torch.zeros(1, 3, 8)), positions)
    converted = _apply_to_tensors(
        lambda value: value.to(torch.bfloat16) if value.is_floating_point() else value.clone(),
        envelope,
    )
    assert isinstance(converted, RotaryEmbeddingWithPositions)
    assert len(converted) == 2 and all(value.dtype == torch.bfloat16 for value in converted)
    assert torch.equal(converted.position_ids, positions) and converted.position_ids.dtype == torch.int64
    cloned = copy.deepcopy(converted)
    assert torch.equal(cloned.position_ids, positions)
    for left, right in zip(cloned, converted, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("rotary", [ROTARY_FP32_COMPILE, ROTARY_FP32_COMPILE_STATIC])
def test_fused_language_checkpoint_restores_real_owners_and_complete_parameter_values(tmp_path, rotary):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    model = tiny_joint_model(mixed=False)
    model.config.apply_operators_override(
        {
            "gelu": GELU_ERF_TORCH,
            "glu": GLU_PRODUCT_COMPILE,
            "rotary_embedding": rotary,
            "gated_residual": GATED_RESIDUAL_COMPILE,
        }
    )
    model._configure_pi_model_numerics()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    assert restored.config.operator("gelu") == GELU_ERF_TORCH
    assert restored.config.operator("glu") == GLU_PRODUCT_COMPILE
    assert restored.config.operator("rotary_embedding") == rotary
    assert restored.config.operator("gated_residual") == GATED_RESIDUAL_COMPILE
    flow = restored.generator.flow_model
    assert flow.config.operators["gated_residual"] == GATED_RESIDUAL_COMPILE.to_dict()
    for language in (restored.understander.model.language_model, flow.generator_model):
        assert language._enactive_rotary_embedding == rotary
        for layer in language.layers:
            assert isinstance(layer.mlp, CompiledGLUGemmaMLP)
            assert layer.self_attn._enactive_rotary_embedding == rotary
    assert model.state_dict().keys() == restored.state_dict().keys()
    for name, value in model.state_dict().items():
        actual = restored.state_dict()[name]
        assert actual.dtype == value.dtype
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.parametrize("gelu", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
@pytest.mark.parametrize("glu", [GLU_PRODUCT_EAGER, GLU_PRODUCT_COMPILE])
def test_gelu_and_glu_remain_independent_after_full_model_reload_and_reconfiguration(tmp_path, gelu, glu):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

    model = tiny_joint_model(mixed=False, layers=1)
    model.config.apply_operators_override({"gelu": gelu, "glu": glu})
    model._configure_pi_model_numerics()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    assert restored.config.operator("gelu") == gelu
    assert restored.config.operator("glu") == glu
    assert model.state_dict().keys() == restored.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    batch = joint_batch()

    def run(instance, expected_gelu, expected_glu):
        activation_class = _pi_gelu_class(expected_gelu)
        owner_class = CompiledGLUGemmaMLP if expected_glu == GLU_PRODUCT_COMPILE else GemmaMLP
        for language in (
            instance.understander.model.language_model,
            instance.generator.flow_model.generator_model,
        ):
            for layer in language.layers:
                assert type(layer.mlp) is owner_class
                assert type(layer.mlp.act_fn) is activation_class
        for layer in instance.understander.model.vision_tower.vision_model.encoder.layers:
            assert type(layer.mlp.activation_fn) is activation_class
        instance.train()
        instance.set_knowledge_insulation(False)
        instance.configure_representation_training(enabled=True)
        instance.zero_grad(set_to_none=True)
        with patch("enactive.modeling.ops.arithmetic.compiled_glu_product", wraps=compiled_glu_product) as compiled, patch.object(
            GLU, "resolve", return_value=compiled
        ):
            result = instance(**batch)
            result["loss"].backward()
        assert (compiled.call_count > 0) == (expected_glu == GLU_PRODUCT_COMPILE)
        assert all(type(call.args[2]) is activation_class for call in compiled.call_args_list)
        return result["loss"].detach()

    torch.testing.assert_close(run(model, gelu, glu), run(restored, gelu, glu), rtol=0, atol=0)
    for (name, parameter), (_, actual) in zip(model.named_parameters(), restored.named_parameters(), strict=True):
        assert (parameter.grad is None) == (actual.grad is None), name
        if parameter.grad is not None:
            rtol, atol = (1e-5, 1e-6) if name.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(parameter.grad, actual.grad, rtol=rtol, atol=atol, msg=name)

    identities = {name: id(parameter) for name, parameter in restored.named_parameters()}
    changed_gelu = GELU_TANH_TORCH if gelu != GELU_TANH_TORCH else GELU_ERF_TORCH
    restored.config.apply_operators_override({"gelu": changed_gelu})
    restored._configure_pi_model_numerics()
    assert restored.config.operator("glu") == glu
    run(restored, changed_gelu, glu)
    changed_glu = GLU_PRODUCT_EAGER if glu == GLU_PRODUCT_COMPILE else GLU_PRODUCT_COMPILE
    restored.config.apply_operators_override({"glu": changed_glu})
    restored._configure_pi_model_numerics()
    assert restored.config.operator("gelu") == changed_gelu
    run(restored, changed_gelu, changed_glu)
    assert identities == {name: id(parameter) for name, parameter in restored.named_parameters()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_gated_residual_keeps_original_arithmetic_and_complete_gradients(dtype):
    owner = SimpleNamespace(
        config=SimpleNamespace(operators={"gated_residual": GATED_RESIDUAL_EAGER.to_dict()})
    )
    values = [torch.randn(2, 3, 8, dtype=dtype) for _ in range(3)]
    results = []
    for actual in (True, False):
        x, y, gate = [v.clone().requires_grad_() for v in values]
        output = LayerwiseFlowMatchingGenerator._gated_residual(owner, x, y, gate) if actual else x + gate * y
        gradients = torch.autograd.grad(output, (x, y, gate), grad_outputs=torch.ones_like(output))
        results.append((output, gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for a, b in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
