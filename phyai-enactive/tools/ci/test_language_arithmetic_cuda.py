"""CUDA parity against original compiled owners, including complete model gradients.

The external reference is test-only. Set ENACTIVE_NATIVE_RLINF_ROOT to its
verified checkout; production code never imports that runtime.
"""

from __future__ import annotations

import copy
import importlib
import os
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.components.vlm.language_arithmetic import CompiledGLUGemmaMLP
from enactive.modeling.components.vlm.paligemma import _pi_gelu_class
from enactive.modeling.ops.arithmetic import compiled_gated_residual
from enactive.modeling.ops.arithmetic import compiled_glu_product
from enactive.modeling.ops.arithmetic import fused_rotary_embedding
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    RMS_NORM_FP32_EAGER,
    ROTARY_FP32_COMPILE,
)
from tools.ci.test_language_arithmetic import (
    test_compiled_glu_uses_selected_activation_formula_and_complete_gradients as _check_selected_glu,
)
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("gelu", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
def test_compiled_glu_keeps_selected_gelu_formula_on_cuda(gelu):
    _check_selected_glu(gelu, device="cuda")


@pytest.fixture(scope="module")
def native():
    root = Path(os.environ["ENACTIVE_NATIVE_RLINF_ROOT"]).resolve()
    gemma = importlib.import_module("rlinf.models.embodiment.openpi_rlinf.modules.gemma")
    utils = importlib.import_module("rlinf.models.embodiment.openpi_rlinf.modules.utils")
    assert Path(gemma.__file__).resolve().is_relative_to(root)
    assert Path(utils.__file__).resolve().is_relative_to(root)
    return gemma, utils


def _exact(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _vjp(function, values):
    inputs = [value.detach().clone().requires_grad_() for value in values]
    output = function(*inputs)
    cotangent = torch.linspace(-0.7, 0.9, output.numel(), device=output.device).reshape_as(output).to(output.dtype)
    gradients = torch.autograd.grad(output, inputs, grad_outputs=cotangent)
    for gradient in gradients:
        assert gradient.isfinite().all() and gradient.count_nonzero()
    return (output, *gradients)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("operator", ["rope", "glu", "residual"])
def test_compiled_owners_full_output_and_vjp_match_original(native, dtype, operator):
    gemma, utils = native
    torch.manual_seed(531)
    if operator == "rope":
        # The real prefix length and head dimension exercise the same reduction
        # and vectorization boundaries as the whole-model investigation.
        positions = torch.arange(968, device="cuda").unsqueeze(0)
        values = [torch.randn(1, 968, 8, 256, device="cuda", dtype=dtype)]

        def actual(x):
            return fused_rotary_embedding(x, positions=positions)

        def reference(x):
            return gemma._apply_rope(x, positions=positions)
    elif operator == "glu":
        values = [torch.randn(1, 10, 16384, device="cuda", dtype=dtype) for _ in range(2)]
        activation = _pi_gelu_class(GELU_ERF_TORCH)()

        def actual(gate, value):
            return compiled_glu_product(gate, value, activation)

        reference = utils.gelu_glu
    else:
        values = [torch.randn(1, 10, 1024, device="cuda", dtype=dtype) for _ in range(2)]
        values.append(torch.randn(1, 1, 1024, device="cuda", dtype=dtype))
        actual, reference = compiled_gated_residual, gemma._fused_gated_residual
    for left, right in zip(_vjp(actual, values), _vjp(reference, values), strict=True):
        _exact(left, right)


def test_gated_residual_preserves_mixed_dtype_promotion_and_full_vjp(native):
    gemma, _ = native
    values = [torch.randn(1, 10, 16, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    values.append(torch.randn(1, 1, 16, device="cuda", dtype=torch.float32))
    actual = _vjp(compiled_gated_residual, values)
    expected = _vjp(gemma._fused_gated_residual, values)
    assert actual[0].dtype == torch.float32
    for left, right in zip(actual, expected, strict=True):
        _exact(left, right)


def _native_model_oracle(model, native):
    gemma, utils = native

    def mlp_forward(owner, hidden):
        return owner.down_proj(utils.gelu_glu(owner.gate_proj(hidden), owner.up_proj(hidden)))

    def apply_rotary(_owner, _layer, query, key, embeddings):
        return tuple(
            gemma._apply_rope(value.transpose(1, 2), positions=embeddings.position_ids).transpose(1, 2)
            for value in (query, key)
        )

    for module in model.modules():
        if isinstance(module, CompiledGLUGemmaMLP):
            module.forward = MethodType(mlp_forward, module)
    flow = model.generator.flow_model
    assert flow._decoder() is model.decoder_adapter
    flow._decoder().apply_rotary = MethodType(apply_rotary, flow._decoder())
    flow._gated_residual = lambda x, y, gate: gemma._fused_gated_residual(x, y, gate)


def _cuda(value):
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, BatchFeature):
        return BatchFeature({key: _cuda(item) for key, item in value.items()})
    if isinstance(value, dict):
        return {key: _cuda(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("mode", ["fp32", "selective-bf16", "fp32-amp-bf16", "all-bf16"])
def test_formal_combination_entire_model_two_updates_matches_native_language_owners(native, mode):
    model = tiny_joint_model(mixed=mode == "selective-bf16")
    if mode == "all-bf16":
        model.bfloat16()
    model.config.apply_training_attention_override("joint")
    model.config.apply_vision_qkv_layout_override("packed")
    model.config.apply_operators_override(
        {
            "rms_norm": RMS_NORM_FP32_EAGER,
            "gelu": GELU_ERF_TORCH,
            "glu": GLU_PRODUCT_COMPILE,
            "rotary_embedding": ROTARY_FP32_COMPILE,
            "gated_residual": GATED_RESIDUAL_COMPILE,
        }
    )
    model._configure_pi_model_numerics()
    model.rlt_module.configure_sdpa_backend("math")
    model.cuda()
    torch.manual_seed(532)
    # Open all action gradients immediately; both arms receive the same state.
    torch.nn.init.normal_(model.generator.flow_model.action_out_proj.weight, std=0.03)
    for name, parameter in model.named_parameters():
        if "adarms_" in name and name.endswith(("weight", "bias")):
            torch.nn.init.normal_(parameter, mean=0.03, std=0.02)
    oracle = copy.deepcopy(model)
    _native_model_oracle(oracle, native)
    models = [model, oracle]
    original_dtypes = {name: parameter.dtype for name, parameter in model.named_parameters()}
    optimizers = [torch.optim.AdamW(owner.parameters(), lr=0.001, foreach=False) for owner in models]
    batch = _cuda(joint_batch())
    prefixes = (
        "understander.model.vision_tower",
        "understander.model.language_model",
        "generator.flow_model.generator_model",
        "generator.flow_model.adarms_input_proj",
        "generator.flow_model.adarms_post_proj",
        "rlt_module.encoder",
        "rlt_module.decoder",
    )
    for step in range(2):
        results = []
        for owner, optimizer in zip(models, optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(533 + step)
            with torch.autocast("cuda", dtype=torch.bfloat16) if mode == "fp32-amp-bf16" else nullcontext():
                output = owner(**batch, return_pred_velocity=True)
            output["loss"].backward()
            gradients = {
                name: None if parameter.grad is None else parameter.grad.detach().clone()
                for name, parameter in owner.named_parameters()
            }
            assert {name: parameter.dtype for name, parameter in owner.named_parameters()} == original_dtypes
            for prefix in prefixes:
                assert any(
                    gradient is not None and gradient.isfinite().all() and gradient.count_nonzero()
                    for name, gradient in gradients.items()
                    if name.startswith(prefix)
                ), prefix
            optimizer.step()
            state = {name: parameter.detach().clone() for name, parameter in owner.named_parameters()}
            results.append((output, gradients, state, torch.cuda.get_rng_state().clone()))
        for key in ("loss", "loss_action", "loss_representation"):
            _exact(results[0][0][key], results[1][0][key])
        # Compare every returned tensor too, including the complete action
        # velocity when exposed by the real forward contract.
        for key, value in results[0][0].items():
            if isinstance(value, torch.Tensor):
                _exact(value, results[1][0][key])
        assert results[0][1].keys() == results[1][1].keys()
        for phase in (1, 2):
            for name, left in results[0][phase].items():
                right = results[1][phase][name]
                if left is None or right is None:
                    assert left is right, name
                else:
                    _exact(left, right)
        _exact(results[0][3], results[1][3])
        for left_parameter, right_parameter in zip(model.parameters(), oracle.parameters(), strict=True):
            left_state = optimizers[0].state.get(left_parameter, {})
            right_state = optimizers[1].state.get(right_parameter, {})
            assert left_state.keys() == right_state.keys()
            for key in left_state:
                _exact(left_state[key], right_state[key])
