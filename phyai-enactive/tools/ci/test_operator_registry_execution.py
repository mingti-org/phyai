"""Observe projected-attention dispatch in constructed and restored policies."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch
import json

import pytest
import torch

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.ops.attention import ATTENTION
from enactive.modeling.ops.config import OperatorSelection, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import GELU_TANH_TORCH, RMS_NORM_FP32_EAGER
from enactive.modeling.ops.attention_spec import (
    ATTENTION_POSTSCALED_FP32_EAGER,
    ATTENTION_POSTSCALED_FP32_TRITON,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


def _postscaled_reference(query, key, value, mask, *, groups, scale):
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    logits = (query @ key.transpose(-1, -2)) * scale
    bias = torch.zeros_like(mask, dtype=logits.dtype).masked_fill(~mask, torch.finfo(logits.dtype).min)
    probabilities = (logits + bias[:, None]).softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    return (probabilities @ value).transpose(1, 2).contiguous()


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", torch.float32),
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param("cuda", torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param("cuda", torch.float32, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_postscaled_backends_preserve_out_of_place_forward_and_gradients(device, dtype):
    generator = torch.Generator(device=device).manual_seed(31)
    query = torch.randn(2, 4, 11, 32, device=device, dtype=dtype, generator=generator, requires_grad=True)
    key = torch.randn(2, 1, 17, 32, device=device, dtype=dtype, generator=generator, requires_grad=True)
    value = torch.randn(2, 1, 17, 32, device=device, dtype=dtype, generator=generator, requires_grad=True)
    mask = torch.rand(2, 17, 11, device=device, generator=generator).transpose(1, 2) > 0.25
    mask[:, 0, :] = False
    incoming = torch.randn(2, 11, 4, 32, device=device, dtype=dtype, generator=generator)

    expected = _postscaled_reference(query, key, value, mask, groups=4, scale=0.137)
    eager = ATTENTION.resolve(ATTENTION_POSTSCALED_FP32_EAGER)(
        query, key, value, mask, num_key_value_groups=4, query_scale=0.137
    )
    actual = ATTENTION.resolve(ATTENTION_POSTSCALED_FP32_TRITON)(
        query, key, value, mask, num_key_value_groups=4, query_scale=0.137
    )
    assert actual.requested_implementation == ATTENTION_POSTSCALED_FP32_TRITON
    assert actual.executed_implementation == (
        ATTENTION_POSTSCALED_FP32_TRITON if device == "cuda" else ATTENTION_POSTSCALED_FP32_EAGER
    )
    assert actual.fallback_reason == (None if device == "cuda" else "requires_cuda")
    expected_grads = torch.autograd.grad(expected, (query, key, value), incoming)
    for output in (eager.output, actual.output):
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        actual_grads = torch.autograd.grad(output, (query, key, value), incoming)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    "selection",
    [ATTENTION_POSTSCALED_FP32_EAGER, ATTENTION_POSTSCALED_FP32_TRITON],
    ids=["eager", "triton-fallback"],
)
def test_postscaled_attention_supports_vmap_over_masks_with_shared_qkv(selection):
    rng = torch.Generator().manual_seed(33)
    query = torch.randn(1, 2, 3, 4, generator=rng, requires_grad=True)
    key = torch.randn(1, 1, 5, 4, generator=rng, requires_grad=True)
    value = torch.randn(1, 1, 5, 4, generator=rng, requires_grad=True)
    masks = torch.rand(3, 1, 3, 5, generator=rng) > 0.3
    masks[0, :, 0] = False
    operator = ATTENTION.resolve(selection)

    def attend(mask):
        result = operator(query, key, value, mask, num_key_value_groups=2, query_scale=0.137)
        assert result.requested_implementation == selection
        assert result.executed_implementation == ATTENTION_POSTSCALED_FP32_EAGER
        assert result.fallback_reason == ("requires_cuda" if selection == ATTENTION_POSTSCALED_FP32_TRITON else None)
        return result.output

    expected = torch.vmap(lambda mask: _postscaled_reference(query, key, value, mask, groups=2, scale=0.137))(masks)
    actual = torch.vmap(attend)(masks)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    incoming = torch.randn(expected.shape, generator=rng)
    actual_grads = torch.autograd.grad(actual, (query, key, value), incoming)
    expected_grads = torch.autograd.grad(expected, (query, key, value), incoming)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@dataclass(frozen=True)
class _AttentionCall:
    selector: OperatorSelection
    requested: OperatorSelection
    executed: OperatorSelection
    fallback_reason: str | None
    query_shape: tuple[int, ...]
    key_shape: tuple[int, ...]
    mask_shape: tuple[int, ...] | None
    has_masked_positions: bool


@contextmanager
def _observe_attention_calls() -> Iterator[list[_AttentionCall]]:
    calls = []
    resolve = ATTENTION.resolve

    def select(implementation):
        operator = resolve(implementation)

        def observe(query, key, value, mask, **kwargs):
            result = operator(query, key, value, mask, **kwargs)
            visibility = getattr(mask, "mask", mask)
            calls.append(
                _AttentionCall(
                    selector=implementation,
                    requested=result.requested_implementation,
                    executed=result.executed_implementation,
                    fallback_reason=result.fallback_reason,
                    query_shape=tuple(query.shape),
                    key_shape=tuple(key.shape),
                    mask_shape=None if visibility is None else tuple(visibility.shape),
                    has_masked_positions=visibility is not None and bool((~visibility).any()),
                )
            )
            return result

        return observe

    with patch.object(ATTENTION, "resolve", side_effect=select):
        yield calls


def _configured_attention_model(
    mot: OperatorSelection,
    prefix: OperatorSelection,
    execution: str,
) -> LayerwiseModel:
    source = tiny_joint_model(mixed=False)
    # Numerical and projection hooks run during construction and restoration;
    # they must preserve both explicitly selected attention implementations.
    payload = source.config.to_dict()
    payload["operators"].update(
        operators_to_dicts(
            {
                "mot_attention": mot,
                "prefix_attention": prefix,
                "gelu": GELU_TANH_TORCH,
                "rms_norm": RMS_NORM_FP32_EAGER,
            }
        )
    )
    payload["training_attention_execution"] = execution
    payload["vision_qkv_layout"] = "packed"
    config = ActionFlowConfig.from_dict(payload)
    model = LayerwiseModel(config).float()
    model.load_state_dict(source.state_dict(), strict=True)
    flow = model.generator.flow_model
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    for projections in (flow.adarms_input_proj, flow.adarms_post_proj):
        for projection in projections:
            torch.nn.init.normal_(projection.weight, std=0.02)
            torch.nn.init.normal_(projection.bias, mean=0.1, std=0.02)
    return model


def _assert_calls(
    calls: list[_AttentionCall],
    expected: list[tuple[OperatorSelection, int, int]],
) -> None:
    assert [(call.selector, call.query_shape[2], call.key_shape[2]) for call in calls] == expected
    for call in calls:
        assert call.requested == call.selector
        assert call.query_shape[1] == 2 and call.key_shape[1] == 1
        assert call.mask_shape == (1, call.query_shape[2], call.key_shape[2])
        assert call.has_masked_positions
        if call.selector == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
            assert call.executed == ATTENTION_SCALED_DOT_PRODUCT_SDPA
            assert call.fallback_reason == "dense_attention_mask"
        elif call.selector == ATTENTION_POSTSCALED_FP32_TRITON:
            assert call.executed == ATTENTION_POSTSCALED_FP32_EAGER
            assert call.fallback_reason == "requires_cuda"
        else:
            assert call.executed == call.selector
            assert call.fallback_reason is None


@pytest.mark.parametrize(
    "execution,mot,prefix",
    [
        ("split", ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA),
        ("split", ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_QK_SOFTMAX_FP32_EAGER),
        ("split", ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2, ATTENTION_POSTSCALED_FP32_EAGER),
        ("split", ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_POSTSCALED_FP32_TRITON),
        ("joint", ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA),
        ("joint", ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_POSTSCALED_FP32_EAGER),
        ("joint", ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_POSTSCALED_FP32_TRITON),
    ],
)
def test_attention_registry_executes_saved_selections_in_real_loss(tmp_path, execution, mot, prefix):
    configured = _configured_attention_model(mot, prefix, execution)
    configured.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["operators"] == configured.config.to_dict()["operators"]
    assert not any(name.endswith("_implementation") for name in saved)
    assert not any(name.endswith("_implementation") for name in saved["dit_config"]["generator_cfg"])
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    batch = joint_batch()
    prefix_length = batch["input_ids"].shape[-1]
    generator_length = batch["action_input"]["action"].shape[1]
    full_length = prefix_length + generator_length
    if execution == "joint":
        expected = [(mot, full_length, full_length)] * 2
    else:
        expected = [(prefix, prefix_length, prefix_length)] * 2
        expected += [(mot, generator_length, full_length)] * 2

    results = []
    for model in (configured, restored):
        model.train()
        model.set_knowledge_insulation(False)
        model.configure_representation_training(enabled=True)
        assert model.config.operator("mot_attention") == mot
        assert model.config.operator("prefix_attention") == prefix
        with _observe_attention_calls() as calls:
            output = model(**batch)
            output["loss"].backward()
        _assert_calls(calls, expected)
        gradients = {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
        }
        for name in (
            "understander.model.language_model.layers.0.self_attn.v_proj.weight",
            "generator.flow_model.generator_model.layers.0.self_attn.v_proj.weight",
            "generator.flow_model.action_out_proj.weight",
        ):
            gradient = gradients[name]
            assert gradient is not None and gradient.isfinite().all() and gradient.count_nonzero(), name
        results.append((output["loss"].detach(), gradients, calls))

    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][2] == results[1][2]
    assert results[0][1].keys() == results[1][1].keys()
    for name, expected_gradient in results[0][1].items():
        actual_gradient = results[1][1][name]
        if expected_gradient is None:
            assert actual_gradient is None, name
        else:
            rtol, atol = (1e-5, 1e-6) if name.startswith("generator.flow_model.adarms_") else (0, 0)
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize(
    "mot,prefix",
    [
        (ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA),
        (ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_QK_SOFTMAX_FP32_EAGER),
        (ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_POSTSCALED_FP32_EAGER),
        (ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_POSTSCALED_FP32_TRITON),
        (ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2),
    ],
)
@torch.no_grad()
def test_explicit_prefix_registry_selection_survives_cached_policy_reload(tmp_path, mot, prefix):
    configured = _configured_attention_model(mot, prefix, "joint")
    configured.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)
    batch = {key: value for key, value in joint_batch().items() if key not in {"noise", "time", "compute_lm_loss"}}
    prefix_length = batch["input_ids"].shape[-1]
    generator_length = batch["action_input"]["action"].shape[1]
    expected = [(prefix, prefix_length, prefix_length)] * 2
    expected += [(mot, generator_length, prefix_length + generator_length)] * 4
    results = []
    for model in (configured, restored):
        model.eval()
        model.set_knowledge_insulation(False)
        flow = model.generator.flow_model
        with (
            _observe_attention_calls() as calls,
            patch.object(flow, "_run_joint_prefix_suffix", side_effect=AssertionError("cached inference used joint loss")),
        ):
            output = model.get_action(
                **batch,
                initial_noise=torch.ones(1, 3, 2),
                num_inference_steps=2,
                action_dim=2,
            )
        _assert_calls(calls, expected)
        assert model.config.operator("prefix_attention") == prefix
        assert torch.isfinite(output["action_pred"]).all()
        results.append((output["action_pred"], calls))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1] == results[1][1]
