"""Opt-in joint attention exercises the real loss graph without changing precision defaults."""

from __future__ import annotations

from unittest.mock import patch
from collections.abc import Mapping
import os

import pytest
import torch

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            os.environ.get("ENACTIVE_RUN_GPU_ATTENTION_TEST") != "1" or not torch.cuda.is_available(),
            reason="Explicit opt-in and CUDA device required",
        ),
    ),
]


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return type(value)({key: _to_device(item, device) for key, item in value.items()})
    return value


def _set_mot_attention(flow, selection):
    flow.config.operators = {
        **flow.config.operators,
        "mot_attention": selection.to_dict(),
    }


def test_training_attention_config_roundtrip_and_default():
    assert normalize_training_attention_execution(None) == "split"
    for execution in ("split", "joint"):
        config = FlowmatchingGeneratorConfig(training_attention_execution=execution)
        assert FlowmatchingGeneratorConfig(**config.to_dict()).training_attention_execution == execution
    with pytest.raises(ValueError, match="training_attention_execution"):
        FlowmatchingGeneratorConfig(training_attention_execution="automatic")


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("pi_numerics", [False, True])
@pytest.mark.parametrize("mixed", [False, True], ids=["fp32", "selective-bf16"])
def test_split_prefix_without_hidden_skips_terminal_attention_and_preserves_kv(checkpointing, pi_numerics, mixed):
    model = tiny_joint_model(mixed=mixed, layers=2)
    flow = model.generator.flow_model
    flow.gradient_checkpointing = checkpointing
    flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
    hidden = torch.randn(2, 5, 16, dtype=torch.bfloat16 if mixed else torch.float32)
    context = {
        "position_ids": torch.arange(5).expand(2, -1),
        "und_pad_mask": torch.ones(2, 5, dtype=torch.bool),
    }
    reference, candidate = [], []
    decoder = flow._decoder()
    understander = flow._ensure_bound()
    layers = decoder.layers(understander)
    understander._enactive_pi05_jax_numerics = pi_numerics
    for layer in layers:
        layer.self_attn._enactive_pi05_jax_numerics = pi_numerics
    parameters = tuple(parameter for layer in layers for parameter in layer.parameters())
    for return_hidden, results in ((True, reference), (False, candidate)):
        inputs = hidden.clone().requires_grad_()
        terminal_query = layers[-1].self_attn.q_proj
        with (
            patch.object(flow, "_prefix_attention", wraps=flow._prefix_attention) as attention,
            patch.object(terminal_query, "forward", wraps=terminal_query.forward) as query,
        ):
            cache, prefix_hidden, _ = flow._encode_prefix(
                {**context, "inputs_embeds": inputs}, return_hidden=return_hidden
            )
            assert attention.call_count == (2 if return_hidden else 1)
            assert query.call_count == int(return_hidden)
            assert (prefix_hidden is not None) == return_hidden
            tensors = [value for pair in cache for value in pair]
            gradients = torch.autograd.grad(
                sum(value.square().sum() for value in tensors), (inputs, *parameters), allow_unused=True
            )
            if not return_hidden:
                assert query.call_count == 0
        results.extend((*tensors, *gradients))
    for actual, expected in zip(candidate, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "execution,understander,generator,skip_layers,expected",
    [
        ("split", True, False, (), (2, 1)),
        ("split", False, True, (), (1, 2)),
        ("split", True, True, (0,), (1, 2)),
        ("joint", True, False, (), (2,)),
        ("joint", False, True, (), (2,)),
        ("joint", False, False, (), (1,)),
    ],
)
def test_runtime_checkpointing_controls_decoder_replay(execution, understander, generator, skip_layers, expected):
    model = tiny_joint_model(mixed=False, layers=1)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}, understander=understander, generator=generator
    )
    flow = model.generator.flow_model
    flow.config.training_attention_execution = execution
    model.configure_prefix_checkpointing(skip_layers)
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    decoder = flow._decoder()
    layers = (
        (decoder.layers(flow._ensure_bound())[0],)
        if execution == "joint"
        else (decoder.layers(flow._ensure_bound())[0], decoder.layers(flow.generator_model)[0])
    )
    counters = [0] * len(layers)

    def count(position):
        def hook(*args):
            counters[position] += 1

        return hook

    handles = [layer.register_forward_pre_hook(count(position)) for position, layer in enumerate(layers)]
    try:
        model(**joint_batch())["loss"].backward()
    finally:
        for handle in handles:
            handle.remove()
    assert tuple(counters) == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
def test_joint_gqa_matches_native_layout_forward_and_vjp(dtype, device):
    model = tiny_joint_model(mixed=False, layers=1)
    flow = model.generator.flow_model
    _set_mot_attention(flow, ATTENTION_QK_SOFTMAX_FP32_EAGER)
    decoder = flow._decoder()
    layers = (decoder.layers(flow._ensure_bound())[0], decoder.layers(flow.generator_model)[0])
    torch.manual_seed(71)
    shapes = [(2, heads, length, 8) for length in (5, 3) for heads in (2, 1, 1)]
    values = [torch.randn(shape, dtype=dtype, device=device) for shape in shapes]
    mask = torch.ones(2, 8, 8, dtype=torch.bool, device=device)
    mask[:, :5, 5:] = False
    mask[1, :, 2] = False
    mask[1, 2, :] = False
    cotangent = torch.randn(2, 8, 2, 8, dtype=dtype, device=device)
    cotangent[1, 2] = 0
    results = []
    for reference in (False, True):
        inputs = [value.clone().requires_grad_() for value in values]
        prefix, suffix = inputs[:3], inputs[3:]
        if reference:
            # Native-style BTHD grouped formulation, independent of the BHSD dispatcher.
            q, k, v = [
                torch.cat((left.transpose(1, 2), right.transpose(1, 2)), dim=1)
                for left, right in zip(prefix, suffix, strict=True)
            ]
            q = (q * (8**-0.5)).reshape(2, 8, 1, 2, 8)
            logits = torch.einsum("btkgh,bskh->bkgts", q.float(), k.float())
            logits = logits.masked_fill(~mask[:, None, None], -2.3819763e38)
            probabilities = logits.softmax(dim=-1).to(dtype)
            output = torch.einsum("bkgts,bskh->btkgh", probabilities, v).reshape(2, 8, 2, 8)
        else:
            output = flow._joint_attention(*layers, prefix, suffix, mask)
        gradients = torch.autograd.grad(output, inputs, grad_outputs=cotangent)
        results.append((output.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for actual, expected in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Blocked suffix values cannot influence valid prefix outputs.
    changed = [value.clone() for value in values[3:]]
    changed[2].add_(100)
    changed_output = flow._joint_attention(*layers, values[:3], changed, mask)
    valid = mask[:, :5].any(-1)
    torch.testing.assert_close(changed_output[:, :5][valid], results[0][0][:, :5][valid], rtol=0, atol=0)


@pytest.mark.parametrize("mixed", [False, True], ids=["fp32", "selective-bf16"])
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_real_loss_joint_forward_backward_and_layer_boundaries(mixed, checkpointing, device):
    model = tiny_joint_model(mixed=mixed).to(device)
    flow = model.generator.flow_model
    flow.config.training_attention_execution = "joint"
    flow.gradient_checkpointing = checkpointing
    flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    for projections in (flow.adarms_input_proj, flow.adarms_post_proj):
        for projection in projections:
            torch.nn.init.normal_(projection.weight, std=0.02)
    parameter_dtypes = {name: p.dtype for name, p in model.named_parameters()}
    entered = []
    decoder = flow._decoder()
    handles = []
    for role, layers in (
        ("prefix", decoder.layers(flow._ensure_bound())),
        ("suffix", decoder.layers(flow.generator_model)),
    ):
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(lambda module, args, key=(role, index): entered.append(key)))
    with (
        patch.object(flow, "_encode_prefix", side_effect=AssertionError("joint loss used split prefix")),
        patch.object(flow, "_read_suffix", side_effect=AssertionError("joint loss used split suffix")),
    ):
        output = model(**_to_device(joint_batch(), device))
        output["loss"].backward()
    for handle in handles:
        handle.remove()
    assert set(entered) == {(role, index) for role in ("prefix", "suffix") for index in range(2)}
    assert torch.isfinite(output["loss"])
    assert parameter_dtypes == {name: p.dtype for name, p in model.named_parameters()}
    for layers in (decoder.layers(flow._ensure_bound()), decoder.layers(flow.generator_model)):
        for layer in layers:
            for name in ("k_proj", "v_proj"):
                parameter = getattr(layer.self_attn, name).weight
                assert parameter.grad is not None and parameter.grad.isfinite().all()
                assert parameter.grad.count_nonzero()


def test_default_split_matches_explicit_split_and_keeps_unused_parameters():
    results = []
    for explicit in (False, True):
        model = tiny_joint_model(mixed=False, layers=1)
        model.configure_representation_training(enabled=False)
        flow = model.generator.flow_model
        if explicit:
            flow.config.training_attention_execution = "split"
        torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
        with patch.object(flow, "_run_joint_prefix_suffix", side_effect=AssertionError("default used joint")):
            output = model(**joint_batch())
            output["loss"].backward()
        results.append(
            (
                output["loss"].detach(),
                {name: None if p.grad is None else p.grad.clone() for name, p in model.named_parameters()},
            )
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, actual in results[0][1].items():
        expected = results[1][1][name]
        if actual is None:
            assert expected is None, name
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
    prefix = "understander.model.language_model.layers.0."
    assert results[0][1][prefix + "self_attn.q_proj.weight"] is None
    assert results[0][1][prefix + "self_attn.o_proj.weight"] is None


def test_joint_last_prefix_query_has_zero_gradient_without_auxiliary_loss():
    model = tiny_joint_model(mixed=False, layers=1)
    model.configure_representation_training(enabled=False)
    flow = model.generator.flow_model
    flow.config.training_attention_execution = "joint"
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    model(**joint_batch())["loss"].backward()
    layer = flow._decoder().layers(flow._ensure_bound())[0]
    assert layer.self_attn.q_proj.weight.grad is not None
    assert not layer.self_attn.q_proj.weight.grad.count_nonzero()
    assert layer.self_attn.o_proj.weight.grad is None


@pytest.mark.parametrize(
    "selection",
    [ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA],
    ids=["qk-softmax-fp32-eager", "scaled-dot-product-sdpa"],
)
@pytest.mark.parametrize("device", DEVICES)
def test_joint_checkpointing_reproduces_real_parameter_gradients(selection, device):
    results = []
    for checkpointing in (False, True):
        model = tiny_joint_model(mixed=False).to(device)
        flow = model.generator.flow_model
        flow.config.training_attention_execution = "joint"
        _set_mot_attention(flow, selection)
        flow.gradient_checkpointing = checkpointing
        flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
        torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
        output = model(**_to_device(joint_batch(), device))
        output["loss"].backward()
        results.append(
            (
                output["loss"].detach(),
                {name: None if p.grad is None else p.grad.clone() for name, p in model.named_parameters()},
            )
        )
    for loss, gradients in results[1:]:
        torch.testing.assert_close(results[0][0], loss, rtol=0, atol=0)
        for name, expected in results[0][1].items():
            actual = gradients[name]
            if expected is None:
                assert actual is None, name
            else:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


@torch.no_grad()
def test_joint_training_choice_keeps_cached_policy_inference_identical():
    model = tiny_joint_model(mixed=False, layers=1).eval()
    flow = model.generator.flow_model
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    batch = {key: value for key, value in joint_batch().items() if key not in {"noise", "time", "compute_lm_loss"}}
    results = []
    for execution in ("split", "joint"):
        flow.config.training_attention_execution = execution
        with (
            patch.object(
                flow, "_run_joint_prefix_suffix", side_effect=AssertionError("policy inference used joint loss path")
            ),
            patch.object(flow, "_encode_prefix", wraps=flow._encode_prefix) as prefix,
        ):
            result = model.get_action(**batch, initial_noise=torch.ones(1, 3, 2), num_inference_steps=2, action_dim=2)
        assert prefix.call_count == 1
        results.append(result["action_pred"])
    torch.testing.assert_close(*results, rtol=0, atol=0)


@pytest.mark.parametrize(
    "unsupported,match",
    [
        ("knowledge_insulation", "knowledge_insulation"),
        ("adarms", "split_per_norm"),
        ("flash", "qk_softmax_fp32/torch_eager or scaled_dot_product/torch_sdpa"),
        ("memory", "generator memory"),
        ("linear", "full attention"),
        ("sliding", "sliding-window"),
        ("softcap", "softcapping"),
        ("reentrant", "use_reentrant=False"),
    ],
)
def test_joint_rejects_unsupported_graphs(unsupported, match):
    model = tiny_joint_model(mixed=False, layers=1)
    flow = model.generator.flow_model
    flow.config.training_attention_execution = "joint"
    if unsupported == "knowledge_insulation":
        model.set_knowledge_insulation(True)
    elif unsupported == "adarms":
        flow.config.adarms_layout = "fused_per_layer"
    elif unsupported == "flash":
        _set_mot_attention(flow, ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2)
    elif unsupported == "memory":
        flow.generator_memory = torch.nn.Identity()
    elif unsupported == "linear":
        flow._decoder().is_linear_attention_layer = lambda layer: True
    elif unsupported == "sliding":
        flow._decoder().layers(flow._ensure_bound())[0].self_attn.sliding_window = 4
    elif unsupported == "softcap":
        flow._decoder().layers(flow._ensure_bound())[0].self_attn.config.attn_logit_softcapping = 50.0
    elif unsupported == "reentrant":
        flow.gradient_checkpointing = True
        flow.gradient_checkpointing_kwargs = {"use_reentrant": True}
    with pytest.raises(ValueError, match=match):
        flow._validate_joint_attention()
