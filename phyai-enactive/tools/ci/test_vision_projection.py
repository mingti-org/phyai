"""Packed SigLIP arithmetic preserves parameter and attention-owner contracts."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import inspect

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from transformers import SiglipVisionConfig
from transformers.models.siglip.modeling_siglip import SiglipAttention

from enactive.modeling.components.vlm.vision_projection import (
    PackedSiglipAttention,
    _packed_qkv,
    configure_siglip_qkv_projection,
)


def _attention(dtype=torch.float32, device="cpu"):
    torch.manual_seed(109)
    config = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1, attention_dropout=0.0
    )
    config._attn_implementation = "eager"
    return SiglipAttention(config).to(device=device, dtype=dtype).train()


def _signature(module):
    return [
        (name, id(parameter), parameter.dtype, tuple(parameter.shape), parameter.requires_grad)
        for name, parameter in module.named_parameters()
    ]


def test_default_is_noop_and_selection_is_atomic():
    attention = _attention()
    attributes = dict(attention.__dict__)
    assert configure_siglip_qkv_projection(attention, implementation="separate") == 1
    assert type(attention) is SiglipAttention
    assert attention.__dict__.keys() == attributes.keys()
    for key in attributes:
        assert attention.__dict__[key] is attributes[key]

    class CustomAttention(SiglipAttention):
        pass

    custom = CustomAttention(attention.config)
    root = nn.ModuleList([attention, custom])
    with pytest.raises(ValueError, match="custom attention forward"):
        configure_siglip_qkv_projection(root, implementation="packed")
    assert type(attention) is SiglipAttention
    with pytest.raises(ValueError):
        configure_siglip_qkv_projection(attention, implementation="unknown")
    assert type(attention) is SiglipAttention


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp32_amp_bf16"])
def test_projection_matches_native_packed_full_vjp_and_adam(device, batch, precision):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    module = _attention(dtype, device)
    signature, keys = _signature(module), tuple(module.state_dict())
    children = [module.q_proj, module.k_proj, module.v_proj]
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0, foreach=False)
    assert configure_siglip_qkv_projection(module, implementation="packed") == 1
    assert configure_siglip_qkv_projection(module, implementation="packed") == 1
    assert type(module) is PackedSiglipAttention
    assert _signature(module) == signature and tuple(module.state_dict()) == keys
    assert children == [module.q_proj, module.k_proj, module.v_proj]
    values = torch.randn(batch, 9, 32, device=device, dtype=dtype)
    actual_input = values.detach().clone().requires_grad_()
    native_input = values.detach().clone().requires_grad_()
    native_weight = torch.cat([getattr(module, name + "_proj").weight for name in "qkv"]).detach().requires_grad_()
    native_bias = torch.cat([getattr(module, name + "_proj").bias for name in "qkv"]).detach().requires_grad_()
    native_optimizer = torch.optim.AdamW([native_weight, native_bias], lr=0.001, weight_decay=0, foreach=False)
    context = (
        torch.autocast(device_type=device, dtype=torch.bfloat16) if precision == "fp32_amp_bf16" else nullcontext()
    )
    with context:
        actual = _packed_qkv(module, actual_input)
        sequence = native_input.transpose(0, 1)
        native = tuple(
            value.transpose(0, 1)
            for value in F._in_projection_packed(sequence, sequence, sequence, native_weight, native_bias)
        )
    cotangents = tuple(torch.randn_like(value) for value in native)
    torch.autograd.backward(actual, cotangents)
    torch.autograd.backward(native, cotangents)
    actual_weight_grad = torch.cat([getattr(module, name + "_proj").weight.grad for name in "qkv"])
    actual_bias_grad = torch.cat([getattr(module, name + "_proj").bias.grad for name in "qkv"])
    for reference, candidate in [
        *zip(native, actual),
        (native_input.grad, actual_input.grad),
        (native_weight.grad, actual_weight_grad),
        (native_bias.grad, actual_bias_grad),
    ]:
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
        assert candidate.isfinite().all() and candidate.count_nonzero()
    optimizer.step()
    native_optimizer.step()
    torch.testing.assert_close(
        torch.cat([getattr(module, name + "_proj").weight for name in "qkv"]), native_weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.cat([getattr(module, name + "_proj").bias for name in "qkv"]), native_bias, rtol=0, atol=0
    )
    assert _signature(module) == signature and tuple(module.state_dict()) == keys
    for parameter, state in optimizer.state.items():
        assert parameter.dtype == state["exp_avg"].dtype == state["exp_avg_sq"].dtype == dtype


@pytest.mark.parametrize("output_attentions", [False, True])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_attention_api_mask_kernel_and_restored_default(output_attentions, implementation):
    original = _attention()
    original.config._attn_implementation = implementation
    module = deepcopy(original)
    x = torch.randn(1, 5, 32)
    mask = torch.zeros(1, 1, 5, 5)
    mask[..., -1] = -1e4
    expected = original(x, attention_mask=mask, output_attentions=output_attentions)
    signature = _signature(module)
    configure_siglip_qkv_projection(module, implementation="packed")
    actual = module(x, attention_mask=mask, output_attentions=output_attentions)
    assert module.config._attn_implementation == implementation
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-6, atol=1e-6)
    assert (actual[1] is None) == (expected[1] is None)
    if expected[1] is not None:
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-6, atol=1e-6)
    actual[0].square().sum().backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in module.parameters())
    module.zero_grad(set_to_none=True)
    configure_siglip_qkv_projection(module, implementation="separate")
    restored = module(x, attention_mask=mask, output_attentions=output_attentions)
    torch.testing.assert_close(restored[0], expected[0], rtol=0, atol=0)
    assert _signature(module) == signature and type(module) is SiglipAttention
    assert type(original) is SiglipAttention
    assert (
        "output_attentions" in inspect.signature(module.forward).parameters
        or "kwargs" in inspect.signature(module.forward).parameters
    )


@pytest.mark.parametrize("copy_mode", ["deepcopy", "state_dict"])
def test_copy_and_state_reconstruction_keep_packed_behavior(copy_mode):
    original = _attention()
    configure_siglip_qkv_projection(original, implementation="packed")
    if copy_mode == "deepcopy":
        restored = deepcopy(original)
    else:
        restored = _attention()
        configure_siglip_qkv_projection(restored, implementation="packed")
        restored.load_state_dict(original.state_dict(), strict=True)
    assert type(restored) is PackedSiglipAttention
    assert original.q_proj.weight is not restored.q_proj.weight
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(restored(x)[0], original(x)[0], rtol=0, atol=0)
    restored(x)[0].square().sum().backward()
    assert original.q_proj.weight.grad is None and restored.q_proj.weight.grad.count_nonzero()


def test_execution_rejects_independent_wrappers_and_mixed_projection_dtypes():
    module = _attention()
    configure_siglip_qkv_projection(module, implementation="packed")
    module.q_proj = nn.Sequential(module.q_proj)
    with pytest.raises(ValueError, match="separately wrapped QKV"):
        module(torch.randn(1, 5, 32))
    module = _attention()
    configure_siglip_qkv_projection(module, implementation="packed")
    module.q_proj.bfloat16()
    with pytest.raises(ValueError, match="common projection dtype"):
        module(torch.randn(1, 5, 32))
