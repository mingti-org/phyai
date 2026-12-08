"""Exercise explicit vision backends through real attention and HF loaders."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch
from torch import nn
from transformers import PaliGemmaConfig, SiglipVisionConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.siglip.modeling_siglip import SiglipAttention

from enactive.modeling.components.vlm.attention_config import (
    vision_attention_execution_key,
    vision_selection_from_vlm_request,
)
from enactive.modeling.components.vlm.paligemma import PaliGemmaBackend
from enactive.modeling.components.vlm.vision_attention import (
    INPUT_DTYPE_ATTENTION_EXECUTION_KEY,
    PACKED_QKV_ATTENTION_EXECUTION_KEY,
    PackedQKVSiglipAttention,
    admitted_packed_attention_types,
    eager_input_dtype_attention_forward,
)
from enactive.modeling.components.vlm.vision_projection import configure_siglip_qkv_projection
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GELU_TANH_TORCH,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_EAGER,
    VISION_ATTENTION_PROVIDER_SDPA,
)


def attention(backend=PACKED_QKV_ATTENTION_EXECUTION_KEY, dtype=torch.float32, heads=4):
    config = SiglipVisionConfig(hidden_size=72, num_attention_heads=heads)
    config._attn_implementation = backend
    config._enactive_vision_attention_scaling = VISION_SCALING_SCALAR_MULTIPLY_EAGER
    model = SiglipAttention(config).to(dtype).eval()
    configure_siglip_qkv_projection(model, implementation="packed")
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_qkv_actual_fused_forward_weights_and_identity(dtype, monkeypatch):
    module = attention(dtype=dtype)
    native = nn.MultiheadAttention(72, 4, batch_first=True).to(dtype).eval()
    with torch.no_grad():
        native.in_proj_weight.copy_(torch.cat([getattr(module, n + "_proj").weight for n in "qkv"]))
        native.in_proj_bias.copy_(torch.cat([getattr(module, n + "_proj").bias for n in "qkv"]))
        native.out_proj.load_state_dict(module.out_proj.state_dict())
    parameters, keys = dict(module.named_parameters()), tuple(module.state_dict())
    calls = []
    original = torch._native_multi_head_attention

    def record(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "_native_multi_head_attention", record)
    x = torch.randn(2, 9, 72).to(dtype)
    rng = torch.get_rng_state().clone()
    with torch.no_grad():
        expected = native(x, x, x, average_attn_weights=False)
        actual = module(x, output_attentions=True)
    assert len(calls) == 2 and all(c[10] is True and c[11] is False for c in calls)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    assert torch.equal(torch.get_rng_state(), rng)
    assert dict(module.named_parameters()).keys() == parameters.keys()
    assert all(module.get_parameter(name) is value for name, value in parameters.items())
    assert tuple(module.state_dict()) == keys
    assert module._enactive_attention_execution == {
        "requested": VISION_ATTENTION_PACKED_QKV,
        "executed": VISION_ATTENTION_PACKED_QKV,
        "fallback_reason": None,
    }


@pytest.mark.parametrize(
    "backend",
    [
        vision_attention_execution_key(VISION_ATTENTION_PROVIDER_EAGER),
        vision_attention_execution_key(VISION_ATTENTION_PROVIDER_SDPA),
        INPUT_DTYPE_ATTENTION_EXECUTION_KEY,
    ],
)
@pytest.mark.parametrize("projection", ["separate", "packed"])
def test_existing_backend_is_executed_without_hidden_fusion(backend, projection, monkeypatch):
    module = attention(backend=backend)
    configure_siglip_qkv_projection(module, implementation=projection)
    monkeypatch.setattr(torch, "_native_multi_head_attention", lambda *a, **k: pytest.fail("unexpected MHA"))
    calls = []
    if backend != "eager":
        original = ALL_ATTENTION_FUNCTIONS[backend]

        def record(*args, **kwargs):
            calls.append(backend)
            return original(*args, **kwargs)

        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, backend, record)
    with torch.no_grad():
        assert module(torch.randn(2, 5, 72))[0].shape == (2, 5, 72)
    assert calls == ([] if backend == "eager" else [backend])
    assert module.config._attn_implementation == backend
    assert not isinstance(module, PackedQKVSiglipAttention)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["training", "grad_enabled", "mask", "disabled", "autocast", "odd_heads"])
def test_fallback_matches_explicit_eager_input_dtype_forward_vjp_and_update(dtype, mode, monkeypatch):
    candidate = attention(dtype=dtype, heads=3 if mode == "odd_heads" else 4)
    base = deepcopy(candidate)
    base.config._attn_implementation = INPUT_DTYPE_ATTENTION_EXECUTION_KEY
    configure_siglip_qkv_projection(base, implementation="packed")
    if mode == "training":
        base.train()
        candidate.train()
    if mode == "disabled":
        monkeypatch.setattr(torch.backends.mha, "get_fastpath_enabled", lambda: False)
    monkeypatch.setattr(torch, "_native_multi_head_attention", lambda *a, **k: pytest.fail("ineligible MHA"))
    x = torch.randn(2, 7, 72, dtype=dtype)
    mask = torch.zeros(2, 1, 7, 7, dtype=dtype) if mode == "mask" else None
    train = mode in {"training", "grad_enabled"}
    values = []
    with (
        torch.enable_grad() if train else torch.no_grad(),
        torch.autocast("cpu", dtype=torch.bfloat16) if mode == "autocast" else nullcontext(),
    ):
        for model in (base, candidate):
            inp = x.clone().requires_grad_()
            out = model(inp, attention_mask=mask)[0]
            values.append(out.detach())
            if train:
                out.square().sum().backward()
                values.append(inp.grad)
    half = len(values) // 2
    for a, b in zip(values[:half], values[half:], strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    if train:
        for a, b in zip(base.parameters(), candidate.parameters(), strict=True):
            assert a.grad is not None and torch.equal(a.grad, b.grad)
        for model in (base, candidate):
            torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1, foreach=False).step()
        for a, b in zip(base.parameters(), candidate.parameters(), strict=True):
            assert torch.equal(a, b)
    expected_reason = {"mask": "attention_mask", "disabled": "mha_fastpath_disabled", "odd_heads": "odd_num_heads"}.get(
        mode, mode
    )
    assert candidate._enactive_attention_execution == {
        "requested": VISION_ATTENTION_PACKED_QKV,
        "executed": VISION_ATTENTION_INPUT_DTYPE_EAGER,
        "fallback_reason": expected_reason,
    }
    assert candidate.config._attn_implementation == PACKED_QKV_ATTENTION_EXECUTION_KEY


def tiny_config():
    return PaliGemmaConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 8,
            "patch_size": 4,
        },
        projection_dim=16,
        hidden_size=16,
    )


@pytest.mark.parametrize(
    "backend",
    [
        "eager",
        "sdpa",
        VISION_ATTENTION_INPUT_DTYPE_EAGER.key,
        VISION_ATTENTION_PACKED_QKV.key,
    ],
)
def test_real_hf_loader_and_save_reload_keep_requested_backend(tmp_path, backend):
    owner = PaliGemmaBackend()
    selected = {"text_config": "eager", "vision_config": backend}
    model, _ = owner.load_model_from_config(
        {
            "vl_config": tiny_config().to_dict(),
            "dtype": "float32",
            "attn_implementation": selected,
        }
    )
    owner.configure_pi_model_numerics(
        model,
        generator_model=None,
        operators=operators_to_dicts(
            {
                "gelu": GELU_TANH_TORCH,
                "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
            }
        ),
        vision_qkv_layout="packed",
    )
    vision = model.model.vision_tower.vision_model
    requested = vision_selection_from_vlm_request(backend)
    runtime_key = vision_attention_execution_key(requested)
    assert vision.config._attn_implementation == runtime_key
    assert model.config.text_config._attn_implementation == "eager"
    module = vision.encoder.layers[0].self_attn
    assert isinstance(module, PackedQKVSiglipAttention) == (requested == VISION_ATTENTION_PACKED_QKV)
    model.save_pretrained(tmp_path)
    restored = owner.load_model(str(tmp_path), torch_dtype=torch.float32, attn_implementation=selected)
    owner.configure_pi_model_numerics(
        restored,
        generator_model=None,
        operators=operators_to_dicts(
            {
                "gelu": GELU_TANH_TORCH,
                "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
            }
        ),
        vision_qkv_layout="packed",
    )
    assert restored.config.vision_config._attn_implementation == runtime_key
    assert model.state_dict().keys() == restored.state_dict().keys()
    pixels = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        model.eval()
        restored.eval()
        a = model.model.vision_tower(pixels).last_hidden_state
        b = restored.model.vision_tower(pixels).last_hidden_state
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_packed_qkv_rejects_conflicting_projection_scaling_and_postprojection_call():
    module = attention()
    with pytest.raises(ValueError, match="requires vision_qkv_layout"):
        configure_siglip_qkv_projection(module, implementation="separate")
    module.config._enactive_vision_attention_scaling = VISION_SCALING_TENSOR_DIVIDE_EAGER
    with pytest.raises(ValueError, match="vision_attention_scaling"):
        module(torch.randn(2, 5, 72))
    with pytest.raises(RuntimeError, match="before QKV projection"):
        ALL_ATTENTION_FUNCTIONS[PACKED_QKV_ATTENTION_EXECUTION_KEY]()


def test_eager_input_dtype_registry_uses_explicit_activation_dtype_operator():
    assert ALL_ATTENTION_FUNCTIONS[INPUT_DTYPE_ATTENTION_EXECUTION_KEY] is eager_input_dtype_attention_forward


def test_packed_owner_admission_is_exact_and_third_party_qkv_dispatch_survives(monkeypatch):
    from transformers.models.siglip.modeling_siglip import eager_attention_forward

    class UnadmittedAttention(PackedQKVSiglipAttention):
        pass

    assert PackedQKVSiglipAttention in admitted_packed_attention_types()
    assert UnadmittedAttention not in admitted_packed_attention_types()
    calls = []

    def kernel(*args, **kwargs):
        calls.append(True)
        return eager_attention_forward(*args, **kwargs)

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "test_vision_kernel", kernel)
    module = attention(backend="test_vision_kernel")
    with torch.no_grad():
        module(torch.randn(2, 5, 72))
    assert calls == [True]
    assert module.config._attn_implementation == "test_vision_kernel"
