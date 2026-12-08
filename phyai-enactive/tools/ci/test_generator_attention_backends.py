"""Generator kernels preserve one attention contract across available backends."""
from __future__ import annotations

from types import SimpleNamespace
import sys

import pytest
import torch

from enactive.modeling.models.generator import attention


def _reference(q, k, v, q_lens, k_lens, *, causal, window, scale, q_scale):
    samples = []
    for sample in range(q.shape[0]):
        rows = []
        offset = int(k_lens[sample] - q_lens[sample])
        for index in range(q.shape[1]):
            indices = [
                j for j in range(int(k_lens[sample]))
                if index < int(q_lens[sample])
                and (not causal or j <= index + offset)
                and (window[0] < 0 or j >= index + offset - window[0])
                and (window[1] < 0 or j <= index + offset + window[1])
            ]
            if not indices:
                rows.append(torch.zeros_like(v[sample, 0]))
            else:
                scores = torch.einsum("hd,khd->hk", q[sample, index] * q_scale, k[sample, indices]) * scale
                rows.append(torch.einsum("hk,khd->hd", scores.softmax(-1), v[sample, indices]))
        samples.append(torch.stack(rows))
    return torch.stack(samples)


@pytest.mark.parametrize("backend", ["torch", "FA2", "FA3"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [(-1, -1), (1, 0), (1, 1)])
def test_attention_preserves_padding_window_scale_and_output_dtype(backend, causal, window):
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(2, 3, 2, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 4, 2, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 4, 2, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    q_lens, k_lens = torch.tensor([3, 1]), torch.tensor([4, 2])
    module = attention.AttentionModule(
        num_heads=2, head_dim=4, backend=backend, dtype=torch.float64,
        softmax_scale=.3, q_scale=.7, causal=causal, window_size=window,
    )
    result = module(q, k, v, q_lens=q_lens, k_lens=k_lens)
    expected = _reference(q, k, v, q_lens, k_lens, causal=causal, window=window, scale=.3, q_scale=.7)
    torch.testing.assert_close(result, expected)
    assert result.dtype == q.dtype
    result.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert torch.count_nonzero(q.grad[1, 1:]) == 0
    assert torch.count_nonzero(k.grad[1, 2:]) == 0
    assert torch.count_nonzero(v.grad[1, 2:]) == 0


def test_explicit_backend_takes_precedence_over_environment(monkeypatch):
    monkeypatch.setenv("ATTENTION_BACKEND", "FA2")
    module = attention.AttentionModule(num_heads=1, head_dim=2, backend="torch")
    assert module.backend == "torch"
    assert attention.AttentionModule(num_heads=1, head_dim=2).backend == "FA2"


def test_causal_attention_aligns_short_queries_with_the_end_of_keys():
    q = torch.zeros(1, 2, 1, 2)
    k = torch.zeros(1, 4, 1, 2)
    v = torch.arange(4, dtype=torch.float32)[None, :, None, None].expand_as(k)
    result = attention.sdpa_attention(q, k, v, causal=True, dtype=torch.float32)
    torch.testing.assert_close(result[0, :, 0, 0], torch.tensor([1., 1.5]))


def test_flash_variable_query_lengths_are_padded_back_with_zero_gradients(monkeypatch):
    # A CPU kernel stand-in checks packing/reconstruction independently of CUDA availability.
    def kernel(**kwargs):
        queries = kwargs["q"]
        assert kwargs["cu_seqlens_q"].tolist() == [0, 3, 4]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 4, 6]
        return queries * 2

    monkeypatch.setattr(attention, "_flash_version", lambda *_: 2)
    monkeypatch.setattr(attention, "flash_attn", SimpleNamespace(flash_attn_varlen_func=kernel))
    q = torch.randn(2, 3, 1, 2, requires_grad=True)
    k = torch.randn(2, 4, 1, 2)
    actual = attention.flash_attention(
        q, k, k, q_lens=torch.tensor([3, 1]), k_lens=torch.tensor([4, 2]), dtype=torch.float32,
    )
    torch.testing.assert_close(actual[0], 2 * q[0])
    torch.testing.assert_close(actual[1, :1], 2 * q[1, :1])
    assert torch.count_nonzero(actual[1, 1:]) == 0
    actual.sum().backward()
    assert torch.count_nonzero(q.grad[1, 1:]) == 0


def test_sdpa_supports_grouped_query_heads():
    q = torch.randn(1, 2, 4, 3)
    k, v = torch.randn(2, 1, 3, 2, 3)
    actual = attention.sdpa_attention(q, k, v, dtype=torch.float32)
    expected = attention.sdpa_attention(
        q, k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2), dtype=torch.float32,
    )
    torch.testing.assert_close(actual, expected)


def test_image_encoder_attention_keeps_its_input_precision():
    from enactive.modeling.models.generator.image_encoder import SelfAttention
    torch.manual_seed(4)
    module = SelfAttention(dim=8, num_heads=2).eval()
    value = torch.randn(2, 3, 8)
    q, k, v = module.to_qkv(value).chunk(3, dim=-1)
    heads = [tensor.unflatten(-1, (2, 4)).transpose(1, 2) for tensor in (q, k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)
    torch.testing.assert_close(module(value), module.proj(expected))


@pytest.mark.parametrize("kind", ["t2v_cross_attn", "i2v_cross_attn"])
def test_video_cross_attention_uses_one_attention_contract(kind):
    from enactive.modeling.models.generator.wan_layers import WAN_CROSSATTENTION_CLASSES

    torch.manual_seed(5)
    module = WAN_CROSSATTENTION_CLASSES[kind](dim=8, num_heads=2).eval()
    value, context = torch.randn(1, 2, 8), torch.randn(1, 3, 8)
    q, k, v = module.norm_q(module.q(value)), module.norm_k(module.k(context)), module.v(context)

    def expected_attention(query, key, values):
        heads = [tensor.unflatten(-1, (2, 4)).transpose(1, 2).bfloat16() for tensor in (query, key, values)]
        return torch.nn.functional.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2).float()

    expected = expected_attention(q, k, v)
    if kind == "i2v_cross_attn":
        image_context = torch.randn(1, 257, 8)
        k_img, v_img = module.norm_k_img(module.k_img(image_context)), module.v_img(image_context)
        expected = expected + expected_attention(q, k_img, v_img)
        context = torch.cat([image_context, context], dim=1)
    cache = {"is_init": False}
    # CausalWanAttentionBlock supplies exactly these two positional inputs.
    actual = module(value, context)
    torch.testing.assert_close(actual, module.o(expected))
    torch.testing.assert_close(module(value, context, crossattn_cache=cache), actual)
    # Runtime text K/V reuse must preserve the same attention result.
    changed_context = context.clone()
    changed_context[:, -3:] += 10
    torch.testing.assert_close(module(value, changed_context, crossattn_cache=cache), actual)
    assert cache["is_init"] and cache["k"].shape == (1, 3, 2, 4)


@pytest.mark.parametrize("backend", ["torch", "FA2", "FA3", "TE"])
def test_eval_disables_attention_dropout_for_every_backend(monkeypatch, backend):
    class UnusedCudaKernel(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["deterministic"] is True
        def forward(self, **kwargs):
            pytest.fail("CPU inputs require SDPA")

    monkeypatch.setitem(
        sys.modules, "enactive.modeling.models.generator.cudnn_attention",
        SimpleNamespace(DotProductAttention=UnusedCudaKernel),
    )
    module = attention.AttentionModule(
        1, 4, backend=backend, dtype=torch.float32, dropout_p=.5, deterministic=True,
    ).eval()
    q = k = torch.zeros(1, 4, 1, 4)
    v = torch.ones_like(k)
    torch.testing.assert_close(module(q, k, v), v)
    torch.testing.assert_close(module(q, k, v), v)
