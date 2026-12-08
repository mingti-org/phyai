"""Bounded numerical and work-reduction checks against the pre-optimization SDPA."""

from collections import Counter
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLDecoderAdapter
from enactive.modeling.models.common import attention
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.ops.attention import ATTENTION, AttentionResult
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA


def _old_repeat(x, groups):
    batch, heads, length, width = x.shape
    if groups == 1:
        return x
    return x[:, :, None, :, :].expand(batch, heads, groups, length, width).reshape(
        batch, heads * groups, length, width,
    )


def _old_sdpa(q, k, v, mask, *, num_key_value_groups=1, query_scale=None):
    """Main pre-optimization bool SDPA, independently retaining its slice operations."""
    if isinstance(mask, attention.SDPAMask):
        mask = mask.mask
    grouped_v = v
    k, v = _old_repeat(k, num_key_value_groups), _old_repeat(v, num_key_value_groups)
    bias = None if mask is None else mask[:, None, :, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, scale=query_scale)
    if mask is not None:
        fully_masked = ~mask.any(dim=-1)
        probabilities = torch.softmax(torch.zeros(v.shape[-2], dtype=torch.float32, device=v.device), dim=-1).to(q.dtype)
        grouped_output = torch.einsum("s,bhsd->bhd", probabilities, grouped_v)
        fallback = _old_repeat(grouped_output.unsqueeze(2), num_key_value_groups).squeeze(2)
        out = torch.where(fully_masked[:, None, :, None], fallback[:, :, None, :], out)
    return out.transpose(1, 2).contiguous()


def _graph_names(tensor):
    pending, seen, names = [tensor.grad_fn], set(), Counter()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names[type(node).__name__] += 1
        pending.extend(child for child, _ in node.next_functions)
    return names


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_repeat_preserves_values_layout_and_gradients_without_identity_slices(dtype, groups):
    rng = torch.Generator().manual_seed(31)
    source = torch.randn(2, 7, 2, 8, generator=rng, dtype=dtype).transpose(1, 2)
    old_input, new_input = (source.detach().requires_grad_() for _ in range(2))
    old, new = _old_repeat(old_input, groups), attention.repeat_kv_heads(new_input, groups)
    assert torch.equal(old, new)
    assert old.stride() == new.stride()
    assert _graph_names(new)["SliceBackward0"] == 0
    assert _graph_names(old)["SliceBackward0"] == (4 if groups > 1 else 0)
    if groups == 1:
        assert new is new_input
    weights = torch.randn(old.shape, generator=rng, dtype=dtype)
    assert torch.equal(torch.autograd.grad(old, old_input, weights)[0], torch.autograd.grad(new, new_input, weights)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["none", "causal_padding", "fully_masked", "broadcast_keys"])
def test_shared_mask_matches_old_attention_for_changing_layer_values(monkeypatch, dtype, mask_kind):
    rng = torch.Generator().manual_seed(37)
    mask = torch.ones(2, 3, 1 if mask_kind == "broadcast_keys" else 5, dtype=torch.bool)
    if mask_kind == "none":
        mask = None
    elif mask_kind == "causal_padding":
        mask = torch.arange(5)[None, None, :] <= torch.arange(3)[None, :, None]
        mask = mask.expand(2, -1, -1).clone()
        mask[1, :, 1] = False
    elif mask_kind == "fully_masked":
        mask[0, 1] = False
        mask[1] = False
    prepared = None if mask is None else attention.SDPAMask(mask)
    calls = []
    original = attention.SDPAMask.prepare

    def count_bias(self, *args, **kwargs):
        previous = self._prepared
        result = original(self, *args, **kwargs)
        if result is not previous:
            calls.append(1)
        return result

    monkeypatch.setattr(attention.SDPAMask, "prepare", count_bias)
    for _ in range(3):
        source = [torch.randn(2, length, heads, 8, generator=rng, dtype=dtype).transpose(1, 2)
                  for length, heads in [(3, 4), (5, 2), (5, 2)]]
        old_inputs = [x.detach().requires_grad_() for x in source]
        new_inputs = [x.detach().requires_grad_() for x in source]
        before = torch.get_rng_state().clone()
        old = _old_sdpa(*old_inputs, mask, num_key_value_groups=2, query_scale=0.31)
        new = attention.sdpa_attention_with_bool_mask(*new_inputs, prepared, num_key_value_groups=2, query_scale=0.31)
        assert torch.equal(before, torch.get_rng_state())
        assert torch.equal(old, new)
        assert old.stride() == new.stride()
        assert _graph_names(new)["SliceBackward0"] == 0
        weights = torch.randn(old.shape, generator=rng, dtype=dtype)
        for expected, actual in zip(torch.autograd.grad(old, old_inputs, weights),
                                    torch.autograd.grad(new, new_inputs, weights), strict=True):
            assert torch.equal(expected, actual)
    assert len(calls) == (0 if mask is None else 1)
    if prepared is not None:
        assert all(not x.requires_grad and x.grad_fn is None for x in prepared._prepared)


def test_preparation_tracks_actual_dtype_and_key_length_without_growing_cache():
    mask = torch.zeros(1, 2, 1, dtype=torch.bool)
    prepared = attention.SDPAMask(mask)
    for dtype, key_length in [(torch.float32, 5), (torch.bfloat16, 5), (torch.float32, 7)]:
        current = prepared.prepare(dtype=dtype, device=mask.device, key_length=key_length)
        assert current[0].dtype == torch.bool
        assert current[2].dtype == dtype
        assert current[2].shape == (key_length,)
        assert torch.equal(current[0], mask.unsqueeze(1))
        assert current[0].data_ptr() == mask.data_ptr()
        assert prepared.prepare(dtype=dtype, device=mask.device, key_length=key_length) is current
        assert prepared._prepared is current


def _tiny_flow(dtype, layout, layers=3):
    torch.manual_seed(43)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=layers,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
        ),
        vision_config=dict(
            depth=1, hidden_size=32, out_hidden_size=32, intermediate_size=48,
            num_heads=4, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
            num_position_embeddings=16, deepstack_visual_indexes=[],
        ),
    )
    config._attn_implementation = "sdpa"
    vlm = Qwen3VLForConditionalGeneration(config)
    flow = LayerwiseFlowMatchingGenerator(FlowmatchingGeneratorConfig(
        action_dim=4, action_horizon=2, max_state_dim=4,
        generator_hidden_size=32, generator_intermediate_size=48,
        adarms_layout=layout, vlm_und_causal=True,
        operators={"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA},
        enable_relative_aux_abs_loss=False,
    ))
    flow.bind_vlm(vlm, decoder_adapter=Qwen3VLDecoderAdapter(vlm))
    vlm.to(dtype=dtype).train()
    flow.to(dtype=dtype).train()
    return vlm, flow


def _run_flow(vlm, flow, *, dtype, autocast, insulate, microbatches=2):
    rng = torch.Generator().manual_seed(47)
    inputs, outputs, losses = [], [], []
    for micro in range(microbatches):
        hidden = torch.randn(2, 5, 32, dtype=dtype, generator=rng, requires_grad=True)
        tokens = torch.randn(2, 3, 32, dtype=dtype, generator=rng, requires_grad=True)
        cond = torch.randn(2, 32, dtype=dtype, generator=rng, requires_grad=True)
        deepstack = torch.randn(2, 32, dtype=dtype, generator=rng, requires_grad=True)
        inputs.extend([hidden, tokens, cond, deepstack])
        pad = torch.tensor([[True, True, True, False, False], [False, True, True, True, True]])
        pad[0, 2] = micro == 0  # A new batch must use its own mask.
        visual = torch.zeros_like(pad)
        visual[:, 1] = True
        context = BatchFeature({
            "inputs_embeds": hidden, "und_pad_mask": pad,
            "position_ids": torch.arange(5).view(1, 1, 5).expand(3, 2, -1),
            "deepstack_visual_embeds": [deepstack], "deepstack_visual_pos_masks": visual,
        })
        gen_mask = torch.tensor([[True, True, False], [False, True, True]])
        with torch.autocast("cpu", dtype=torch.bfloat16) if autocast else nullcontext():
            cache, und, eligible = flow._encode_prefix(context, return_hidden=True, insulate_action_gradients=insulate)
            out = flow._read_suffix(
                context, cache, tokens, gen_mask, flow._build_gen_position_ids(context, 3), cond,
                fa2_unmasked_eligible=eligible,
            )
            losses.append((out.float() * torch.randn(out.shape, generator=rng)).sum()
                          + (und.float() * torch.randn(und.shape, generator=rng)).sum())
        outputs.extend([und.detach().clone(), out.detach().clone()])
        outputs.extend(x.detach().clone() for entry in cache for x in entry)
    sum(losses).backward()
    gradients = {f"{prefix}.{name}": None if p.grad is None else p.grad.detach().clone()
                 for prefix, module in [("vlm", vlm), ("flow", flow)] for name, p in module.named_parameters()}
    gradients.update({f"input.{i}": None if x.grad is None else x.grad.detach().clone() for i, x in enumerate(inputs)})
    return outputs, gradients, torch.get_rng_state().clone()


@pytest.mark.parametrize("dtype,autocast,layout,recompute,insulate", [
    (torch.float32, False, "fused_per_layer", False, False),
    (torch.bfloat16, False, "split_per_norm", False, True),
    (torch.float32, True, "split_per_norm", False, True),
    (torch.bfloat16, False, "fused_per_layer", True, True),
])
def test_pi_cache_and_generator_preserve_outputs_all_gradients_masks_and_rng(
    monkeypatch, dtype, autocast, layout, recompute, insulate,
):
    results, biases, preparations = [], [], []
    native_sdpa = F.scaled_dot_product_attention
    native_bias = attention.SDPAMask.prepare
    resolve = ATTENTION.resolve

    def old_sdpa_operator(*args, **kwargs):
        return AttentionResult(
            _old_sdpa(*args, **kwargs),
            ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        )

    for legacy in [True, False]:
        vlm, flow = _tiny_flow(dtype, layout)
        keys = (tuple(vlm.state_dict()), tuple(flow.state_dict()))
        if recompute:
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            flow.generator_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        current_biases, counts = [], []

        def capture_sdpa(*args, current_biases=current_biases, **kwargs):
            bias = kwargs.get("attn_mask")
            current_biases.append(None if bias is None else bias.detach().clone())
            return native_sdpa(*args, **kwargs)

        def count_preparation(self, *args, counts=counts, **kwargs):
            previous = self._prepared
            result = native_bias(self, *args, **kwargs)
            if result is not previous:
                counts.append(1)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(F, "scaled_dot_product_attention", capture_sdpa)
            patch.setattr(attention.SDPAMask, "prepare", count_preparation)
            if legacy:
                patch.setattr(
                    ATTENTION,
                    "resolve",
                    lambda selection: (
                        old_sdpa_operator
                        if selection == ATTENTION_SCALED_DOT_PRODUCT_SDPA
                        else resolve(selection)
                    ),
                )
            results.append(_run_flow(vlm, flow, dtype=dtype, autocast=autocast, insulate=insulate))
        biases.append(current_biases)
        preparations.append(len(counts))
        assert keys == (tuple(vlm.state_dict()), tuple(flow.state_dict()))
    assert preparations[1] == 4  # Two distinct masks for each of two outstanding forwards.
    assert len(biases[0]) == len(biases[1])
    for expected, actual in zip(biases[0], biases[1], strict=True):
        assert torch.equal(expected, actual)
    for expected, actual in zip(results[0][0], results[1][0], strict=True):
        assert torch.equal(expected, actual)
    assert results[0][1].keys() == results[1][1].keys()
    for name, expected in results[0][1].items():
        actual = results[1][1][name]
        if expected is None:
            assert actual is None, name
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
    assert torch.equal(results[0][2], results[1][2])


def test_28_layer_pi_forward_prepares_each_mask_once(monkeypatch):
    vlm, flow = _tiny_flow(torch.float32, "split_per_norm", layers=28)
    counts = []
    original = attention.SDPAMask.prepare

    def count(self, *args, **kwargs):
        previous = self._prepared
        result = original(self, *args, **kwargs)
        if result is not previous:
            counts.append(1)
        return result

    monkeypatch.setattr(attention.SDPAMask, "prepare", count)
    _run_flow(vlm, flow, dtype=torch.float32, autocast=False, insulate=True, microbatches=1)
    assert len(counts) == 2
