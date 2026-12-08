"""CI contracts for shared MoT attention."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from enactive.modeling.models.common.attention import (
    bool_mask_to_sdpa_bias,
    build_generator_visible_und_mask,
    repeat_kv_heads,
    sdpa_attention_with_bool_mask,
)
from enactive.modeling.models.common.mot_attention import (
    build_mot_prefix_flash_plan,
    mot_attention_bhsd,
    mot_cross_path_attention,
    mot_prefix_flash_attention_bhsd,
)
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


@pytest.mark.parametrize("backend_name", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("insulate_action_gradients", [False, True])
def test_video_prefix_preserves_native_visual_hidden_states_and_kv(backend_name, insulate_action_gradients):
    from types import SimpleNamespace
    from transformers import DynamicCache
    from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm
    from enactive.modeling.models.layerwise.video_action_flow.mot import build_mot_from_config

    torch.manual_seed(701)
    backend, source, ids, visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    if backend_name == "qwen3_vl":
        source.config.vision_config.spatial_merge_size = 1
        source.config.vision_config.deepstack_visual_indexes = [0]
        source = backend.model_class()(source.config)
        ids = torch.tensor([[118, 120, 120, 120, 120, 119, 3, 4]])
    if backend_name in {"paligemma2", "gemma3"}:
        source.config.text_config.sliding_window = 2
        for layer in backend.create_layer_aligned_decoder_adapter(source).und_model.layers:
            if getattr(layer.self_attn, "sliding_window", None) is not None:
                layer.self_attn.sliding_window = 2
    source.eval()
    config = backend.build_vlm_config_dict(
        vlm_config=source.config.to_dict(), vlm_path="", torch_dtype=torch.float32,
        device="cpu", attn_implementation="eager",
    )
    understander, generator = build_mot_from_config(
        dict(hidden_size=24, intermediate_size=48, num_hidden_layers=2,
             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
             rope_scaling={"mrope_section": [2, 1, 1]}, patch_latent_dim=16,
             latent_channel=4, latent_patch_size=2),
        vlm_config=config, understander_backend=backend_name,
    )
    understander.vlm_model.load_state_dict(source.state_dict(), strict=True)
    understander.eval()
    valid = torch.ones_like(ids)
    token_types = torch.zeros_like(ids)
    token_types[:, -2:] = 1
    if backend_name == "gemma3":
        token_types = (ids == source.config.image_token_id).long()
    reference_hidden = []
    source_adapter = backend.create_layer_aligned_decoder_adapter(source)
    norm_hook = source_adapter.und_model.norm.register_forward_hook(
        lambda module, inputs, output: reference_hidden.append(output),
    )
    reference = source(
        input_ids=ids, attention_mask=valid, token_type_ids=token_types, labels=ids,
        output_hidden_states=True, use_cache=True, **visual,
        **({} if source_adapter.supports_hybrid_attention else {"past_key_values": DynamicCache()}),
    )
    norm_hook.remove()
    hidden, context = understander.prepare_und_inputs(
        ids[0], attention_mask=valid, token_type_ids=token_types, **visual,
    )
    cos, sin = generator.rotary_emb(
        torch.arange(ids.shape[1]).unsqueeze(0), device=hidden.device, dtype=hidden.dtype,
    )
    cache = []
    for index, (layer, gen_layer) in enumerate(zip(understander.layers, generator.layers, strict=True)):
        hidden, kv = understander.forward_und_layer(
            layer, hidden, condition_attn=gen_layer.self_attn,
            rotary_emb=(cos[0], sin[0]), context=context, layer_idx=index,
            insulate_action_gradients=insulate_action_gradients,
        )
        cache.append(kv)
    actual = understander.norm(hidden).unsqueeze(0)
    torch.testing.assert_close(actual, reference_hidden[0], rtol=0, atol=0)
    if reference.past_key_values is not None:
        for actual_kv, reference_kv in zip(cache, reference.past_key_values, strict=True):
            for actual_tensor, reference_tensor in zip(actual_kv, reference_kv, strict=True):
                torch.testing.assert_close(actual_tensor.transpose(0, 1).unsqueeze(0), reference_tensor,
                                           rtol=0, atol=0)
    if insulate_action_gradients:
        owned_condition_tensors = [tensor for kv in cache for tensor in kv if tensor.requires_grad]
        if source_adapter.supports_hybrid_attention:
            assert owned_condition_tensors
            sum(tensor.square().mean() for tensor in owned_condition_tensors).backward()
            projection = generator.layers[0].self_attn.condition_k_proj
            assert projection.weight.grad.abs().sum() > 0
        else:
            assert not owned_condition_tensors
        assert all(parameter.grad is None for parameter in understander.parameters())
        actual.square().mean().backward()
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in understander.parameters())


def _qk_softmax_fp32_reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    num_key_value_groups: int = 1,
) -> torch.Tensor:
    batch, query_heads, query_length, head_dim = query.shape
    key_value_heads = key.shape[1]
    groups = int(num_key_value_groups)
    assert query_heads == key_value_heads * groups

    scaled_query = query * (head_dim**-0.5)
    grouped_query = scaled_query.reshape(
        batch,
        key_value_heads,
        groups,
        query_length,
        head_dim,
    ).permute(0, 3, 1, 2, 4)
    sequenced_key = key.permute(0, 2, 1, 3)
    scores = torch.einsum(
        "btkgh,bskh->bkgts",
        grouped_query.float(),
        sequenced_key.float(),
    )
    if mask is not None:
        scores = scores.masked_fill(~mask[:, None, None, :, :], -2.3819763e38)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    sequenced_value = value.permute(0, 2, 1, 3)
    return torch.einsum(
        "bkgts,bskh->btkgh",
        probabilities,
        sequenced_value,
    ).reshape(batch, query_length, query_heads, head_dim)


def _repeat_matmul_reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    num_key_value_groups: int = 1,
) -> torch.Tensor:
    key = repeat_kv_heads(key, num_key_value_groups)
    value = repeat_kv_heads(value, num_key_value_groups)
    scores = torch.matmul(query, key.transpose(2, 3)) * (query.shape[-1] ** -0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask[:, None, :, :], -2.3819763e38)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probabilities, value).transpose(1, 2).contiguous()


def test_generator_visibility_threshold_can_vary_per_sample() -> None:
    und_ar_mask = torch.tensor(
        [
            [0, 1, 2],
            [0, 1, 2],
            [0, 1, 2],
        ]
    )

    visible = build_generator_visible_und_mask(
        und_ar_mask,
        gen_block_threshold=torch.tensor([1, 2, 3]),
    )

    assert torch.equal(
        visible,
        torch.tensor(
            [
                [True, False, False],
                [True, True, False],
                [True, True, True],
            ]
        ),
    )


def test_pi_layout_matches_qk_softmax_fp32_mot_concatenation_exactly() -> None:
    generator = torch.Generator().manual_seed(7)
    q_und = torch.randn(2, 3, 4, 5, generator=generator)
    q_gen = torch.randn(2, 3, 2, 5, generator=generator)
    k_und = torch.randn(2, 3, 4, 5, generator=generator)
    v_und = torch.randn(2, 3, 4, 5, generator=generator)
    k_gen = torch.randn(2, 3, 2, 5, generator=generator)
    v_gen = torch.randn(2, 3, 2, 5, generator=generator)
    mask = torch.ones(2, 6, 6, dtype=torch.bool)
    mask[:, 4:, 3] = False

    expected = _qk_softmax_fp32_reference_attention(
        torch.cat([q_und, q_gen], dim=2),
        torch.cat([k_und, k_gen], dim=2),
        torch.cat([v_und, v_gen], dim=2),
        mask,
    )
    actual, plan = mot_cross_path_attention(
        q_gen,
        k_und,
        v_und,
        k_gen,
        v_gen,
        understander_query=q_und,
        attention_mask=mask,
        sequence_dim=2,
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER,
    )

    assert torch.equal(actual, expected)
    assert plan.kind == f"bhsd_{ATTENTION_QK_SOFTMAX_FP32_EAGER.key}_masked"
    assert plan.visible_und_len == 4


def test_pi_cached_condition_layout_matches_qk_softmax_fp32_mot_concatenation_exactly() -> None:
    generator = torch.Generator().manual_seed(11)
    query = torch.randn(1, 2, 3, 4, generator=generator)
    und_key = torch.randn(1, 2, 5, 4, generator=generator)
    und_value = torch.randn(1, 2, 5, 4, generator=generator)
    gen_key = torch.randn(1, 2, 3, 4, generator=generator)
    gen_value = torch.randn(1, 2, 3, 4, generator=generator)
    mask = torch.ones(1, 3, 8, dtype=torch.bool)
    mask[:, :, 4] = False

    expected = _qk_softmax_fp32_reference_attention(
        query,
        torch.cat([und_key, gen_key], dim=2),
        torch.cat([und_value, gen_value], dim=2),
        mask,
    )
    actual, plan = mot_cross_path_attention(
        query,
        und_key,
        und_value,
        gen_key,
        gen_value,
        attention_mask=mask,
        sequence_dim=2,
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER,
    )

    assert torch.equal(actual, expected)
    assert plan.kind == f"bhsd_{ATTENTION_QK_SOFTMAX_FP32_EAGER.key}_masked"
    assert plan.visible_und_len == 5


def test_qk_softmax_fp32_gqa_forward_and_backward_match_reference_formula() -> None:
    generator = torch.Generator().manual_seed(19)
    source = (
        torch.randn(1, 4, 3, 8, generator=generator),
        torch.randn(1, 4, 2, 8, generator=generator),
        torch.randn(1, 2, 3, 8, generator=generator),
        torch.randn(1, 2, 3, 8, generator=generator),
        torch.randn(1, 2, 2, 8, generator=generator),
        torch.randn(1, 2, 2, 8, generator=generator),
    )
    reference_inputs = tuple(t.clone().requires_grad_() for t in source)
    common_inputs = tuple(t.clone().requires_grad_() for t in source)
    mask = torch.ones(1, 5, 5, dtype=torch.bool)
    mask[:, 3:, 2] = False

    rq_und, rq_gen, rk_und, rv_und, rk_gen, rv_gen = reference_inputs
    expected = _qk_softmax_fp32_reference_attention(
        torch.cat([rq_und, rq_gen], dim=2),
        torch.cat([rk_und, rk_gen], dim=2),
        torch.cat([rv_und, rv_gen], dim=2),
        mask,
        num_key_value_groups=2,
    )
    q_und, q_gen, k_und, v_und, k_gen, v_gen = common_inputs
    actual, _ = mot_cross_path_attention(
        q_gen,
        k_und,
        v_und,
        k_gen,
        v_gen,
        understander_query=q_und,
        attention_mask=mask,
        sequence_dim=2,
        num_key_value_groups=2,
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER,
    )

    assert torch.equal(actual, expected)
    weights = torch.randn(expected.shape, generator=generator)
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for reference, common in zip(reference_inputs, common_inputs, strict=True):
        assert reference.grad is not None
        assert torch.equal(common.grad, reference.grad)


def test_qk_softmax_fp32_attention_matches_repeat_matmul_formula_within_float32_tolerance() -> None:
    generator = torch.Generator().manual_seed(23)
    query = torch.randn(2, 8, 7, 16, generator=generator)
    key = torch.randn(2, 2, 9, 16, generator=generator)
    value = torch.randn(2, 2, 9, 16, generator=generator)
    mask = torch.rand(2, 7, 9, generator=generator) > 0.2
    mask[:, :, 0] = True

    grouped = _qk_softmax_fp32_reference_attention(
        query,
        key,
        value,
        mask,
        num_key_value_groups=4,
    )
    repeated = _repeat_matmul_reference_attention(
        query,
        key,
        value,
        mask,
        num_key_value_groups=4,
    )

    torch.testing.assert_close(grouped, repeated, rtol=1e-5, atol=1e-6)


def test_sdpa_fully_masked_queries_match_openpi_finite_mask_forward_and_backward() -> None:
    generator = torch.Generator().manual_seed(27)
    source_query = torch.randn(2, 4, 3, 8, generator=generator)
    source_key = torch.randn(2, 2, 5, 8, generator=generator)
    source_value = torch.randn(2, 2, 5, 8, generator=generator)
    mask = torch.ones(2, 3, 5, dtype=torch.bool)
    mask[0, 1] = False
    mask[1, 2] = False

    reference_inputs = tuple(
        tensor.clone().requires_grad_() for tensor in (source_query, source_key, source_value)
    )
    sdpa_inputs = tuple(
        tensor.clone().requires_grad_() for tensor in (source_query, source_key, source_value)
    )
    expected = _qk_softmax_fp32_reference_attention(
        *reference_inputs,
        mask,
        num_key_value_groups=2,
    )
    actual = sdpa_attention_with_bool_mask(
        *sdpa_inputs,
        mask,
        num_key_value_groups=2,
    )

    fully_masked = ~mask.any(dim=-1)
    torch.testing.assert_close(actual[fully_masked], expected[fully_masked], rtol=1e-6, atol=1e-6)
    repeated_key = repeat_kv_heads(sdpa_inputs[1], 2)
    repeated_value = repeat_kv_heads(sdpa_inputs[2], 2)
    native_sdpa = F.scaled_dot_product_attention(
        sdpa_inputs[0],
        repeated_key,
        repeated_value,
        attn_mask=bool_mask_to_sdpa_bias(
            mask,
            dtype=sdpa_inputs[0].dtype,
            device=sdpa_inputs[0].device,
        ),
        dropout_p=0.0,
    ).transpose(1, 2)
    assert torch.equal(actual[~fully_masked], native_sdpa[~fully_masked])
    weights = torch.zeros_like(expected)
    weights[fully_masked] = torch.randn(
        expected[fully_masked].shape,
        generator=generator,
    )
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for reference, current in zip(reference_inputs, sdpa_inputs, strict=True):
        assert reference.grad is not None
        assert current.grad is not None
        torch.testing.assert_close(current.grad, reference.grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "selection",
    [
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        ATTENTION_QK_SOFTMAX_FP32_EAGER,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    ],
    ids=["flash-attention-2", "qk-softmax-fp32-eager", "scaled-dot-product-sdpa"],
)
def test_mot_selection_is_independent_of_tensor_layout(selection) -> None:
    generator = torch.Generator().manual_seed(29)
    query = torch.randn(1, 4, 3, 8, generator=generator)
    und_key = torch.randn(1, 2, 5, 8, generator=generator)
    und_value = torch.randn(1, 2, 5, 8, generator=generator)
    gen_key = torch.randn(1, 2, 3, 8, generator=generator)
    gen_value = torch.randn(1, 2, 3, 8, generator=generator)
    mask = torch.ones(1, 3, 8, dtype=torch.bool)
    mask[:, 1:, 4] = False

    bhsd_output, bhsd_plan = mot_cross_path_attention(
        query,
        und_key,
        und_value,
        gen_key,
        gen_value,
        attention_mask=mask,
        sequence_dim=2,
        num_key_value_groups=2,
        mot_attention=selection,
    )
    bshd_output, bshd_plan = mot_cross_path_attention(
        query.permute(0, 2, 1, 3),
        und_key.permute(0, 2, 1, 3),
        und_value.permute(0, 2, 1, 3),
        gen_key.permute(0, 2, 1, 3),
        gen_value.permute(0, 2, 1, 3),
        attention_mask=mask,
        sequence_dim=1,
        num_key_value_groups=2,
        mot_attention=selection,
    )

    assert torch.equal(bhsd_output, bshd_output)
    executed = (
        f"{selection.key}_{ATTENTION_SCALED_DOT_PRODUCT_SDPA.key}_fallback"
        if selection == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2
        else selection.key
    )
    assert bhsd_plan.kind == f"bhsd_{executed}_masked"
    assert bshd_plan.kind == f"bshd_{executed}_masked"
    for plan in (bhsd_plan, bshd_plan):
        assert plan.requested_implementation == selection
        if selection == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
            assert plan.executed_implementation == ATTENTION_SCALED_DOT_PRODUCT_SDPA
            assert plan.fallback_reason == "dense_attention_mask"
        else:
            assert plan.executed_implementation == selection
            assert plan.fallback_reason is None


def test_flash_attention_2_dense_block_mask_uses_exact_sdpa_fallback_on_cpu() -> None:
    generator = torch.Generator().manual_seed(30)
    query = torch.randn(1, 4, 3, 8, generator=generator)
    und_key = torch.randn(1, 2, 5, 8, generator=generator)
    und_value = torch.randn(1, 2, 5, 8, generator=generator)
    gen_key = torch.randn(1, 2, 3, 8, generator=generator)
    gen_value = torch.randn(1, 2, 3, 8, generator=generator)
    mask = torch.ones(1, 3, 8, dtype=torch.bool)
    mask[:, 1, 2:5] = False

    expected, _ = mot_cross_path_attention(
        query,
        und_key,
        und_value,
        gen_key,
        gen_value,
        attention_mask=mask,
        sequence_dim=2,
        num_key_value_groups=2,
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )
    actual, plan = mot_cross_path_attention(
        query,
        und_key,
        und_value,
        gen_key,
        gen_value,
        attention_mask=mask,
        sequence_dim=2,
        num_key_value_groups=2,
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    )

    assert torch.equal(actual, expected)
    assert plan.kind == (
        f"bhsd_{ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.key}_"
        f"{ATTENTION_SCALED_DOT_PRODUCT_SDPA.key}_fallback_masked"
    )


def test_flash_prefix_plan_packs_noncontiguous_understander_tokens_per_sample() -> None:
    plan = build_mot_prefix_flash_plan(
        torch.tensor(
            [
                [True, True, False, False],
                [True, False, True, False],
            ]
        ),
        gen_len=2,
    )

    assert torch.equal(plan.und_cu_seqlens, torch.tensor([0, 2, 4], dtype=torch.int32))
    assert torch.equal(plan.gen_cu_seqlens, torch.tensor([0, 2, 4], dtype=torch.int32))
    assert torch.equal(plan.key_cu_seqlens, torch.tensor([0, 4, 8], dtype=torch.int32))
    assert torch.equal(plan.und_key_destinations, torch.tensor([0, 1, 4, 5]))
    assert torch.equal(plan.gen_key_destinations, torch.tensor([2, 3, 6, 7]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention2 contract requires CUDA")
def test_flash_prefix_cuda_matches_sdpa_on_valid_queries_with_padding() -> None:
    generator = torch.Generator().manual_seed(41)
    host = tuple(
        torch.randn(shape, generator=generator)
        for shape in (
            (2, 4, 4, 16),
            (2, 4, 2, 16),
            (2, 1, 4, 16),
            (2, 1, 4, 16),
            (2, 1, 2, 16),
            (2, 1, 2, 16),
        )
    )
    flash_inputs = tuple(t.cuda().to(torch.bfloat16).requires_grad_() for t in host)
    sdpa_inputs = tuple(t.cuda().to(torch.bfloat16).requires_grad_() for t in host)
    und_mask = torch.tensor(
        [[True, True, False, False], [True, False, True, False]],
        device="cuda",
    )
    plan = build_mot_prefix_flash_plan(und_mask, gen_len=2)
    q_und, q_gen, k_und, v_und, k_gen, v_gen = flash_inputs
    actual = mot_prefix_flash_attention_bhsd(
        q_und,
        q_gen,
        k_und,
        v_und,
        k_gen,
        v_gen,
        plan=plan,
    )

    full_mask = torch.zeros(2, 6, 6, dtype=torch.bool, device="cuda")
    full_mask[:, :4, :4] = und_mask[:, None, :]
    full_mask[:, 4:, :4] = und_mask[:, None, :]
    full_mask[:, 4:, 4:] = True
    expected = sdpa_attention_with_bool_mask(
        torch.cat(sdpa_inputs[:2], dim=2),
        torch.cat((sdpa_inputs[2], sdpa_inputs[4]), dim=2),
        torch.cat((sdpa_inputs[3], sdpa_inputs[5]), dim=2),
        full_mask,
        num_key_value_groups=4,
    )
    valid_queries = torch.cat((und_mask, torch.ones(2, 2, dtype=torch.bool, device="cuda")), dim=1)
    torch.testing.assert_close(actual[valid_queries], expected[valid_queries], rtol=3e-2, atol=6e-3)


def test_shared_attention_rejects_an_implicit_implementation() -> None:
    with pytest.raises(ValueError, match="must be explicit"):
        normalize_optional_operator_selection("mot_attention", None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA contract requires an NVIDIA GPU")
def test_cosmos_layout_sdpa_runs_cuda_bf16_forward_and_backward() -> None:
    query = torch.randn(1, 7, 8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    und_key = torch.randn(1, 11, 2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    und_value = torch.randn(1, 11, 2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gen_key = torch.randn(1, 7, 2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gen_value = torch.randn(1, 7, 2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(1, 7, 18, device="cuda", dtype=torch.bool)
    mask[:, 3:, 9] = False

    output, plan = mot_cross_path_attention(
        query,
        und_key,
        und_value,
        gen_key,
        gen_value,
        attention_mask=mask,
        sequence_dim=1,
        num_key_value_groups=4,
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )
    output.float().square().mean().backward()

    assert output.shape == query.shape
    assert output.dtype == torch.bfloat16
    assert plan.kind == f"bshd_{ATTENTION_SCALED_DOT_PRODUCT_SDPA.key}_masked"
    for tensor in (query, und_key, und_value, gen_key, gen_value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA contract requires an NVIDIA GPU")
def test_sdpa_cuda_bf16_fully_masked_rows_match_openpi_finite_mask() -> None:
    generator = torch.Generator().manual_seed(31)
    host_inputs = (
        torch.randn(1, 4, 3, 16, generator=generator),
        torch.randn(1, 2, 5, 16, generator=generator),
        torch.randn(1, 2, 5, 16, generator=generator),
    )
    reference_inputs = tuple(
        tensor.to(device="cuda", dtype=torch.bfloat16).requires_grad_() for tensor in host_inputs
    )
    sdpa_inputs = tuple(
        tensor.to(device="cuda", dtype=torch.bfloat16).requires_grad_() for tensor in host_inputs
    )
    mask = torch.ones(1, 3, 5, dtype=torch.bool, device="cuda")
    mask[:, 1] = False
    expected = _qk_softmax_fp32_reference_attention(
        *reference_inputs,
        mask,
        num_key_value_groups=2,
    )
    actual = sdpa_attention_with_bool_mask(
        *sdpa_inputs,
        mask,
        num_key_value_groups=2,
    )

    fully_masked = ~mask.any(dim=-1)
    assert torch.equal(actual[fully_masked], expected[fully_masked])
    weights = torch.zeros_like(expected)
    weights[fully_masked] = torch.randn(
        expected[fully_masked].shape,
        generator=generator,
    ).to(device="cuda", dtype=torch.bfloat16)
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for index, (reference, current) in enumerate(zip(reference_inputs, sdpa_inputs, strict=True)):
        assert reference.grad is not None
        assert current.grad is not None
        if index < 2:
            assert torch.equal(current.grad, reference.grad)
        else:
            torch.testing.assert_close(current.grad, reference.grad, rtol=5e-3, atol=2.5e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention2 contract requires CUDA")
def test_flash_attention_2_cuda_bf16_gqa_matches_openpi_attention_contract() -> None:
    generator = torch.Generator().manual_seed(37)
    source_query = torch.randn(2, 8, 7, 256, generator=generator)
    source_key = torch.randn(2, 1, 13, 256, generator=generator)
    source_value = torch.randn(2, 1, 13, 256, generator=generator)
    reference_inputs = tuple(
        tensor.to(device="cuda", dtype=torch.bfloat16).requires_grad_()
        for tensor in (source_query, source_key, source_value)
    )
    flash_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in reference_inputs)

    expected = _qk_softmax_fp32_reference_attention(
        *reference_inputs,
        None,
        num_key_value_groups=8,
    )
    actual = mot_attention_bhsd(
        *flash_inputs,
        None,
        num_key_value_groups=8,
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    )

    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=6e-3)
    weights = torch.randn(actual.shape, generator=generator).to(device="cuda", dtype=torch.bfloat16)
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for reference, current in zip(reference_inputs, flash_inputs, strict=True):
        assert reference.grad is not None
        assert current.grad is not None
        assert torch.isfinite(current.grad).all()
        torch.testing.assert_close(current.grad, reference.grad, rtol=7e-2, atol=2e-2)
