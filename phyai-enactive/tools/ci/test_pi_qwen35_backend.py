import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.components.vlm.base import infer_understander_backend_name_from_hf_config
from enactive.modeling.components.vlm.qwen3_5 import (
    Qwen35Backend,
    Qwen35Config,
    Qwen35ForConditionalGeneration,
    Qwen35DecoderAdapter,
)
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.ops.attention import ATTENTION, AttentionResult
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_qwen35_config_construction_respects_callers_device(device):
    with torch.device(device):
        model, dtype = Qwen35Backend().load_model_from_config({
            "vl_config": _tiny_qwen35_config().to_dict(), "dtype": "float32",
        })
    assert dtype == torch.float32
    assert {parameter.device.type for parameter in model.parameters()} == {device}


@pytest.mark.parametrize("as_dict", [True, False])
@pytest.mark.parametrize("text_type,expected", [("gemma", "paligemma"), ("gemma2", "paligemma2")])
def test_composite_vlm_inference_uses_nested_text_architecture(as_dict, text_type, expected):
    from transformers import Gemma2Config, PaliGemmaConfig

    config = PaliGemmaConfig()
    if text_type == "gemma2":
        config.text_config = Gemma2Config()
    assert infer_understander_backend_name_from_hf_config(config.to_dict() if as_dict else config) == expected


def _tiny_qwen35_config() -> Qwen35Config:
    return Qwen35Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "deepstack_visual_indexes": [],
        },
        image_token_id=120,
        video_token_id=121,
    )


def test_qwen35_config_roundtrip_and_backend_inference() -> None:
    config = _tiny_qwen35_config()
    restored = Qwen35Config.from_dict(config.to_dict())

    assert restored.text_config.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert restored.text_config.attn_output_gate is True
    assert infer_understander_backend_name_from_hf_config(config.to_dict()) == "qwen3_5"


def test_qwen35_native_forward_exposes_hidden_layers_and_shifted_language_loss() -> None:
    model = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    ids = torch.tensor([[2, 3, 4, 5]])
    labels = torch.tensor([[-100, -100, 4, 5]])
    baseline = model(ids)
    output = model(ids, labels=labels, output_hidden_states=True)
    torch.testing.assert_close(output.logits, baseline.logits, rtol=0, atol=0)
    assert len(output.hidden_states) == len(model.language_model.layers) + 1
    torch.testing.assert_close(model.lm_head(output.hidden_states[-1]), output.logits, rtol=0, atol=0)
    expected = torch.nn.functional.cross_entropy(output.logits[:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(output.loss, expected)
    assert model(ids, labels=torch.full_like(ids, -100)).loss.item() == 0
    output.loss.backward()
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="cached continuation"):
        model(ids, past_key_values=object())


@pytest.mark.parametrize("generator_hidden_size", [32, 24])
def test_pi_qwen35_prefix_suffix_runner_matches_explicit_stages(generator_hidden_size) -> None:
    torch.manual_seed(7)
    vlm = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    adapter = Qwen35DecoderAdapter(vlm)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=generator_hidden_size,
            generator_intermediate_size=64,
            generator_attention_layout="full",
            adarms_layout="split_per_norm",
            vlm_und_causal=True,
            num_inference_timesteps=2,
        )
    )
    flow.bind_vlm(vlm, decoder_adapter=adapter)
    flow.config.vlm_und_causal = False
    assert flow._vlm_und_causal() is True
    generator_layers = adapter.layers(flow.generator_model)
    assert all(not adapter.is_linear_attention_layer(layer) for layer in generator_layers)
    if generator_hidden_size == 32:
        assert torch.equal(
            generator_layers[3].self_attn.q_proj.weight,
            adapter.layers(adapter.und_model)[3].self_attn.q_proj.weight,
        )
    else:
        assert generator_layers[0].self_attn.condition_k_proj.in_features == 32
        assert generator_layers[0].self_attn.k_proj.in_features == generator_hidden_size
        for projection in (*flow.adarms_input_proj, *flow.adarms_post_proj, flow.adarms_final_proj):
            torch.nn.init.normal_(projection.weight, std=0.03)

    batch_size, und_len, gen_len = 2, 5, 3
    und_context = BatchFeature(
        {
            "inputs_embeds": torch.randn(batch_size, und_len, 32),
            "und_pad_mask": torch.ones(batch_size, und_len, dtype=torch.bool),
            "position_ids": torch.arange(und_len).view(1, 1, und_len).expand(3, batch_size, -1),
        }
    )
    gen_tokens = torch.randn(batch_size, gen_len, generator_hidden_size)
    gen_mask = torch.ones(batch_size, gen_len, dtype=torch.bool)
    gen_position_ids = flow._build_gen_position_ids(und_context, gen_len)
    adarms_cond = torch.randn(batch_size, generator_hidden_size)

    mot_output = flow._run_prefix_suffix(
        und_context,
        gen_tokens,
        gen_mask,
        gen_position_ids,
        adarms_cond,
    )
    cache, _, fa2_unmasked_eligible = flow._encode_prefix(und_context)
    cached = flow._read_suffix(
        und_context,
        cache,
        gen_tokens,
        gen_mask,
        gen_position_ids,
        adarms_cond,
        fa2_unmasked_eligible=fa2_unmasked_eligible,
    )
    attention_weights: dict[int, torch.Tensor] = {}
    captured = flow._read_suffix(
        und_context,
        cache,
        gen_tokens,
        gen_mask,
        gen_position_ids,
        adarms_cond,
        fa2_unmasked_eligible=fa2_unmasked_eligible,
        attention_capture_layers={3},
        attention_weights=attention_weights,
    )

    assert [entry is None for entry in cache] == [False, False, False, False]
    assert torch.isfinite(mot_output).all()
    assert torch.equal(mot_output, cached)
    assert torch.equal(cached, captured)
    assert set(attention_weights) == {3}
    assert attention_weights[3].shape == (batch_size, 4, gen_len, und_len + gen_len)
    torch.testing.assert_close(
        attention_weights[3].sum(dim=-1),
        torch.ones(batch_size, 4, gen_len),
    )
    if generator_hidden_size != 32:
        mot_output.square().mean().backward()
        assert generator_layers[0].self_attn.condition_k_proj.weight.grad.abs().sum() > 0
        assert generator_layers[0].self_attn.condition_v_proj.weight.grad.abs().sum() > 0
        saved = {name: value.detach().clone() for name, value in flow.state_dict().items()}
        restored = LayerwiseFlowMatchingGenerator(flow.config)
        restored.bind_vlm(vlm, decoder_adapter=adapter)
        restored.load_state_dict(saved, strict=True)
        torch.testing.assert_close(restored._run_prefix_suffix(
            und_context, gen_tokens, gen_mask, gen_position_ids, adarms_cond,
        ), mot_output, rtol=0, atol=0)
        flow.zero_grad(set_to_none=True)
        vlm.zero_grad(set_to_none=True)
        insulated_cache, _, _ = flow._encode_prefix(und_context, insulate_action_gradients=True)
        sum(kv[0].square().mean() + kv[1].square().mean() for kv in insulated_cache).backward()
        assert generator_layers[0].self_attn.condition_k_proj.weight.grad.abs().sum() > 0
        assert all(parameter.grad is None for parameter in vlm.parameters())


def _tiny_qwen35_flash_flow(monkeypatch: pytest.MonkeyPatch) -> LayerwiseFlowMatchingGenerator:
    vlm = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    adapter = Qwen35DecoderAdapter(vlm)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=32,
            generator_intermediate_size=64,
            generator_attention_layout="full",
            adarms_layout="split_per_norm",
            operators={
                "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
            },
        )
    )
    flow.bind_vlm(vlm, decoder_adapter=adapter)
    monkeypatch.setattr(flow, "_vlm_und_causal", lambda: False)
    return flow


def _stub_flash_attention_for_cpu(
    monkeypatch: pytest.MonkeyPatch,
    plans: list[str],
) -> None:
    resolve = ATTENTION.resolve
    cpu_attention = resolve(ATTENTION_SCALED_DOT_PRODUCT_SDPA)

    def select(selection):
        operator = resolve(selection)
        if selection != ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
            return operator

        def tracked_flash(query, key, value, mask, **kwargs):
            if mask is None:
                # Replace only the CUDA kernel for this CPU routing test.
                output = cpu_attention(query, key, value, None, **kwargs).output
                result = AttentionResult(
                    output,
                    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
                    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
                )
            else:
                result = operator(query, key, value, mask, **kwargs)
                assert result.fallback_reason == "dense_attention_mask"
            executed = result.executed_implementation
            if result.requested_implementation != executed:
                plans.append("bhsd_flash_attention_2_sdpa_fallback_masked")
            else:
                plans.append("bhsd_flash_attention_2_unmasked")
            return result

        return tracked_flash

    monkeypatch.setattr(ATTENTION, "resolve", select)


def _flash_cache_context(und_pad_mask: torch.Tensor) -> BatchFeature:
    batch_size, und_len = und_pad_mask.shape
    return BatchFeature(
        {
            "inputs_embeds": torch.randn(batch_size, und_len, 32),
            "und_pad_mask": und_pad_mask,
            "position_ids": torch.arange(und_len).view(1, 1, und_len).expand(3, batch_size, -1),
        }
    )


@pytest.mark.parametrize(
    "und_pad_mask",
    [
        torch.tensor([[True, True, True, True, True]]),
        torch.tensor([[True, True, True, False, False]]),
    ],
    ids=["unpadded", "padded"],
)
def test_pi_flash_cache_explicitly_selects_unmasked_plan(
    monkeypatch: pytest.MonkeyPatch,
    und_pad_mask: torch.Tensor,
) -> None:
    torch.manual_seed(13)
    plans: list[str] = []
    _stub_flash_attention_for_cpu(monkeypatch, plans)
    flow = _tiny_qwen35_flash_flow(monkeypatch)
    und_context = _flash_cache_context(und_pad_mask)

    cache, und_output, fa2_unmasked_eligible = flow._encode_prefix(und_context)
    plans.clear()
    first_cache_entry = next(entry for entry in cache if entry is not None)
    assert first_cache_entry[0].shape[2] == int(und_pad_mask.sum())
    assert und_output is None
    assert fa2_unmasked_eligible is True

    gen_len = 3
    output = flow._read_suffix(
        und_context=und_context,
        und_cache=cache,
        gen_tokens=torch.randn(1, gen_len, 32),
        gen_input_mask=torch.ones(1, gen_len, dtype=torch.bool),
        gen_position_ids=flow._build_gen_position_ids(und_context, gen_len),
        adarms_cond=torch.randn(1, 32),
        fa2_unmasked_eligible=fa2_unmasked_eligible,
    )

    assert torch.isfinite(output).all()
    assert plans == ["bhsd_flash_attention_2_unmasked"] * 4


def test_pi_flash_cache_block_mask_explicitly_uses_sdpa_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(17)
    plans: list[str] = []
    _stub_flash_attention_for_cpu(monkeypatch, plans)
    flow = _tiny_qwen35_flash_flow(monkeypatch)
    und_pad_mask = torch.ones(1, 5, dtype=torch.bool)
    und_context = _flash_cache_context(und_pad_mask)
    und_ar_mask = torch.tensor([[0, 1, 2, 2, 2]])

    cache, _, fa2_unmasked_eligible = flow._encode_prefix(
        und_context,
        und_ar_mask=und_ar_mask,
    )
    plans.clear()
    assert fa2_unmasked_eligible is False

    gen_len = 3
    output = flow._read_suffix(
        und_context=und_context,
        und_cache=cache,
        gen_tokens=torch.randn(1, gen_len, 32),
        gen_input_mask=torch.ones(1, gen_len, dtype=torch.bool),
        gen_position_ids=flow._build_gen_position_ids(und_context, gen_len),
        adarms_cond=torch.randn(1, 32),
        fa2_unmasked_eligible=fa2_unmasked_eligible,
        und_ar_mask=und_ar_mask,
    )

    assert torch.isfinite(output).all()
    assert plans == ["bhsd_flash_attention_2_sdpa_fallback_masked"] * 4


def test_pi_qwen35_legacy_generator_still_matches_understander_layout() -> None:
    vlm = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    adapter = Qwen35DecoderAdapter(vlm)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=32,
            generator_intermediate_size=64,
        )
    )

    flow.bind_vlm(vlm, decoder_adapter=adapter)

    assert [adapter.is_linear_attention_layer(layer) for layer in adapter.layers(flow.generator_model)] == [
        True,
        True,
        True,
        False,
    ]


def test_pi_qwen35_full_generator_can_initialize_on_meta() -> None:
    with torch.device("meta"):
        vlm = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    adapter = Qwen35DecoderAdapter(vlm)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=32,
            generator_intermediate_size=64,
            generator_attention_layout="full",
        )
    )
    flow.bind_vlm(vlm, decoder_adapter=adapter)

    assert all(not parameter.is_meta for parameter in flow.generator_model.parameters())
