import copy
import json

import pytest
import torch
from diffusers import AutoencoderKLWan
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from enactive.modeling.components.vlm.names import normalize_understander_backend_name
from enactive.modeling.components.vlm.qwen3_5 import qwen35_transformer_config_from_hf_config
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig, default_qwen3vl_omni_transformer_cfg
from enactive.modeling.models.layerwise.video_action_flow.init_export import (
    _qwen35_text_tensor_to_generator,
    _resolve_omni_understander,
    export_init,
)
from enactive.modeling.models.layerwise.video_action_flow.mot import build_mot_from_config


@pytest.mark.parametrize("generator_init", ["scratch", "qwen"])
@pytest.mark.parametrize("mechanisms", [{}, {
    "generator_visibility_mode": "world_action_cascade",
    "latent_action": {"enabled": True, "dim": 3, "dream_forcing": True},
    "action_factorization": {"enabled": True, "mobility_dim": 1, "manipulation_dim": 3},
}])
def test_qwen3vl_export_preserves_non_2b_source_architecture(tmp_path, generator_init, mechanisms) -> None:
    source = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
        text_config={
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 80,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8,
            "rope_scaling": {"mrope_section": [2, 1, 1], "mrope_interleaved": True, "rope_type": "default"},
            "rope_theta": 10000.0,
        },
        vision_config={
            "depth": 2, "hidden_size": 16, "intermediate_size": 48, "num_heads": 2,
            "out_hidden_size": 32, "patch_size": 2, "temporal_patch_size": 1,
            "spatial_merge_size": 1, "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=120, video_token_id=121,
        vision_start_token_id=122, vision_end_token_id=123,
    ))
    vlm_path = tmp_path / "source-vlm"
    source.save_pretrained(vlm_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(vlm_path)
    vae_path = tmp_path / "source-vae"
    AutoencoderKLWan(
        base_dim=4, z_dim=48, dim_mult=[1], num_res_blocks=1,
        temperal_downsample=[], latents_mean=[0.0] * 48, latents_std=[1.0] * 48,
    ).save_pretrained(vae_path)

    exported = export_init(
        vlm_path=str(vlm_path), vae_path=str(vae_path), output_dir=str(tmp_path / "policy"),
        generator_init=generator_init, action_dim=4, action_horizon=2,
        torch_dtype=torch.float32, verify=True, **mechanisms,
    )
    restored = LayerwiseModel.from_pretrained(exported)
    assert restored.config.transformer_cfg["hidden_size"] == 32
    assert restored.config.transformer_cfg["intermediate_size"] == 80
    assert len(restored.understander.layers) == len(restored.generator.layers) == 2
    assert restored.understander.layers[0].self_attn.k_proj.weight.shape == (16, 32)
    assert restored.generator.layers[0].self_attn.add_q_proj.weight.shape == (32, 32)
    assert restored.understander.vision_encoder.config.hidden_size == 16
    assert restored.understander.vision_encoder.config.deepstack_visual_indexes == [0]
    assert restored.config.image_pad_token_id == 120
    restored_state = restored.state_dict()
    for name, weight in source.state_dict().items():
        target_name = f"understander.vlm_model.{name}"
        torch.testing.assert_close(restored_state[target_name], weight, rtol=0, atol=0)

    result = restored(
        input_ids=torch.tensor([[3, 4, 5]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
        labels=torch.tensor([[-100, 4, 5]]), actions=torch.randn(1, 2, 4),
        video_latents=torch.randn(1, 48, 2, 2, 2), state=torch.randn(1, 1, 64),
    )
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert restored.generator.layers[0].self_attn.add_q_proj.weight.grad is not None
    if mechanisms:
        for stream in ("latent_action", "mobility_action", "manipulation_action"):
            assert torch.isfinite(result[f"{stream}_loss"])
            projection = getattr(restored.generator, f"{stream}_proj_out")
            assert any(parameter.grad is not None for parameter in projection.parameters())
        config = restored.config.to_dict()
        assert "world_action" not in config and "action_streams" not in config
        assert config["action_factorization"] == mechanisms["action_factorization"]


def test_qwen3vl_export_preserves_2b_reference_dimensions(tmp_path) -> None:
    expected = default_qwen3vl_omni_transformer_cfg()
    text_config = copy.deepcopy(expected)
    vision_config = text_config.pop("vision_encoder_cfg")
    source = {"model_type": "qwen3_vl", "text_config": text_config, "vision_config": vision_config}
    (tmp_path / "config.json").write_text(json.dumps(source))
    backend, converted, image_token_id = _resolve_omni_understander(tmp_path, "auto")
    assert backend == "qwen3_vl"
    assert image_token_id == 151655
    for name, value in expected.items():
        assert converted[name] == value


@pytest.mark.parametrize("source, message", [
    ({"model_type": "unknown"}, "Could not infer VLM backend"),
    ({"model_type": "qwen3_vl_moe"}, "dense Qwen3-VL"),
    ({"model_type": "qwen3_vl"}, "text_config and vision_config"),
])
def test_qwen3vl_export_rejects_unknown_or_incomplete_source_config(tmp_path, source, message) -> None:
    (tmp_path / "config.json").write_text(json.dumps(source))
    with pytest.raises(ValueError, match=message):
        _resolve_omni_understander(tmp_path, "auto")


def test_qwen35_config_conversion_preserves_hybrid_layers() -> None:
    source = {
        "model_type": "qwen3_5",
        "image_token_id": 17,
        "text_config": {
            "head_dim": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 1,
            "vocab_size": 128,
            "rope_parameters": {
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000000,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }

    converted = qwen35_transformer_config_from_hf_config(source)

    assert converted["layer_types"] == ["linear_attention", "full_attention"]
    assert converted["partial_rotary_factor"] == 0.5
    assert converted["rope_scaling"]["mrope_section"] == [2, 1, 1]
    assert converted["vision_encoder_cfg"]["deepstack_visual_indexes"] == []
    assert normalize_understander_backend_name("qwen3_5") == "qwen3_5"


def test_qwen35_hybrid_understander_layers_produce_generator_kv() -> None:
    config = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "vocab_size": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "partial_rotary_factor": 0.5,
        "rope_scaling": {"mrope_section": [2, 1, 1]},
        "rope_theta": 10000000.0,
        "action_dim": 4,
        "latent_channel": 4,
        "patch_latent_dim": 16,
    }
    understander, generator = build_mot_from_config(
        config,
        text_understander_type="qwen3_5",
    )
    hidden_states = torch.randn(5, 32)
    position_ids = torch.arange(5).view(1, -1).expand(3, -1)
    cos, sin = understander.rotary_emb(
        position_ids.unsqueeze(1),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    rotary_emb = (cos.squeeze(0), sin.squeeze(0))

    for layer, gen_layer in zip(understander.layers, generator.layers, strict=True):
        hidden_states, (key_states, value_states) = understander.forward_und_layer(
            layer,
            hidden_states,
            condition_attn=gen_layer.self_attn,
            rotary_emb=rotary_emb,
        )
        assert hidden_states.shape == (5, 32)
        assert key_states.shape == (5, 1, 16)
        assert value_states.shape == (5, 1, 16)


def test_qwen35_gated_query_mapping_keeps_query_rows_only() -> None:
    source = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 6)

    mapped = _qwen35_text_tensor_to_generator(
        "model.language_model.layers.0.self_attn.q_proj.weight",
        source,
        head_dim=1,
    )

    assert mapped is not None
    target_key, target = mapped
    assert target_key == "generator.layers.0.self_attn.add_q_proj.weight"
    assert torch.equal(target, source.view(2, 2, 1, 6)[:, 0].reshape(2, 6))


@pytest.fixture(params=["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def native_video_vlm(request):
    from transformers import Gemma2Config, Gemma3Config, PaliGemmaConfig
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.modeling.components.vlm.qwen3_5 import Qwen35Config

    backend = build_understander_backend(request.param)
    text = {
        "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "max_position_embeddings": 128,
        "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1,
    }
    vision = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
              "num_attention_heads": 4, "image_size": 8, "patch_size": 4}
    ids = torch.tensor([[120, 120, 120, 120, 3, 4]])
    visual = {"pixel_values": torch.randn(1, 3, 8, 8)}
    if backend.name in {"qwen3_vl", "qwen3_5"}:
        text["rope_scaling"] = {"rope_type": "default", "mrope_section": [2, 1, 1]}
        vision = {"depth": 1, "hidden_size": 32, "out_hidden_size": 32, "intermediate_size": 64,
                  "num_heads": 4, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
                  "num_position_embeddings": 16, "deepstack_visual_indexes": []}
        config_class = Qwen3VLConfig
        if backend.name == "qwen3_5":
            config_class = Qwen35Config
            text.update(layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
                        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
                        linear_num_value_heads=4, rope_parameters={"rope_type": "default",
                            "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1]})
        config = config_class(text_config=text, vision_config=vision, image_token_id=120, video_token_id=121,
                              vision_start_token_id=118, vision_end_token_id=119)
        ids = torch.tensor([[118, 120, 119, 2, 3, 4]])
        visual = {"pixel_values": torch.randn(4, 24), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    elif backend.name == "gemma3":
        text["layer_types"] = ["sliding_attention", "full_attention"]
        config = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4,
                             image_token_index=120, boi_token_index=118, eoi_token_index=119)
    else:
        config = PaliGemmaConfig(text_config=text, vision_config=vision, projection_dim=32, hidden_size=32,
                                image_token_index=120, pad_token_id=0, bos_token_id=2, eos_token_id=1)
        if backend.name == "paligemma2":
            config.text_config = Gemma2Config(**text, sliding_window=64)
    config._attn_implementation = "eager"
    source = backend.model_class()(config)
    if backend.name == "gemma3":
        # HF initializes this projection to zero; simulate nonzero pretrained
        # weights so the regression can measure gradients into the vision tower.
        torch.nn.init.normal_(source.model.multi_modal_projector.mm_input_projection_weight, std=0.02)
    return backend, source, ids, visual


@pytest.mark.parametrize("dimensions", [{}, {"generator_intermediate_size": 48}, {"generator_hidden_size": 24, "generator_intermediate_size": 48}])
def test_video_action_flow_all_vlm_backends_export_visual_train_and_reload(tmp_path, native_video_vlm, dimensions):
    backend, source, ids, visual = native_video_vlm
    source_dir = tmp_path / "vlm"
    source.save_pretrained(source_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({f"token_{i}": i for i in range(128)}, unk_token="token_0")),
        unk_token="token_0", pad_token="token_0", eos_token="token_1",
    )
    tokenizer.save_pretrained(source_dir)
    vae_dir = tmp_path / "vae"
    AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                    temperal_downsample=[], latents_mean=[0.0] * 4, latents_std=[1.0] * 4).save_pretrained(vae_dir)
    exported = export_init(
        vlm_path=str(source_dir), vae_path=str(vae_dir), output_dir=str(tmp_path / "policy"),
        action_dim=4, action_horizon=2, max_state_dim=6, torch_dtype=torch.float32, verify=True, **dimensions,
    )
    model = LayerwiseModel.from_pretrained(exported)
    assert model.config.understander_backend == backend.name
    assert model.understander.config.hidden_size == 32
    assert model.generator.config.hidden_size == dimensions.get("generator_hidden_size", 32)
    assert model.generator.config.intermediate_size == dimensions.get("generator_intermediate_size", 64)
    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(model.understander.vlm_model.state_dict()[name], tensor, rtol=0, atol=0)
    labels = torch.full_like(ids, -100)
    labels[:, -2:] = ids[:, -2:]
    batch_ids = ids.repeat(2, 1)
    batch_visual = {name: value.repeat(2, *([1] * (value.ndim - 1))) for name, value in visual.items()}
    batch = dict(input_ids=batch_ids, attention_mask=torch.ones_like(batch_ids), labels=labels.repeat(2, 1),
                 token_type_ids=torch.tensor([[0, 0, 0, 0, 1, 1]]).repeat(2, 1), actions=torch.randn(2, 2, 4),
                 video_latents=torch.randn(2, 4, 2, 2, 2), state=torch.randn(2, 1, 6, requires_grad=True), **batch_visual)
    torch.manual_seed(203)
    output = model(**batch)
    assert torch.isfinite(output["loss"]) and output["loss"] > 0
    changed = {**batch, "state": batch["state"].detach() + 5}
    torch.manual_seed(203)
    assert not torch.equal(model(**changed)["loss_action"], output["loss_action"])
    output["loss"].backward()
    assert model.generator.state_proj.weight.grad.abs().sum() > 0
    assert batch["state"].grad.abs().sum() > 0
    assert model.understander.embed_tokens.weight.grad.abs().sum() > 0
    assert model.generator.layers[0].self_attn.add_q_proj.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.understander.vision_encoder.parameters())
    saved = tmp_path / "resaved"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    # Use the exported public metadata, as the Trainer finalizer does on save.
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    write_policy_export_contract(saved, artifact_stage="initialization", action_horizon=2,
                                 runtime={"online_policy_contract": "navigation"})
    finalize_policy_checkpoint(saved, purpose="load")
    reloaded = LayerwiseModel.from_pretrained(saved)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[name], tensor, rtol=0, atol=0)
    torch.manual_seed(203)
    restored_output = reloaded(**batch)
    torch.testing.assert_close(restored_output["loss"], output["loss"], rtol=0, atol=0)

    condition = reloaded.build_understander_condition(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        token_type_ids=batch["token_type_ids"][:1], vision_latents=batch["video_latents"][:1, :, :1],
        num_inference_steps=2, state=batch["state"][:1], **visual,
    )
    actions = reloaded.generate_policy_action(condition["understander_condition"])
    assert actions["action_pred"].shape == (1, 2, 4)
    assert torch.isfinite(actions["action_pred"]).all()


def test_video_export_parameter_precision_overrides_preserve_source_values(tmp_path, native_video_vlm):
    backend, source, _ids, _visual = native_video_vlm
    source_dir = tmp_path / "vlm"
    source.save_pretrained(source_dir)
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")),
        unk_token="<unk>",
    ).save_pretrained(source_dir)
    vae_dir = tmp_path / "vae"
    vae = AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                          temperal_downsample=[], latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
    vae.save_pretrained(vae_dir)
    exported = export_init(
        vlm_path=str(source_dir), vae_path=str(vae_dir), output_dir=str(tmp_path / "policy"),
        action_dim=4, action_horizon=2, torch_dtype=torch.bfloat16, compute_dtype="float16",
        parameter_precision_overrides={"understander": "float32", "vae": "float32"},
    )
    restored = LayerwiseModel.from_pretrained(exported)
    assert restored.config.compute_dtype == "float16"
    assert {p.dtype for p in restored.understander.parameters()} == {torch.float32}
    assert {p.dtype for p in restored.generator.parameters()} == {torch.bfloat16}
    assert {p.dtype for p in restored.vae.parameters()} == {torch.float32}
    for name, weight in source.state_dict().items():
        torch.testing.assert_close(restored.understander.vlm_model.state_dict()[name], weight, rtol=0, atol=0)
    for name, weight in vae.state_dict().items():
        torch.testing.assert_close(restored.vae.state_dict()[name], weight, rtol=0, atol=0)


def test_video_vlm_backend_and_vision_tower_switch_are_independent(tmp_path, native_video_vlm, monkeypatch):
    backend, source, visual_ids, visual = native_video_vlm
    source_dir = tmp_path / "vlm"
    source.save_pretrained(source_dir)
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")),
        unk_token="<unk>",
    ).save_pretrained(source_dir)
    vae_dir = tmp_path / "vae"
    AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                    temperal_downsample=[], latents_mean=[0.0] * 4, latents_std=[1.0] * 4).save_pretrained(vae_dir)
    exported = export_init(
        vlm_path=str(source_dir), vae_path=str(vae_dir), output_dir=str(tmp_path / "policy"),
        understander_type=backend.name, understander_vit_enabled=False,
        generator_hidden_size=24, action_dim=4, action_horizon=2, torch_dtype=torch.float32, verify=True,
    )
    model = LayerwiseModel.from_pretrained(exported)
    assert model.config.understander_backend == backend.name
    assert model.config.understander_vit_enabled is False
    assert not any(p.requires_grad for p in model.understander.vision_encoder.parameters())
    active_text = {id(p) for module in (model.understander.decoder_adapter.und_model, model.understander.lm_head)
                   for p in module.parameters()}
    assert all(not p.requires_grad for p in model.understander.vlm_model.parameters() if id(p) not in active_text)

    def disabled_vision(*args, **kwargs):
        raise AssertionError("Disabled understanding vision tower must not execute")

    monkeypatch.setattr(model.understander.vision_encoder, "forward", disabled_vision)
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    from enactive.modeling.models.layerwise.video_action_flow.runtime import _text_only_understander_inputs

    collator = VLACoTrainDataCollator(
        processor=None, target_dtype=torch.float32, model_ready_batch=True, include_goal_text_labels=False,
        prompt_path="scripts/configs/prompts/images_then_instruction.py",
        training_batch_adapter=model.build_training_batch_adapter(compute_lm_loss=True),
    )
    batch = collator([dict(
        input_ids=visual_ids[0], attention_mask=torch.ones_like(visual_ids[0]), labels=visual_ids[0],
        token_type_ids=torch.tensor([0, 0, 0, 0, 1, 1]),
        und_ar_mask=torch.tensor([0, 0, 0, 0, 1, 1]),
        state=torch.randn(1, 64), action=torch.randn(2, 4), video_latents=torch.randn(1, 4, 2, 2, 2), **visual,
    )])
    expected_ids = torch.tensor([[2, 3, 4]]) if backend.name.startswith("qwen") else torch.tensor([[3, 4]])
    expected_types = torch.tensor([[0, 1, 1]]) if backend.name.startswith("qwen") else torch.tensor([[1, 1]])
    normalized = _text_only_understander_inputs(model, {
        **batch, "geometry_token_spans": torch.tensor([[4, 6]]),
        "cognitive_map_token_spans": torch.tensor([[4, 6]]),
    })
    torch.testing.assert_close(normalized["input_ids"], expected_ids)
    torch.testing.assert_close(normalized["labels"], expected_ids)
    for name in ("geometry_token_spans", "cognitive_map_token_spans"):
        torch.testing.assert_close(normalized[name], torch.tensor([[expected_ids.shape[1] - 2, expected_ids.shape[1]]]))
    torch.manual_seed(41)
    result = model(**batch)
    assert torch.isfinite(result["loss"])
    torch.manual_seed(41)
    text_only_result = model(**{
        **batch, "input_ids": expected_ids, "attention_mask": torch.ones_like(expected_ids),
        "labels": expected_ids, "token_type_ids": expected_types, "und_ar_mask": expected_types,
    })
    torch.testing.assert_close(result["loss"], text_only_result["loss"], rtol=0, atol=0)
    result["loss"].backward()
    assert model.generator.layers[0].self_attn.add_q_proj.weight.grad.abs().sum() > 0
    condition = model.build_understander_condition(
        input_ids=visual_ids, attention_mask=torch.ones_like(visual_ids),
        vision_latents=batch["video_latents"][:, :, :1], num_inference_steps=2, state=torch.randn(1, 1, 64), **visual,
    )
    predicted = model.generate_policy_action(condition["understander_condition"])
    assert torch.isfinite(predicted["action_pred"]).all()


@pytest.mark.parametrize("visual_cognitive", [False, True])
def test_video_memory_conditions_share_training_and_cached_inference(native_video_vlm, monkeypatch, visual_cognitive):
    backend, source, source_ids, visual = native_video_vlm
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig

    vae = AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                          temperal_downsample=[], latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
    config = VideoActionFlowConfig(
        vlm_config=backend.build_vlm_config_dict(vlm_config=source.config, vlm_path=".",
                                                torch_dtype=torch.float32, device="cpu", attn_implementation="eager"),
        understander_backend=backend.name, understander_vit_enabled=visual_cognitive,
        transformer_cfg={"hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 2,
                         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                         "rope_scaling": {"mrope_section": [2, 1, 1]}, "vocab_size": 128},
        vae_config=dict(vae.config), text_tokenizer_path="", action_dim=4, action_horizon=2,
        compute_dtype="float32", dtype="float32",
        geometry_memory={"type": "mock", "mock_output_dim": 16, "projector": {"input_dim": 16}},
        cognitive_map={"type": "slot_mlp", "num_slots": 2, "num_tokens": 2, "hidden_dim": 16,
                       "grid_dim": 8, "meta_dim": 5, "use_visual": visual_cognitive, "freeze_visual_vit": False},
    )
    model = LayerwiseModel(config, _skip_component_loading=True)
    model.understander.vlm_model.load_state_dict(source.state_dict(), strict=True)
    original_geometry_forward = model.understander.geometry_memory.forward

    def mask_one_memory_slot(*args, **kwargs):
        projected = original_geometry_forward(*args, **kwargs)
        projected.token_mask[:, -1] = False
        return projected

    monkeypatch.setattr(model.understander.geometry_memory, "forward", mask_one_memory_slot)
    prefix = source_ids if visual_cognitive else torch.tensor([[2]])
    ids = torch.cat([prefix, torch.tensor([[90, 90, 91, 91, 3, 4]])], dim=1)
    geometry_start = prefix.shape[1]
    batch = dict(
        input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids,
        und_ar_mask=torch.cat([torch.zeros(1, ids.shape[1] - 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.long)], dim=1),
        geometry_token_spans=torch.tensor([[geometry_start, geometry_start + 2]]),
        cognitive_map_token_spans=torch.tensor([[geometry_start + 2, geometry_start + 4]]),
        geometry_memory_pixel_values=torch.randn(1, 2, 3, 8, 8),
        visual_memory_pose_delta=torch.randn(1, 2, 4), visual_memory_frame_gaps=torch.tensor([[-1., 0.]]),
        state=torch.randn(1, 1, 64), actions=torch.randn(1, 2, 4), video_latents=torch.randn(1, 4, 2, 2, 2),
    )
    if visual_cognitive:
        batch.update(visual)
        if backend.name.startswith("qwen"):
            batch.update(visual_memory_pixel_values_videos=torch.randn(8, 24),
                         visual_memory_video_grid_thw=torch.tensor([[2, 2, 2]]))
        else:
            batch["visual_memory_pixel_values_videos"] = torch.randn(1, 2, 3, 8, 8)
        batch["visual_memory_view_indices"] = torch.tensor([[0]])
    output = model(**batch)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert model.understander.geometry_projector.proj.weight.grad.abs().sum() > 0
    assert model.cognitive_map.out_mlp[-1].weight.grad.abs().sum() > 0
    if visual_cognitive:
        assert model.cognitive_map.visual_proj[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.eval()
    inference = {**batch, "vision_latents": batch["video_latents"][:, :, :1], "num_inference_steps": 2}
    condition = model.build_understander_condition(**inference)["understander_condition"]
    expected_mask = torch.ones_like(ids)
    expected_mask[:, geometry_start + 1] = 0
    torch.testing.assert_close(condition["und_pad_mask"], expected_mask)
    baseline_cache = condition["und_kv_cache"]
    assert all(not tensor.requires_grad for pair in baseline_cache for tensor in pair)
    assert all(parameter.grad is None for parameter in model.parameters())
    changed_inputs = ["geometry_memory_pixel_values", "visual_memory_pose_delta"]
    if visual_cognitive:
        changed_inputs.append("visual_memory_pixel_values_videos")
    for key in changed_inputs:
        changed = model.build_understander_condition(**{**inference, key: torch.randn_like(inference[key])})["understander_condition"]
        assert any(not torch.equal(left, right) for pair, changed_pair in zip(baseline_cache, changed["und_kv_cache"], strict=True)
                   for left, right in zip(pair, changed_pair, strict=True))
    result = model.generate_policy_action(condition)
    assert torch.isfinite(result["action_pred"]).all()
    with pytest.raises(ValueError, match="span length must match token count"):
        model.build_understander_condition(**{**inference, "geometry_token_spans": torch.tensor([[geometry_start, geometry_start + 1]])})


@pytest.mark.parametrize("backend,vit_enabled", [
    (None, False),
    ("qwen3_vl", False),
    ("qwen3_vl", True),
    ("qwen3_5", False),
    ("qwen3_5", True),
])
def test_native_understander_roundtrip_uses_shared_backend(backend, vit_enabled) -> None:
    config = VideoActionFlowConfig(
        understander_backend=backend,
        understander_vit_enabled=vit_enabled,
        image_pad_token_id=120 if vit_enabled else None,
    )
    restored = VideoActionFlowConfig.from_dict(config.to_dict())
    assert restored.understander_backend == backend
    assert restored.understander_vit_enabled == vit_enabled
    assert restored.image_pad_token_id == (120 if vit_enabled else None)


@pytest.mark.parametrize("field", ["transformer_cfg", "vae_config", "latent_action"])
def test_native_video_config_rejects_nested_retired_fields(field) -> None:
    with pytest.raises(ValueError, match="Retired internal model field"):
        VideoActionFlowConfig(**{field: {"cosmos3_vision_frames_per_block": 3}})
