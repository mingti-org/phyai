"""CPU contracts for one architecture host with real generator execution."""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchFeature, Gemma3Config

from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from enactive.modeling.models.layerwise.video_action_flow.model import VideoActionFlowCore
from enactive.modeling.models.layerwise.components import resolve_generator_core_spec
from enactive.modeling.models.layerwise.config import LayerwiseConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.init_export import build_action_flow_config_dict


def test_graph_flow_draws_keep_fp32_through_fsdp_input_cast():
    from torch.distributed.utils import _cast_forward_inputs

    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
    from enactive.modeling.models.layerwise.action_flow.runtime import build_cuda_graph_training_preparer

    noise = torch.tensor([[[0.1234567]]], dtype=torch.float32)
    time = torch.tensor([0.3456789], dtype=torch.float32)
    flow = SimpleNamespace(
        use_abs_loss=False,
        generator_memory=None,
        config=SimpleNamespace(training_noise_std=1.0, rtc_training_max_delay_steps=0),
        sample_noise=lambda *args, **kwargs: noise,
        sample_time=lambda *args, **kwargs: time,
    )
    model = SimpleNamespace(
        generator=SimpleNamespace(flow_model=flow),
        understander_backend=SimpleNamespace(name="paligemma"),
        config=SimpleNamespace(visual_memory={"type": "native"}),
        _discrete_action_classifier=lambda: None,
        _forward_vla_inner=lambda **kwargs: (kwargs["noise"], kwargs["flow_time"]),
    )
    prepare = build_cuda_graph_training_preparer(model, prefix_length=4)
    payload = prepare(
        {
            "input_ids": torch.tensor([[12, 13]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.bool),
            "compute_lm_loss": False,
            "action_input": BatchFeature({"action": torch.zeros_like(noise)}),
        }
    )
    assert payload["input_ids"].tolist() == [[12, 13, 0, 0]]
    assert payload["attention_mask"].tolist() == [[True, True, False, False]]
    _, cast_payload = _cast_forward_inputs(torch.bfloat16, **payload)
    actual_noise, actual_time = ActionFlowCore.forward(model, **cast_payload)
    torch.testing.assert_close(actual_noise, noise, atol=0, rtol=0)
    torch.testing.assert_close(actual_time, time, atol=0, rtol=0)


@pytest.mark.parametrize("hidden_size", [24, 32])
def test_qwen3_attention_projection_width_is_independent_of_hidden_size(hidden_size, tmp_path):
    from transformers import Qwen3VLConfig
    from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLBackend

    vlm = Qwen3VLConfig(
        text_config={
            "vocab_size": 128, "hidden_size": hidden_size, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "out_hidden_size": hidden_size,
            "intermediate_size": 32, "num_heads": 4, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2,
            "num_position_embeddings": 16, "deepstack_visual_indexes": [],
        },
    )
    config = LayerwiseConfig(**Qwen3VLBackend().build_action_flow_config_dict(
        vlm_config=vlm, vlm_path=str(tmp_path), torch_dtype=torch.float32,
        device="cpu", action_dim=4, action_horizon=2,
        vlm_attn_implementation="sdpa", generator_hidden_size=16, generator_intermediate_size=32,
    ))
    model = LayerwiseModel(config)
    layer = model.understander.model.language_model.layers[0]
    assert layer.self_attn.q_proj.weight.shape == (32, hidden_size)
    assert layer.self_attn.o_proj.weight.shape == (hidden_size, 32)
    output = model(**_batch("action_flow"))
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert layer.self_attn.q_proj.weight.grad is not None


@pytest.mark.parametrize("backend_name", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("freeze_visual", [False, True])
def test_cognitive_map_reads_real_history_frames_for_every_backend(backend_name, freeze_visual):
    from enactive.modeling.components.cognitive_map import build_cognitive_map_encoder, normalize_cognitive_map_config
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
    from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm

    torch.manual_seed(302)
    backend, source, _ids, current_visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    source.eval()
    cfg = normalize_cognitive_map_config(dict(
        type="slot_mlp", num_slots=3, num_tokens=2, hidden_dim=16, visual_dim=8,
        use_visual=True, use_pose=False, use_grid=False, freeze_visual_vit=freeze_visual,
    ))
    runtime = backend.create_understander_runtime(source)
    host = SimpleNamespace(config=SimpleNamespace(cognitive_map=cfg), understander=source,
                           understander_runtime=runtime)
    if "image_grid_thw" in current_visual:
        history = torch.randn(12, current_visual["pixel_values"].shape[-1])
        grid = torch.tensor([[3, 2, 2]])
        first_frame = slice(0, 4)
        current_frame = slice(8, 12)
    else:
        history = torch.randn(3, *current_visual["pixel_values"].shape[1:])
        grid = None
        first_frame = slice(0, 1)
        current_frame = slice(2, 3)

    def pool(pixels):
        return ActionFlowCore._pool_cognitive_map_visual_features(
            host, visual_memory_pixel_values_videos=pixels,
            visual_memory_video_grid_thw=grid, batch_size=1,
        )

    features = pool(history)
    assert features.shape == (1, 3, 32)
    assert features.requires_grad is not freeze_visual
    encoder = build_cognitive_map_encoder(cfg, und_hidden_size=32, visual_input_dim=32)
    pose = torch.zeros(1, 3, 4)
    original = encoder(pose_delta=pose, visual_features=features).tokens
    changed_history = history.clone()
    changed_history[first_frame] = torch.randn_like(changed_history[first_frame])
    changed = encoder(pose_delta=pose, visual_features=pool(changed_history)).tokens
    assert not torch.equal(original, changed)
    changed_current = history.clone()
    changed_current[current_frame] = torch.randn_like(changed_current[current_frame])
    only_current_changed = encoder(pose_delta=pose, visual_features=pool(changed_current)).tokens
    torch.testing.assert_close(original, only_current_changed, rtol=0, atol=0)
    (original * torch.randn_like(original)).sum().backward()
    visual_parameters = list(backend.visual_model(source).parameters())
    if freeze_visual:
        assert all(parameter.grad is None for parameter in visual_parameters)
    else:
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in visual_parameters)
    assert encoder.visual_proj[0].weight.grad.abs().sum() > 0
    assert pool(None) is None


@pytest.mark.parametrize("backend_name", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def test_cognitive_map_history_preserves_sample_and_view_axes(backend_name):
    from enactive.modeling.components.cognitive_map import pool_cognitive_map_visual_features
    from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm

    backend, source, _ids, current_visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    source.eval()
    host = backend.create_visual_memory_host()
    if "image_grid_thw" in current_visual:
        pixels = torch.randn(24, current_visual["pixel_values"].shape[-1])
        grid = torch.tensor([[3, 2, 2], [3, 2, 2]])
    else:
        pixels = torch.randn(1, 2, 3, *current_visual["pixel_values"].shape[1:])
        grid = None
    args = dict(model=source, visual_memory_host=host, pixel_values_videos=pixels,
                video_grid_thw=grid, batch_size=2, sample_indices=torch.tensor([1]),
                view_indices=torch.tensor([[0, 1]]))
    pooled = pool_cognitive_map_visual_features({"enabled": True}, **args)
    assert pooled.shape == (2, 3, 32)
    assert torch.equal(pooled[0], torch.zeros_like(pooled[0]))
    with torch.no_grad():
        views = host.pooled_history_features(source, pixels, grid)
    torch.testing.assert_close(pooled[1], torch.stack(views).mean(0), rtol=0, atol=0)
    assert not torch.equal(pooled[1, 0], pooled[1, -1])
    assert pool_cognitive_map_visual_features({"enabled": True, "use_visual": False}, **args) is None
    with pytest.raises(ValueError, match="sample/view axes"):
        pool_cognitive_map_visual_features({"enabled": True}, **{**args, "view_indices": torch.tensor([[0]])})


class _LatentCodec(torch.nn.Module):
    """The tests supply already encoded latents; only codec lifecycle is used."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(latents_mean=[0] * 4, latents_std=[1] * 4)


@pytest.fixture
def core_config(request, tmp_path, monkeypatch):
    if request.param == "video_action_flow":
        monkeypatch.setattr(VideoActionFlowCore, "_build_vae", staticmethod(lambda config: _LatentCodec()))
        return LayerwiseConfig(
            generator_core="video_action_flow",
            transformer_cfg={
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "vocab_size": 128, "rope_scaling": {"mrope_section": [2, 1, 1]},
                "latent_channel": 4, "patch_latent_dim": 16,
            },
            vae_config={"z_dim": 4}, text_tokenizer_path="", action_dim=4,
            action_horizon=2, compute_dtype="float32", dtype="float32", domain_name="test",
        )
    vlm = Gemma3Config(
        text_config={
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "max_position_embeddings": 128,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 4, "image_size": 16, "patch_size": 8,
        },
        mm_tokens_per_image=4, boi_token_index=120, eoi_token_index=121, image_token_index=122,
    )
    return LayerwiseConfig(**build_action_flow_config_dict(
        vlm_config=vlm, vlm_path=str(tmp_path / "no-external-weights"),
        torch_dtype=torch.float32, device="cpu", action_dim=4, action_horizon=2,
        generator_hidden_size=16, generator_intermediate_size=48, understander_backend="gemma3",
    ))


def _batch(generator_core):
    common = {
        "input_ids": torch.tensor([[3, 4, 5]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.tensor([[-100, 4, 5]]),
    }
    if generator_core == "video_action_flow":
        return {**common, "actions": torch.randn(1, 2, 4), "video_latents": torch.randn(1, 4, 2, 2, 2),
                "state": torch.randn(1, 1, 64)}
    return {
        **common,
        "action_input": BatchFeature({
            "action": torch.randn(1, 2, 4), "action_mask": torch.ones(1, 2, 4),
            "state": torch.randn(1, 1, 64),
        }),
        "noise": torch.zeros(1, 2, 4), "time": torch.tensor([0.5]),
    }


@pytest.mark.parametrize("core_config", ["action_flow", "video_action_flow"], indirect=True)
def test_registered_cores_use_one_model_with_real_forward_and_backward(core_config):
    torch.manual_seed(37)
    model = LayerwiseModel(core_config)
    assert type(model) is LayerwiseModel
    assert not isinstance(model._execution, torch.nn.Module)
    namespaces = {key.split(".")[0] for key in model.state_dict()}
    assert {"understander", "generator"} <= namespaces
    assert namespaces <= {"understander", "generator", "vae"}
    spec = resolve_generator_core_spec(core_config)
    assert model.supported_generator_attention_layouts == spec.generator_attention.layouts
    assert model.supported_generator_visibility_modes == spec.generator_attention.visibility_modes
    if core_config.generator_core == "action_flow":
        assert {"input_ids", "attention_mask", "action_input", "noise", "time"} <= model.forward_input_names

    outputs = model(**_batch(core_config.generator_core))
    assert torch.isfinite(outputs["loss"])
    assert outputs["loss_action"] > 0
    assert outputs["loss_lm"] > 0
    outputs["loss"].backward()
    for stream in (model.understander, model.generator):
        gradients = [p.grad for p in stream.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) > 0 for g in gradients)


@pytest.mark.parametrize("core_config", ["action_flow", "video_action_flow"], indirect=True)
@pytest.mark.parametrize("last_n", [0, 1, 2])
def test_shared_trainer_builder_routes_real_core_gradients(core_config, tmp_path, last_n):
    from transformers import TrainingArguments
    from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
    from enactive.training.sft.train_builder import _create_vla_trainer

    torch.manual_seed(71)
    model = LayerwiseModel(core_config)
    # Fresh zero residual gates can block all action gradients into the prefix.
    # Use nonzero generator matrices to exercise routing after training begins.
    with torch.no_grad():
        for parameter in model.generator.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0, 0.02)
    reference = deepcopy(model)
    batch = _batch(core_config.generator_core)
    trainer, _ = _create_vla_trainer(
        model=model, model_args=SimpleNamespace(),
        runtime_args=SimpleNamespace(understander_action_grad_last_n_layers=last_n),
        data_args=SimpleNamespace(),
        training_args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[], disable_tqdm=True),
        vla_build=SimpleNamespace(train_dataset=None, eval_dataset=None, checkpoint_norm_stats=None, norm_stats=None),
        collator=None, action_tokenizer=None, metadata_payload={"metadata": {}, "manifest": {}},
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision="fp32", parameter_precision="fp32", optimizer_precision="fp32",
            train_diagnostics_grad_coverage_steps=0,
        ),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=1.7, language_loss_weight=0.3, reweight_action_loss=True,
        ),
        model_forward_kwargs={"compute_lm_loss": True},
    )
    trainer.current_gradient_accumulation_steps = 1
    torch.manual_seed(83)
    trainer.training_step(model, batch, num_items_in_batch=torch.tensor(2))

    # Compute each objective's gradient independently, without the production router.
    reference.train()
    torch.manual_seed(83)
    outputs = reference(**batch)
    parameters = dict(reference.named_parameters())
    trainable = {name: p for name, p in parameters.items() if p.requires_grad}
    action_gradients = torch.autograd.grad(
        1.7 * outputs["loss_action"], tuple(trainable.values()), retain_graph=True, allow_unused=True,
    )
    remainder_gradients = torch.autograd.grad(
        outputs["loss"] - outputs["loss_action"] - 0.7 * outputs["loss_lm"],
        tuple(trainable.values()), allow_unused=True,
    )
    layers = (reference.understander.layers if core_config.generator_core == "video_action_flow"
              else reference.understander.model.language_model.layers)
    allowed = {id(p) for layer in list(layers)[len(layers) - last_n:] for p in layer.parameters()}
    actual_parameters = dict(model.named_parameters())
    routed_nonzero = 0
    for (name, parameter), action, remainder in zip(trainable.items(), action_gradients, remainder_gradients):
        if action is None and remainder is None:
            assert actual_parameters[name].grad is None
            continue
        expected = torch.zeros_like(parameter) if remainder is None else remainder
        if action is not None and (not name.startswith("understander.") or id(parameter) in allowed):
            expected = expected + action
            if name.startswith("understander.") and action.abs().sum() > 0:
                routed_nonzero += 1
        torch.testing.assert_close(actual_parameters[name].grad, expected, atol=2e-6, rtol=2e-4, msg=name)
    if last_n:
        assert routed_nonzero > 0


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_action_gradient_routing_keeps_visual_encoder_out_of_text_decoder_tail(core):
    from enactive.training.sft.model_wiring import UnderstanderActionGradientRouter
    from tools.ci.test_layerwise_physical_history import _case

    model, inputs = _case(core, "paligemma", 1)
    with torch.no_grad():
        for parameter in model.generator.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0, 0.02)
    model.train()
    torch.manual_seed(99)
    model(**inputs)["loss_action"].backward()
    original = {id(p): p.grad.clone() for p in model.understander.parameters() if p.grad is not None}
    visual = model._get_understander_visual_module()
    assert visual is not None
    assert any(id(p) in original and original[id(p)].abs().sum() > 0 for p in visual.parameters())
    layers = model.get_understander_decoder_layers()
    model.zero_grad(set_to_none=True)
    router = UnderstanderActionGradientRouter(model, last_n_layers=len(layers) + 1)
    torch.manual_seed(99)
    loss = model(**inputs)["loss_action"]
    router.backward(
        accelerator=SimpleNamespace(backward=lambda value, **kwargs: value.backward(**kwargs)),
        total_loss=loss, component_loss=loss, component_weight=1.0, gradient_accumulation_steps=1,
    )
    for parameter in visual.parameters():
        assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
    for layer in layers:
        for parameter in layer.parameters():
            if id(parameter) in original:
                torch.testing.assert_close(parameter.grad, original[id(parameter)], atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("core_config", ["action_flow", "video_action_flow"], indirect=True)
def test_component_checkpoint_roundtrip_preserves_weights_and_forward(core_config, tmp_path):
    torch.manual_seed(19)
    model = LayerwiseModel(core_config).eval()
    batch = _batch(core_config.generator_core)
    path = tmp_path / "policy"
    model.save_pretrained(path)
    payload = json.loads((path / "config.json").read_text())
    assert payload["model_type"] == "layerwise"
    assert payload["generator_core"] == core_config.generator_core
    assert not {"architecture_family", "variant", "model_family", "model_mode"} & payload.keys()
    restored = LayerwiseModel.from_pretrained(path, torch_dtype="auto").eval()
    assert type(restored) is type(model)
    assert restored.config.generator_core == core_config.generator_core
    assert model.state_dict().keys() == restored.state_dict().keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, restored.state_dict()[name], rtol=0, atol=0)
    torch.manual_seed(53)
    expected = model(**batch)
    torch.manual_seed(53)
    actual = restored(**batch)
    for name in ("loss", "loss_action", "loss_lm"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("core_config", ["action_flow"], indirect=True)
@pytest.mark.parametrize("missing", [
    "action_min", "action_max", "traj_min", "traj_max", "_abs_loss_scale_buf", "_abs_scale_step_buf",
])
def test_native_action_checkpoint_rejects_missing_training_state(core_config, tmp_path, missing):
    from safetensors.torch import load_file, save_file

    model = LayerwiseModel(core_config)
    model.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(str(path))
    del state[f"generator.flow_model.{missing}"]
    save_file(state, str(path), metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match=missing):
        LayerwiseModel.from_pretrained(tmp_path, torch_dtype="auto")


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_config_codec_and_capabilities_are_selected_before_model_construction(core, tmp_path):
    config = LayerwiseConfig(generator_core=core)
    config.save_pretrained(tmp_path)
    restored = LayerwiseConfig.from_pretrained(tmp_path)
    assert type(restored) is type(config)
    assert restored.to_dict()["model_type"] == "layerwise"
    spec = resolve_generator_core_spec(restored)
    assert spec.capabilities.supports_action_prefix_conditioning == (core == "action_flow")
    assert spec.supports_action_horizon_retarget == (core == "action_flow")
    assert spec.training_input_strategy == {
        "action_flow": "conditioned_vla", "video_action_flow": "model_ready",
    }[core]


def test_config_rejects_missing_unknown_and_mismatched_components():
    with pytest.raises(ValueError, match="explicit generator_core"):
        LayerwiseConfig.from_dict({"model_type": "layerwise"})
    with pytest.raises(ValueError, match="Unknown generator_core"):
        LayerwiseConfig(generator_core="pi")
    with pytest.raises(ValueError, match="requires generator_core"):
        ActionFlowConfig(generator_core="video_action_flow")
    with pytest.raises(ValueError, match="requires generator_core"):
        VideoActionFlowConfig(generator_core="action_flow")
    config = LayerwiseConfig(generator_core="action_flow")
    config.generator_core = "video_action_flow"
    with pytest.raises(ValueError, match="requires generator_core"):
        config.to_dict()


def test_horizon_retarget_is_a_component_capability():
    action = LayerwiseConfig(generator_core="action_flow", action_horizon=2)
    LayerwiseModel.apply_training_action_horizon_contract(action, action_horizon=3)
    assert action.action_horizon == action.dit_config["generator_cfg"]["action_horizon"] == 3
    video_action = LayerwiseConfig(generator_core="video_action_flow", action_horizon=2)
    with pytest.raises(ValueError, match="does not support"):
        LayerwiseModel.apply_training_action_horizon_contract(video_action, action_horizon=3)


@pytest.mark.parametrize("core_config", ["action_flow", "video_action_flow"], indirect=True)
def test_shared_trainer_keeps_component_inputs_and_updates_weights(core_config, tmp_path):
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from enactive.training.sft.runtime_config import LossRuntimeConfig

    torch.manual_seed(73)
    model = LayerwiseModel(core_config)
    batch = _batch(core_config.generator_core)
    before = {name: tensor.clone() for name, tensor in model.generator.state_dict().items()}
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path / "train"), use_cpu=True, report_to=[],
            max_steps=1, per_device_train_batch_size=1, save_strategy="no",
            logging_strategy="no", disable_tqdm=True, remove_unused_columns=False,
            learning_rate=1e-3,
        ),
        train_dataset=[batch],
        data_collator=lambda samples: samples[0],
        loss_runtime_config=LossRuntimeConfig(action_loss_weight=1.0, language_loss_weight=1.0),
        model_forward_kwargs={"compute_lm_loss": True, "return_lm_statistics": True},
        filter_forward_inputs=core_config.generator_core == "action_flow",
    )
    result = trainer.train()
    assert result.global_step == 1
    assert any(not torch.equal(tensor, model.generator.state_dict()[name]) for name, tensor in before.items())


@pytest.mark.parametrize("core_config", ["action_flow", "video_action_flow"], indirect=True)
def test_gradient_checkpointing_uses_selected_core_without_changing_namespace(core_config):
    model = LayerwiseModel(core_config)
    keys = set(model.state_dict())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert any(getattr(module, "gradient_checkpointing", False) for module in model.modules())
    output = model(**_batch(core_config.generator_core))
    output["loss"].backward()
    model.gradient_checkpointing_disable()
    assert not any(getattr(module, "gradient_checkpointing", False) for module in model.modules())
    assert set(model.state_dict()) == keys


@pytest.mark.parametrize("core_config", ["video_action_flow"], indirect=True)
@pytest.mark.parametrize("enabled,understander,generator", [
    (False, True, True), (True, False, False),
    (True, True, False), (True, False, True), (True, True, True),
])
def test_video_action_training_policy_replaces_checkpointing_state(core_config, enabled, understander, generator, monkeypatch):
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.modeling.models.layerwise.video_action_flow import mot

    checkpoint_calls = []
    checkpoint = mot.checkpoint

    def record_checkpoint(*args, **kwargs):
        checkpoint_calls.append(kwargs)
        return checkpoint(*args, **kwargs)

    monkeypatch.setattr(mot, "checkpoint", record_checkpoint)

    model = LayerwiseModel(core_config)
    model.configure_training(ModelTrainingPolicy(use_gradient_checkpointing=True))
    model.configure_training(ModelTrainingPolicy(
        use_gradient_checkpointing=enabled,
        gradient_checkpointing_understander=understander,
        gradient_checkpointing_generator=generator,
        tune_understander=False,
        tune_generator=True,
    ))
    # The two MoT streams share one layer replay unit.
    active = enabled and (understander or generator)
    assert model.understander.gradient_checkpointing is active
    outputs = model(**_batch(core_config.generator_core))
    outputs["loss"].backward()
    assert bool(checkpoint_calls) is active
    assert all(call["use_reentrant"] is False for call in checkpoint_calls)
    assert any(p.grad is not None and p.grad.count_nonzero() for p in model.generator.parameters())
    assert all(p.requires_grad for p in model.generator.parameters())
    assert not any(p.requires_grad for p in model.understander.parameters())
    assert not any(p.requires_grad for p in model.vae.parameters())
    assert not model.vae.training


@pytest.mark.parametrize("core_config", ["action_flow"], indirect=True)
def test_shared_trainer_evaluates_labels_declared_by_execution_core(core_config, tmp_path):
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from enactive.training.sft.runtime_config import LossRuntimeConfig

    model = LayerwiseModel(core_config).eval()
    batch = _batch(core_config.generator_core)
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path / "eval"), use_cpu=True, report_to=[],
            per_device_eval_batch_size=1, disable_tqdm=True, remove_unused_columns=False,
        ),
        eval_dataset=[batch],
        data_collator=lambda samples: samples[0],
        loss_runtime_config=LossRuntimeConfig(
            reweight_action_loss=True, action_loss_weight=2.0, language_loss_weight=0.5,
        ),
        model_forward_kwargs={"compute_lm_loss": True},
        filter_forward_inputs=True,
    )
    with torch.no_grad():
        outputs = model(**batch)
    expected_loss = (2.0 * outputs["loss_action"] + 0.5 * outputs["loss_lm"]).item()
    metrics = trainer.evaluate()
    assert metrics["eval_loss"] == pytest.approx(expected_loss, rel=1e-5)
    assert metrics["eval_lm_valid_tokens"] == 2
