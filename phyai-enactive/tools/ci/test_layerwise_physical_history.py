"""Physical observation history reaches both layerwise cores through every VLM."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLWan

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from tools.ci.test_action_flow_ttt_backends import BACKENDS, _model_and_inputs
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm


def _case(core, backend_name, frames):
    torch.manual_seed(141)
    memory = {"type": "video_vit", "temporal_attention_every": 1, "temporal_attn_mode": "joint_causal",
              "pose_dim": 0, "output_mode": "current_only", "history": {
                  "num_frames": frames, "sampling": {"mode": "timestamp"}}}
    if core == "action_flow":
        model, inputs = _model_and_inputs(backend_name, memory=False)
        model.set_visual_memory_config(memory)
    else:
        backend, source, ids, visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
        vae = AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                              temperal_downsample=[], latents_mean=[0.] * 4, latents_std=[1.] * 4)
        config = VideoActionFlowConfig(
            vlm_config=backend.build_vlm_config_dict(vlm_config=source.config, vlm_path=".",
                torch_dtype=torch.float32, device="cpu", attn_implementation="eager"),
            understander_backend=backend_name, understander_vit_enabled=True,
            transformer_cfg={"hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 2,
                             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                             "rope_scaling": {"mrope_section": [2, 1, 1]}, "vocab_size": 128},
            vae_config=dict(vae.config), text_tokenizer_path="", action_dim=4, action_horizon=2,
            compute_dtype="float32", dtype="float32", max_state_dim=6, visual_memory=memory,
        )
        model = LayerwiseModel(config, _skip_component_loading=True)
        model.understander.vlm_model.load_state_dict(source.state_dict(), strict=False)
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), **visual,
                      state=torch.randn(1, 1, 6), actions=torch.randn(1, 2, 4),
                      video_latents=torch.randn(1, 4, 2, 2, 2))
    # Raw cameras use the same [B,V,T,C,H,W] layout for every vision backend.
    # The tiny Qwen tower has patch size 2/merge 2, while SigLIP uses patch 4.
    side = 4 if backend_name.startswith("qwen") else 8
    inputs.update(visual_memory_pixel_values_videos=torch.randn(1, 1, frames, 3, side, side),
                  visual_memory_video_grid_thw=torch.tensor([[[frames, 2, 2]]]),
                  visual_memory_view_indices=torch.tensor([[0]]),
                  visual_memory_frame_gaps=torch.arange(1-frames, 1, dtype=torch.float32).unsqueeze(0))
    inputs.update(compute_lm_loss=False, noise=torch.ones(1, 2, 4), time=torch.tensor([0.5]))
    if core == "video_action_flow":
        inputs["video_noise"] = torch.ones_like(inputs["video_latents"])
    return model, inputs


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("frames", [1, 3])
def test_physical_history_trains_and_changes_policy(core, backend, frames):
    model, inputs = _case(core, backend, frames)
    model.eval()
    output = model(**inputs)
    output["loss"].backward()
    temporal = [p.grad for name, p in model.named_parameters() if "temporal" in name and p.grad is not None]
    if frames > 1:
        assert temporal and any(value.abs().sum() > 0 for value in temporal)
    changed = deepcopy(inputs)
    changed["visual_memory_pixel_values_videos"][:, :, 0] += torch.randn_like(changed["visual_memory_pixel_values_videos"][:, :, 0])
    assert not torch.equal(output["loss"], model(**changed)["loss"])
    sampling = {key: value for key, value in inputs.items() if key not in {"noise", "time", "video_noise"}}
    if core == "video_action_flow":
        sampling["vision_latents"] = sampling.pop("video_latents")[:, :, :1]
    sampling.update(initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    predicted = model.get_action(**sampling)
    assert predicted["action_pred"].shape == (1, 2, 4)
    torch.testing.assert_close(predicted["action_pred"], model.get_action(**sampling)["action_pred"], rtol=0, atol=0)


def test_frame_sampled_physical_history_cannot_be_omitted_by_text_generation(monkeypatch):
    model, inputs = _case("action_flow", "paligemma", 3)
    model.config.visual_memory["history"]["sampling"] = {"mode": "frame_ebbinghaus", "k": 0}

    def forbidden_generation(**kwargs):
        pytest.fail("Physical history must be validated before generating labels")

    monkeypatch.setattr(model, "_generate_coord_sequences", forbidden_generation)
    with pytest.raises(ValueError, match="generated-label inference would omit history"):
        model.get_action(**inputs, infer_generate=True)


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_physical_history_collator_batch_and_checkpoint(core, backend, tmp_path):
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator

    model, sample = _case(core, backend, 3)
    model.eval()
    sample = {key: value for key, value in sample.items() if isinstance(value, torch.Tensor) or key == "action_input"}
    if core == "action_flow":
        action = sample.pop("action_input")
        sample.update(state=action["state"], actions=action["action"], action_mask=action["action_mask"])
    collator = VLACoTrainDataCollator(
        processor=None, target_dtype=torch.float32, model_ready_batch=True,
        training_batch_adapter=model.build_training_batch_adapter(compute_lm_loss=False),
        include_goal_text_labels=False, prompt_path="scripts/configs/prompts/cobot_joint_state_3view.py",
    )
    from enactive.core.common.training_rng import make_training_rng_key
    sample["sample_meta"] = {"training_rng_key": make_training_rng_key(
        training_seed=42, logical_epoch=0, component_name="physical-history", component_index=0,
        source_identity="sample:0", sampling_cycle=0)}
    second = deepcopy(sample)
    second["visual_memory_pixel_values_videos"] += 0.3
    batch = collator([sample, second])
    batch.update(compute_lm_loss=False, return_loss_per_sample=True)
    assert batch["visual_memory_pixel_values_videos"].shape[:3] == (2, 1, 3)
    result = model(**batch)
    assert result["loss_action_per_sample"].shape == (2,)
    result["loss"].backward()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32).eval()
    assert restored.config.visual_memory == model.config.visual_memory
    assert set(restored.state_dict()) == set(model.state_dict())
    torch.testing.assert_close(restored(**batch)["loss"], result["loss"], rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["qwen3_vl", "gemma3"])
def test_video_history_prefix_preserves_supervised_text(backend):
    model, inputs = _case("video_action_flow", backend, 3)
    inputs["compute_lm_loss"] = True
    inputs["labels"] = torch.full_like(inputs["input_ids"], -100)
    inputs["labels"][:, -2:] = inputs["input_ids"][:, -2:]
    inputs["und_ar_mask"] = torch.zeros_like(inputs["input_ids"])
    inputs["und_ar_mask"][:, -2:] = 1
    from enactive.modeling.models.layerwise.video_action_flow.runtime import prepare_mot_lm_labels
    labels = prepare_mot_lm_labels(model, inputs)
    assert len(labels) == 1 and labels[0].shape[-1] == inputs["input_ids"].shape[-1]
    expected = model._shift_lm_labels_for_und(
        input_ids=inputs["input_ids"], labels=inputs["labels"], attention_mask=inputs["attention_mask"],
    )
    torch.testing.assert_close(labels[0], expected)
    result = model(**inputs)
    assert result["loss_lm"] > 0
    result["loss"].backward()


@pytest.mark.parametrize("backend", BACKENDS)
def test_video_physical_history_batch_keeps_camera_and_sample_axes(backend):
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator

    model, sample = _case("video_action_flow", backend, 3)
    model.eval()
    sample["input_ids"] = sample["input_ids"].repeat(1, 2)
    sample["attention_mask"] = torch.ones_like(sample["input_ids"])
    sample["pixel_values"] = torch.cat((sample["pixel_values"], sample["pixel_values"] + 0.1))
    if "image_grid_thw" in sample:
        sample["image_grid_thw"] = sample["image_grid_thw"].repeat(2, 1)
    sample["visual_memory_pixel_values_videos"] = sample["visual_memory_pixel_values_videos"].repeat(1, 2, 1, 1, 1, 1)
    sample["visual_memory_video_grid_thw"] = sample["visual_memory_video_grid_thw"].repeat(1, 2, 1)
    sample["visual_memory_view_indices"] = torch.tensor([[1, 0]])
    sample["visual_memory_image_counts_per_sample"] = torch.tensor([2])
    second = deepcopy(sample)
    second["visual_memory_pixel_values_videos"][:, :, 0] += 1
    collator = VLACoTrainDataCollator(processor=None, target_dtype=torch.float32, model_ready_batch=True,
        prompt_path="scripts/configs/prompts/cobot_joint_state_3view.py", include_goal_text_labels=False,
        training_batch_adapter=model.build_training_batch_adapter(compute_lm_loss=False))
    batch = collator([sample, second])
    result = model(**batch, return_loss_per_sample=True)
    expected = torch.cat([model(**single, return_loss_per_sample=True)["loss_action_per_sample"] for single in (sample, second)])
    torch.testing.assert_close(result["loss_action_per_sample"], expected, rtol=1e-6, atol=1e-7)
    remapped = dict(batch, visual_memory_sample_indices=torch.tensor([1, 0]))
    for key in ("visual_memory_pixel_values_videos", "visual_memory_video_grid_thw", "visual_memory_view_indices"):
        remapped[key] = batch[key].flip(0)
    torch.testing.assert_close(model(**remapped, return_loss_per_sample=True)["loss_action_per_sample"],
                               expected, rtol=1e-6, atol=1e-7)
    result["loss"].backward()


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5"])
def test_packed_history_temporal_metadata_follows_memory_camera_groups(backend):
    model, inputs = _case("action_flow", backend, 3)
    from enactive.modeling.components.visual_memory import build_visual_memory_adapter
    memory = build_visual_memory_adapter(model.config.visual_memory, host=model.understander_runtime.visual_memory_host)
    raw = inputs["visual_memory_pixel_values_videos"].repeat(2, 2, 1, 1, 1, 1)
    raw[1] += 0.4
    gaps = torch.tensor([[-2., -1., 0.], [-20., -10., 0.]])
    kwargs = dict(
        visual_memory_pixel_values_videos=raw,
        visual_memory_video_grid_thw=torch.tensor([[[3, 2, 2]] * 2] * 2),
        visual_memory_frame_gaps=gaps,
        visual_memory_view_indices=torch.tensor([[0, 1], [0, 1]]),
        visual_memory_image_counts_per_sample=torch.tensor([2, 2]),
    )
    current = inputs["pixel_values"].repeat(4, 1)
    grid = inputs["image_grid_thw"].repeat(4, 1)
    baseline = memory.get_image_features(model.understander, current, grid, **kwargs)[0]
    kwargs.update(visual_memory_pixel_values_videos=raw.flip(0), visual_memory_frame_gaps=gaps.flip(0),
                  visual_memory_sample_indices=torch.tensor([1, 0]))
    remapped = memory.get_image_features(model.understander, current, grid, **kwargs)[0]
    for actual, expected in zip(remapped, baseline, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_physical_online_input_hooks_use_native_processors(core, backend, tmp_path):
    """Canonical observations reach real vision, history, state and VAE modules."""
    import numpy as np
    from transformers import Qwen2VLImageProcessor, SiglipImageProcessor

    model, template = _case(core, backend, 3)
    model.eval()
    side = 4 if backend.startswith("qwen") else 8
    state_dim = 64 if core == "action_flow" else 6
    image_processor = (Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2, do_resize=False)
                       if backend.startswith("qwen") else SiglipImageProcessor(size={"height": side, "width": side}))

    class Processor:
        def __init__(self):
            self.image_processor = image_processor

        def apply_chat_template(self, *_args, **_kwargs):
            return "move"

        def __call__(self, *, images, **kwargs):
            encoded = dict(self.image_processor(images=images[0], return_tensors="pt"))
            encoded.update(input_ids=template["input_ids"], attention_mask=template["attention_mask"])
            return encoded

    model.understander_processor = Processor()
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "images_then_instruction.py"}))
    model.config.policy_input = {"image_view_count": 1, "image_view_order": ["base"],
        "state_dim": state_dim, "model_state_dim": state_dim, "valid_action_dim": 4,
        "normalization_required": False,
        **({"generator_image_view": "base"} if core == "video_action_flow" else {})}
    metadata = model.configure_policy_input_runtime(checkpoint=tmp_path, manifest={}, num_inference_steps=2)
    assert metadata["policy_image_views"] == ["base"]
    rng = np.random.default_rng(611)
    frames = [rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8) for _ in range(3)]
    states = rng.normal(size=(3, state_dim)).astype(np.float32)
    request = dict(instruction="move", rgb_views={"base": frames[-1]}, proprio_state=states[-1],
        device=torch.device("cpu"), visual_memory_frames={"base": frames},
        visual_memory_frame_gaps=np.array([-2., -0.5, 0.], dtype=np.float32))
    inputs = model.build_policy_inputs(**request)
    expected_images = image_processor(images=frames, return_tensors="pt")["pixel_values"]
    torch.testing.assert_close(inputs["visual_memory_pixel_values_videos"].reshape_as(expected_images), expected_images)
    if core == "video_action_flow":
        assert "vision_latents" not in inputs
        torch.testing.assert_close(inputs["generator_images"][0, 0], torch.from_numpy(frames[-1]).permute(2, 0, 1))
    inputs["initial_noise"] = torch.ones(1, 2, 4)
    output = model.infer_policy(inputs)
    assert output["action_pred"].shape == (1, 2, 4)
    torch.testing.assert_close(output["action_pred"], model.infer_policy(inputs)["action_pred"], rtol=0, atol=0)
    decoded = model.decode_policy_actions(output, proprio_state=states[-1])
    assert decoded.shape == (2, 4) and np.isfinite(decoded).all()
    with pytest.raises(ValueError, match="Historical proprio"):
        model.build_policy_inputs(**request, visual_memory_states=states)
    assert model.config.to_dict()["policy_input"] == model.config.policy_input


def test_generic_policy_contract_preserves_chunk_anchor_in_decode_and_rtc(tmp_path):
    import numpy as np
    from enactive.core.common.joint_action import JointPositionActionContract
    from enactive.modeling.models.common.policy_runtime import (
        configure_default_policy_input_runtime, decode_default_policy_actions, encode_default_policy_action_prefix,
    )

    normalizer = {key: {"q01": [-2., 0., 0., 0.], "q99": [2., 1., 0., 0.],
                       "valid_dim": 2, "normalization_type": "bounds"}
                  for key in ("state", "action")}
    (tmp_path / "normalization.json").write_text(json.dumps(normalizer))
    joint = JointPositionActionContract(2, "chunk_anchor", (True, False))
    metadata = {"joint_position": {"modalities": {"action": {"joint_position": joint.action_metadata()}}}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "images_then_instruction.py"}))
    model = SimpleNamespace(understander_processor=object(), config=SimpleNamespace(
        action_horizon=2,
        dit_config={"generator_cfg": {"action_dim": 4}}, policy_input={"image_view_count": 1,
            "image_view_order": ["base"], "state_dim": 2, "model_state_dim": 4, "valid_action_dim": 2}))
    result = configure_default_policy_input_runtime(model, checkpoint=tmp_path,
        manifest={"normalization_file": "normalization.json", "metadata_file": "metadata.json"}, num_inference_steps=2)
    assert result["joint_delta_mask"] == [True, False]
    proprio = np.array([1., .5], dtype=np.float32)
    target = np.array([[1.4, .8], [.6, .2]], dtype=np.float32)
    encoded = encode_default_policy_action_prefix(model, target, proprio_state=proprio, device=torch.device("cpu"))
    assert encoded.shape == (1, 2, 4) and torch.count_nonzero(encoded[..., 2:]) == 0
    np.testing.assert_allclose(encoded[0, :, :2], [[.2, .6], [-.2, -.6]], atol=1e-6)
    for width in (2, 3, 4):
        decoded = decode_default_policy_actions(
            model, {"action_pred_full": encoded[..., :width]}, proprio_state=proprio
        )
        np.testing.assert_allclose(decoded, target, atol=1e-6)
    with pytest.raises(ValueError, match="requires proprio_state"):
        encode_default_policy_action_prefix(model, target, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="requires proprio_state"):
        decode_default_policy_actions(model, {"action_pred_full": encoded}, proprio_state=None)


def test_video_online_loads_checkpoint_local_processor(tmp_path):
    import numpy as np
    from transformers import Gemma3ImageProcessor, Gemma3Processor
    from tools.ci.test_pi_gemma3_backend import _write_tiny_gemma3_processor_assets

    template, _ = _case("video_action_flow", "gemma3", 3)
    config = deepcopy(template.config)
    # These are the actual token IDs in the checkpoint-local tokenizer fixture.
    config.vlm_config["vl_config"].update(image_token_index=122, boi_token_index=120, eoi_token_index=121)
    config.image_pad_token_id = 122
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "images_then_instruction.py"}))
    config.policy_input = {"image_view_count": 1, "image_view_order": ["base"], "generator_image_view": "base",
        "state_dim": 6, "model_state_dim": 6, "valid_action_dim": 4, "normalization_required": False}
    model = LayerwiseModel(config, _skip_component_loading=True).eval()
    _write_tiny_gemma3_processor_assets(tmp_path)
    Gemma3ImageProcessor(size={"height": 8, "width": 8}, do_pan_and_scan=False).save_pretrained(tmp_path)
    model.configure_policy_input_runtime(checkpoint=tmp_path, manifest={}, num_inference_steps=2)
    assert isinstance(model.understander_processor, Gemma3Processor)
    image = np.ones((8, 8, 3), dtype=np.uint8)
    inputs = model.build_policy_inputs(instruction="move", rgb_views={"base": image},
        proprio_state=np.zeros(6, dtype=np.float32), device=torch.device("cpu"),
        visual_memory_frames={"base": [image] * 3},
        visual_memory_frame_gaps=np.array([-2., -1., 0.], dtype=np.float32))
    inputs["initial_noise"] = torch.ones(1, 2, 4)
    output = model.infer_policy(inputs)
    assert output["action_pred"].shape == (1, 2, 4) and torch.isfinite(output["action_pred"]).all()


def test_shared_policy_condition_inputs_do_not_leak_into_native_text_generation(monkeypatch):
    model, inputs = _model_and_inputs("qwen3_vl", memory=False)
    model.eval()
    model.understander_processor = SimpleNamespace(tokenizer=SimpleNamespace(
        eos_token_id=1, pad_token_id=0, convert_tokens_to_ids=lambda _: 1,
        batch_decode=lambda tokens, **kwargs: ["0 0 0"] * len(tokens)))
    monkeypatch.setattr(model, "_load_prompt_config", lambda: None)
    native_generate = model.understander.generate
    calls = []

    def generate(**kwargs):
        assert not {"generator_images", "action_input", "generator_state", "understander_state", "num_inference_steps"}.intersection(kwargs)
        calls.append(kwargs)
        return native_generate(**{**kwargs, "max_new_tokens": 1})

    monkeypatch.setattr(model.understander, "generate", generate)
    result = model.get_action(**inputs, generator_images=torch.ones(1, 1, 3, 4, 4), infer_generate=True,
                             initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    assert len(calls) == 1 and result["action_pred"].shape == (1, 2, 4)


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_online_history_preserves_current_state_width_default(core, tmp_path):
    import numpy as np
    from transformers import Qwen2VLImageProcessor

    template, _ = _case(core, "qwen3_vl", 3)
    config = deepcopy(template.config)
    config.policy_input = {"image_view_count": 1, "image_view_order": ["base"],
        "state_dim": 14, "valid_action_dim": 4, "normalization_required": False,
        **({"generator_image_view": "base"} if core == "video_action_flow" else {})}
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "images_then_instruction.py"}))
    if core == "action_flow":
        config.dit_config["generator_cfg"]["max_state_dim"] = 14
    else:
        config.max_state_dim = 14
    model = LayerwiseModel(config, _skip_component_loading=True).eval()

    class Processor:
        image_processor = Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2, do_resize=False)

        def apply_chat_template(self, *_args, **_kwargs):
            return "move"

        def __call__(self, *, images, **kwargs):
            encoded = dict(self.image_processor(images=images[0], return_tensors="pt"))
            ids = torch.tensor([[118, 120, 119, 2, 3, 4]])
            return {**encoded, "input_ids": ids, "attention_mask": torch.ones_like(ids)}

    model.understander_processor = Processor()
    model.configure_policy_input_runtime(checkpoint=tmp_path, manifest={}, num_inference_steps=2)
    image = np.full((4, 4, 3), 64, dtype=np.uint8)
    state = np.arange(14, dtype=np.float32) / 14
    inputs = model.build_policy_inputs(instruction="move", rgb_views={"base": image},
        proprio_state=state, device=torch.device("cpu"), visual_memory_frames={"base": [image] * 3},
        visual_memory_frame_gaps=np.array([-2., -1., 0.], dtype=np.float32))
    output = model.infer_policy({**inputs, "initial_noise": torch.ones(1, 2, 4)})
    assert output["action_pred"].shape == (1, 2, 4) and torch.isfinite(output["action_pred"]).all()


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_historical_proprio_payload_is_rejected(core):
    model, inputs = _case(core, "gemma3", 3)
    assert not any("visual_memory_state_proj" in name for name, _ in model.named_parameters())
    inputs["visual_memory_states"] = torch.zeros(1, 3, 32)
    with pytest.raises(ValueError, match="Historical proprio"):
        model(**inputs)
