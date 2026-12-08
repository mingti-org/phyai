"""Prompt consumers retain short history and dispatch the selected ViT output mode."""

from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.components.visual_memory.video_vit import VideoVitVisualMemoryAdapter
from enactive.evaluation.open_loop.input_building import build_default_prompts
from enactive.evaluation.open_loop.types import BatchSamples
from enactive.core.prompt.adapters import PromptAdapter
from enactive.core.prompt.config import load_prompt_module
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from tools.ci.test_gradient_checkpointing_contract import _model


PROMPT = "scripts/configs/prompts/nothink.py"


class PatchProcessor:
    """Keep supplied tiny Qwen patches intact while recording the actual media layout."""

    def apply_chat_template(self, conversation, **kwargs):
        return "go"

    def __call__(self, *, text, images=None, videos=None, **kwargs):
        inputs = {"input_ids": torch.ones(len(text), 1, dtype=torch.long),
                  "attention_mask": torch.ones(len(text), 1, dtype=torch.long)}
        if images and any(images):
            flattened = [frame for sample in images for frame in sample]
            inputs.update(pixel_values=torch.cat(flattened),
                          image_grid_thw=torch.tensor([[1, 2, 2]] * len(flattened)))
        if videos:
            inputs.update(pixel_values_videos=torch.cat([torch.cat(video) for video in videos]),
                          video_grid_thw=torch.tensor([[len(video), 2, 2] for video in videos]))
        return inputs


@pytest.mark.parametrize("output_mode", ["current_only", "full_tokens"])
@pytest.mark.parametrize("frame_count", [1, 2, 3])
def test_eval_prompt_dispatch_reaches_real_video_vit_features(output_mode, frame_count):
    wrapper, host = _model("joint_causal", output_mode=output_mode)
    vlm = wrapper.understander.eval()
    adapter = VideoVitVisualMemoryAdapter(wrapper.config.visual_memory, host=host)
    frames = [torch.randn(4, 24) for _ in range(frame_count)]
    prompt = load_prompt_module(PROMPT)
    rt = SimpleNamespace(model=wrapper, processor=PatchProcessor(), prompt_adapter=PromptAdapter(prompt),
                         device="cpu", state_input_mode="gen", context_sub_mode=None)

    def build(values):
        samples = BatchSamples([values], [[]], ["go"], [None], [])
        return build_default_prompts(rt, prompt, {}, samples, 1, len(values))

    inputs, memory, _ = build(frames)

    def image_features(inputs, memory):
        return adapter.get_image_features(vlm, inputs["pixel_values"], inputs["image_grid_thw"],
            visual_memory_pixel_values_videos=memory.get("pixel_values_videos"),
            visual_memory_video_grid_thw=memory.get("video_grid_thw"))[0]

    features = image_features(inputs, memory)
    assert torch.isfinite(torch.cat(features)).all()
    changed = [frames[0] + torch.randn_like(frames[0]), *frames[1:]]
    changed_inputs, changed_memory, _ = build(changed)
    if output_mode == "current_only":
        assert inputs["image_grid_thw"].shape == (1, 3)
        torch.testing.assert_close(memory["pixel_values_videos"], torch.cat(frames))
        assert not torch.equal(torch.cat(features), torch.cat(image_features(changed_inputs, changed_memory)))
    else:
        assert not memory
        if frame_count < 3:
            # A single history frame has no temporal neighbours; native images and
            # a one-frame video yield the same features. Both frames reach the LLM.
            assert len(features) == frame_count
            video, _ = host.video_vit_video_features(vlm, frames[0], torch.tensor([[1, 2, 2]]),
                                                    output_mode="full_tokens")
            torch.testing.assert_close(features[0], video[0], rtol=1e-5, atol=1e-7)
            assert not torch.equal(features[0], image_features(changed_inputs, changed_memory)[0])
        else:
            torch.testing.assert_close(inputs["pixel_values_videos"], torch.cat(frames[:-1]))
            video, _ = adapter.get_video_features(vlm, inputs["pixel_values_videos"], inputs["video_grid_thw"])
            changed_video, _ = adapter.get_video_features(vlm, changed_inputs["pixel_values_videos"],
                                                         changed_inputs["video_grid_thw"])
            assert video[0].shape[0] == frame_count - 1
            assert not torch.equal(video[0], changed_video[0])


@pytest.mark.parametrize("memory_type,output_mode", [
    ("native", "current_only"), ("video_vit", "current_only"), ("video_vit", "full_tokens"),
])
@pytest.mark.parametrize("frame_count", [1, 2, 3])
def test_training_and_eval_prompt_layouts_match_for_short_windows(memory_type, output_mode, frame_count):
    processor = PatchProcessor()
    collator = VLACoTrainDataCollator(processor=processor, prompt_path=PROMPT,
        include_goal_text_labels=False, state_input_mode="gen",
        current_image_only_when_video_mode=memory_type == "video_vit" and output_mode == "current_only")
    # Real frame conversion decides whether this is a video or multi-image input.
    batch = {"understander_images": torch.rand(1, frame_count, 3, 4, 4),
             "action_input": {"state": torch.zeros(1, 1, 4)}}
    images, videos, sequences, views = collator._prepare_understander_frames(batch, [])
    _, _, train_images, train_videos, train_memory, _ = collator._build_prompt_texts(
        batch, ["go"], images, videos, sequences, views, [""], [{}], None, None, [False])
    frames = list(sequences[0]) + [images[0]] if sequences is not None else (
        list(videos[0]) if videos is not None else [images[0]])
    from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes
    config = SimpleNamespace(visual_memory={"type": memory_type, "output_mode": output_mode})
    modes = resolve_visual_memory_modes(config, num_understander_frames=frame_count)
    rendered = collator.prompt_adapter.render_sample(processor=processor, instruction="go", frames=frames,
        use_video_mode=modes.use_video_mode, current_image_only=modes.use_video_vit_memory, inference=True)
    assert len(train_images[0]) == len(rendered.images)
    assert len(train_videos) == len(rendered.videos)
    for actual, expected in zip(train_images[0], rendered.images, strict=True):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(train_videos, rendered.videos, strict=True):
        torch.testing.assert_close(torch.stack(actual), torch.stack(expected))
    if modes.use_video_vit_memory:
        torch.testing.assert_close(torch.stack(train_memory[0]), torch.stack(frames))
    else:
        assert not train_memory


@pytest.mark.parametrize("backend_name", ["qwen3_vl", "qwen3_5"])
@pytest.mark.parametrize("native_forward", [False, True])
@pytest.mark.parametrize("current_image", [False, True])
def test_full_token_context_aligns_pose_and_gaps_to_actual_video(
    backend_name, native_forward, current_image, monkeypatch,
):
    from enactive.modeling.components.vlm.context import UnderstanderRuntime
    from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm

    backend, model, _, image = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    runtime = UnderstanderRuntime(model.eval(), backend, visual_memory={
        "type": "video_vit", "output_mode": "full_tokens", "temporal_attn_mode": "joint_causal",
        "temporal_attention_every": 1, "pose_dim": 4,
    })
    runtime.prepare_model()
    ids = torch.tensor([[121, 121, 121, 121, 120 if current_image else 2]])
    pixels = torch.randn(16, 24)
    grid = torch.tensor([[4, 2, 2]])
    gaps = torch.tensor([[-9., -6., -2., -1., 0.]])
    poses = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4) / 10
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
        position_ids=torch.zeros(3, 1, ids.shape[1], dtype=torch.long),
        pixel_values_videos=pixels, video_grid_thw=grid,
        visual_memory_pose_delta=poses, visual_memory_frame_gaps=gaps)
    if current_image:
        inputs.update(image)
    else:
        inputs.update(visual_memory_pose_delta=poses[:, :-1], visual_memory_frame_gaps=gaps[:, :-1])
    host = runtime.visual_memory_host
    original = host.video_vit_video_features
    expected, _ = original(model, pixels, grid, output_mode="full_tokens",
                           pose_delta=poses[:, :-1], frame_gaps=gaps[:, :-1])
    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "video_vit_video_features", record)

    def run():
        if native_forward:
            runtime.enable_native_visual_memory()
            with runtime.native_visual_memory(**inputs):
                return torch.cat(runtime._native_visual_owner().get_video_features(pixels, grid)[0])
        return runtime.build_context(**inputs)["inputs_embeds"][0, :4]

    actual = run()
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(seen[-1]["pose_delta"]), poses[:, :-1])
    torch.testing.assert_close(torch.stack(seen[-1]["frame_gaps"]), gaps[:, :-1])
    if current_image:
        # Metadata attached to the separate current image cannot change history
        # video features; all public consumers share this context owner.
        inputs["visual_memory_pose_delta"] = poses.clone()
        inputs["visual_memory_pose_delta"][:, -1] += 100
        inputs["visual_memory_frame_gaps"] = gaps.clone()
        inputs["visual_memory_frame_gaps"][:, -1] = 100
        torch.testing.assert_close(run(), actual, rtol=0, atol=0)


@pytest.mark.parametrize("native_forward", [False, True])
def test_full_token_mixed_batch_keeps_video_only_metadata_and_skips_image_only_rows(native_forward, monkeypatch):
    from enactive.modeling.components.vlm.context import UnderstanderRuntime
    from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm

    backend, model, _, image = native_video_vlm.__wrapped__(SimpleNamespace(param="qwen3_vl"))
    runtime = UnderstanderRuntime(model.eval(), backend, visual_memory={
        "type": "video_vit", "output_mode": "full_tokens", "temporal_attn_mode": "joint_causal",
        "temporal_attention_every": 1, "pose_dim": 4,
    })
    runtime.prepare_model()
    ids = torch.tensor([[120, 2, 2, 2, 2], [121, 121, 121, 121, 121], [121, 121, 121, 121, 120]])
    pixels, grid = torch.randn(36, 24), torch.tensor([[5, 2, 2], [4, 2, 2]])
    poses = torch.arange(60, dtype=torch.float32).reshape(3, 5, 4) / 10
    gaps = torch.tensor([[-99., -80., -50., -40., 0.], [-20., -17., -8., -1., 0.], [-10., -6., -4., -1., 0.]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
        position_ids=torch.zeros(3, 3, 5, dtype=torch.long), pixel_values=image["pixel_values"].repeat(2, 1),
        image_grid_thw=image["image_grid_thw"].repeat(2, 1), pixel_values_videos=pixels,
        video_grid_thw=grid, visual_memory_pose_delta=poses, visual_memory_frame_gaps=gaps)
    host, seen = runtime.visual_memory_host, []
    original = host.video_vit_video_features
    expected, _ = original(model, pixels, grid, output_mode="full_tokens",
        pose_delta=(poses[1], poses[2, :-1]), frame_gaps=(gaps[1], gaps[2, :-1]))

    def record(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "video_vit_video_features", record)
    if native_forward:
        runtime.enable_native_visual_memory()
        with runtime.native_visual_memory(**inputs):
            actual = torch.cat(runtime._native_visual_owner().get_video_features(pixels, grid)[0])
    else:
        embeds = runtime.build_context(**inputs)["inputs_embeds"]
        actual = embeds[ids.eq(121)]
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
    assert len(seen[-1]["pose_delta"]) == 2
    torch.testing.assert_close(seen[-1]["pose_delta"][0], poses[1])
    torch.testing.assert_close(seen[-1]["pose_delta"][1], poses[2, :-1])
    torch.testing.assert_close(seen[-1]["frame_gaps"][0], gaps[1])
    torch.testing.assert_close(seen[-1]["frame_gaps"][1], gaps[2, :-1])
