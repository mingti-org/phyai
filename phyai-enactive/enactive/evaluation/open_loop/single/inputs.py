from __future__ import annotations

import logging
from typing import Any, Mapping

import torch

from enactive.core.common.image_processing import image_to_chw_uint8
from enactive.evaluation.open_loop.types import (
    SingleEvalSettings as _SingleEvalSettings,
    SingleSample as _SingleSample,
    WorkerRuntime as _WorkerRuntime,
)
from enactive.runtime.inference.common.model_modes import (
    resolve_visual_memory_modes,
)
from enactive.runtime.inference.common.image_utils import to_pil_safe
from enactive.core.prompt.config import load_prompt_module


logger = logging.getLogger("enactive_traindata_inference")


def _single_prepare_sample(st: _SingleEvalSettings, batch: Mapping) -> _SingleSample:
    """Phase A: batch 张量搬运 + GT goal/state 解析 + PIL 图像转换。

    与 batch 的 _prepare_batch_samples 的区别：B=1、张量需同时搬到 device
    （batch 路径在推理阶段才搬）、额外构建 action_input BatchFeature 与
    past_actions。
    """
    from transformers import BatchFeature

    # 准备数据
    pixel_values = batch.get("pixel_values")
    if pixel_values is not None:
        pixel_values = pixel_values.to(st.device)
    pixel_values_videos = batch.get("pixel_values_videos")
    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.to(st.device)

    image_grid_thw = batch.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(st.device)
    video_grid_thw = batch.get("video_grid_thw")
    if video_grid_thw is not None:
        video_grid_thw = video_grid_thw.to(st.device)

    generator_images = batch["generator_images"].to(st.device)
    understander_images = batch["understander_images"].to(st.device)
    action_input = batch.get("action_input")

    action_input_device = {}
    for k, v in action_input.items():
        if isinstance(v, torch.Tensor):
            action_input_device[k] = v.to(st.device)
        else:
            action_input_device[k] = v
    action_input = BatchFeature(action_input_device)

    # full_cot_hist_act: past_actions from collator (history action tokens)
    past_actions_t = action_input.get("past_actions")  # [B, K, 4] float32 or None

    (has_action_target,) = batch.get("eval_action_targets", (True,))
    gt_action_normalized = batch.get("eval_action_reference") if has_action_target else None
    understander_goal = batch.get("goal_texts")
    if isinstance(understander_goal, (list, tuple)):
        gt_goal_str = (
            str(understander_goal[0]) if len(understander_goal) > 0 and understander_goal[0] is not None else None
        )
    elif understander_goal is None:
        gt_goal_str = None
    else:
        gt_goal_str = str(understander_goal)
    if gt_goal_str is not None and gt_goal_str.strip() == "":
        gt_goal_str = None
    world_state = batch.get("eval_world_state_m", batch.get("world_state_m", {}))
    understander_state = world_state.get("understander_state")
    generator_state = world_state.get("generator_state")
    if gt_action_normalized is not None:
        gt_action_normalized = gt_action_normalized.to(st.device)

    instruction = batch.get("instruction", [""])[0]
    logger.info(f"Instruction: {instruction}")

    # 图像处理
    vlm_frames = understander_images
    num_understander_frames = vlm_frames.shape[1]
    pil_videos = []
    processor_frames = []
    for f_idx in range(num_understander_frames):
        frame = image_to_chw_uint8(vlm_frames[0, f_idx], device=st.device)
        processor_frames.append(frame.permute(1, 2, 0))
        pil_videos.append(to_pil_safe(frame))

    generator_frames = generator_images
    pil_generator = []
    if generator_frames is not None:
        for f_idx in range(generator_frames.shape[1]):
            frame_cpu = generator_frames[0, f_idx]
            pil_generator.append(to_pil_safe(frame_cpu))

    return _SingleSample(
        generator_images=generator_images,
        understander_images=understander_images,
        action_input=action_input,
        past_actions_t=past_actions_t,
        gt_action_normalized=gt_action_normalized,
        gt_goal_str=gt_goal_str,
        understander_state=understander_state,
        generator_state=generator_state,
        instruction=instruction,
        pil_videos=pil_videos,
        pil_generator=pil_generator,
        num_understander_frames=num_understander_frames,
        processor_frames=processor_frames,
    )


def _single_build_prompt(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    batch: Mapping,
    sample: _SingleSample,
) -> tuple[Any, dict, dict, Any, str]:
    visual_modes = resolve_visual_memory_modes(
        getattr(rt.model, "config", None),
        num_understander_frames=sample.num_understander_frames,
    )
    return rt.prompt_adapter.build_single_inference_inputs(
        default_builder=lambda: _single_build_default_prompt(rt, st, batch, sample),
        processor=rt.processor,
        instructions=[sample.instruction],
        batch_images=[sample.processor_frames if sample.processor_frames is not None else sample.pil_videos],
        states=[sample.action_input["state"][0, -1]],
        device=st.device,
        visual_modes=visual_modes,
        sub_mode=rt.context_sub_mode,
    )


def _single_build_default_prompt(rt, st, batch, sample):
    """Render B=1 through the same semantic builder as batched evaluation."""
    from enactive.evaluation.open_loop.input_building import build_default_prompts
    from enactive.evaluation.open_loop.types import BatchSamples

    prompt_mod = load_prompt_module(st.prompt_path)
    samples = BatchSamples(
        pil_videos=[sample.pil_videos],
        pil_generator=[sample.pil_generator],
        instructions=[sample.instruction],
        gt_goal_strs=[sample.gt_goal_str],
        eval_user_texts=[],
        processor_frames=([sample.processor_frames] if getattr(sample, "processor_frames", None) is not None else None),
    )
    vlm_inputs, memory_inputs, visual_modes = build_default_prompts(
        rt,
        prompt_mod,
        batch,
        samples,
        1,
        sample.num_understander_frames,
    )
    return prompt_mod, vlm_inputs, memory_inputs, visual_modes, samples.eval_user_texts[0]
