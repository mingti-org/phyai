from __future__ import annotations

from typing import Any, Mapping

from enactive.core.common.image_processing import call_processor_on_device
from enactive.evaluation.open_loop.types import BatchSamples, WorkerRuntime
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes
from enactive.modeling.models.common.state_input import uses_und_state, resolve_understander_state_prompt_dims
from enactive.core.prompt.state import format_understander_state_prompt


def text_for_plot(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(value)


def build_default_prompts(
    rt: WorkerRuntime,
    prompt_mod: Any,
    batch: Mapping,
    samples: BatchSamples,
    actual_bs: int,
    num_understander_frames: int,
) -> tuple[dict, dict, Any]:
    """Build chat prompts and batched processor tensors for one eval batch."""
    model = rt.model
    processor = rt.processor
    visual_modes = resolve_visual_memory_modes(
        getattr(model, "config", None), num_understander_frames=num_understander_frames
    )
    use_video_mode = visual_modes.use_video_mode

    formatted_texts = []
    processor_images = []
    use_video_vit_memory = visual_modes.use_video_vit_memory
    use_geometry_current_image_only = visual_modes.geometry_current_image_only
    processor_videos = [] if use_video_mode and not use_video_vit_memory else None
    model_frames = samples.processor_frames if samples.processor_frames is not None else samples.pil_videos

    for b in range(actual_bs):
        summary_ctx = ""
        summary_formatter = getattr(prompt_mod, "format_summary_context", None)
        contexts = batch.get("cot_summary_contexts") or []
        if rt.prompt_adapter.allow_summary and callable(summary_formatter) and b < len(contexts):
            summary_ctx = summary_formatter(contexts[b] or "")
        prompt_state = None
        if uses_und_state(rt.state_input_mode):
            state_prompt_dims = resolve_understander_state_prompt_dims(model)
            prompt_state = batch["action_input"]["state"][b, -1, :state_prompt_dims]
            state_ctx = format_understander_state_prompt(
                rt.prompt_adapter,
                prompt_state,
                dims=state_prompt_dims,
            )
            if state_ctx:
                summary_ctx = "\n\n".join(filter(None, (summary_ctx, state_ctx)))

        rendered = rt.prompt_adapter.render_sample(
            processor=processor,
            instruction=samples.instructions[b],
            frames=model_frames[b],
            use_video_mode=use_video_mode,
            current_image_only=use_video_vit_memory or use_geometry_current_image_only,
            state=prompt_state,
            summary_context=summary_ctx,
            geometry_tokens_enabled=visual_modes.geometry_memory_enabled,
            cognitive_map_tokens_enabled=visual_modes.cognitive_map_enabled,
            sub_mode=rt.context_sub_mode,
            inference=True,
            assistant_text=None,
        )
        formatted_texts.append(rendered.full_text)
        samples.eval_user_texts.append(rendered.user_text)
        processor_images.append(rendered.images)
        if processor_videos is not None:
            processor_videos.extend(rendered.videos)

    if processor_videos:
        vlm_inputs = call_processor_on_device(
            processor,
            device=rt.device,
            text=formatted_texts,
            images=processor_images,
            videos=processor_videos,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=rt.prompt_adapter.processor_add_special_tokens,
        )
    else:
        vlm_inputs = call_processor_on_device(
            processor,
            device=rt.device,
            text=formatted_texts,
            images=processor_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=rt.prompt_adapter.processor_add_special_tokens,
        )
    vlm_inputs = {k: v.to(rt.device) for k, v in vlm_inputs.items()}
    visual_memory_inputs = {}
    if use_video_vit_memory:
        visual_memory_inputs = call_processor_on_device(
            processor,
            device=rt.device,
            text=[""] * actual_bs,
            videos=model_frames[:actual_bs],
            return_tensors="pt",
            padding=True,
        )
        visual_memory_inputs = {k: v.to(rt.device) for k, v in visual_memory_inputs.items()}

    return vlm_inputs, visual_memory_inputs, visual_modes
