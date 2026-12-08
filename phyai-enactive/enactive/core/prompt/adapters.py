from __future__ import annotations

from dataclasses import dataclass
import inspect
from types import ModuleType
from typing import Any, Callable

from enactive.core.prompt.layout import build_prompt_turn, normalize_prompt_layout, resolve_prompt_image_slots
from enactive.core.common.image_processing import call_processor_on_device, call_prompt_builder_on_device


LM_ONLY_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question accurately using the provided visual context."
)


def _trim_processor_token_padding(
    inputs: Any,
    *,
    expected_batch_size: int,
) -> list[list[int]]:
    input_ids = inputs.get("input_ids")
    attention_mask = inputs.get("attention_mask")
    if input_ids is None or attention_mask is None:
        raise ValueError("Processor training batches must return input_ids and attention_mask")
    input_rows = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
    mask_rows = attention_mask.tolist() if hasattr(attention_mask, "tolist") else list(attention_mask)
    if len(input_rows) != expected_batch_size or len(mask_rows) != expected_batch_size:
        raise ValueError(
            "Processor training batch size mismatch: "
            f"expected={expected_batch_size}, input_ids={len(input_rows)}, "
            f"attention_mask={len(mask_rows)}"
        )

    keep_masks: list[list[bool]] = []
    for row_index, (input_row, mask_row) in enumerate(zip(input_rows, mask_rows, strict=True)):
        ids = input_row.tolist() if hasattr(input_row, "tolist") else list(input_row)
        mask = mask_row.tolist() if hasattr(mask_row, "tolist") else list(mask_row)
        if len(ids) != len(mask):
            raise ValueError(
                "Processor input_ids and attention_mask lengths differ for "
                f"sample {row_index}: {len(ids)} != {len(mask)}"
            )
        keep = [bool(value) for value in mask]
        unpadded = [int(token_id) for token_id, valid in zip(ids, keep, strict=True) if valid]
        if not unpadded:
            raise ValueError(f"Processor returned an empty token sequence for sample {row_index}")
        keep_masks.append(keep)

    for key in ("input_ids", "attention_mask", "token_type_ids"):
        value = inputs.get(key)
        if value is None:
            continue
        rows = value.tolist() if hasattr(value, "tolist") else list(value)
        if len(rows) != expected_batch_size:
            raise ValueError(f"Processor {key} batch size mismatch: expected={expected_batch_size}, actual={len(rows)}")
        trimmed_rows: list[list[int]] = []
        for row_index, (row, keep) in enumerate(zip(rows, keep_masks, strict=True)):
            values = row.tolist() if hasattr(row, "tolist") else list(row)
            if len(values) != len(keep):
                raise ValueError(
                    f"Processor {key} length differs from attention_mask for sample "
                    f"{row_index}: {len(values)} != {len(keep)}"
                )
            trimmed_rows.append([int(item) for item, valid in zip(values, keep, strict=True) if valid])
        inputs[key] = trimmed_rows
    return inputs["input_ids"]


@dataclass(frozen=True)
class RenderedPrompt:
    prompt_text: str
    full_text: str
    images: list[Any]
    videos: list[Any]
    visual_memory_frames: list[Any] | None = None
    user_text: str = ""
    conversation: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class PromptRuntime:
    context_mix: str
    context_mode: str
    context_sub_mode: int | None
    generator_prompt_only: bool
    infer_generate: bool


class PromptAdapter:
    """One configuration-driven prompt engine for every prompt module."""

    def __init__(self, prompt_module: ModuleType):
        self.prompt_module = prompt_module
        legacy_fields = (
            "MESSAGE_FORMAT",
            "DEFAULT_INSTRUCTION",
            "DEFAULT_NEGATIVE_PROMPT",
            "USER_PROMPT_HIST_ACT",
            "USER_PROMPT_HIST_ACT_MODES",
            "USER_PROMPT_HIST_ACT_INFERENCE",
            "build_user_content",
            "format_prompt",
            "get_system_prompt",
        )
        present_legacy_fields = [name for name in legacy_fields if hasattr(prompt_module, name)]
        if present_legacy_fields:
            raise ValueError(
                f"Prompt recipe {prompt_module.__file__} uses legacy contract fields: "
                + ", ".join(present_legacy_fields)
            )
        missing = [
            name
            for name in (
                "PROMPT_SERIALIZATION",
                "SYSTEM_PROMPT",
                "USER_CONTENT_LAYOUT",
                "format_user_text",
            )
            if not hasattr(prompt_module, name)
        ]
        if missing:
            raise ValueError(
                f"Prompt recipe {prompt_module.__file__} is missing required fields: " + ", ".join(missing)
            )
        if not callable(prompt_module.format_user_text):
            raise TypeError("Prompt recipe format_user_text must be callable")
        if "instruction" not in inspect.signature(prompt_module.format_user_text).parameters:
            raise TypeError("Prompt recipe formatter must have signature format_user_text(instruction, **context)")
        if prompt_module.SYSTEM_PROMPT is not None and not isinstance(prompt_module.SYSTEM_PROMPT, str):
            raise TypeError("Prompt recipe SYSTEM_PROMPT must be a string or None")

        self.prompt_serialization = str(prompt_module.PROMPT_SERIALIZATION).strip().lower()
        if self.prompt_serialization not in {"chat_template", "raw_text"}:
            raise ValueError(f"Unsupported PROMPT_SERIALIZATION={self.prompt_serialization!r}")
        if self.prompt_serialization == "raw_text" and prompt_module.SYSTEM_PROMPT:
            raise ValueError("raw_text prompt recipes cannot define a SYSTEM_PROMPT role")
        self.requires_processor_collation = self.prompt_serialization == "chat_template"
        self.processor_add_special_tokens = not self.requires_processor_collation

        self._layout = normalize_prompt_layout(prompt_module)
        resolve_prompt_image_slots(prompt_module, self._layout)
        layout_types = {slot["type"] for slot in self._layout}
        self.allow_goal_text_labels = any(
            callable(getattr(prompt_module, name, None)) for name in ("format_point", "format_cot_label")
        )
        self.allow_prompt_only_branch_training = self.allow_goal_text_labels
        self.uses_action_tokenizer = "hist_tokens" in layout_types
        self.allow_context_mix = self.allow_goal_text_labels
        self.allow_summary = any(
            callable(getattr(prompt_module, name, None)) for name in ("format_summary_context", "format_summary_only")
        )
        self.allow_geometry_memory = "geometry_tokens" in layout_types
        self.allow_cognitive_map = "cognitive_map_tokens" in layout_types

    def uses_processor_collation(self, context_mix: str | None = None) -> bool:
        """Select the same serialization owner for training and policy inputs."""
        return bool(self.requires_processor_collation or (context_mix and self.allow_context_mix))

    @property
    def negative_prompt(self) -> str:
        return str(getattr(self.prompt_module, "NEGATIVE_PROMPT", ""))

    def resolve_runtime(
        self,
        context_mix: str | None,
        *,
        recipe_name: str = "prompt",
    ) -> PromptRuntime:
        if not self.allow_context_mix:
            return PromptRuntime("", recipe_name, None, False, False)

        from enactive.core.prompt.context_mix import resolve_context_mix_for_inference

        requested = context_mix or getattr(self.prompt_module, "DEFAULT_INFERENCE_CONTEXT_MIX", None) or "none=1.0"
        mode, sub_mode, generator_prompt_only, infer_generate = resolve_context_mix_for_inference(requested)
        return PromptRuntime(
            f"{mode}=1.0",
            mode,
            sub_mode,
            generator_prompt_only,
            infer_generate,
        )

    def select_context_mix(self, context_mix: str | None) -> str:
        if not self.allow_context_mix:
            return ""
        from enactive.core.prompt.context_mix import serialize_context_mix

        return serialize_context_mix(context_mix)

    def validate_collator_options(self, **options: Any) -> None:
        capability_options = {
            "include_goal_text_labels": self.allow_goal_text_labels,
            "enable_prompt_only_branch_training": self.allow_prompt_only_branch_training,
            "context_mix": self.allow_context_mix,
            "enable_summary": self.allow_summary,
            "enable_geometry_memory": self.allow_geometry_memory,
            "enable_cognitive_map": self.allow_cognitive_map,
        }
        incompatible = [name for name, supported in capability_options.items() if options.get(name) and not supported]
        if incompatible:
            raise ValueError("Prompt recipe cannot be combined with: " + ", ".join(incompatible))

    def render_sample(
        self,
        *,
        processor,
        instruction: str,
        frames: list[Any] | None = None,
        state: Any | None = None,
        summary_context: str = "",
        hist_tokens: str = "",
        sub_mode: int | None = None,
        inference: bool = False,
        use_video_mode: bool | None = None,
        current_image_only: bool = False,
        current_view_images: list[Any] | None = None,
        current_view_names: tuple[str, ...] | list[str] | None = None,
        prompt_images: list[Any] | None = None,
        assistant_text: str | None = None,
        geometry_tokens_enabled: bool = False,
        cognitive_map_tokens_enabled: bool = False,
        visual_memory_frames: list[Any] | None = None,
        **values: Any,
    ) -> RenderedPrompt:
        prompt_frames = list(frames or [])
        current_views = list(current_view_images or [])
        if prompt_images is None:
            prompt_images = current_views if current_views else prompt_frames

        conversation, images, videos, content = build_prompt_turn(
            self.prompt_module,
            instruction=instruction,
            frames=prompt_frames,
            summary_context=summary_context,
            hist_tokens=hist_tokens,
            sub_mode=sub_mode,
            inference=inference,
            use_video_mode=use_video_mode,
            current_image_only=current_image_only,
            layout=self._layout,
            current_view_images=current_views or None,
            current_view_names=current_view_names,
            prompt_images=prompt_images,
            state=state,
            geometry_tokens_enabled=geometry_tokens_enabled,
            cognitive_map_tokens_enabled=cognitive_map_tokens_enabled,
            **values,
        )
        user_text = next(
            (str(item.get("text", "")) for item in reversed(content) if item.get("type") == "text"),
            instruction,
        )
        if self.prompt_serialization == "raw_text":
            prompt_text = self._raw_text(content)
            full_text = prompt_text + (str(assistant_text) if assistant_text is not None else "")
        else:
            prompt_text, full_text, conversation = self._serialize_chat(
                processor=processor,
                conversation=conversation,
                assistant_text=assistant_text,
            )
        return RenderedPrompt(
            prompt_text,
            full_text,
            images,
            videos,
            visual_memory_frames,
            user_text,
            conversation,
        )

    def render_training_sample(self, **context: Any) -> RenderedPrompt:
        lm_only_prompt = bool(context.pop("lm_only_prompt", False))
        if lm_only_prompt:
            return self._render_lm_only_training_sample(**context)
        return self.render_sample(**context)

    def _render_lm_only_training_sample(self, **context: Any) -> RenderedPrompt:
        if self.prompt_serialization == "raw_text":
            raise ValueError("raw_text prompt recipe does not support LM-only/VQA samples")

        instruction = str(context.get("instruction", "")).strip()
        if not instruction:
            raise ValueError("LM-only/VQA prompt requires a non-empty question")

        image_values = context.get("prompt_images")
        if image_values is None:
            image_values = context.get("frames")
        if image_values is None:
            image_values = context.get("current_view_images")
        images = list(image_values) if image_values is not None else []
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": instruction})
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": LM_ONLY_SYSTEM_PROMPT}],
            },
            {"role": "user", "content": content},
        ]
        prompt_text, full_text, conversation = self._serialize_chat(
            processor=context.get("processor"),
            conversation=conversation,
            assistant_text=context.get("assistant_text"),
        )
        return RenderedPrompt(
            prompt_text=prompt_text,
            full_text=full_text,
            images=images,
            videos=[],
            user_text=instruction,
            conversation=conversation,
        )

    @staticmethod
    def _serialize_chat(
        *,
        processor: Any,
        conversation: list[dict[str, Any]],
        assistant_text: str | None,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        if processor is None:
            raise ValueError("chat_template prompt rendering requires a processor with apply_chat_template()")
        prompt_text = processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        if assistant_text is None:
            return prompt_text, prompt_text, conversation

        full_conversation = list(conversation) + [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            }
        ]
        full_text = processor.apply_chat_template(
            full_conversation,
            tokenize=False,
            add_generation_prompt=False,
        )
        return prompt_text, full_text, full_conversation

    @staticmethod
    def _raw_text(content: list[dict[str, Any]]) -> str:
        return "".join(str(item.get("text", "")) for item in content if item.get("type") == "text")

    def tokenize_training_batch(
        self,
        **context: Any,
    ) -> tuple[Any, Any, Any, list[int]]:
        context.setdefault(
            "processor_add_special_tokens",
            self.processor_add_special_tokens,
        )
        prompt_input_builder = getattr(context["processor"], "enactive_build_prompt_inputs", None)
        if self.prompt_serialization == "raw_text" and callable(prompt_input_builder):
            return self._tokenize_processor_contract_training_batch(
                prompt_input_builder=prompt_input_builder,
                **context,
            )
        return self._tokenize_processor_training_batch(**context)

    @staticmethod
    def _tokenize_processor_training_batch(
        **context: Any,
    ) -> tuple[Any, Any, Any, list[int]]:
        processor = context["processor"]
        batch_images = context["batch_images"]
        processor_images = batch_images if any(batch_images) else None
        processor_videos = [seq for seq in context["batch_video_seqs"] if seq is not None] or None
        inputs_full = call_processor_on_device(
            processor,
            device=context.get("device") or "cpu",
            text=context["text_fulls"],
            images=processor_images,
            videos=processor_videos,
            padding=True,
            add_special_tokens=context["processor_add_special_tokens"],
        )
        _trim_processor_token_padding(
            inputs_full,
            expected_batch_size=len(context["text_fulls"]),
        )
        visual_memory_inputs = None
        memory_videos = context["batch_visual_memory_video_seqs"]
        if memory_videos:
            visual_memory_inputs = call_processor_on_device(
                processor,
                device=context.get("device") or "cpu",
                text=[""] * len(memory_videos),
                videos=memory_videos,
                padding=False,
            )

        prompt_id_list = None
        if context["any_has_labels"] or context["enable_prompt_only_branch_training"]:
            if context["text_prompts"] == context["text_fulls"]:
                # Visual inputs and processor options match; keep label/mask
                # construction independent from the already unpadded full IDs.
                prompt_id_list = [list(row) for row in inputs_full["input_ids"]]
            else:
                inputs_prompt = call_processor_on_device(
                    processor,
                    device=context.get("device") or "cpu",
                    text=context["text_prompts"],
                    images=processor_images,
                    videos=processor_videos,
                    padding=True,
                    add_special_tokens=context["processor_add_special_tokens"],
                )
                prompt_id_list = _trim_processor_token_padding(
                    inputs_prompt,
                    expected_batch_size=len(context["text_prompts"]),
                )
        image_counts = [len(items) for items in batch_images]
        return inputs_full, visual_memory_inputs, prompt_id_list, image_counts

    @staticmethod
    def _tokenize_processor_contract_training_batch(
        *,
        prompt_input_builder: Callable[..., dict[str, Any]],
        **context: Any,
    ) -> tuple[Any, Any, Any, list[int]]:
        if any(seq is not None for seq in context.get("batch_video_seqs", [])):
            raise ValueError("Processor prompt-input contract accepts image inputs only")
        batch_images = context["batch_images"]
        inputs = call_prompt_builder_on_device(
            prompt_input_builder,
            device=context.get("device") or "cpu",
            texts=context["text_fulls"],
            batch_images=batch_images,
            padding=False,
        )
        visual_memory_inputs = None
        memory_videos = context.get("batch_visual_memory_video_seqs", [])
        if memory_videos:
            visual_memory_inputs = call_processor_on_device(
                context["processor"],
                device=context.get("device") or "cpu",
                text=[""] * len(memory_videos),
                videos=memory_videos,
                padding=False,
            )

        prompt_id_list = None
        if context["any_has_labels"] or context["enable_prompt_only_branch_training"]:
            prompt_inputs = call_prompt_builder_on_device(
                prompt_input_builder,
                device=context.get("device") or "cpu",
                texts=context["text_prompts"],
                batch_images=batch_images,
                padding=False,
            )
            prompt_id_list = prompt_inputs["input_ids"]
        return (
            inputs,
            visual_memory_inputs,
            prompt_id_list,
            [len(images) for images in batch_images],
        )

    def build_inference_inputs(
        self,
        *,
        default_builder: Callable[[], tuple[dict, dict, Any]],
        **context: Any,
    ) -> tuple[dict, dict, Any]:
        if self.prompt_serialization == "chat_template":
            return default_builder()
        return self._build_raw_text_processor_inference_inputs(**context)

    def _render_raw_text_inference_batch(
        self,
        **context: Any,
    ) -> tuple[list[str], list[list[Any]], list[list[Any]]]:
        instructions = context["instructions"]
        states = context.get("states") or [None] * len(instructions)
        source_images = context["batch_images"]
        sub_mode = context.get("sub_mode")
        if sub_mode is None:
            sub_mode = self.resolve_runtime(None).context_sub_mode
        texts: list[str] = []
        batch_images: list[list[Any]] = []
        batch_videos: list[list[Any]] = []
        for instruction, state, images in zip(instructions, states, source_images, strict=True):
            rendered = self.render_sample(
                processor=context["processor"],
                instruction=instruction,
                frames=list(images),
                use_video_mode=False,
                prompt_images=list(images),
                state=state,
                sub_mode=sub_mode,
                inference=True,
            )
            texts.append(rendered.prompt_text)
            batch_images.append(rendered.images)
            batch_videos.append(rendered.videos)
        return texts, batch_images, batch_videos

    def _build_raw_text_processor_inference_inputs(
        self,
        **context: Any,
    ) -> tuple[dict, dict, Any]:
        texts, batch_images, batch_videos = self._render_raw_text_inference_batch(**context)
        videos = [video for sample_videos in batch_videos for video in sample_videos]
        processor = context["processor"]
        prompt_input_builder = getattr(processor, "enactive_build_prompt_inputs", None)
        if callable(prompt_input_builder):
            if videos:
                raise ValueError("Processor prompt-input contract accepts image inputs only")
            inputs = call_prompt_builder_on_device(
                prompt_input_builder,
                device=context.get("device") or "cpu",
                texts=texts,
                batch_images=batch_images,
                padding=True,
            )
        else:
            inputs = call_processor_on_device(
                processor,
                device=context["device"],
                text=texts,
                images=batch_images if any(batch_images) else None,
                videos=videos or None,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
        device = context["device"]
        inputs = {key: value.to(device) for key, value in inputs.items()}
        formatted_texts = context.get("formatted_texts")
        if isinstance(formatted_texts, list):
            formatted_texts.extend(texts)
        eval_user_texts = context.get("eval_user_texts")
        if eval_user_texts is not None:
            eval_user_texts.extend(context["instructions"])
        return inputs, {}, context["visual_modes"]

    def build_single_inference_inputs(
        self,
        *,
        default_builder: Callable[[], tuple[Any, dict, dict, Any, str]],
        **context: Any,
    ) -> tuple[Any, dict, dict, Any, str]:
        if self.prompt_serialization == "chat_template":
            return default_builder()
        inputs, visual_memory_inputs, visual_modes = self.build_inference_inputs(
            default_builder=lambda: ({}, {}, context["visual_modes"]),
            **context,
        )
        return None, inputs, visual_memory_inputs, visual_modes, context["instructions"][0]
