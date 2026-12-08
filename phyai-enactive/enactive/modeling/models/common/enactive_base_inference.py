"""End-to-end inference and action generation mixin for EnactiveBase."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
from transformers import BatchFeature

from enactive.modeling.models.common.enactive_base_save import save_enactive_pretrained


# ---------------------------------------------------------------------------
# EnactiveBase — shared parent for all Enactive model variants.
#
# Naming convention:
# - ``understander``: the upstream perception module that produces
#   navigation / video embeddings (Qwen-VL, Wan2.1, etc.)
# - ``generator``: the downstream module that turns those embeddings into
#   an action chunk (DiT generator, WAN flow-matching, etc.)
# Families and execution components own generator layouts through explicit hooks;
# the shared base never discovers flow-core config or normalization by probing.
# ---------------------------------------------------------------------------


class EnactiveBaseInferenceMixin:
    # ------------------------------------------------------------------
    # Inference: understander condition → generated policy action → end-to-end
    # ------------------------------------------------------------------
    def build_understander_condition(self, **kwargs):
        raise NotImplementedError("Subclasses must implement build_understander_condition")

    def generate_policy_action(self, **kwargs):
        raise NotImplementedError("Subclasses must implement generate_policy_action")

    @torch.no_grad()
    def get_action(
        self,
        input_ids: torch.Tensor | Mapping[str, Any] | None = None,
        attention_mask: Optional[torch.Tensor] = None,
        prompt_input_ids: Optional[torch.Tensor] = None,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        generator_images: torch.Tensor = None,
        action_input: BatchFeature = None,
        generator_state=None,
        understander_state=None,
        num_inference_steps: int = None,
        action_dim: int | None = None,
        cfg_scale: float = None,
        initial_noise: torch.Tensor | None = None,
        inject_rel_pose_generator: Optional[bool] = None,
        state_min=None,
        state_max=None,
        normalizer=None,
        logger=None,
        **kwargs,
    ):
        """Run the default conditioned action flow exposed by all callers."""

        if isinstance(input_ids, Mapping):
            payload = dict(input_ids)
            if attention_mask is not None:
                payload["attention_mask"] = attention_mask
            payload.update(kwargs)
        elif input_ids is None:
            payload = dict(kwargs)
        else:
            payload = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "prompt_input_ids": prompt_input_ids,
                "prompt_attention_mask": prompt_attention_mask,
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "pixel_values_videos": pixel_values_videos,
                "generator_images": generator_images,
                "action_input": action_input,
                "generator_state": generator_state,
                "understander_state": understander_state,
                "num_inference_steps": num_inference_steps,
                "action_dim": action_dim,
                "cfg_scale": cfg_scale,
                "initial_noise": initial_noise,
                "inject_rel_pose_generator": inject_rel_pose_generator,
                "state_min": state_min,
                "state_max": state_max,
                "normalizer": normalizer,
                "logger": logger,
            }
            payload.update(kwargs)

        if "input_ids" not in payload:
            raise TypeError(f"{type(self).__name__}.get_action requires input_ids")

        input_ids = payload.pop("input_ids")
        attention_mask = payload.pop("attention_mask", None)
        prompt_input_ids = payload.pop("prompt_input_ids", None)
        prompt_attention_mask = payload.pop("prompt_attention_mask", None)
        pixel_values = payload.pop("pixel_values", None)
        image_grid_thw = payload.pop("image_grid_thw", None)
        video_grid_thw = payload.pop("video_grid_thw", None)
        pixel_values_videos = payload.pop("pixel_values_videos", None)
        generator_images = payload.pop("generator_images", None)
        action_input = payload.pop("action_input", None)
        generator_state = payload.pop("generator_state", None)
        understander_state = payload.pop("understander_state", None)
        num_inference_steps = payload.pop("num_inference_steps", None)
        action_dim = payload.pop("action_dim", None)
        cfg_scale = payload.pop("cfg_scale", None)
        initial_noise = payload.pop("initial_noise", None)
        inject_rel_pose_generator = payload.pop("inject_rel_pose_generator", None)
        state_min = payload.pop("state_min", None)
        state_max = payload.pop("state_max", None)
        normalizer = payload.pop("normalizer", None)
        history_action_bounds = payload.pop("history_action_bounds", None)
        if history_action_bounds is None:
            history_action_bounds = getattr(normalizer, "history_action_bounds", None)
        logger = payload.pop("logger", None)
        return_intermediates = bool(payload.pop("return_intermediates", False))

        condition_result = self.build_understander_condition(
            **({"history_action_bounds": history_action_bounds} if history_action_bounds is not None else {}),
            **({"num_inference_steps": num_inference_steps} if num_inference_steps is not None else {}),
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_input_ids=prompt_input_ids,
            prompt_attention_mask=prompt_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
            generator_images=generator_images,
            action_input=action_input,
            generator_state=generator_state,
            understander_state=understander_state,
            **payload,
        )
        understander_condition = condition_result["understander_condition"]
        raw_text = condition_result.get("raw_text", "")

        if understander_condition is None:
            batch_size = input_ids.shape[0]
            horizon = int(self.config.action_horizon)
            full_dim = self.resolve_action_dim()
            resolved_action_dim = self.resolve_action_dim() if action_dim is None else int(action_dim)
            return {
                "action_pred": torch.zeros(
                    (batch_size, horizon, resolved_action_dim),
                    device=input_ids.device,
                ),
                "action_pred_full": torch.zeros(
                    (batch_size, horizon, full_dim),
                    device=input_ids.device,
                ),
                "raw_text": raw_text,
                "matched_text": condition_result.get("matched_text"),
                "valid": False,
            }

        outputs = self.generate_policy_action(
            understander_condition=understander_condition,
            und_pad_mask=condition_result.get("und_pad_mask"),
            generator_images=generator_images,
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            action_dim=action_dim,
            cfg_scale=cfg_scale,
            initial_noise=initial_noise,
            generator_state=generator_state,
            understander_state=understander_state,
            inject_rel_pose_generator=inject_rel_pose_generator,
            state_min=state_min,
            state_max=state_max,
            normalizer=normalizer,
            logger=logger,
            **payload,
        )
        outputs["raw_text"] = raw_text
        outputs["raw_texts"] = condition_result.get("raw_texts", [raw_text])
        outputs["matched_text"] = condition_result.get("matched_text")
        outputs["matched_texts"] = condition_result.get(
            "matched_texts",
            [condition_result.get("matched_text")],
        )
        outputs["valid"] = True

        if return_intermediates:
            outputs["_enactive_intermediates"] = {
                "understander_condition": understander_condition,
                "und_pad_mask": condition_result.get("und_pad_mask"),
                "action_context_input_ids": condition_result.get("action_context_input_ids"),
                "action_context_attention_mask": condition_result.get("action_context_attention_mask"),
                "full_context_input_ids": condition_result.get("full_context_input_ids"),
                "full_context_attention_mask": condition_result.get("full_context_attention_mask"),
                "raw_inputs": {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "prompt_input_ids": prompt_input_ids,
                    "prompt_attention_mask": prompt_attention_mask,
                    "pixel_values": pixel_values,
                    "pixel_values_videos": pixel_values_videos,
                    "image_grid_thw": image_grid_thw,
                    "video_grid_thw": video_grid_thw,
                    "generator_images": generator_images,
                    "action_input": action_input,
                    "initial_noise": initial_noise,
                },
            }
        return outputs

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def save_pretrained(self, save_directory, **kwargs):
        return save_enactive_pretrained(self, save_directory, **kwargs)
