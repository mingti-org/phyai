"""Autoregressive action decoding and physical observation input adaptation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import BatchFeature

from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.modeling.models.understander.config import resolve_action_token_layout
from enactive.modeling.models.common.policy_runtime import (
    normalize_policy_input_contract,
    prepare_policy_images,
    prepare_policy_state,
)


@torch.no_grad()
def generate_understander_actions(model: Any, inputs: dict | None = None, **kwargs: Any) -> dict[str, Any]:
    """Generate action codes with the VLM and decode one normalized action chunk."""

    if inputs is not None:
        if not isinstance(inputs, dict):
            raise TypeError("Positional action inputs must be a dict")
        kwargs = {**inputs, **kwargs}
    for name in (
        "action_prefix",
        "past_actions",
        "geometry_memory_pixel_values",
        "visual_memory_states",
    ):
        if kwargs.get(name) is not None:
            raise ValueError(f"Understander action inference does not support {name}")
    action_tokenizer = model.get_action_tokenizer()
    if action_tokenizer is None:
        raise RuntimeError("Understander action inference requires a checkpoint action tokenizer")
    processor = getattr(model, "understander_processor", None)
    if processor is None or getattr(processor, "tokenizer", None) is None:
        raise RuntimeError("Understander action inference requires a checkpoint-local VLM tokenizer")
    tokenizer = processor.tokenizer
    layout = resolve_action_token_layout(model.config, action_tokenizer, tokenizer)
    prefix_ids, suffix_ids = layout["prefix_token_ids"], layout["suffix_token_ids"]
    end_id = suffix_ids[-1]
    horizon = int(model.config.action_horizon)
    model_action_dim = int(model.resolve_action_dim())
    if int(action_tokenizer.H_fut) != horizon or int(action_tokenizer.action_dim) != model_action_dim:
        raise ValueError("Checkpoint action tokenizer horizon/dimension does not match the model")
    action_dim = model_action_dim if kwargs.get("action_dim") is None else int(kwargs["action_dim"])
    if not 0 < action_dim <= model_action_dim:
        raise ValueError(f"action_dim must be in [1, {model_action_dim}], got {action_dim}")

    input_ids = kwargs.get("prompt_input_ids")
    attention_mask = kwargs.get("prompt_attention_mask")
    if input_ids is None:
        input_ids = kwargs.get("input_ids")
        attention_mask = kwargs.get("attention_mask")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] == 0:
        raise ValueError("Understander action inference requires input_ids with shape [batch, sequence]")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    prompt_rows = []
    for row, mask in zip(input_ids, attention_mask, strict=True):
        prompt = row[mask.bool()]
        if prompt.numel() == 0:
            raise ValueError("Understander action inference requires a non-empty prompt")
        if not layout["prefix_is_condition"] and prefix_ids and prompt[-len(prefix_ids) :].tolist() == prefix_ids:
            raise ValueError("This checkpoint generates the action prefix; the prompt must stop before it")
        if layout["prefix_is_condition"] and prefix_ids and prompt[-len(prefix_ids) :].tolist() != prefix_ids:
            prompt = torch.cat((prompt, prompt.new_tensor(prefix_ids)))
        prompt_rows.append(prompt)
    prompt_width = max(row.numel() for row in prompt_rows)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = end_id
    prompt_ids = input_ids.new_full((len(prompt_rows), prompt_width), int(pad_id))
    prompt_mask = attention_mask.new_zeros(prompt_ids.shape)
    for index, row in enumerate(prompt_rows):
        prompt_ids[index, -row.numel() :] = row
        prompt_mask[index, -row.numel() :] = 1
    generation_inputs = model.understander_backend.generation_kwargs(
        **{**kwargs, "input_ids": prompt_ids, "attention_mask": prompt_mask},
    )
    with model.understander_runtime.native_visual_memory(**{**kwargs, **generation_inputs}):
        generated = model.understander.generate(
            **generation_inputs,
            max_new_tokens=int(model.config.action_token_max_length),
            eos_token_id=end_id,
            pad_token_id=int(pad_id),
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=False,
        )
    sequences = generated.sequences
    if sequences.ndim != 2 or sequences.shape[0] != input_ids.shape[0] or sequences.shape[1] < prompt_width:
        raise ValueError("VLM generation returned an invalid action token batch")
    actions = []
    for index, row in enumerate(sequences[:, prompt_width:].tolist()):
        if end_id not in row:
            raise ValueError(f"Generated action sequence {index} did not terminate within action_token_max_length")
        framed = row[: row.index(end_id) + 1]
        if framed[-len(suffix_ids) :] != suffix_ids:
            raise ValueError(f"Generated action sequence {index} has an invalid action suffix")
        framed = framed[: -len(suffix_ids)]
        if not layout["prefix_is_condition"]:
            if framed[: len(prefix_ids)] != prefix_ids:
                raise ValueError(f"Generated action sequence {index} has an invalid action prefix")
            framed = framed[len(prefix_ids) :]
        code_ids = framed
        if not code_ids:
            raise ValueError(f"Generated action sequence {index} contains no action codes")
        codes = action_tokenizer.token_ids_to_codes(
            code_ids,
            tokenizer,
            code_token_ids=layout["code_token_ids"],
        )
        action = action_tokenizer.decode_strict(codes, T=horizon)
        if tuple(action.shape) != (horizon, model_action_dim) or not bool(torch.isfinite(action).all()):
            raise ValueError("Action tokenizer returned an invalid normalized action chunk")
        actions.append(action)
    prediction = torch.stack(actions).to(device=input_ids.device, dtype=torch.float32)
    return {
        "action_pred": prediction[..., :action_dim],
        "action_pred_full": prediction,
        "raw_text": "",
        "raw_texts": [""] * len(actions),
        "matched_text": None,
        "matched_texts": [None] * len(actions),
        "valid": True,
    }


class PhysicalTrainingFeatureAdapter:
    """Normalize physical samples into the existing shared VLA collator schema."""

    model_ready_batch = False

    def __init__(self, *, policy_input: dict, norm_stats: dict, action_horizon: int, action_dim: int):
        self.contract = normalize_policy_input_contract(policy_input)
        self.normalizer = PolicyNormalizer(
            {"state": norm_stats["state"], "actions": norm_stats.get("action", norm_stats.get("actions"))}
        )
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        if self.normalizer.action_dim != self.contract["valid_action_dim"]:
            raise ValueError("Training normalization action width does not match checkpoint policy_input")
        if self.normalizer.action_dim > self.action_dim:
            raise ValueError("Physical action width exceeds model action_dim")

    def __call__(self, feature: dict[str, Any]) -> dict[str, Any]:
        return self.prepare_on_device(feature, device="cpu")

    def prepare_on_device(self, feature: dict[str, Any], *, device) -> dict[str, Any]:
        if feature.get("visual_memory_frames") is not None or feature.get("visual_memory_states") is not None:
            raise ValueError("Understander training does not support physical observation history")
        state = prepare_policy_state(feature["state"], self.contract, self.normalizer)
        images = prepare_policy_images(feature["rgb_views"], self.contract, device=device)
        if len({image.shape for image in images}) != 1:
            raise ValueError("Training views must share a shape; configure policy_input.image_resize_hw")
        pixels = torch.stack(images).contiguous()
        actions = self.normalizer.normalize_actions(feature["actions"])
        if actions.shape[0] != self.action_horizon:
            raise ValueError("Training action horizon does not match the checkpoint")
        valid_action_dim = actions.shape[-1]
        actions = np.pad(actions, ((0, 0), (0, self.action_dim - valid_action_dim)))
        action_mask = np.zeros(actions.shape, dtype=np.bool_)
        action_mask[:, :valid_action_dim] = True
        sample_meta = feature.get("sample_meta") or {}
        action_is_pad = sample_meta.get("action_is_pad")
        if action_is_pad is not None:
            padding = np.asarray(action_is_pad, dtype=np.bool_)
            if padding.shape != (self.action_horizon,):
                raise ValueError("Training action_is_pad must match action_horizon")
            action_mask[padding] = False
        return {
            "instruction": str(feature["instruction"]),
            "cot": str(feature.get("cot") or ""),
            "understander_images": pixels.unsqueeze(0),
            "action_input": BatchFeature(
                {
                    "state": torch.from_numpy(state).reshape(1, 1, -1),
                    "action": torch.from_numpy(actions.astype(np.float32)).unsqueeze(0),
                    "action_mask": torch.from_numpy(action_mask).unsqueeze(0),
                    "embodiment_id": torch.zeros(1, dtype=torch.long),
                }
            ),
            "world_state_m": BatchFeature(
                {
                    "generator_state": torch.from_numpy(state),
                    "understander_state": torch.from_numpy(state.copy()),
                }
            ),
            "sample_meta": sample_meta,
        }


def build_understander_training_feature_adapter(
    model: Any,
    *,
    sample_contract: str,
    policy_tokenizer_path=None,
    norm_stats: dict[str, Any] | None,
    prompt_collator_enabled: bool = False,
    prompt_collator_requires_cot: bool = False,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> PhysicalTrainingFeatureAdapter | None:
    del policy_tokenizer_path, prompt_collator_enabled, prompt_collator_requires_cot
    if sample_contract == "vla":
        return None
    if sample_contract not in {"libero_joint_physical_v1", "joint_position_physical_v1"}:
        raise ValueError(f"Understander does not support training sample contract {sample_contract!r}")
    if (
        not isinstance(norm_stats, dict)
        or "state" not in norm_stats
        or not ("action" in norm_stats or "actions" in norm_stats)
    ):
        raise ValueError("Physical understander training requires state/action normalization statistics")
    if checkpoint_metadata:
        declarations = [
            value["modalities"]
            for value in checkpoint_metadata.values()
            if isinstance(value, dict) and isinstance(value.get("modalities"), dict)
        ]
        if len(declarations) != 1:
            raise ValueError("Physical training metadata must declare one observation/action embodiment")
        modalities = declarations[0]
        views = modalities.get("video")
        if not isinstance(views, dict) or not views:
            raise ValueError("Physical training metadata must declare canonical camera views")
        dimensions = {}
        for name in ("state", "action"):
            entries = modalities.get(name)
            if not isinstance(entries, dict) or len(entries) != 1:
                raise ValueError(f"Physical training metadata requires one {name} vector")
            shape = next(iter(entries.values())).get("shape")
            if not isinstance(shape, list) or len(shape) != 1 or not isinstance(shape[0], int) or shape[0] <= 0:
                raise ValueError(f"Physical training metadata requires {name}.shape: [positive_dimension]")
            dimensions[name] = shape[0]
        configured = getattr(model.config, "policy_input", None)
        if configured is None:
            vision_config = getattr(getattr(model.understander, "config", None), "vision_config", None)
            image_size = (
                vision_config.get("image_size")
                if isinstance(vision_config, dict)
                else getattr(vision_config, "image_size", None)
            )
            resize_hw = None
            if isinstance(image_size, int) and image_size > 0:
                resize_hw = [image_size, image_size]
            elif isinstance(image_size, (list, tuple)) and len(image_size) == 2:
                resize_hw = list(image_size)
            else:
                image_processor = getattr(model.understander_processor, "image_processor", None)
                processor_size = getattr(image_processor, "size", None)
                if isinstance(processor_size, dict) and "height" in processor_size and "width" in processor_size:
                    resize_hw = [processor_size["height"], processor_size["width"]]
            # Dynamic-resolution processors own their resize. Their shortest_edge
            # can be a pixel budget, so it cannot be reinterpreted as a side length.
            configured = {
                "image_view_count": len(views),
                "image_view_order": list(views),
                "state_dim": dimensions["state"],
                "model_state_dim": dimensions["state"],
                "valid_action_dim": dimensions["action"],
                "normalization_required": True,
                "image_resize_hw": resize_hw,
            }
            model.config.policy_input = configured
        contract = normalize_policy_input_contract(configured)
        if (
            contract["state_dim"] != dimensions["state"]
            or contract["valid_action_dim"] != dimensions["action"]
            or contract["image_view_count"] != len(views)
            or (contract["image_view_order"] and tuple(contract["image_view_order"]) != tuple(views))
        ):
            raise ValueError("Checkpoint policy_input does not match physical training metadata")
        physical_stats = {}
        for name in ("state", "action"):
            stats = dict(norm_stats.get(name, norm_stats.get("actions")))
            for key in ("q01", "q99"):
                values = np.asarray(stats[key], dtype=np.float32)
                if values.ndim != 1 or len(values) < dimensions[name]:
                    raise ValueError(f"Training {name}.{key} does not cover the physical dimension")
                stats[key] = values[: dimensions[name]].tolist()
            stats["valid_dim"] = dimensions[name]
            physical_stats[name] = stats
        norm_stats = physical_stats
    return PhysicalTrainingFeatureAdapter(
        policy_input=model.config.policy_input,
        norm_stats=norm_stats,
        action_horizon=model.config.action_horizon,
        action_dim=model.resolve_action_dim(),
    )
