"""Default checkpoint-driven runtime for continuous joint-action policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2
from transformers import BatchFeature

from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.checkpoint.metadata import load_joint_position_action_contract
from enactive.core.common.action_chunking import (
    model_supports_action_prefix_conditioning,
    model_supports_action_prefix_guidance,
    supported_rtc_strategies,
)
from enactive.core.common.image_processing import (
    to_image_tensor,
    resize_uint8_image,
    resize_with_pad,
    process_images_on_device,
    call_processor_on_device,
    call_prompt_builder_on_device,
)
from enactive.modeling.models.common.state_input import resolve_understander_state_prompt_dims
from enactive.core.prompt.config import load_prompt_adapter


_REPO_ROOT = Path(__file__).resolve().parents[4]
_POLICY_INPUT_KEYS = frozenset(
    {
        "image_view_count",
        "image_view_order",
        "image_resize_hw",
        "image_resize_mode",
        "image_center_crop_hw",
        "generator_image_view",
        "state_dim",
        "model_state_dim",
        "valid_action_dim",
        "normalization_required",
    }
)


def _positive_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"policy_input.{field} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"policy_input.{field} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"policy_input.{field} must be positive, got {result}")
    return result


def _image_hw(value: Any, *, field: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"policy_input.{field} must be [height, width]")
    return (
        _positive_int(value[0], field=f"{field}[0]"),
        _positive_int(value[1], field=f"{field}[1]"),
    )


def normalize_policy_input_contract(value: Any) -> dict[str, Any]:
    """Validate the source-neutral observation contract stored by a checkpoint."""

    if not isinstance(value, Mapping):
        raise ValueError(
            "Continuous manipulation checkpoints using the default runtime must declare config.policy_input"
        )
    unknown = sorted(set(value) - _POLICY_INPUT_KEYS)
    if unknown:
        raise ValueError(f"Unknown config.policy_input field(s): {unknown}")

    view_count = _positive_int(value.get("image_view_count", 1), field="image_view_count")
    raw_order = value.get("image_view_order")
    if raw_order is None:
        view_order: tuple[str, ...] = ()
    else:
        if not isinstance(raw_order, (list, tuple)):
            raise ValueError("policy_input.image_view_order must be a list of canonical view names")
        view_order = tuple(str(item).strip() for item in raw_order)
        if len(view_order) != view_count or any(not item for item in view_order):
            raise ValueError("policy_input.image_view_order must contain exactly image_view_count non-empty names")
        if len(set(view_order)) != len(view_order):
            raise ValueError("policy_input.image_view_order must not contain duplicates")

    generator_view = value.get("generator_image_view")
    if generator_view is not None and (not isinstance(generator_view, str) or generator_view not in view_order):
        raise ValueError("policy_input.generator_image_view must name a view in image_view_order")
    state_dim = _positive_int(value.get("state_dim"), field="state_dim")
    model_state_dim = _positive_int(
        value.get("model_state_dim", state_dim),
        field="model_state_dim",
    )
    if state_dim > model_state_dim:
        raise ValueError("policy_input.state_dim cannot exceed model_state_dim")
    valid_action_dim = _positive_int(
        value.get("valid_action_dim"),
        field="valid_action_dim",
    )
    resize_mode = str(value.get("image_resize_mode", "stretch")).strip().lower()
    if resize_mode not in {"stretch", "pad"}:
        raise ValueError("policy_input.image_resize_mode must be 'stretch' or 'pad'")
    return {
        "image_view_count": view_count,
        "image_view_order": view_order,
        "generator_image_view": generator_view,
        "image_resize_hw": _image_hw(value.get("image_resize_hw"), field="image_resize_hw"),
        "image_resize_mode": resize_mode,
        "image_center_crop_hw": _image_hw(
            value.get("image_center_crop_hw"),
            field="image_center_crop_hw",
        ),
        "state_dim": state_dim,
        "model_state_dim": model_state_dim,
        "valid_action_dim": valid_action_dim,
        "normalization_required": bool(value.get("normalization_required", True)),
    }


def _model_action_contract(model: Any) -> tuple[int, int]:
    config = getattr(model, "config", None)
    horizon = getattr(config, "action_horizon", None)
    dit_config = getattr(config, "dit_config", None)
    generator_cfg = dit_config.get("generator_cfg") if isinstance(dit_config, dict) else None
    resolve_action_dim = getattr(model, "resolve_action_dim", None)
    action_dim = generator_cfg.get("action_dim") if isinstance(generator_cfg, dict) else None
    if action_dim is None and callable(resolve_action_dim):
        action_dim = resolve_action_dim()
    return (
        _positive_int(horizon, field="action_horizon"),
        _positive_int(action_dim, field="action_dim"),
    )


def configure_default_policy_input_runtime(
    model: Any,
    *,
    checkpoint: str | Path,
    manifest: dict[str, Any],
    num_inference_steps: int,
    prompt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Configure a model from its checkpoint-local observation/action contract."""

    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    contract = normalize_policy_input_contract(getattr(model.config, "policy_input", None))
    resolved_prompt, _ = resolve_prompt_path(
        checkpoint, prompt_path=prompt_path, repo_root=_REPO_ROOT, require_checkpoint=False,
    )
    if getattr(model, "understander_processor", None) is None:
        backend = getattr(model, "understander_backend", None) or getattr(
            getattr(model, "understander", None), "backend", None
        )
        if backend is None:
            raise RuntimeError("Default online policy runtime requires a checkpoint-local processor")
        model.understander_processor = backend.load_processor_from_config(
            {
                **(getattr(model.config, "vlm_config", {}) or {}),
                "processor_path": str(checkpoint),
            }
        )
    memory = getattr(model.config, "visual_memory", {}) or {}
    if memory.get("history") and not contract["image_view_order"]:
        raise ValueError("Physical history requires policy_input.image_view_order with canonical camera names")
    if memory.get("type") == "video_vit":
        model.prepare_understander_processor_for_visual_memory(model.understander_processor, visual_memory=memory)

    normalizer = None
    if manifest.get("normalization_file") is not None:
        normalizer = PolicyNormalizer.from_checkpoint(checkpoint, manifest)
    elif contract["normalization_required"]:
        raise ValueError(
            "Checkpoint policy_input requires physical state/action normalization, but the "
            "manifest does not declare normalization_file"
        )

    action_horizon, model_action_dim = _model_action_contract(model)
    policy_action_dim = normalizer.action_dim if normalizer is not None else contract["valid_action_dim"]
    if policy_action_dim != contract["valid_action_dim"]:
        raise ValueError(
            "Checkpoint policy_input/normalization action width mismatch: "
            f"policy_input={contract['valid_action_dim']} normalization={policy_action_dim}"
        )
    if policy_action_dim > model_action_dim:
        raise ValueError(f"Decoded policy action dim {policy_action_dim} exceeds model dim {model_action_dim}")

    joint_contract = load_joint_position_action_contract(checkpoint, manifest)
    if joint_contract is not None and joint_contract.action_dim != policy_action_dim:
        raise ValueError("Checkpoint joint action metadata width differs from policy action dimension")
    model._default_policy_input_contract = contract
    model._default_policy_prompt_adapter = load_prompt_adapter(resolved_prompt)
    model._default_policy_normalizer = normalizer
    model._default_joint_position_action_contract = joint_contract
    model._default_policy_num_inference_steps = int(num_inference_steps)
    model._default_policy_action_horizon = action_horizon
    model._default_policy_model_action_dim = model_action_dim
    trained_delay = int(getattr(model, "action_prefix_training_max_delay_steps", 0) or 0)
    return {
        "action_reference_frame": joint_contract.reference_frame if joint_contract is not None else "robot",
        "model_action_horizon": action_horizon,
        "model_action_dim": model_action_dim,
        "policy_action_horizon": action_horizon,
        "policy_action_dim": policy_action_dim,
        "policy_image_view_count": contract["image_view_count"],
        "policy_image_views": list(contract["image_view_order"]),
        "generator_image_view": contract["generator_image_view"],
        "policy_state_dim": contract["state_dim"],
        "policy_normalization": normalizer.method if normalizer is not None else "none",
        **(
            {
                "model_action_representation": joint_contract.representation,
                "decoded_action_representation": "absolute_target",
                "joint_delta_mask": list(joint_contract.delta_mask),
            }
            if joint_contract is not None
            else {}
        ),
        "rtc_training_max_delay_steps": trained_delay,
        "rtc_strategies": supported_rtc_strategies(
            action_prefix_conditioning=model_supports_action_prefix_conditioning(model),
            action_prefix_guidance=model_supports_action_prefix_guidance(model),
            trained_delay=trained_delay,
        ),
    }


def prepare_policy_images(
    rgb_views: Mapping[str, np.ndarray],
    contract: Mapping[str, Any],
    *,
    device: torch.device | str | None = None,
) -> list[Image.Image] | list[torch.Tensor]:
    if not isinstance(rgb_views, Mapping) or not rgb_views:
        raise ValueError("Default online policy runtime requires at least one RGB view")
    view_order = tuple(contract["image_view_order"])
    if view_order:
        missing = [name for name in view_order if name not in rgb_views]
        if missing:
            raise ValueError(f"Policy input is missing canonical RGB view(s): {missing}")
        values = [rgb_views[name] for name in view_order]
    else:
        values = list(rgb_views.values())[: int(contract["image_view_count"])]
        if len(values) != int(contract["image_view_count"]):
            raise ValueError(f"Policy requires {contract['image_view_count']} RGB view(s), got {len(values)}")

    result = []
    for value in values:
        image = to_image_tensor(value, device=device if device is not None else "cpu").to(torch.uint8)
        if contract["image_resize_hw"] is not None:
            if contract.get("image_resize_mode", "stretch") == "pad":
                image = resize_with_pad(image, contract["image_resize_hw"])
            else:
                image = resize_uint8_image(image, contract["image_resize_hw"])
        if contract["image_center_crop_hw"] is not None:
            image = v2.functional.center_crop(image, list(contract["image_center_crop_hw"]))
        # Keep the historical CPU utility API; model owners always pass device.
        result.append(Image.fromarray(image.permute(1, 2, 0).numpy()) if device is None else image)

    return result


def prepare_policy_state(
    proprio_state: Any,
    contract: Mapping[str, Any],
    normalizer: PolicyNormalizer | None,
) -> np.ndarray:
    """Normalize and pad physical state identically for training and serving."""

    if proprio_state is None:
        raise ValueError("Continuous joint-action policy input requires proprio_state")
    physical_state = np.asarray(proprio_state, dtype=np.float32).reshape(-1)
    if physical_state.shape != (int(contract["state_dim"]),):
        raise ValueError(f"Policy proprio_state must have shape ({contract['state_dim']},), got {physical_state.shape}")
    if not np.all(np.isfinite(physical_state)):
        raise ValueError("Policy proprio_state must contain only finite values")
    state = normalizer.normalize_state(physical_state) if normalizer is not None else physical_state
    model_state_dim = int(contract["model_state_dim"])
    if state.size > model_state_dim:
        raise ValueError(f"Normalized policy state has {state.size} dims; model accepts {model_state_dim}")
    return np.pad(state, (0, model_state_dim - state.size)).astype(np.float32)


def build_default_policy_inputs(
    model: Any,
    *,
    instruction: str,
    rgb_views: Mapping[str, np.ndarray],
    proprio_state: np.ndarray | None,
    device: torch.device,
    visual_memory_frames=None,
    visual_memory_states=None,
    visual_memory_frame_gaps=None,
) -> dict[str, Any]:
    """Convert one canonical observation into the checkpoint's tensor contract."""

    if visual_memory_states is not None:
        raise ValueError("Historical proprio inputs have been removed; provide current proprio_state only")

    contract = getattr(model, "_default_policy_input_contract", None)
    if contract is None:
        raise RuntimeError("Default online policy runtime is not configured")
    normalizer = getattr(model, "_default_policy_normalizer", None)
    state = prepare_policy_state(proprio_state, contract, normalizer)

    images = prepare_policy_images(rgb_views, contract, device=device)
    state_prompt_dims = resolve_understander_state_prompt_dims(model)
    rendered = model._default_policy_prompt_adapter.render_sample(
        processor=model.understander_processor,
        instruction=str(instruction),
        prompt_images=[image.permute(1, 2, 0).contiguous() for image in images],
        state=state[:state_prompt_dims],
        inference=True,
    )
    prompt_builder = getattr(model.understander_processor, "enactive_build_prompt_inputs", None)
    if getattr(model._default_policy_prompt_adapter, "prompt_serialization", None) == "raw_text" and callable(
        prompt_builder
    ):
        processor_inputs = call_prompt_builder_on_device(
            prompt_builder,
            device=device,
            texts=[rendered.prompt_text],
            batch_images=[rendered.images],
            padding=True,
        )
    else:
        processor_inputs = call_processor_on_device(
            model.understander_processor,
            device=device,
            text=[rendered.prompt_text],
            images=[rendered.images],
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=model._default_policy_prompt_adapter.processor_add_special_tokens,
        )
    inputs = {key: value.to(device) for key, value in processor_inputs.items()}
    inputs["action_input"] = BatchFeature({"state": torch.from_numpy(state).reshape(1, 1, -1).to(device)})
    generator_view = contract["generator_image_view"]
    if generator_view is not None:
        image = images[contract["image_view_order"].index(generator_view)]
        inputs["generator_images"] = image[None, None]
    inputs.update(
        prepare_policy_history(
            model,
            contract=contract,
            normalizer=normalizer,
            device=device,
            feature={
                "rgb_views": rgb_views,
                "state": proprio_state,
                "visual_memory_frames": visual_memory_frames,
                "visual_memory_states": visual_memory_states,
                "visual_memory_frame_gaps": visual_memory_frame_gaps,
            },
        )
    )
    return inputs


def prepare_policy_history(model, *, feature, contract, normalizer, device):
    """Use the checkpoint image processor for both current and historical views."""
    from enactive.modeling.components.visual_memory.processor import validate_observation_history

    validated = validate_observation_history(
        feature, getattr(model.config, "visual_memory", None), current_views=list(contract["image_view_order"])
    )
    if validated is None:
        return {}
    views, frames, gaps = validated
    count = len(gaps)
    images = [
        prepare_policy_images(
            {view: image}, {**contract, "image_view_order": (view,), "image_view_count": 1}, device=device
        )[0]
        for view, video in zip(views, frames, strict=True)
        for image in video
    ]
    encoded = process_images_on_device(
        model.understander_processor.image_processor, images=images, device=device, return_tensors="pt"
    )
    pixels = encoded["pixel_values"]
    grid = encoded.get("image_grid_thw")
    if grid is not None:
        rows = grid.reshape(len(views), count, 3)
        if not bool((rows[..., 0] == 1).all()) or not torch.equal(
            rows[..., 1:], rows[:, :1, 1:].expand_as(rows[..., 1:])
        ):
            raise ValueError("Historical images must retain one temporal slot and a consistent spatial grid per camera")
        grid = rows[:, 0].clone()
        grid[:, 0] = count
    else:
        pixels = pixels.reshape(1, len(views), count, *pixels.shape[-3:])
        visual = model._get_understander_visual_module()
        patch_size = int(visual.config.patch_size)
        grid = torch.tensor([[count, pixels.shape[-2] // patch_size, pixels.shape[-1] // patch_size]] * len(views))
    result = {
        "visual_memory_pixel_values_videos": pixels.to(device),
        "visual_memory_video_grid_thw": grid.to(device),
        "visual_memory_view_indices": torch.tensor(
            [[contract["image_view_order"].index(view) for view in views]], device=device
        ),
        "visual_memory_image_counts_per_sample": torch.tensor([len(contract["image_view_order"])], device=device),
        "visual_memory_frame_gaps": torch.from_numpy(gaps[None]).to(device),
    }
    return result


def infer_default_policy(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Call the single public action API used by every compatible model."""

    return dict(
        model.get_action(
            **inputs,
            num_inference_steps=int(model._default_policy_num_inference_steps),
            action_dim=int(model._default_policy_model_action_dim),
        )
    )


def encode_default_policy_action_prefix(
    model: Any,
    actions: np.ndarray,
    *,
    device: torch.device,
    normalizer: Any | None = None,
    proprio_state: np.ndarray | None = None,
) -> torch.Tensor:
    """Encode canonical physical actions into the default runtime's model space."""

    physical = np.asarray(actions, dtype=np.float32)
    if physical.ndim != 2:
        raise ValueError(f"RTC action prefix must have shape [prefix, action_dim], got {physical.shape}")
    if not np.all(np.isfinite(physical)):
        raise ValueError("RTC action prefix must contain only finite values")
    policy_normalizer = normalizer if normalizer is not None else getattr(model, "_default_policy_normalizer", None)
    expected_action_dim = (
        int(policy_normalizer.action_dim)
        if policy_normalizer is not None
        else int(model._default_policy_input_contract["valid_action_dim"])
    )
    if physical.shape[1] != expected_action_dim:
        raise ValueError(
            f"RTC action prefix has {physical.shape[1]} physical dims; policy requires {expected_action_dim}"
        )
    joint_contract = getattr(model, "_default_joint_position_action_contract", None)
    model_space = physical
    if joint_contract is not None and not joint_contract.is_absolute_target:
        if proprio_state is None:
            raise ValueError("Chunk-anchor RTC action prefix requires proprio_state")
        model_space = joint_contract.to_model_space(physical, proprio_state)
    normalized = policy_normalizer.normalize_actions(model_space) if policy_normalizer is not None else model_space
    model_action_dim = int(getattr(model, "_default_policy_model_action_dim", 0) or 0)
    if model_action_dim <= 0:
        _, model_action_dim = _model_action_contract(model)
    if normalized.shape[1] > model_action_dim:
        raise ValueError(f"RTC action prefix has {normalized.shape[1]} dims; model accepts {model_action_dim}")
    padded = np.pad(
        normalized,
        ((0, 0), (0, model_action_dim - normalized.shape[1])),
    ).astype(np.float32)
    return torch.from_numpy(padded[None, ...]).to(device)


def decode_default_policy_actions(
    model: Any,
    output: dict[str, Any],
    *,
    proprio_state: np.ndarray | None,
) -> np.ndarray:
    """Decode a normalized model chunk into physical joint actions."""

    if "physical_action_chunk" in output:
        physical = output["physical_action_chunk"]
        if isinstance(physical, torch.Tensor):
            physical = physical.detach().float().cpu().numpy()
        return np.asarray(physical, dtype=np.float32)
    prediction = output.get("action_pred_full", output.get("action_pred"))
    if prediction is None:
        raise ValueError("Policy output is missing action_pred/action_pred_full")
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.detach().to(dtype=torch.float32).cpu().numpy()
    normalized = np.asarray(prediction, dtype=np.float32)
    if normalized.ndim != 3 or normalized.shape[0] != 1:
        raise ValueError(
            f"Policy action prediction must have shape [1, horizon, model_action_dim], got {normalized.shape}"
        )
    normalizer = getattr(model, "_default_policy_normalizer", None)
    if normalizer is None:
        action_dim = int(model._default_policy_input_contract["valid_action_dim"])
        physical = np.ascontiguousarray(normalized[0, :, :action_dim], dtype=np.float32)
    else:
        physical = normalizer.denormalize_actions(normalized[0])
    joint_contract = getattr(model, "_default_joint_position_action_contract", None)
    if joint_contract is not None and not joint_contract.is_absolute_target:
        if proprio_state is None:
            raise ValueError("Chunk-anchor joint-position decoding requires proprio_state")
        return joint_contract.to_absolute(physical, proprio_state)
    return physical


__all__ = [
    "build_default_policy_inputs",
    "configure_default_policy_input_runtime",
    "decode_default_policy_actions",
    "encode_default_policy_action_prefix",
    "infer_default_policy",
    "normalize_policy_input_contract",
    "prepare_policy_images",
    "prepare_policy_state",
]
