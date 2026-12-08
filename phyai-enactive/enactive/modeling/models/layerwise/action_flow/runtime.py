"""Pi specialization of the shared Enactive MoT condition/action contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece
import torch
import torch.nn.functional as F
from transformers import BatchFeature

from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.checkpoint.schema import POLICY_TOKENIZER_FILENAME
from enactive.core.checkpoint.metadata import load_joint_position_action_contract
from enactive.core.common.quantiles import normalize_quantiles
from enactive.modeling.ops.arithmetic import PIXEL_NORMALIZATION
from enactive.core.common.image_processing import (
    to_image_batch_tensor,
    to_image_tensor,
    resize_with_pad,
    call_processor_on_device,
    call_prompt_builder_on_device,
)
from enactive.modeling.models.common.enactive_base import build_policy_inputs_by_row, concatenate_policy_input_rows
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    normalize_flow_matching_padding_mode,
)
from enactive.modeling.models.common.rtc_training import attach_flow_training_seeds
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.config import OperatorSelection
from enactive.modeling.ops.arithmetic_spec import PIXEL_NORM_TENSOR_RESCALE_EAGER
from enactive.modeling.models.common.state_input import (
    resolve_understander_state_prompt_dims,
    uses_und_state,
)
from enactive.core.prompt.config import load_prompt_adapter
from enactive.core.prompt.state import (
    format_understander_state_prompt,
)
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    resolve_visual_history_num_frames,
    validate_visual_history_generation,
    validate_visual_history_views,
)

OPENPI_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
OPENPI_MODEL_ACTION_DIM = 32
OPENPI_MODEL_STATE_DIM = 32
OPENPI_MODEL_IMAGE_SIZE = 224
OPENPI_MODEL_TOKEN_LEN = 200
LIBERO_JOINT_PHYSICAL_CONTRACT = "libero_joint_physical_v1"
JOINT_POSITION_PHYSICAL_CONTRACT = "joint_position_physical_v1"
_POLICY_VIEW_NAMES = ("base", "left_wrist", "right_wrist")


def _prepare_pi05_state(state, normalize_state):
    normalized = normalize_state(np.asarray(state, dtype=np.float32).reshape(-1))
    if normalized.size > OPENPI_MODEL_STATE_DIM:
        raise ValueError(f"Pi0.5 state has {normalized.size} dims; maximum is {OPENPI_MODEL_STATE_DIM}")
    # Quantization consumes the declared normalization arithmetic before the
    # model tensor is cast. Casting here can change bins near an edge.
    return np.pad(normalized, (0, OPENPI_MODEL_STATE_DIM - normalized.size))


def _prepare_pi05_images(
    views, *, image_size, device=None, pixel_normalization=PIXEL_NORM_TENSOR_RESCALE_EAGER, return_uint8=False
):
    if not isinstance(views, dict) or not all(key in views for key in ("base", "left_wrist")):
        raise ValueError("Pi0.5 inputs require base and left_wrist RGB views")

    def prepare(image):
        if return_uint8:
            pixels = to_image_tensor(image, device=device if device is not None else "cpu")
            return _resize_openpi_pixels(pixels, size=image_size)
        return preprocess_openpi_image(image, size=image_size, device=device, pixel_normalization=pixel_normalization)

    base = prepare(views["base"])
    left_wrist = prepare(views["left_wrist"])
    has_right_wrist = views.get("right_wrist") is not None
    if has_right_wrist:
        right_wrist = prepare(views["right_wrist"])
    else:
        full_like = torch.full_like if isinstance(base, torch.Tensor) else np.full_like
        right_wrist = full_like(base, 0 if return_uint8 else -1.0)
    stack = torch.stack if isinstance(base, torch.Tensor) else np.stack
    return stack((base, left_wrist, right_wrist)), [True, True, has_right_wrist]


def _tokenize_pi05_inputs(prompt, *, tokenizer, max_token_len, image_token_id, image_seq_len, image_present):
    if tokenizer is None:
        raise RuntimeError("Pi0.5 policy input runtime is not configured")
    # The prompt owner has already cleaned the instruction and rendered state.
    # Keep internal newlines/trailing spaces; only tokenize the final newline
    # separately to preserve the existing instruction-only reference contract.
    text = str(prompt)
    tokens = (
        tokenizer.encode(text[:-1], add_bos=True) + tokenizer.encode("\n")
        if text.endswith("\n")
        else tokenizer.encode(text, add_bos=True)
    )[:max_token_len]
    language_ids = np.zeros(max_token_len, dtype=np.int64)
    language_mask = np.zeros(max_token_len, dtype=np.bool_)
    language_ids[: len(tokens)] = tokens
    language_mask[: len(tokens)] = True
    image_ids = np.full(len(image_present) * image_seq_len, image_token_id, dtype=np.int64)
    image_mask = np.repeat(np.asarray(image_present, dtype=np.bool_), image_seq_len)
    return np.concatenate((image_ids, language_ids)), np.concatenate((image_mask, language_mask))


def _render_pi05_prompt(
    prompt_adapter,
    *,
    instruction,
    state,
    state_input_mode,
    state_prompt_dims,
    prompt_images=None,
    processor=None,
    prompt_runtime=None,
    inference=False,
):
    """Render the selected prompt before either model-ready serialization path."""
    if prompt_adapter is None:
        return str(instruction).strip().replace("_", " ").replace("\n", " ") + "\n"
    state_context = (
        format_understander_state_prompt(prompt_adapter, state, dims=state_prompt_dims)
        if uses_und_state(state_input_mode)
        else ""
    )
    return prompt_adapter.render_sample(
        processor=processor,
        instruction=instruction,
        prompt_images=prompt_images,
        state=state[:state_prompt_dims],
        summary_context=state_context,
        sub_mode=(prompt_runtime.context_sub_mode if prompt_runtime is not None else None),
        inference=inference,
    ).prompt_text


def _prepare_pi05_visual_history(
    feature,
    *,
    image_size,
    image_seq_len,
    normalize_state,
    visual_memory,
    device=None,
    pixel_normalization=PIXEL_NORM_TENSOR_RESCALE_EAGER,
):
    """Use the same image/state preprocessing for training and online history."""
    from enactive.modeling.components.visual_memory.processor import validate_observation_history

    current = feature.get("rgb_views", {})
    validated = validate_observation_history(
        feature, visual_memory, current_views=[view for view in _POLICY_VIEW_NAMES if current.get(view) is not None]
    )
    if validated is None:
        return {}
    views, frames, gaps = validated
    processed = [
        [
            preprocess_openpi_image(
                frame, size=image_size, device=device, pixel_normalization=pixel_normalization
            )
            for frame in video
        ]
        for video in frames
    ]
    processed = (
        torch.stack([torch.stack(video) for video in processed]) if device is not None else np.asarray(processed)
    )
    patch_side = int(round(image_seq_len**0.5))
    if patch_side * patch_side != image_seq_len:
        raise ValueError("Visual-memory image tokens must form a square patch grid")
    result = {
        "visual_memory_pixel_values_videos": processed[None],
        "visual_memory_video_grid_thw": np.tile(np.asarray([len(gaps), patch_side, patch_side]), (1, len(views), 1)),
        "visual_memory_view_indices": np.asarray([[_POLICY_VIEW_NAMES.index(view) for view in views]], dtype=np.int64),
        "visual_memory_frame_gaps": gaps[None],
    }
    return result


class Pi05TrainingFeatureAdapter:
    """Convert one physical control sample into the Pi0.5 tensor contract."""

    def __init__(
        self,
        *,
        tokenizer_path: str | Path | None,
        norm_stats: dict[str, Any],
        image_token_id: int,
        image_seq_len: int,
        image_size: int = OPENPI_MODEL_IMAGE_SIZE,
        max_token_len: int = OPENPI_MODEL_TOKEN_LEN,
        prompt_collator_enabled: bool = False,
        prompt_collator_requires_cot: bool = False,
        visual_memory: dict | None = None,
        prompt_path: str | Path | None = None,
        state_input_mode: str = "gen",
        understander_state_prompt_dims: int = 4,
        pixel_normalization: OperatorSelection = PIXEL_NORM_TENSOR_RESCALE_EAGER,
    ) -> None:
        path = Path(tokenizer_path).expanduser().resolve() if tokenizer_path is not None else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Pi0.5 policy tokenizer not found: {path}")
        if path is None and not prompt_collator_enabled:
            raise ValueError("Pi0.5 model-ready training requires checkpoint-local policy_tokenizer.model")
        if not all(key in norm_stats for key in ("state", "action")):
            raise ValueError("Pi0.5 training input runtime requires state/action quantile stats")
        self._tokenizer_bytes = path.read_bytes() if path is not None else None
        self._tokenizer: sentencepiece.SentencePieceProcessor | None = None
        self.norm_stats = norm_stats
        self.image_token_id = int(image_token_id)
        self.image_seq_len = int(image_seq_len)
        self.image_size = int(image_size)
        self.max_token_len = int(max_token_len)
        self.prompt_collator_enabled = bool(prompt_collator_enabled)
        self.pixel_normalization = normalize_optional_operator_selection("pixel_normalization", pixel_normalization, default=PIXEL_NORM_TENSOR_RESCALE_EAGER)
        if self.prompt_collator_enabled and self.pixel_normalization != PIXEL_NORM_TENSOR_RESCALE_EAGER:
            raise ValueError(
                f"operators.pixel_normalization={self.pixel_normalization.key!r} requires model-ready Pi image inputs; "
                "processor collation owns its own pixel normalization"
            )
        self.prompt_collator_requires_cot = bool(prompt_collator_requires_cot)
        self.model_ready_batch = not self.prompt_collator_enabled
        self.visual_memory = normalize_visual_memory_config(visual_memory)
        # Store the path rather than a module so DataLoader spawn can pickle us.
        self.prompt_path = str(prompt_path) if prompt_path is not None else None
        self.state_input_mode = state_input_mode
        self.state_prompt_dims = int(understander_state_prompt_dims)

    def _sentencepiece(self) -> sentencepiece.SentencePieceProcessor:
        if self._tokenizer_bytes is None:
            raise RuntimeError("Pi0.5 model-ready tokenization requires policy_tokenizer.model")
        if self._tokenizer is None:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=self._tokenizer_bytes)
        return self._tokenizer

    def __call__(self, feature: dict[str, Any]) -> dict[str, Any]:
        return self._prepare(feature, device=None)

    def prepare_on_device(self, feature: dict[str, Any], *, device) -> dict[str, Any]:
        return self._prepare(feature, device=device)

    def _prepare(self, feature: dict[str, Any], *, device) -> dict[str, Any]:
        history_inputs = _prepare_pi05_visual_history(
            feature,
            image_size=self.image_size,
            image_seq_len=self.image_seq_len,
            normalize_state=lambda state: normalize_quantiles(state, self.norm_stats["state"]),
            visual_memory=self.visual_memory,
            device=device,
            pixel_normalization=self.pixel_normalization,
        )
        pixel_values, image_present = _prepare_pi05_images(
            feature.get("rgb_views"),
            image_size=self.image_size,
            device=device,
            pixel_normalization=self.pixel_normalization,
            return_uint8=self.prompt_collator_enabled,
        )
        state = _prepare_pi05_state(
            feature["state"],
            lambda value: normalize_quantiles(value, self.norm_stats["state"]),
        )

        physical_actions = np.asarray(feature["actions"], dtype=np.float32)
        normalized_actions = normalize_quantiles(physical_actions, self.norm_stats["action"])
        if normalized_actions.shape[-1] > OPENPI_MODEL_ACTION_DIM:
            raise ValueError(f"Pi0.5 action dim exceeds {OPENPI_MODEL_ACTION_DIM}: {normalized_actions.shape}")
        actions = np.pad(
            normalized_actions,
            ((0, 0), (0, OPENPI_MODEL_ACTION_DIM - normalized_actions.shape[-1])),
        ).astype(np.float32)
        action_mask = np.zeros_like(actions, dtype=np.bool_)
        action_mask[:, : normalized_actions.shape[-1]] = True

        sample_meta = feature.get("sample_meta")
        if isinstance(sample_meta, dict) and sample_meta.get("action_is_pad") is not None:
            action_is_pad = np.asarray(sample_meta["action_is_pad"], dtype=np.bool_).reshape(-1)
            if action_is_pad.shape[0] != action_mask.shape[0]:
                raise ValueError(
                    "Pi0.5 action_is_pad length does not match the action horizon: "
                    f"{action_is_pad.shape[0]} != {action_mask.shape[0]}"
                )
            if not sample_meta.get("supervise_repeated_action_tail", False):
                action_mask[action_is_pad] = False
        if self.prompt_collator_enabled:
            cot = str(feature.get("cot") or "").strip()
            subtask_source = str(sample_meta.get("subtask_source") or "") if isinstance(sample_meta, dict) else ""
            if self.prompt_collator_requires_cot and (not cot or subtask_source == "episode_instruction_fallback"):
                raise ValueError(
                    "Pi0.5 subtask context training requires a frame-level task_index label "
                    "resolved from LeRobot meta/tasks parquet"
                )
            state_tensor = torch.from_numpy(state.astype(np.float32)).view(1, 1, -1)
            return {
                "instruction": str(feature["instruction"]),
                "cot": cot,
                "understander_images": pixel_values.unsqueeze(0),
                "action_input": BatchFeature(
                    {
                        "state": state_tensor,
                        "action": torch.from_numpy(actions).unsqueeze(0),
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
                **{key: torch.as_tensor(value, device=device) for key, value in history_inputs.items()},
            }

        prompt_text = _render_pi05_prompt(
            load_prompt_adapter(self.prompt_path) if self.prompt_path else None,
            instruction=feature["instruction"],
            state=state,
            state_input_mode=self.state_input_mode,
            state_prompt_dims=self.state_prompt_dims,
            prompt_images=_pi05_uint8_prompt_images(pixel_values),
        )
        input_ids, attention_mask = _tokenize_pi05_inputs(
            prompt_text,
            tokenizer=self._sentencepiece(),
            max_token_len=self.max_token_len,
            image_token_id=self.image_token_id,
            image_seq_len=self.image_seq_len,
            image_present=image_present,
        )
        position_ids = np.cumsum(attention_mask.astype(np.int64)) - 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "state": state.astype(np.float32),
            "actions": actions,
            "action_mask": action_mask,
            "sample_meta": sample_meta,
            **history_inputs,
        }


def build_pi05_training_feature_adapter(
    model: Any,
    *,
    sample_contract: str,
    policy_tokenizer_path: str | Path | None,
    norm_stats: dict[str, Any] | None,
    prompt_collator_enabled: bool = False,
    prompt_collator_requires_cot: bool = False,
) -> Pi05TrainingFeatureAdapter | None:
    if sample_contract == "vla":
        return None
    if sample_contract not in {
        LIBERO_JOINT_PHYSICAL_CONTRACT,
        JOINT_POSITION_PHYSICAL_CONTRACT,
        "control_action_physical_v1",
    }:
        raise ValueError(f"Pi does not support training sample contract {sample_contract!r}")
    if policy_tokenizer_path is None and not prompt_collator_enabled:
        raise ValueError(
            "Pi0.5 joint-position training requires checkpoint-local policy_tokenizer.model; "
            "reconvert or migrate the checkpoint with an explicit policy tokenizer source"
        )
    if norm_stats is None:
        raise ValueError("Pi0.5 joint-position training requires dataset quantile stats")
    return Pi05TrainingFeatureAdapter(
        tokenizer_path=policy_tokenizer_path,
        norm_stats=norm_stats,
        image_token_id=int(model.understander.config.image_token_id),
        image_seq_len=_pi05_image_seq_len(model),
        image_size=resolve_pi05_image_size(model),
        prompt_collator_enabled=prompt_collator_enabled,
        prompt_collator_requires_cot=prompt_collator_requires_cot,
        visual_memory=getattr(getattr(model, "config", None), "visual_memory", None),
        prompt_path=getattr(getattr(model, "config", None), "prompt_path", None),
        state_input_mode=getattr(getattr(model, "config", None), "state_input_mode", "gen"),
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(model),
        pixel_normalization=normalize_optional_operator_selection("pixel_normalization", (getattr(getattr(model, "config", None), "operators", None) or {}).get("pixel_normalization"), default=PIXEL_NORM_TENSOR_RESCALE_EAGER),
    )


def adapt_pi_training_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Map flat Pi training tensors to the model's action_input contract."""

    adapted = attach_flow_training_seeds(
        batch,
        domains=("flow_noise", "flow_time", "flow_rtc_prefix"),
    )
    adapted.pop("generator_images", None)
    adapted.pop("understander_images", None)
    adapted.pop("understander_current_view_images", None)
    required = ("state", "actions", "action_mask")
    missing = [key for key in required if key not in adapted]
    if missing:
        return adapted
    adapted["action_input"] = BatchFeature(
        {
            "state": adapted.pop("state"),
            "action": adapted.pop("actions"),
            "action_mask": adapted.pop("action_mask"),
        }
    )
    return adapted


def build_pi05_normalized_batch(
    model: Any,
    *,
    images: dict[str, torch.Tensor],
    image_masks: dict[str, torch.Tensor],
    state: torch.Tensor,
    tokenized_prompt: torch.Tensor,
    tokenized_prompt_mask: torch.Tensor,
    actions: torch.Tensor,
    valid_action_dim: int,
) -> dict[str, Any]:
    """Package already normalized, tokenized dense observations for action flow.

    The caller owns normalization and tokenization. This boundary only assembles
    image tokens, attention and the action container; model input adaptation owns
    the single training augmentation. Dense action chunks include repeated tails.
    """
    batch_size = len(state)
    if state.shape != (batch_size, OPENPI_MODEL_STATE_DIM):
        raise ValueError("Normalized state must have shape [B,32]")
    if actions.ndim != 3 or actions.shape[0] != batch_size or actions.shape[2] != OPENPI_MODEL_ACTION_DIM:
        raise ValueError("Normalized actions must have shape [B,H,32]")
    if not 0 < valid_action_dim <= OPENPI_MODEL_ACTION_DIM:
        raise ValueError("Physical action width must lie in [1,32]")
    if (
        tokenized_prompt.ndim != 2
        or tokenized_prompt.shape != tokenized_prompt_mask.shape
        or len(tokenized_prompt) != batch_size
    ):
        raise ValueError("Token IDs and masks must have matching [B,T] shapes")
    pixels, masks = [], []
    for name in OPENPI_IMAGE_KEYS:
        value = images[name]
        if value.ndim != 4 or len(value) != batch_size:
            raise ValueError("Normalized images must have batch and RGB dimensions")
        if value.shape[-1] == 3:
            value = value.permute(0, 3, 1, 2)
        if value.shape[1] != 3 or not value.is_floating_point():
            raise ValueError("Normalized images must be floating RGB tensors")
        pixels.append(value.float())
        masks.append(image_masks[name].to(device=state.device, dtype=torch.bool).reshape(batch_size, 1))
    seq_len = _pi05_image_seq_len(model)
    image_mask = torch.cat(masks, dim=1).repeat_interleave(seq_len, dim=1)
    image_ids = torch.full(
        image_mask.shape, int(model.understander.config.image_token_id), dtype=torch.long, device=state.device
    )
    input_ids = torch.cat((image_ids, tokenized_prompt.to(device=state.device, dtype=torch.long)), dim=1)
    attention_mask = torch.cat((image_mask, tokenized_prompt_mask.to(device=state.device, dtype=torch.bool)), dim=1)
    action_mask = torch.zeros_like(actions, dtype=torch.bool)
    action_mask[..., :valid_action_dim] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": attention_mask.long().cumsum(dim=1) - 1,
        "pixel_values": torch.stack(pixels, dim=1),
        "action_input": BatchFeature({"state": state.float(), "action": actions.float(), "action_mask": action_mask}),
    }


def preprocess_openpi_image(
    image: Any,
    *,
    size: int = OPENPI_MODEL_IMAGE_SIZE,
    device: torch.device | str | None = None,
    pixel_normalization: OperatorSelection = PIXEL_NORM_TENSOR_RESCALE_EAGER,
) -> np.ndarray | torch.Tensor:
    """Match OpenPI pixels; transfer raw pixels before resize/normalization.

    Omitting device retains the NumPy CPU utility contract. Model entry points
    provide their device and receive a tensor without a host round trip.

    ``fp32_divide`` reproduces FP32 division rounding for uint8 pixels before
    FP32 multiply/subtract. Only the division uses a temporary FP64 tensor;
    model precision and the reference device arithmetic are unchanged.
    """
    selection = normalize_optional_operator_selection("pixel_normalization", pixel_normalization, default=PIXEL_NORM_TENSOR_RESCALE_EAGER)
    pixels = to_image_tensor(image, device=device if device is not None else "cpu")
    normalized = _normalize_openpi_pixels(pixels, size=size, selection=selection)
    return normalized.numpy() if device is None else normalized


def _normalize_openpi_pixels(
    pixels: torch.Tensor, *, size: int, selection: OperatorSelection
) -> torch.Tensor:
    if selection != PIXEL_NORM_TENSOR_RESCALE_EAGER and pixels.dtype != torch.uint8:
        raise TypeError("operators.pixel_normalization=fp32_divide/torch_eager requires uint8 input images")
    return PIXEL_NORMALIZATION.resolve(selection)(_resize_openpi_pixels(pixels, size=size))


def _resize_openpi_pixels(pixels: torch.Tensor, *, size: int) -> torch.Tensor:
    pixels = (255.0 * pixels).to(torch.uint8) if pixels.is_floating_point() else pixels.to(torch.uint8)
    return resize_with_pad(pixels, (size, size))


def _square_image_size(value: Any) -> int | None:
    if isinstance(value, dict):
        height = value.get("height", value.get("shortest_edge"))
        width = value.get("width", value.get("shortest_edge"))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        height, width = value
    elif value is not None and not isinstance(value, bool):
        height = width = value
    else:
        return None
    try:
        height = int(height)
        width = int(width)
    except (TypeError, ValueError):
        return None
    if height <= 0 or width <= 0:
        return None
    if height != width:
        raise ValueError(f"Pi policy image preprocessing requires a square size, got {height}x{width}")
    return height


def resolve_pi05_image_size(model: Any) -> int:
    """Resolve checkpoint-local processor/vision image size for Pi inputs."""

    processor = getattr(model, "understander_processor", None)
    image_processor = getattr(processor, "image_processor", None)
    for value in (
        getattr(image_processor, "size", None),
        getattr(image_processor, "crop_size", None),
    ):
        resolved = _square_image_size(value)
        if resolved is not None:
            return resolved
    understander_config = getattr(getattr(model, "understander", None), "config", None)
    vision_config = getattr(understander_config, "vision_config", None)
    resolved = _square_image_size(getattr(vision_config, "image_size", None))
    return resolved if resolved is not None else OPENPI_MODEL_IMAGE_SIZE


def augment_openpi_pi05_images(pixel_values: torch.Tensor, *, mode: str = "random") -> torch.Tensor:
    """Apply the image transform selected by the training caller."""

    if mode == "none":
        return flatten_openpi_pi05_images(pixel_values)
    if mode not in {"random", "fixed_crop"}:
        raise ValueError("Image training augmentation must be random, fixed_crop, or none")

    if pixel_values.ndim == 4:
        if pixel_values.shape[0] % 3 != 0:
            raise ValueError(
                "OpenPI pi0.5 augmentation expects flattened pixel_values [B*3,C,H,W] "
                f"or grouped [B,3,C,H,W], got {tuple(pixel_values.shape)}"
            )
        pixel_values = pixel_values.reshape(pixel_values.shape[0] // 3, 3, *pixel_values.shape[1:])
    if pixel_values.ndim != 5 or pixel_values.shape[1] != 3:
        raise ValueError(f"OpenPI pi0.5 augmentation expects pixel_values [B,3,C,H,W], got {tuple(pixel_values.shape)}")
    batch, views, channels, height, width = pixel_values.shape
    if channels != 3:
        raise ValueError(f"OpenPI pi0.5 images must be RGB, got channels={channels}")

    if mode == "fixed_crop":
        from torchvision.transforms import functional as TF

        # Explicit deterministic crop, including torchvision antialiasing. This
        # mode consumes no RNG and preserves wrist views and the masked slot.
        views_out = []
        for view_index in range(views):
            image = pixel_values[:, view_index] / 2.0 + 0.5
            if view_index == 0:
                image = torch.stack(
                    [
                        TF.rotate(
                            TF.resize(
                                TF.crop(row, 0, 0, int(height * 0.95), int(width * 0.95)),
                                [height, width],
                                antialias=True,
                            ),
                            0.0,
                            fill=0,
                        )
                        for row in image
                    ]
                )
            views_out.append(image * 2.0 - 1.0)
        return torch.stack(views_out, dim=1).reshape(batch * views, channels, height, width)

    augmented: list[torch.Tensor] = []
    for view_index in range(views):
        image = pixel_values[:, view_index].permute(0, 2, 3, 1) / 2.0 + 0.5
        if view_index == 0:
            crop_height = int(height * 0.95)
            crop_width = int(width * 0.95)
            max_h = height - crop_height
            max_w = width - crop_width
            if max_h > 0 and max_w > 0:
                start_h = torch.randint(0, max_h + 1, (1,), device=image.device)
                start_w = torch.randint(0, max_w + 1, (1,), device=image.device)
                if image.is_cuda:
                    rows = start_h + torch.arange(crop_height, device=image.device)
                    columns = start_w + torch.arange(crop_width, device=image.device)
                    image = image[:, rows[:, None], columns, :]
                else:
                    image = image[:, start_h : start_h + crop_height, start_w : start_w + crop_width, :]
            image = F.interpolate(
                image.permute(0, 3, 1, 2),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)

            angle = torch.rand(1, device=image.device) * 10 - 5
            if torch.abs(angle) > 0.1:
                angle_rad = angle * torch.pi / 180.0
                cos_a = torch.cos(angle_rad)
                sin_a = torch.sin(angle_rad)
                grid_x = torch.linspace(-1, 1, width, device=image.device)
                grid_y = torch.linspace(-1, 1, height, device=image.device)
                grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
                grid = torch.stack(
                    [grid_x * cos_a - grid_y * sin_a, grid_x * sin_a + grid_y * cos_a],
                    dim=-1,
                ).unsqueeze(0).expand(batch, -1, -1, -1)
                image = F.grid_sample(
                    image.permute(0, 3, 1, 2),
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).permute(0, 2, 3, 1)

        brightness_factor = 0.7 + torch.rand(1, device=image.device) * 0.6
        image = image * brightness_factor
        contrast_factor = 0.6 + torch.rand(1, device=image.device) * 0.8
        mean = image.mean(dim=(1, 2, 3), keepdim=True)
        image = (image - mean) * contrast_factor + mean
        saturation_factor = 0.5 + torch.rand(1, device=image.device)
        gray = image.mean(dim=-1, keepdim=True)
        image = gray + (image - gray) * saturation_factor
        image = torch.clamp(image, 0, 1) * 2.0 - 1.0
        augmented.append(image.permute(0, 3, 1, 2))

    return torch.stack(augmented, dim=1).reshape(batch * views, channels, height, width)


def flatten_openpi_pi05_images(pixel_values: torch.Tensor) -> torch.Tensor:
    if pixel_values.ndim == 4:
        return pixel_values
    if pixel_values.ndim != 5 or pixel_values.shape[1] != 3:
        raise ValueError(f"Expected OpenPI images [B,3,C,H,W], got {tuple(pixel_values.shape)}")
    return pixel_values.reshape(-1, *pixel_values.shape[-3:])


def adapt_openpi_pi05_batch(
    model: Any,
    inputs: dict[str, Any],
    *,
    training: bool,
    image_training_augmentation: str | None = None,
) -> dict[str, Any]:
    """Apply Pi0.5's model-owned image batch contract when selected by config."""

    backend = getattr(model, "understander_backend", None)
    if not bool(getattr(backend, "uses_pi_reference_numerics", False)):
        return inputs
    pixel_values = inputs.get("pixel_values")
    if pixel_values is None:
        return inputs
    adapted = dict(inputs)
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        parameter = next(parameters(), None)
        if parameter is not None:
            pixel_values = pixel_values.to(device=parameter.device)
    adapted["pixel_values"] = (
        augment_openpi_pi05_images(
            pixel_values,
            mode="random" if image_training_augmentation is None else image_training_augmentation,
        )
        if training and inputs.get("visual_memory_pixel_values_videos") is None
        else flatten_openpi_pi05_images(pixel_values)
    )
    return adapted


def build_cuda_graph_training_preparer(model, prefix_length):
    flow = model.generator.flow_model
    if (
        model.understander_backend.name != "paligemma"
        or normalize_visual_memory_config(model.config.visual_memory)["type"] != "native"
        or flow.use_abs_loss
        or flow.generator_memory is not None
        or flow.config.rtc_training_max_delay_steps
        or getattr(model, "_representation_training_enabled", False)
        or model._discrete_action_classifier() is not None
    ):
        raise ValueError("CUDA Graph training requires the stateless PaliGemma action loss with native vision")

    def prepare(payload):
        if payload.get("compute_lm_loss", True) or any(
            payload.get(name) is not None for name in ("geometry_inputs_embeds", "geometry_memory_pixel_values")
        ):
            raise ValueError("CUDA Graph training requires action-only batches without geometry tokens")
        for name, fill in (
            ("input_ids", 0),
            ("attention_mask", 0),
            ("position_ids", 0),
            ("und_ar_mask", 0),
            ("labels", -100),
            ("prompt_input_ids", 0),
            ("prompt_attention_mask", 0),
        ):
            value = payload.get(name)
            if isinstance(value, torch.Tensor):
                padding = prefix_length - value.shape[-1]
                if padding < 0:
                    raise ValueError(f"{name} exceeds the configured CUDA Graph prefix length {prefix_length}")
                if padding:
                    payload[name] = F.pad(value, (0, padding), value=fill)
        actions = payload["action_input"]["action"]
        draw_bits = {}
        if payload.get("noise") is None:
            scale = float(flow.config.training_noise_std)
            noise = (
                flow.sample_noise(payload.get("flow_noise_seeds"), shape=actions.shape, device=actions.device) * scale
                if scale
                else torch.zeros_like(actions, dtype=torch.float32)
            )
            draw_bits["noise"] = noise.view(torch.int32)
        if payload.get("time") is None:
            time = flow.sample_time(
                payload.get("flow_time_seeds"), batch_size=actions.shape[0], device=actions.device, dtype=torch.float32
            )
            draw_bits["time"] = time.view(torch.int32)
        payload["_flow_draw_bits"] = draw_bits
        for name in ("flow_noise_seeds", "flow_time_seeds", "flow_rtc_prefix_seeds", "visual_memory_global_step"):
            payload.pop(name, None)
        return payload

    return prepare


def resolve_pi05_tokenizer_path(
    checkpoint: str | Path,
    manifest: dict[str, Any],
) -> Path:
    root = Path(checkpoint).expanduser().resolve()
    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Pi0.5 checkpoint manifest is missing runtime")
    tokenizer_file = runtime.get("policy_tokenizer_file")
    if tokenizer_file != POLICY_TOKENIZER_FILENAME:
        raise ValueError(
            "Pi0.5 checkpoint must contain its policy tokenizer and declare "
            f"runtime.policy_tokenizer_file={POLICY_TOKENIZER_FILENAME!r}"
        )
    tokenizer_path = root / tokenizer_file
    if not tokenizer_path.is_file() or tokenizer_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Checkpoint-local policy tokenizer not found: {tokenizer_path}")
    return tokenizer_path


def _pi05_image_seq_len(model: Any) -> int:
    text_config = model.understander.config.text_config
    configured = getattr(text_config, "num_image_tokens", None)
    if configured is not None:
        return int(configured)
    vision_config = model.understander.config.vision_config
    return int(vision_config.image_size // vision_config.patch_size) ** 2


def configure_pi05_policy_input_runtime(
    model: Any,
    *,
    checkpoint: str | Path,
    manifest: dict[str, Any],
    num_inference_steps: int,
    prompt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Initialize checkpoint-owned Pi0.5 policy input state on the model."""

    if manifest.get("model_family") != "layerwise" or model.config.generator_core != "action_flow":
        raise ValueError("Pi0.5 policy inputs require a Pi checkpoint")
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    normalizer = PolicyNormalizer.from_checkpoint(checkpoint, manifest)
    if normalizer.method != "quantile":
        raise ValueError(f"Pi0.5 policy inputs require quantile normalization, got {normalizer.method!r}")
    resolved_prompt_path, _prompt_source = resolve_prompt_path(
        checkpoint,
        prompt_path=prompt_path,
        env_var="ENACTIVE_SIM_PROMPT_PATH",
        repo_root=Path(__file__).resolve().parents[5],
        require_checkpoint=False,
    )
    model._pi05_policy_prompt_adapter = load_prompt_adapter(resolved_prompt_path)
    if model._pi05_policy_prompt_adapter.requires_processor_collation:
        if getattr(model, "understander_processor", None) is None:
            raise RuntimeError("Chat-template Pi policy input requires a checkpoint-local processor")
        model._pi05_policy_tokenizer = None
    else:
        tokenizer_path = resolve_pi05_tokenizer_path(checkpoint, manifest)
        model._pi05_policy_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=tokenizer_path.read_bytes())
    model._pi05_policy_image_token_id = int(model.understander.config.image_token_id)
    model._pi05_policy_image_seq_len = _pi05_image_seq_len(model)
    model._pi05_policy_max_token_len = OPENPI_MODEL_TOKEN_LEN
    flow_config = model.generator.flow_model.config
    model._pi05_policy_action_dim = int(flow_config.action_dim)
    model._pi05_policy_action_horizon = int(flow_config.action_horizon)
    model._pi05_policy_num_inference_steps = int(num_inference_steps)
    prepare_processor = getattr(model, "prepare_understander_processor_for_visual_memory", None)
    processor = getattr(model, "understander_processor", None)
    if processor is not None and callable(prepare_processor):
        prompt_image_count = getattr(
            model._pi05_policy_prompt_adapter.prompt_module,
            "NUM_UNDERSTANDER_IMAGES",
            None,
        )
        prepare_processor(
            processor,
            visual_memory=getattr(getattr(model, "config", None), "visual_memory", None),
            num_frames=(
                resolve_visual_history_num_frames(
                    getattr(model.config, "visual_memory", None),
                    default=int(prompt_image_count or 1),
                )
                if prompt_image_count is not None or getattr(model.config, "visual_memory", None)
                else None
            ),
        )
    model._pi05_policy_prompt_runtime = model._pi05_policy_prompt_adapter.resolve_runtime(
        getattr(model.config, "inference_context_mix", None),
        recipe_name=Path(resolved_prompt_path).stem,
    )
    validate_visual_history_generation(
        getattr(model.config, "visual_memory", None),
        infer_generate=bool(getattr(model._pi05_policy_prompt_runtime, "infer_generate", False)),
        physical_history=True,
    )
    model._pi05_policy_normalizer = normalizer
    model._pi05_joint_position_action_contract = load_joint_position_action_contract(
        checkpoint,
        manifest,
    )
    joint_contract = model._pi05_joint_position_action_contract
    if joint_contract is not None and joint_contract.action_dim != model._pi05_policy_normalizer.action_dim:
        raise ValueError(
            "Pi0.5 joint action metadata/normalization width mismatch: "
            f"metadata={joint_contract.action_dim} "
            f"normalization={model._pi05_policy_normalizer.action_dim}"
        )
    return pi05_policy_input_metadata(model)


def _pi05_uint8_prompt_images(pixel_values: np.ndarray) -> list[np.ndarray]:
    """Convert OpenPI-normalized CHW images back to processor-ready HWC uint8."""

    if isinstance(pixel_values, torch.Tensor):
        uint8 = ((pixel_values + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return [image.permute(1, 2, 0).contiguous() for image in uint8]
    uint8 = np.rint((pixel_values + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return [np.ascontiguousarray(np.transpose(image, (1, 2, 0))) for image in uint8]


def _build_pi05_processor_prompt_inputs(
    model: Any,
    *,
    prompt_text: str,
    prompt_images: list[np.ndarray],
    device: torch.device,
    add_special_tokens: bool,
) -> dict[str, torch.Tensor] | None:
    processor = getattr(model, "understander_processor", None)
    prompt_input_builder = getattr(processor, "enactive_build_prompt_inputs", None)
    prompt_adapter = getattr(model, "_pi05_policy_prompt_adapter", None)
    if getattr(prompt_adapter, "prompt_serialization", None) == "raw_text" and callable(prompt_input_builder):
        inputs = call_prompt_builder_on_device(
            prompt_input_builder,
            device=device,
            texts=[prompt_text],
            batch_images=[prompt_images],
            padding=True,
        )
    elif processor is not None:
        inputs = call_processor_on_device(
            processor,
            device=device,
            text=[prompt_text],
            images=[prompt_images],
            return_tensors="pt",
            padding=True,
            add_special_tokens=bool(add_special_tokens),
        )
    else:
        return None
    input_ids = inputs.get("input_ids")
    attention_mask = inputs.get("attention_mask")
    pixel_values = inputs.get("pixel_values")
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("Pi0.5 processor prompt contract must return tensor input_ids")
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("Pi0.5 processor prompt contract must return tensor attention_mask")
    if not isinstance(pixel_values, torch.Tensor):
        raise TypeError("Pi0.5 processor prompt contract must return tensor pixel_values")
    return {key: value.to(device=device) for key, value in inputs.items() if isinstance(value, torch.Tensor)}


def build_pi05_policy_inputs(
    model: Any,
    *,
    instruction: str,
    rgb_views: dict[str, np.ndarray],
    proprio_state: np.ndarray | None,
    device: torch.device,
    visual_memory_frames: dict | None = None,
    visual_memory_states: np.ndarray | None = None,
    visual_memory_frame_gaps: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build the Pi0.5 PaliGemma token/image/state policy input contract."""

    if visual_memory_states is not None:
        raise ValueError("Historical proprio inputs have been removed; provide current proprio_state only")
    image_size = resolve_pi05_image_size(model)
    pixel_selection = model.config.operator("pixel_normalization")
    pixel_values, image_present = _prepare_pi05_images(
        rgb_views,
        image_size=image_size,
        device=device,
        pixel_normalization=pixel_selection,
    )
    return _build_pi05_policy_inputs_from_pixels(
        model,
        instruction=instruction,
        rgb_views=rgb_views,
        proprio_state=proprio_state,
        device=device,
        pixel_values=pixel_values,
        image_present=image_present,
        image_size=image_size,
        pixel_selection=pixel_selection,
        visual_memory_frames=visual_memory_frames,
        visual_memory_frame_gaps=visual_memory_frame_gaps,
    )


def _build_pi05_policy_inputs_from_pixels(
    model: Any,
    *,
    instruction: str,
    rgb_views: dict[str, Any],
    proprio_state: np.ndarray | None,
    device: torch.device,
    pixel_values: torch.Tensor,
    image_present: list[bool],
    image_size: int,
    pixel_selection: OperatorSelection,
    visual_memory_frames: dict | None = None,
    visual_memory_frame_gaps: np.ndarray | None = None,
) -> dict[str, Any]:
    if proprio_state is None:
        raise ValueError("Pi0.5 policy input requires proprio_state")
    normalizer = getattr(model, "_pi05_policy_normalizer", None)
    if normalizer is None:
        raise RuntimeError("Pi0.5 online policy runtime is not configured")
    state = _prepare_pi05_state(proprio_state, normalizer.normalize_state)
    prompt_adapter = getattr(model, "_pi05_policy_prompt_adapter", None)
    prompt_runtime = getattr(model, "_pi05_policy_prompt_runtime", None)
    prompt_images = _pi05_uint8_prompt_images(pixel_values)
    prompt_text = _render_pi05_prompt(
        prompt_adapter,
        instruction=instruction,
        state=state,
        state_input_mode=getattr(getattr(model, "config", None), "state_input_mode", "gen"),
        state_prompt_dims=resolve_understander_state_prompt_dims(model),
        prompt_images=prompt_images,
        processor=getattr(model, "understander_processor", None),
        prompt_runtime=prompt_runtime,
        inference=True,
    )
    processor_inputs = None
    if prompt_adapter is not None and prompt_adapter.uses_processor_collation(
        getattr(prompt_runtime, "context_mix", None),
    ):
        processor_inputs = _build_pi05_processor_prompt_inputs(
            model,
            prompt_text=prompt_text,
            prompt_images=prompt_images,
            device=device,
            add_special_tokens=prompt_adapter.processor_add_special_tokens,
        )
    if processor_inputs is None:
        input_ids_np, attention_mask_np = _tokenize_pi05_inputs(
            prompt_text,
            tokenizer=getattr(model, "_pi05_policy_tokenizer", None),
            max_token_len=model._pi05_policy_max_token_len,
            image_token_id=model._pi05_policy_image_token_id,
            image_seq_len=model._pi05_policy_image_seq_len,
            image_present=image_present,
        )
        input_ids = torch.from_numpy(input_ids_np[None]).to(device)
        attention_mask = torch.from_numpy(attention_mask_np[None]).to(device)
        pixel_values_t = pixel_values
    else:
        if pixel_selection != PIXEL_NORM_TENSOR_RESCALE_EAGER:
            raise ValueError(
                "operators.pixel_normalization=fp32_divide/torch_eager requires model-ready Pi image inputs; "
                "processor collation owns its own pixel normalization"
            )
        input_ids = processor_inputs["input_ids"].to(dtype=torch.long)
        attention_mask = processor_inputs["attention_mask"].to(dtype=torch.long)
        pixel_values_t = processor_inputs["pixel_values"]
    position_ids = attention_mask.long().cumsum(dim=1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    action_input_data = {"state": torch.from_numpy(state[None, :].astype(np.float32)).to(device)}
    if getattr(model, "rlt_actor", None) is not None:
        action_input_data["physical_state"] = torch.as_tensor(
            np.array(proprio_state, copy=True), dtype=torch.float32, device=device
        )[None]
    flow_config = getattr(
        getattr(getattr(model, "generator", None), "flow_model", None),
        "config",
        None,
    )
    if (
        normalize_flow_matching_padding_mode(getattr(flow_config, "flow_matching_padding_mode", None))
        == FLOW_MATCHING_PADDING_MODE_VALID_ONLY
    ):
        model_action_dim = int(flow_config.action_dim)
        valid_action_dim = int(normalizer.action_dim)
        if valid_action_dim > model_action_dim:
            raise ValueError(f"Policy action dim {valid_action_dim} exceeds model action dim {model_action_dim}")
        action_mask = torch.zeros(
            (1, int(flow_config.action_horizon), model_action_dim),
            device=device,
            dtype=torch.bool,
        )
        action_mask[..., :valid_action_dim] = True
        action_input_data["action_mask"] = action_mask
    action_input = BatchFeature(action_input_data)
    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "pixel_values": pixel_values_t,
        "action_input": action_input,
    }
    if processor_inputs is not None:
        result.update(processor_inputs)
        result["input_ids"] = input_ids
        result["attention_mask"] = attention_mask
        result["position_ids"] = position_ids
        result["action_input"] = action_input
    result.update(
        {
            key: torch.as_tensor(value, device=device)
            for key, value in _prepare_pi05_visual_history(
                {
                    "rgb_views": rgb_views,
                    "state": proprio_state,
                    "visual_memory_frames": visual_memory_frames,
                    "visual_memory_frame_gaps": visual_memory_frame_gaps,
                },
                image_size=image_size,
                image_seq_len=model._pi05_policy_image_seq_len,
                normalize_state=normalizer.normalize_state,
                visual_memory=getattr(getattr(model, "config", None), "visual_memory", None),
                device=device,
                pixel_normalization=pixel_selection,
            ).items()
        }
    )
    return result


def build_pi05_policy_inputs_batch(
    model: Any,
    *,
    instructions: list[str],
    rgb_views: dict[str, Any],
    proprio_state: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Batch dense camera preprocessing while assembling each prompt through its usual owner."""
    right_images = rgb_views.get("right_wrist")
    sparse_right = isinstance(right_images, (list, tuple)) and any(image is None for image in right_images)
    dense_views = {
        name: rgb_views[name]
        for name in _POLICY_VIEW_NAMES
        if rgb_views.get(name) is not None and not (name == "right_wrist" and sparse_right)
    }
    if not {"base", "left_wrist"} <= dense_views.keys() or any(
        not isinstance(images, (torch.Tensor, np.ndarray)) or images.ndim != 4 for images in dense_views.values()
    ):
        return build_policy_inputs_by_row(
            model, instructions=instructions, rgb_views=rgb_views, proprio_state=proprio_state, device=device
        )
    image_size = resolve_pi05_image_size(model)
    pixel_selection = model.config.operator("pixel_normalization")
    pixels = {
        name: _normalize_openpi_pixels(
            to_image_batch_tensor(images, device=device), size=image_size, selection=pixel_selection
        )
        for name, images in dense_views.items()
    }
    right_wrist = pixels.get("right_wrist")
    if right_wrist is None:
        right_wrist = torch.full_like(pixels["base"], -1.0)
        if sparse_right:
            for index, image in enumerate(right_images):
                if image is not None:
                    right_wrist[index] = preprocess_openpi_image(
                        image, size=image_size, device=device, pixel_normalization=pixel_selection
                    )
    pixel_values = torch.stack((pixels["base"], pixels["left_wrist"], right_wrist), dim=1)
    rows = [
        _build_pi05_policy_inputs_from_pixels(
            model,
            instruction=instruction,
            rgb_views={name: value[index] for name, value in rgb_views.items()},
            proprio_state=proprio_state[index],
            device=device,
            pixel_values=pixel_values[index],
            image_present=[True, True, right_images[index] is not None if sparse_right else "right_wrist" in pixels],
            image_size=image_size,
            pixel_selection=pixel_selection,
        )
        for index, instruction in enumerate(instructions)
    ]
    return dict(concatenate_policy_input_rows(rows))


def pi05_policy_inference_kwargs(model: Any) -> dict[str, Any]:
    return {
        "num_inference_steps": int(model._pi05_policy_num_inference_steps),
        "action_dim": int(model._pi05_policy_action_dim),
    }


def pi05_policy_input_metadata(model: Any) -> dict[str, Any]:
    prompt_runtime = getattr(model, "_pi05_policy_prompt_runtime", None)
    metadata = {
        "pixel_normalization": model.config.operator("pixel_normalization").to_dict(),
        "model_action_dim": int(model._pi05_policy_action_dim),
        "model_action_horizon": int(model._pi05_policy_action_horizon),
        "policy_action_dim": int(model._pi05_policy_normalizer.action_dim),
        "policy_action_horizon": int(model._pi05_policy_action_horizon),
        "rtc_training_max_delay_steps": int(model.action_prefix_training_max_delay_steps),
        "inference_context_mix": (prompt_runtime.context_mix if prompt_runtime is not None else ""),
    }
    joint_contract = getattr(model, "_pi05_joint_position_action_contract", None)
    visual_memory = normalize_visual_memory_config(getattr(getattr(model, "config", None), "visual_memory", None))
    metadata["visual_memory"] = visual_memory
    metadata["policy_image_views"] = list(_POLICY_VIEW_NAMES)
    if visual_memory.get("history") is not None:
        validate_visual_history_views(visual_memory, current_views=_POLICY_VIEW_NAMES, history_views=_POLICY_VIEW_NAMES)
    if joint_contract is not None:
        metadata.update(
            {
                "model_action_representation": joint_contract.representation,
                "decoded_action_representation": "absolute_target",
                "joint_delta_mask": list(joint_contract.delta_mask),
                "model_action_reference_frame": joint_contract.reference_frame,
                "action_reference_frame": joint_contract.reference_frame,
            }
        )
    if getattr(model, "rlt_actor", None) is not None:
        metadata["policy_action_horizon"] = model.rlt_actor.chunk_size
        metadata["default_execute_horizon"] = model.rlt_actor.chunk_size
        metadata["supports_rtc"] = False
    return metadata


def encode_pi_policy_action_prefix(
    model: Any,
    actions: np.ndarray,
    *,
    proprio_state: np.ndarray | None,
    device: torch.device,
    normalizer: Any | None = None,
) -> torch.Tensor:
    """Encode canonical physical actions into the checkpoint's normalized model space."""

    physical = np.asarray(actions, dtype=np.float32)
    if physical.ndim != 2:
        raise ValueError(f"RTC action prefix must have shape [prefix, action_dim], got {physical.shape}")
    if normalizer is not None:
        normalize_prefix = getattr(normalizer, "normalize_action_prefix", None)
        if not callable(normalize_prefix):
            raise TypeError("RTC policy normalizer must implement normalize_action_prefix")
        normalized = np.asarray(normalize_prefix(physical), dtype=np.float32)
    else:
        joint_contract = getattr(model, "_pi05_joint_position_action_contract", None)
        if joint_contract is not None:
            if proprio_state is None:
                raise ValueError("joint RTC action prefix requires proprio_state")
            model_space = joint_contract.to_model_space(physical, proprio_state)
        else:
            model_space = physical
        normalized = model._pi05_policy_normalizer.normalize_actions(model_space)
    flow_config = getattr(
        getattr(getattr(model, "generator", None), "flow_model", None),
        "config",
        None,
    )
    model_action_dim = int(getattr(flow_config, "action_dim", model.resolve_action_dim()))
    if normalized.shape[1] > model_action_dim:
        raise ValueError(f"RTC action prefix has {normalized.shape[1]} dims; model accepts {model_action_dim}")
    padded = np.pad(
        normalized,
        ((0, 0), (0, model_action_dim - normalized.shape[1])),
    ).astype(np.float32)
    return torch.from_numpy(padded[None, ...]).to(device)


@torch.no_grad()
def infer_stateless_policy_batch(
    model: Any,
    *,
    instructions: list[str],
    rgb_views: dict[str, Any],
    proprio_state: Any,
    initial_noise: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run the existing policy input/inference/decode owners for a dense batch.

    Returns decoded physical actions, normalized proprioception and the model
    output. Optional initial noise is passed unchanged to the existing sampler.
    This boundary excludes recurrent policies and embedded small RL actors.
    """
    if getattr(model, "rlt_actor", None) is not None:
        raise ValueError("Batched VLA inference requires a checkpoint without an RL actor")
    if model.stream_capabilities.supports_stateful_policy:
        raise ValueError("Batched VLA inference requires a stateless policy")
    if getattr(model.config, "policy_input", None) is not None:
        raise ValueError("Batched VLA inference requires fixed-width token/image policy inputs")
    device = next(model.parameters()).device

    def as_numpy(value):
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    states = as_numpy(proprio_state)
    count = len(instructions)
    if states.ndim != 2 or len(states) != count or not count:
        raise ValueError("Batched proprioception and instructions must have matching nonempty rows")
    views = {name: value for name, value in rgb_views.items() if value is not None}
    if any(len(value) != count for value in views.values()):
        raise ValueError("Batched RGB views must match the instruction count")
    batch_builder = getattr(model, "build_policy_inputs_batch", None)
    batch_kwargs = dict(instructions=instructions, rgb_views=views, proprio_state=states, device=device)
    inputs = batch_builder(**batch_kwargs) if callable(batch_builder) else build_policy_inputs_by_row(model, **batch_kwargs)
    if initial_noise is not None:
        if initial_noise.ndim != 3 or len(initial_noise) != count:
            raise ValueError("Initial noise must have shape [batch, horizon, model_action_dim]")
        inputs["initial_noise"] = initial_noise
    output = model.infer_policy(inputs)
    prediction = output["action_pred_full"]
    if prediction.shape[0] != count:
        raise ValueError("Policy output batch size differs")
    actions = np.stack(
        [
            model.decode_policy_actions(
                {"action_pred_full": prediction[i : i + 1]},
                proprio_state=states[i],
            )
            for i in range(count)
        ]
    )
    return {
        "output": output,
        "actions": torch.as_tensor(actions, device=device, dtype=torch.float32),
        "proprio": inputs["action_input"]["state"][:, : states.shape[1]].float(),
    }


def infer_action_flow_policy(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    prompt_runtime = getattr(model, "_pi05_policy_prompt_runtime", None)
    context_kwargs = {}
    if prompt_runtime is not None:
        context_kwargs = {
            "generator_prompt_only": prompt_runtime.generator_prompt_only,
            "infer_generate": prompt_runtime.infer_generate,
        }
    if getattr(model.config, "policy_input", None) is not None:
        from enactive.modeling.models.common.policy_runtime import infer_default_policy

        output = infer_default_policy(model, inputs)
    else:
        output = dict(
            model.get_action(
                **inputs,
                **pi05_policy_inference_kwargs(model),
                **context_kwargs,
            )
        )

    if getattr(model, "rlt_actor", None) is not None:
        proprio = inputs["action_input"]["physical_state"]
        reference = model.decode_policy_actions(output, proprio_state=proprio[0].detach().cpu().numpy())
        features = {
            "z_rl": output["z_rl"].float(),
            "proprio": proprio.float(),
            "ref_chunk": torch.as_tensor(reference, device=proprio.device, dtype=torch.float32)[None],
        }
        actor_dtype = next(model.rlt_actor.parameters()).dtype
        with torch.autocast(device_type=proprio.device.type, enabled=False):
            features = {name: value.to(dtype=actor_dtype) for name, value in features.items()}
            output["physical_action_chunk"] = model.rlt_actor.physical_actions(features, deterministic=True)[0]
    return output


def decode_pi05_policy_actions(
    model: Any,
    output: dict[str, Any],
    *,
    proprio_state: np.ndarray | None,
) -> np.ndarray:
    if "physical_action_chunk" in output:
        chunk = output["physical_action_chunk"]
        if isinstance(chunk, torch.Tensor):
            chunk = chunk.detach().float().cpu().numpy()
        return np.asarray(chunk, dtype=np.float32)
    prediction = output.get("action_pred_full")
    if prediction is None:
        raise ValueError("Pi0.5 policy output is missing action_pred_full")
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.detach().to(dtype=torch.float32).cpu().numpy()
    normalized = np.asarray(prediction, dtype=np.float32)
    if normalized.ndim != 3 or normalized.shape[0] != 1:
        raise ValueError(f"Pi0.5 action_pred_full must have shape [1, horizon, action_dim], got {normalized.shape}")
    physical = model._pi05_policy_normalizer.denormalize_actions(normalized[0])
    joint_contract = getattr(model, "_pi05_joint_position_action_contract", None)
    if joint_contract is None:
        return physical
    if proprio_state is None and not joint_contract.is_absolute_target:
        raise ValueError("Chunk-anchor joint-position decoding requires proprio_state")
    return joint_contract.to_absolute(physical, proprio_state)


@torch.no_grad()
def build_mot_understander_condition(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Build Pi's VLM-backed understander side of the common MoT contract."""

    inputs = dict(inputs)
    input_ids = inputs.pop("input_ids")
    attention_mask = inputs.pop("attention_mask", None)
    prompt_input_ids = inputs.pop("prompt_input_ids", None)
    prompt_attention_mask = inputs.pop("prompt_attention_mask", None)
    pixel_values = inputs.pop("pixel_values", None)
    image_grid_thw = inputs.pop("image_grid_thw", None)
    position_ids = inputs.pop("position_ids", None)
    video_grid_thw = inputs.pop("video_grid_thw", None)
    pixel_values_videos = inputs.pop("pixel_values_videos", None)
    visual_memory_pixel_values_videos = inputs.pop("visual_memory_pixel_values_videos", None)
    visual_memory_video_grid_thw = inputs.pop("visual_memory_video_grid_thw", None)
    visual_memory_pose_delta = inputs.pop("visual_memory_pose_delta", None)
    visual_memory_frame_gaps = inputs.pop("visual_memory_frame_gaps", None)
    visual_memory_global_step = inputs.pop("visual_memory_global_step", None)
    visual_memory_image_counts_per_sample = inputs.pop("visual_memory_image_counts_per_sample", None)
    visual_memory_sample_indices = inputs.pop("visual_memory_sample_indices", None)
    visual_memory_view_indices = inputs.pop("visual_memory_view_indices", None)
    visual_memory_states = inputs.pop("visual_memory_states", None)
    if visual_memory_states is not None:
        raise ValueError("Historical proprio inputs have been removed; provide current proprio_state only")
    geometry_inputs_embeds = inputs.pop("geometry_inputs_embeds", None)
    geometry_attention_mask = inputs.pop("geometry_attention_mask", None)
    geometry_token_type_ids = inputs.pop("geometry_token_type_ids", None)
    geometry_token_spans = inputs.pop("geometry_token_spans", None)
    geometry_mark_as_visual = bool(inputs.pop("geometry_mark_as_visual", False))
    prompt_geometry_token_spans = inputs.pop("prompt_geometry_token_spans", None)
    cognitive_map_token_spans = inputs.pop("cognitive_map_token_spans", None)
    prompt_cognitive_map_token_spans = inputs.pop("prompt_cognitive_map_token_spans", None)
    geometry_memory_pixel_values = inputs.pop("geometry_memory_pixel_values", None)
    geometry_memory_pose_delta = inputs.pop("geometry_memory_pose_delta", None)
    geometry_memory_frame_gaps = inputs.pop("geometry_memory_frame_gaps", None)
    geometry_memory_arc_gap_m = inputs.pop("geometry_memory_arc_gap_m", None)
    geometry_memory_intrinsics = inputs.pop("geometry_memory_intrinsics", None)
    past_actions = inputs.pop("past_actions", None)
    history_action_bounds = inputs.pop("history_action_bounds", None)
    generator_prompt_only = bool(inputs.pop("generator_prompt_only", False))
    infer_generate = bool(inputs.pop("infer_generate", False))
    validate_visual_history_generation(
        getattr(getattr(model, "config", None), "visual_memory", None),
        infer_generate=infer_generate,
        physical_history=visual_memory_view_indices is not None,
    )
    # These condition the action expert after label generation; they are not
    # text-generation kwargs for the understander.
    inputs.pop("action_prefix", None)
    inputs.pop("action_prefix_length", None)

    effective_attention_mask = model._ensure_attention_mask(input_ids, attention_mask)
    batch_size = input_ids.shape[0]
    raw_texts = [""] * batch_size
    matched_texts = [None] * batch_size

    generated_input_ids = None
    generated_attention_mask = None
    if infer_generate:
        generated_input_ids, generated_attention_mask, raw_texts, matched_texts = model._generate_coord_sequences(
            input_ids=input_ids,
            attention_mask=effective_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
            visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
            visual_memory_video_grid_thw=visual_memory_video_grid_thw,
            **inputs,
        )

    action_context_input_ids, action_context_attention_mask = model._select_action_context_inputs(
        input_ids=input_ids,
        attention_mask=effective_attention_mask,
        prompt_input_ids=prompt_input_ids,
        prompt_attention_mask=prompt_attention_mask,
        generated_input_ids=generated_input_ids,
        generated_attention_mask=generated_attention_mask,
        generator_prompt_only=generator_prompt_only,
    )
    if generated_input_ids is not None and not generator_prompt_only:
        position_ids = action_context_attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(action_context_attention_mask == 0, 0)

    hist_injected = past_actions is not None
    if hist_injected:
        action_context_input_ids, action_context_attention_mask = model._inject_history_action_tokens(
            action_context_input_ids,
            action_context_attention_mask,
            past_actions,
            history_action_bounds=history_action_bounds,
        )
        geometry_token_spans = prompt_geometry_token_spans
        cognitive_map_token_spans = prompt_cognitive_map_token_spans

    if geometry_inputs_embeds is None and geometry_memory_pixel_values is not None:
        geometry_inputs = model._project_geometry_memory(
            geometry_memory_pixel_values=geometry_memory_pixel_values,
            geometry_memory_pose_delta=geometry_memory_pose_delta,
            geometry_memory_frame_gaps=geometry_memory_frame_gaps,
            geometry_memory_arc_gap_m=geometry_memory_arc_gap_m,
            geometry_memory_intrinsics=geometry_memory_intrinsics,
            target_device=action_context_input_ids.device,
        )
        geometry_inputs_embeds = geometry_inputs.get("geometry_inputs_embeds")
        geometry_attention_mask = geometry_inputs.get("geometry_attention_mask", geometry_attention_mask)
        geometry_mark_as_visual = bool(geometry_inputs.get("geometry_mark_as_visual", geometry_mark_as_visual))

    geometry_token_count = None
    if geometry_inputs_embeds is not None:
        geometry_token_count = int(geometry_inputs_embeds.shape[1])
    cognitive_map_token_spans = model._shift_marker_spans_after_replacement(
        cognitive_map_token_spans,
        replaced_spans=geometry_token_spans,
        replacement_count=geometry_token_count,
    )

    und_context = model.understander_runtime.build_context(
        input_ids=action_context_input_ids,
        attention_mask=action_context_attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        position_ids=position_ids,
        video_grid_thw=video_grid_thw,
        pixel_values_videos=pixel_values_videos,
        visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
        visual_memory_video_grid_thw=visual_memory_video_grid_thw,
        visual_memory_pose_delta=visual_memory_pose_delta,
        visual_memory_frame_gaps=visual_memory_frame_gaps,
        visual_memory_global_step=visual_memory_global_step,
        visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
        visual_memory_sample_indices=visual_memory_sample_indices,
        visual_memory_view_indices=visual_memory_view_indices,
        geometry_inputs_embeds=geometry_inputs_embeds,
        geometry_attention_mask=geometry_attention_mask,
        geometry_token_type_ids=geometry_token_type_ids,
        geometry_token_spans=geometry_token_spans,
        geometry_mark_as_visual=geometry_mark_as_visual,
    )
    und_context = model._apply_cognitive_map_to_und_context(
        und_context,
        visual_memory_pose_delta=visual_memory_pose_delta,
        visual_memory_frame_gaps=visual_memory_frame_gaps,
        visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
        visual_memory_video_grid_thw=visual_memory_video_grid_thw,
        cognitive_map_token_spans=cognitive_map_token_spans,
    )
    if hist_injected:
        und_context["_hist_injected"] = True
    return {
        "understander_condition": und_context,
        "und_pad_mask": und_context.get("und_pad_mask"),
        "action_context_input_ids": action_context_input_ids,
        "action_context_attention_mask": action_context_attention_mask,
        "raw_text": raw_texts[0] if raw_texts else "",
        "raw_texts": raw_texts,
        "matched_text": matched_texts[0] if matched_texts else None,
        "matched_texts": matched_texts,
        "valid": True,
    }


@torch.no_grad()
def generate_mot_policy_action(
    model: Any,
    understander_condition: Any,
    *,
    generator_images: torch.Tensor | None = None,
    action_input: BatchFeature | None = None,
    und_pad_mask: torch.Tensor | None = None,
    num_inference_steps: int | None = None,
    action_dim: int | None = None,
    cfg_scale: float | None = None,
    num_samples: int = 1,
    smooth_sigma: float = 0.0,
    chunk_ensemble: int = 1,
    act_lambda: float = 0.1,
    initial_noise: torch.Tensor | None = None,
    action_prefix: torch.Tensor | None = None,
    action_prefix_length: torch.Tensor | int | None = None,
    action_prefix_strategy: str | None = None,
    generator_call_kwargs: dict[str, Any] | None = None,
    **_: Any,
) -> BatchFeature:
    """Denoise Pi action tokens from a reusable MoT understander condition."""

    del und_pad_mask
    if understander_condition is None:
        raise ValueError("[LayerwiseModel] understander_condition is None. Check VLM generation.")

    condition = BatchFeature(
        {
            "nav_embeddings": understander_condition,
            "pi_und_context": understander_condition,
        }
    )
    discrete_classifier = model._discrete_action_classifier()
    if discrete_classifier is not None or getattr(model, "rlt_module", None) is not None:
        condition["return_und_hidden"] = True

    if generator_images is not None and len(generator_images.shape) == 4:
        generator_images = generator_images.unsqueeze(1)

    def _run_once():
        return model.generator.get_action(
            condition=condition,
            images=generator_images,
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
            initial_noise=initial_noise,
            action_prefix=action_prefix,
            action_prefix_length=action_prefix_length,
            **({"action_prefix_strategy": action_prefix_strategy} if action_prefix_strategy is not None else {}),
            **(generator_call_kwargs or {}),
        )

    outputs = model._apply_action_sampling_postprocess(
        _run_once,
        num_samples=num_samples,
        smooth_sigma=smooth_sigma,
        chunk_ensemble=chunk_ensemble,
        act_lambda=act_lambda,
    )
    if getattr(model, "rlt_module", None) is not None:
        from enactive.modeling.models.layerwise.action_flow.representation import encode_representation

        outputs["z_rl"] = encode_representation(
            model,
            outputs["und_output"],
            understander_condition["und_pad_mask"],
        )
    action_pred_full = outputs["action_pred"]

    if action_dim is None:
        action_dim = model.resolve_action_dim()
    if action_dim is not None:
        outputs["action_pred"] = action_pred_full[:, :, :action_dim]
        outputs["action_pred_full"] = action_pred_full

    if discrete_classifier is not None:
        und_output = outputs.pop("und_output", None)
        model._predict_discrete_action_from_hidden(
            outputs,
            und_output=und_output,
            und_pad_mask=understander_condition["und_pad_mask"],
        )

    return outputs


def generate_memory_policy_action(
    model: Any,
    understander_condition: Any,
    **kwargs: Any,
) -> BatchFeature:
    names = (
        "memory_state",
        "memory_active_mask",
        "memory_temporal_position",
        "memory_bypass",
    )
    missing = [name for name in names[:3] if name not in kwargs]
    if missing:
        raise ValueError(f"recurrent action-flow action generation is missing explicit memory inputs: {missing}")
    call_kwargs = {name: kwargs.pop(name) for name in names if name in kwargs}
    requested_action_dim = kwargs.get("action_dim")
    valid_action_dim = model.resolve_action_dim() if requested_action_dim is None else int(requested_action_dim)
    call_kwargs["memory_valid_action_dim"] = valid_action_dim
    return generate_mot_policy_action(
        model,
        understander_condition,
        generator_call_kwargs=call_kwargs,
        **kwargs,
    )
