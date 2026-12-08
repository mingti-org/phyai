import html
import os
from typing import Any

import numpy as np
import torch

from transformers.feature_extraction_utils import BatchFeature

from enactive.core.prompt.config import load_prompt_adapter

UNDERSTANDER_FEATURE_KEY = "understander_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3

GENERATOR_EMBODIMENT_IDS = {
    "oxe_droid": 17,
    "agibot": 26,
    "gr1_unified": 24,
    "mecka_hands": 27,
    "xdof": 22,
    "yam": 32,
}


def _basic_clean(text: str) -> str:
    import ftfy

    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def _whitespace_clean(text: str) -> str:
    import regex as re

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_whitespace(text: str) -> str:
    return _whitespace_clean(_basic_clean(text))


def _compose_video_grid_oxe_droid(views: dict) -> torch.Tensor:
    wrist = torch.as_tensor(views["video.wrist_image_left"]).permute(0, 3, 1, 2)
    left_ext = torch.as_tensor(views["video.exterior_image_1_left"]).permute(0, 3, 1, 2)
    right_ext = torch.as_tensor(views["video.exterior_image_2_left"]).permute(0, 3, 1, 2)
    return torch.cat((wrist.repeat_interleave(2, dim=-1), torch.cat((left_ext, right_ext), dim=-1)), dim=-2)[None]


def _compose_video_grid_single_view(views: dict) -> torch.Tensor:
    video_keys = [key for key in views if key.startswith("video.")]
    if not video_keys:
        raise ValueError("No video.* keys in views dict")
    return torch.as_tensor(views[video_keys[0]]).permute(0, 3, 1, 2)[None]


def _compose_video_grid_4view(views: dict, view_keys: list[str]) -> torch.Tensor:
    if len(view_keys) < 3:
        raise ValueError(f"4-view grid requires at least 3 view keys, got {view_keys}")
    v0, v1, v2 = [torch.as_tensor(views[key]).permute(0, 3, 1, 2) for key in view_keys[:3]]
    return torch.cat((torch.cat((v0, v2), dim=-1), torch.cat((v1, torch.zeros_like(v0)), dim=-1)), dim=-2)[None]


_VIDEO_GRID_COMPOSERS = {
    "oxe_droid": _compose_video_grid_oxe_droid,
    "gr1_unified": _compose_video_grid_single_view,
    "mecka_hands": _compose_video_grid_single_view,
}


def _pad_state(
    raw_state_concat: np.ndarray,
    *,
    state_horizon: int,
    max_state_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    assert raw_state_concat.shape[0] % state_horizon == 0, f"{raw_state_concat.shape=}, {state_horizon=}"
    n_state_dims = raw_state_concat.shape[-1]
    if n_state_dims > max_state_dim:
        state = raw_state_concat[:, :max_state_dim]
        n_state_dims = max_state_dim
    else:
        state = np.pad(
            raw_state_concat,
            ((0, 0), (0, max_state_dim - n_state_dims)),
            "constant",
        )
    state_mask = np.zeros_like(state).astype(bool)
    state_mask[:, :n_state_dims] = True
    return state, state_mask


class GeneratorInputNormalizer:
    """Normalize raw/reference or Enactive unified input into Generator generator fields."""

    def __init__(
        self,
        *,
        prompt_path: str | None,
        tokenizer_path: str | None = "google/umt5-xxl",
        embodiment: str | None = "oxe_droid",
        max_length: int = 512,
        max_state_dim: int = 64,
        max_action_dim: int = 32,
        state_horizon: int = 1,
        action_horizon: int = 24,
        view_keys: list[str] | None = None,
    ) -> None:
        self.prompt_path = str(prompt_path) if prompt_path else None
        self.tokenizer_path = tokenizer_path or "google/umt5-xxl"
        self.embodiment = embodiment or "oxe_droid"
        self.max_length = int(max_length)
        self.max_state_dim = int(max_state_dim)
        self.max_action_dim = int(max_action_dim)
        self.state_horizon = int(state_horizon)
        self.action_horizon = int(action_horizon)
        self.view_keys = list(view_keys) if view_keys is not None else None
        if self.embodiment not in GENERATOR_EMBODIMENT_IDS:
            raise ValueError(
                f"Unknown Generator embodiment {self.embodiment!r}; known: {sorted(GENERATOR_EMBODIMENT_IDS)}"
            )
        self._prompt_adapter = None
        self._tokenizer = None
        self._embodiment_id = GENERATOR_EMBODIMENT_IDS[self.embodiment]

    def configure(
        self,
        *,
        prompt_path: str,
        tokenizer_path: str | None = None,
        embodiment: str | None = None,
    ) -> None:
        if not prompt_path:
            raise ValueError("Generator requires an explicit prompt_path")
        next_embodiment = embodiment or self.embodiment
        if next_embodiment not in GENERATOR_EMBODIMENT_IDS:
            raise ValueError(
                f"Unknown Generator embodiment {next_embodiment!r}; known: {sorted(GENERATOR_EMBODIMENT_IDS)}"
            )
        if self.prompt_path != str(prompt_path) or self.embodiment != next_embodiment:
            self._prompt_adapter = None
        self.prompt_path = str(prompt_path)
        self.embodiment = next_embodiment
        self._embodiment_id = GENERATOR_EMBODIMENT_IDS[next_embodiment]
        if tokenizer_path and self.tokenizer_path != str(tokenizer_path):
            self.tokenizer_path = str(tokenizer_path)
            self._tokenizer = None

    def _ensure_prompt_assets(self) -> None:
        if self._prompt_adapter is None:
            if not self.prompt_path:
                raise ValueError("Generator requires prompt_path before normalizing model input")
            self._prompt_adapter = load_prompt_adapter(self.prompt_path)
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            load_kwargs: dict[str, Any] = {}
            if os.path.isdir(self.tokenizer_path):
                load_kwargs.setdefault("local_files_only", True)
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, **load_kwargs)

    def _format_prompt(self, raw_task: str) -> str:
        self._ensure_prompt_assets()
        rendered = self._prompt_adapter.render_sample(
            processor=None,
            instruction=raw_task,
            embodiment=self.embodiment,
        )
        return rendered.prompt_text

    def _negative_prompt(self) -> str:
        self._ensure_prompt_assets()
        return self._prompt_adapter.negative_prompt

    def _tokenize(self, sequence: str) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_prompt_assets()
        cleaned = _clean_whitespace(sequence)
        out = self._tokenizer(
            [cleaned],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )
        ids = out.input_ids.cpu().numpy().astype(np.int64)
        mask = out.attention_mask.cpu().numpy().astype(np.int64)
        return ids, mask

    def _default_view_keys(self) -> list[str]:
        if self.embodiment == "oxe_droid":
            return [
                "video.exterior_image_1_left",
                "video.exterior_image_2_left",
                "video.wrist_image_left",
            ]
        return []

    def _compose_raw_video(self, obs: dict[str, Any]) -> torch.Tensor:
        if "video" in obs:
            concat = torch.as_tensor(obs["video"])
            if concat.ndim == 5:
                _t, v, _h, _w, _c = concat.shape
                view_key_order = self.view_keys or self._default_view_keys()
                if len(view_key_order) != v:
                    raise ValueError(f"video tensor has V={v} but configured view_keys has {len(view_key_order)}")
                obs = {**obs, **{k: concat[:, i] for i, k in enumerate(view_key_order)}}

        composer = _VIDEO_GRID_COMPOSERS.get(self.embodiment)
        if composer is None:
            view_keys = self.view_keys
            if view_keys is None:
                raise ValueError(f"GeneratorInputNormalizer({self.embodiment}) requires explicit view_keys")
            grid = _compose_video_grid_4view(obs, view_keys)
        else:
            grid = composer(obs)
        v, _t, _c, _h, _w = grid.shape
        assert v == 1, f"composer should produce v=1 grids, got v={v}"
        return grid[0].permute(0, 2, 3, 1)[None].contiguous()

    def _compose_raw_state(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        raw_state = obs.get("state")
        if raw_state is not None:
            if hasattr(raw_state, "detach"):
                raw_state = raw_state.detach().cpu().numpy()
            raw = np.asarray(raw_state, dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[None]
        else:
            parts: list[np.ndarray] = []
            for key in ("state.joint_position", "state.gripper_position"):
                if key in obs:
                    arr = np.asarray(obs[key], dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[None]
                    parts.append(arr)
            if not parts:
                raise ValueError("No state.* keys in obs and no 'state' array")
            raw = np.concatenate(parts, axis=-1)
        state, state_mask = _pad_state(raw, state_horizon=self.state_horizon, max_state_dim=self.max_state_dim)
        return state[None], state_mask[None]

    @staticmethod
    def _first_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return ""
            value = value.reshape(-1)[0]
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return ""
            value = value[0]
            if isinstance(value, (list, tuple, np.ndarray)):
                return GeneratorInputNormalizer._first_text(value)
        return str(value).strip()

    @staticmethod
    def _to_uint8_images(images: torch.Tensor) -> torch.Tensor:
        images = images.float()
        if images.numel() == 0:
            return images.to(torch.uint8)
        min_v = float(images.min().item())
        max_v = float(images.max().item())
        if min_v >= -1.0 and max_v <= 1.0 and min_v < 0.0:
            images = (images + 1.0) * 127.5
        elif min_v >= 0.0 and max_v <= 1.0:
            images = images * 255.0
        return images.clamp(0, 255).round().to(torch.uint8)

    def _compose_enactive_generator_images(self, generator_images: Any) -> torch.Tensor:
        images = generator_images if isinstance(generator_images, torch.Tensor) else torch.as_tensor(generator_images)
        images = self._to_uint8_images(images)

        if images.ndim == 6:
            if images.shape[3] == 3:
                view_images = images
            elif images.shape[-1] == 3:
                view_images = images.permute(0, 1, 2, 5, 3, 4)
            else:
                raise ValueError(f"Unsupported multi-view generator_images shape: {tuple(images.shape)}")

            if view_images.shape[2] == 1:
                return view_images[:, :, 0].permute(0, 1, 3, 4, 2).contiguous()
            if self.embodiment != "oxe_droid":
                raise ValueError(
                    f"Generator Enactive batch path needs explicit video-grid logic for embodiment={self.embodiment!r}"
                )
            if view_images.shape[2] < 3:
                raise ValueError(f"OXE_DROID generator_images expects 3 views, got {view_images.shape[2]}")
            ext1 = view_images[:, :, 0]
            ext2 = view_images[:, :, 1]
            wrist = view_images[:, :, 2]
            wrist_wide = wrist.repeat_interleave(2, dim=-1)
            bottom = torch.cat([ext1, ext2], dim=-1)
            grid = torch.cat([wrist_wide, bottom], dim=-2)
            return grid.permute(0, 1, 3, 4, 2).contiguous()

        if images.ndim == 5:
            if images.shape[2] == 3:
                return images.permute(0, 1, 3, 4, 2).contiguous()
            if images.shape[-1] == 3:
                return images.contiguous()
        raise ValueError(f"Unsupported generator_images shape: {tuple(images.shape)}")

    def _tokenize_instructions(self, instructions: Any, *, batch_size: int) -> dict[str, torch.Tensor]:
        self._ensure_prompt_assets()
        if isinstance(instructions, str):
            instructions = [instructions]
        if instructions is None:
            raise ValueError("Generator input is missing instruction")
        elif len(instructions) == 1 and int(batch_size) > 1:
            instructions = list(instructions) * int(batch_size)
        elif len(instructions) != int(batch_size):
            raise ValueError(
                f"Generator instruction batch size mismatch: {len(instructions)} texts for batch={batch_size}"
            )
        input_ids = []
        attention_masks = []
        for raw in instructions:
            if raw is None or not str(raw).strip():
                raise ValueError("Generator input contains an empty instruction")
            formatted = self._format_prompt(str(raw))
            ids, mask = self._tokenize(formatted)
            input_ids.append(torch.from_numpy(ids[0]).long())
            attention_masks.append(torch.from_numpy(mask[0]).long())
        neg_ids, neg_mask = self._tokenize(self._negative_prompt())
        return {
            "text": torch.stack(input_ids, dim=0),
            "text_attention_mask": torch.stack(attention_masks, dim=0),
            "text_negative": torch.from_numpy(neg_ids).long().expand(len(input_ids), -1).clone(),
            "text_attention_mask_negative": torch.from_numpy(neg_mask).long().expand(len(input_ids), -1).clone(),
        }

    def normalize_raw_obs(self, obs: dict[str, Any], *, as_torch: bool = True) -> dict[str, Any]:
        self._ensure_prompt_assets()
        out: dict[str, Any] = {}

        raw_task = None
        for key in (
            "annotation.language.action_text",
            "annotation.language.language_instruction",
            "annotation.language.language_instruction_2",
            "annotation.language.language_instruction_3",
        ):
            candidate = self._first_text(obs.get(key))
            if candidate:
                raw_task = candidate
                break
        if raw_task is None:
            raise ValueError("Generator observation is missing a language instruction")
        text_ids, text_mask = self._tokenize(self._format_prompt(raw_task))
        neg_ids, neg_mask = self._tokenize(self._negative_prompt())
        out["text"] = text_ids
        out["text_attention_mask"] = text_mask
        out["text_negative"] = neg_ids
        out["text_attention_mask_negative"] = neg_mask

        state, state_mask = self._compose_raw_state(obs)
        out["state"] = state
        out["state_mask"] = state_mask
        out["images"] = self._compose_raw_video(obs)
        out["embodiment_id"] = np.array([self._embodiment_id], dtype=np.int64)
        out["has_lapa_action"] = np.array([False], dtype=bool)
        out["is_cotrain_instance"] = np.array([self.embodiment == "mecka_hands"], dtype=bool)

        raw_action = obs.get("action")
        if raw_action is not None:
            if hasattr(raw_action, "detach"):
                raw_action = raw_action.detach().cpu().numpy()
            raw_action = np.asarray(raw_action, dtype=np.float32)
            if raw_action.ndim == 1:
                raw_action = raw_action[None]
            t = raw_action.shape[0]
            n_dims = raw_action.shape[-1]
            if n_dims > self.max_action_dim:
                padded = raw_action[:, : self.max_action_dim]
                n_real_dims = self.max_action_dim
            else:
                padded = np.pad(
                    raw_action,
                    ((0, 0), (0, self.max_action_dim - n_dims)),
                    "constant",
                )
                n_real_dims = n_dims
            action_mask = np.zeros((t, self.max_action_dim), dtype=bool)
            action_mask[:, :n_real_dims] = True
            out["action"] = padded[None]
            out["action_mask"] = action_mask[None]
            out["has_real_action"] = np.array([True], dtype=bool)
            out["lapa_action"] = np.zeros_like(out["action"])
            out["lapa_action_mask"] = np.zeros_like(out["action_mask"])
            out["segmentation_target"] = np.zeros((1, 2), dtype=np.float32)
            out["segmentation_target_mask"] = np.zeros((1, 1), dtype=np.float32)

        return self._to_torch_dict(out) if as_torch else out

    def normalize_enactive_batch(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        action_input = inputs.get("action_input")
        if not isinstance(action_input, (dict, BatchFeature)):
            raise TypeError(f"Expected Enactive action_input dict/BatchFeature, got {type(action_input).__name__}")

        action = action_input.get("action")
        generator_images = inputs["generator_images"]
        if action is not None:
            batch_size = int(action.shape[0])
        else:
            batch_size = int(generator_images.shape[0])
        state = action_input.get("state")
        if state is None:
            world_state = inputs.get("world_state_m") or {}
            generator_state = world_state.get("generator_state")
            if generator_state is None:
                raise KeyError(
                    "Generator Enactive batch needs action_input['state'] or world_state_m['generator_state']"
                )
            if generator_state.ndim == 2:
                generator_state = generator_state.unsqueeze(1)
            state = generator_state

        embodiment_id = action_input.get("embodiment_id")
        if embodiment_id is None:
            self._ensure_prompt_assets()
            embodiment_id = torch.full((batch_size,), int(self._embodiment_id), dtype=torch.long)

        out: dict[str, torch.Tensor] = {
            **self._tokenize_instructions(inputs.get("instruction"), batch_size=batch_size),
            "images": self._compose_enactive_generator_images(generator_images),
            "state": state,
            "state_mask": torch.ones_like(state, dtype=torch.bool),
            "embodiment_id": embodiment_id,
            "has_lapa_action": torch.zeros(batch_size, dtype=torch.bool),
            "is_cotrain_instance": torch.zeros(batch_size, dtype=torch.bool),
        }
        if action is not None:
            action_mask = action_input.get("action_mask")
            if action_mask is None:
                action_mask = torch.ones_like(action, dtype=torch.float32)
            out.update(
                {
                    "action": action,
                    "action_mask": action_mask.to(device=action.device),
                    "has_real_action": action_mask.float().flatten(1).sum(dim=1) > 0,
                    "lapa_action": torch.zeros_like(action),
                    "lapa_action_mask": torch.zeros_like(action_mask, dtype=torch.bool),
                    "segmentation_target": torch.zeros((batch_size, 2), dtype=action.dtype, device=action.device),
                    "segmentation_target_mask": torch.zeros((batch_size, 1), dtype=action.dtype, device=action.device),
                }
            )
        return out

    @staticmethod
    def _to_torch_dict(values: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                result[key] = value
            elif isinstance(value, np.ndarray):
                result[key] = torch.from_numpy(value)
            else:
                result[key] = value
        return result

    def normalize(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if "text" in inputs and "images" in inputs:
            return self._to_torch_dict(inputs)
        if "generator_images" in inputs:
            return self.normalize_enactive_batch(inputs)
        if any(key.startswith("video.") for key in inputs) or "video" in inputs:
            return self.normalize_raw_obs(inputs, as_torch=True)
        return inputs


def validate_generator_inputs(
    inputs: dict[str, Any],
    *,
    action_horizon: int | None,
    action_dim: int | None,
) -> None:
    detected_error = False
    error_msg = ERROR_MSG
    if "action" in inputs:
        action = inputs["action"]
        type_ok = isinstance(action, torch.Tensor)
        shape_ok = (
            type_ok
            and len(action.shape) == 3
            and action_horizon is not None
            and action_dim is not None
            and action.shape[1] % int(action_horizon) == 0
            and action.shape[2] == int(action_dim)
        )
        if not type_ok:
            error_msg += f"\n{type(action)=}"
            detected_error = True
        if not shape_ok:
            error_msg += f"\n{getattr(action, 'shape', None)=}"
            error_msg += f"\n{action_horizon=}"
            error_msg += f"\n{action_dim=}"
            detected_error = True

    if "video" in inputs:
        video = inputs["video"]
        type_ok = isinstance(video, np.ndarray)
        dtype_ok = type_ok and video.dtype == np.uint8
        shape_ok = type_ok and len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
        if not type_ok:
            error_msg += f"\n{type(video)=}"
            detected_error = True
        if not dtype_ok:
            error_msg += f"\n{getattr(video, 'dtype', None)=}"
            detected_error = True
        if not shape_ok:
            error_msg += f"\n{getattr(video, 'shape', None)=}"
            detected_error = True

    if detected_error:
        raise ValueError(error_msg)


def validate_generator_outputs(
    generator_outputs: BatchFeature,
    understander_outputs: BatchFeature,
    *,
    action_horizon: int | None,
    action_dim: int | None,
    is_training: bool,
) -> None:
    fail_understander = (
        not isinstance(understander_outputs, BatchFeature) or UNDERSTANDER_FEATURE_KEY not in understander_outputs
    )
    if fail_understander:
        error_msg = ERROR_MSG
        error_msg += f"\n{isinstance(understander_outputs, BatchFeature)=}"
        error_msg += f"\n{UNDERSTANDER_FEATURE_KEY in understander_outputs=}"
        raise ValueError(error_msg)

    has_training_loss = LOSS_KEY in generator_outputs and is_training
    action_pred = generator_outputs.get(ACTION_KEY) if hasattr(generator_outputs, "get") else None
    has_valid_action = (
        action_pred is not None
        and action_horizon is not None
        and action_dim is not None
        and action_pred.shape[1] == int(action_horizon)
        and action_pred.shape[2] == int(action_dim)
    )
    fail_generator = not isinstance(generator_outputs, BatchFeature) or not (has_training_loss or has_valid_action)
    if fail_generator:
        error_msg = ERROR_MSG
        error_msg += f"\n{isinstance(generator_outputs, BatchFeature)=}"
        error_msg += f"\n{LOSS_KEY in generator_outputs=}"
        error_msg += f"\n{getattr(action_pred, 'shape', None)=}"
        error_msg += f"\n{action_horizon=}"
        error_msg += f"\n{action_dim=}"
        raise ValueError(error_msg)


__all__ = [
    "ACTION_KEY",
    "GeneratorInputNormalizer",
    "LOSS_KEY",
    "UNDERSTANDER_FEATURE_KEY",
    "validate_generator_inputs",
    "validate_generator_outputs",
]
