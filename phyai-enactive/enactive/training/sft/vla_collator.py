"""Unified Enactive co-training data collator.

Builds shared understander-context batches (prompt / state text / summary /
visual memory / geometry memory / action tokens) and can also collate model-ready
model batches for source-specific generator paths. layerwise/conditioned use the historical action
generator fields; the video/action flow core additionally receives generator-target fields such
as ``actions``.
"""

import inspect
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
from transformers import BatchFeature
from enactive.core.common.training_rng import require_training_rng_key, training_rng_uniform
from enactive.core.common.decoded_images import DeferredImageTensor, materialize_decoded_images
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module
from enactive.core.prompt.context_mix import (
    CONTEXT_MODE_NAMES,
    CONTEXT_SAMPLE_MODES,
    build_context_mix_cumprobs,
    get_context_mode_spec,
    parse_context_mix,
    prompt_sub_mode_for_context_mode,
)
from enactive.modeling.models.common.state_input import (
    normalize_state_input_mode,
    normalize_understander_state_prompt_dims,
    uses_und_state,
)
from enactive.core.prompt.state import (
    format_understander_state_prompt,
)
from enactive.core.prompt.markers import cognitive_map_marker_token_ids, geometry_marker_token_ids
from enactive.training.sft.collator_model_ready import (
    collate_model_ready_features,
    should_collate_model_ready,
    should_common_model_ready_collate,
)
from enactive.training.sft.collator_helpers import (
    batch_budget_cost,
    cast_batch_to_dtype,
    cat_image_tensors,
    extract_text_instructions,
    normalize_past_actions,
    pad_and_stack_1d,
    resize_video_tensor,
    sample_from_cumprobs,
    select_batch_budget_keep_indices,
    stack_or_cat,
    to_tensor,
)
from enactive.training.sft.collator_token_sequences import build_token_sequences
from enactive.training.sft.collator_visual import prepare_understander_frames
from enactive.training.sft.collator_deferred import DeferredWorkerCollator, defer_collation
from enactive.training.sft.objectives import LANGUAGE_TARGETS

logger = logging.getLogger(__name__)


class _LongSampleDrop(Exception):
    def __init__(self, keep_indices: list[int], bad_indices: list[int]) -> None:
        super().__init__(f"drop {len(bad_indices)} long VLA sample(s)")
        self.keep_indices = keep_indices
        self.bad_indices = bad_indices


class _BatchMemoryBudgetDrop(Exception):
    def __init__(
        self,
        keep_indices: list[int],
        bad_indices: list[int],
        record: dict[str, Any],
        context_sub_modes: list[int | None] | None,
    ) -> None:
        super().__init__(f"drop {len(bad_indices)} over-budget VLA batch sample(s)")
        self.keep_indices = keep_indices
        self.bad_indices = bad_indices
        self.record = record
        self.context_sub_modes = context_sub_modes


class VLACoTrainDataCollator:
    """Assemble shared understanding-stream batches or collate model-ready inputs."""

    def __init__(
        self,
        processor,
        target_dtype=torch.bfloat16,
        include_goal_text_labels=True,
        prompt_path=None,
        enable_prompt_only_branch_training=False,
        context_mix="",
        enable_summary=False,
        state_input_mode: str = "gen",
        understander_state_prompt_dims: int = 4,
        current_image_only_when_video_mode: bool = False,
        enable_geometry_memory: bool = False,
        geometry_current_image_only: bool = True,
        enable_cognitive_map: bool = False,
        model_ready_batch: bool = False,
        training_feature_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        training_batch_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        consume_generator_images: bool = True,
        preserve_model_ready_float32: bool = False,
        action_targets_enabled: bool = True,
        vqa_action_input_shape: tuple[int, int, int] | None = None,
        language_target: str = "language",
        long_sample_policy: str | None = None,
        long_sample_max_tokens: int | None = None,
        long_sample_max_image_grid_tokens: int | None = None,
        long_sample_dump_dir: str | None = None,
        long_sample_dump_decoded_chars: int = 0,
        batch_memory_budget_policy: str | None = None,
        batch_memory_budget_max_cost: int | None = None,
        batch_memory_budget_max_padded_input_tokens: int | None = None,
        batch_memory_budget_min_samples: int | None = None,
        batch_memory_budget_min_action_samples: int | None = None,
        batch_memory_budget_allow_action_drop: bool = False,
        batch_memory_budget_dump_dir: str | None = None,
        batch_memory_budget_dump_decoded_chars: int = 256,
        defer_to_model_device: bool = False,
    ):
        self.processor = processor
        self.defer_to_model_device = bool(defer_to_model_device)
        self._deferred_collator_key = uuid.uuid4().hex
        self._processing_device: torch.device | None = None
        self.target_dtype = target_dtype
        self.lang_key = "instruction"
        self.enable_prompt_only_branch_training = bool(enable_prompt_only_branch_training)
        self.model_ready_batch = bool(model_ready_batch)
        self.training_feature_adapter = training_feature_adapter
        self.training_batch_adapter = training_batch_adapter
        self.consume_generator_images = bool(consume_generator_images)
        self.preserve_model_ready_float32 = bool(preserve_model_ready_float32)
        self.action_targets_enabled = bool(action_targets_enabled)
        self.vqa_action_input_shape = vqa_action_input_shape
        self.language_target = str(language_target).strip().lower()
        if self.language_target not in LANGUAGE_TARGETS:
            raise ValueError(f"language_target must be one of {sorted(LANGUAGE_TARGETS)}, got {language_target!r}")

        # 是否在 VLM 分支构建 assistant 监督文本标签
        self.include_goal_text_labels = bool(include_goal_text_labels)

        self._action_min: list | None = None  # set by set_action_norm_stats()
        self._action_max: list | None = None
        self._action_tokenizer = None  # set by set_action_tokenizer() for context_mix modes
        self._fut_token_ids = []  # lazily resolved after set_action_tokenizer()
        self._context_mix = parse_context_mix(context_mix)
        self._apply_context_mix = bool(self._context_mix)
        self._context_mix_cumprobs = build_context_mix_cumprobs(self._context_mix)
        self._context_mix_requires_future_tokens = any(
            get_context_mode_spec(name).has_future_tokens for name in self._context_mix
        )
        self.state_input_mode = normalize_state_input_mode(state_input_mode)
        self.understander_state_prompt_dims = normalize_understander_state_prompt_dims(understander_state_prompt_dims)
        self.current_image_only_when_video_mode = bool(current_image_only_when_video_mode)
        self.enable_geometry_memory = bool(enable_geometry_memory)
        self.geometry_current_image_only = bool(geometry_current_image_only)
        self.enable_cognitive_map = bool(enable_cognitive_map)
        self.compute_lm_loss = True
        self.long_sample_policy = self._resolve_long_sample_policy(long_sample_policy)
        self.long_sample_max_tokens = self._resolve_positive_int(
            "ENACTIVE_LONG_SAMPLE_MAX_TOKENS",
            long_sample_max_tokens,
            default=200000,
        )
        self.long_sample_max_image_grid_tokens = self._resolve_positive_int(
            "ENACTIVE_LONG_SAMPLE_MAX_IMAGE_GRID_TOKENS",
            long_sample_max_image_grid_tokens,
            default=0,
        )
        self.long_sample_dump_dir = os.environ.get("ENACTIVE_LONG_SAMPLE_DUMP_DIR") or long_sample_dump_dir
        self.long_sample_dump_decoded_chars = self._resolve_positive_int(
            "ENACTIVE_LONG_SAMPLE_DUMP_DECODED_CHARS",
            long_sample_dump_decoded_chars,
            default=0,
        )
        self.batch_memory_budget_policy = self._resolve_budget_policy(batch_memory_budget_policy)
        self.batch_memory_budget_max_cost = self._resolve_positive_int(
            "ENACTIVE_BATCH_MEMORY_BUDGET_MAX_COST",
            batch_memory_budget_max_cost,
            default=0,
        )
        self.batch_memory_budget_max_padded_input_tokens = self._resolve_positive_int(
            "ENACTIVE_BATCH_MEMORY_BUDGET_MAX_PADDED_INPUT_TOKENS",
            batch_memory_budget_max_padded_input_tokens,
            default=0,
        )
        self.batch_memory_budget_min_samples = max(
            1,
            self._resolve_positive_int(
                "ENACTIVE_BATCH_MEMORY_BUDGET_MIN_SAMPLES",
                batch_memory_budget_min_samples,
                default=1,
            ),
        )
        self.batch_memory_budget_min_action_samples = self._resolve_positive_int(
            "ENACTIVE_BATCH_MEMORY_BUDGET_MIN_ACTION_SAMPLES",
            batch_memory_budget_min_action_samples,
            default=0,
        )
        self.batch_memory_budget_allow_action_drop = self._resolve_bool(
            "ENACTIVE_BATCH_MEMORY_BUDGET_ALLOW_ACTION_DROP",
            batch_memory_budget_allow_action_drop,
            default=False,
        )
        self.batch_memory_budget_dump_dir = (
            os.environ.get("ENACTIVE_BATCH_MEMORY_BUDGET_DUMP_DIR") or batch_memory_budget_dump_dir
        )
        self.batch_memory_budget_dump_decoded_chars = self._resolve_positive_int(
            "ENACTIVE_BATCH_MEMORY_BUDGET_DUMP_DECODED_CHARS",
            batch_memory_budget_dump_decoded_chars,
            default=256,
        )
        self._batch_memory_budget_drop_in_progress = False
        self._context_sub_modes_override: list[int | None] | None = None
        self._long_sample_drop_in_progress = False
        noncot_mix = {
            name: weight for name, weight in self._context_mix.items() if not get_context_mode_spec(name).has_cot_label
        }
        if self._context_mix and not noncot_mix:
            noncot_mix = {"none": 1.0}
        self._noncot_context_mix_cumprobs = build_context_mix_cumprobs(noncot_mix)

        if self.processor and hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"

        # --- 加载 prompt 模块 ---
        if prompt_path is None:
            raise ValueError("prompt_path is required. Please provide the path to the prompt config (.py) file.")

        prompt_mod = load_prompt_module(prompt_path)
        self.prompt_adapter = load_prompt_adapter(prompt_path)
        self.prompt_adapter.validate_collator_options(
            include_goal_text_labels=self.include_goal_text_labels,
            enable_prompt_only_branch_training=self.enable_prompt_only_branch_training,
            context_mix=self._apply_context_mix,
            enable_summary=bool(enable_summary),
            enable_geometry_memory=self.enable_geometry_memory,
            enable_cognitive_map=self.enable_cognitive_map,
        )
        self.prompt_mod = prompt_mod
        self.format_point = getattr(prompt_mod, "format_point", None) if prompt_mod is not None else None
        self._format_cot_label = getattr(prompt_mod, "format_cot_label", None) if prompt_mod is not None else None
        self.current_view_names = (
            tuple(str(v) for v in getattr(prompt_mod, "CURRENT_VIEW_NAMES", ()) or ()) if prompt_mod is not None else ()
        )
        self._enable_summary = bool(enable_summary)
        if self._enable_summary and prompt_mod is not None:
            self._format_summary_context = getattr(prompt_mod, "format_summary_context", None)
            self._format_summary_only = getattr(prompt_mod, "format_summary_only", None)
            # Check if format_point accepts cot_summary kwarg
            _fp_params = inspect.signature(prompt_mod.format_point).parameters
            self._fp_has_cot_summary = "cot_summary" in _fp_params
        else:
            self._format_summary_context = None
            self._format_summary_only = None
            self._fp_has_cot_summary = False

        # 拆分 Prompt：定义简短的 User Template (只包含具体的任务描述)
        self.user_prompt_template = "{}"

    def _should_collate_model_ready(self, features: List[Dict[str, Any]]) -> bool:
        return should_collate_model_ready(
            features,
            processor=self.processor,
            model_ready_batch=self.model_ready_batch,
        )

    def _should_common_model_ready_collate(self, features: List[Dict[str, Any]]) -> bool:
        return should_common_model_ready_collate(
            features,
            model_ready_batch=self.model_ready_batch,
            processor=self.processor,
        )

    def _collate_common_model_ready_features(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate shared Enactive samples for models without a VLM processor."""
        texts = self._extract_text_instructions(features)
        batch, _ = self._collate_sample_tensors(features)
        batch["instruction"] = texts
        batch = self._cast_batch_to_dtype(batch)
        return self._adapt_training_batch(batch)

    def _collate_model_ready_features(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate model-ready generator / video-action-flow samples.

        Model-ready samples are already transformed for the model: concatenate
        fields that already carry a leading sample dim of 1, otherwise stack
        them.
        """
        return collate_model_ready_features(
            features,
            target_dtype=self.target_dtype,
            preserve_float32=self.preserve_model_ready_float32,
            batch_adapter=self.training_batch_adapter,
        )

    def _adapt_training_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if self.training_batch_adapter is None:
            return batch
        images = batch.get("understander_images")
        image_metadata = (
            {"shape": list(images.shape), "dtype": str(images.dtype)} if isinstance(images, torch.Tensor) else None
        )
        adapted = self.training_batch_adapter(batch)
        if not isinstance(adapted, dict):
            raise TypeError("training batch adapter must return a dict")
        if image_metadata is not None and "understander_images" not in adapted:
            # Diagnostics/replay still need the original layout after a model
            # consumes raw frames. Keep no tensor or storage reference.
            adapted["understander_image_metadata"] = image_metadata
        return adapted

    @staticmethod
    def _sample_from_cumprobs(
        cumprobs: list[tuple[float, str]],
        *,
        value: float,
    ) -> str:
        return sample_from_cumprobs(cumprobs, value=value)

    @staticmethod
    def _is_lm_only_feature(feature: Dict[str, Any]) -> bool:
        return bool(feature.get("lm_only", False))

    @staticmethod
    def _coerce_current_view_images(
        current_view_images: Any,
        *,
        fallback_understander_images: torch.Tensor,
        expected_views: int,
    ) -> torch.Tensor | None:
        """Return current-view tensors only when a full multi-view set exists.

        Front-only datasets intentionally fall back to the prompt module's
        single-current-image path instead of duplicating front frames as side
        views.
        """
        if expected_views <= 0:
            raise ValueError(f"expected_views must be positive, got {expected_views}")

        if current_view_images is None:
            return None

        if isinstance(current_view_images, DeferredImageTensor):
            current_views = current_view_images.materialize(device="cpu")
        else:
            current_views = to_tensor(current_view_images)
        if current_views.ndim != 5:
            raise ValueError(
                f"understander_current_view_images must have shape [B, V, C, H, W], got {tuple(current_views.shape)}"
            )
        view_count = int(current_views.shape[1])
        if view_count == expected_views:
            selected = current_views
        elif view_count > expected_views:
            selected = current_views[:, :expected_views, ...]
        else:
            return None

        target_size = (
            int(fallback_understander_images.shape[-2]),
            int(fallback_understander_images.shape[-1]),
        )
        return resize_video_tensor(selected, size=target_size)

    @staticmethod
    def _feature_value(feature: Dict[str, Any], key: str):
        if key in feature:
            return feature[key]
        state = feature.get("state")
        if isinstance(state, dict) and key in state:
            return state[key]
        return None

    @staticmethod
    def _resolve_positive_int(env_name: str, value: Any, *, default: int) -> int:
        raw = os.environ.get(env_name)
        if raw is None:
            raw = value
        if raw is None:
            return int(default)
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid %s=%r; using %s", env_name, raw, default)
            return int(default)
        return max(0, parsed)

    @staticmethod
    def _resolve_bool(env_name: str, value: Any, *, default: bool) -> bool:
        raw = os.environ.get(env_name)
        if raw is None:
            raw = value
        if raw is None:
            return bool(default)
        if isinstance(raw, bool):
            return bool(raw)
        text = str(raw).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        logger.warning("Invalid %s=%r; using %s", env_name, raw, default)
        return bool(default)

    @staticmethod
    def _resolve_long_sample_policy(value: str | None) -> str:
        raw = os.environ.get("ENACTIVE_LONG_SAMPLE_POLICY") or value or "warn"
        policy = str(raw).strip().lower()
        aliases = {
            "0": "off",
            "false": "off",
            "no": "off",
            "none": "off",
            "log": "warn",
            "skip": "drop",
        }
        policy = aliases.get(policy, policy)
        if policy not in {"off", "warn", "drop", "error"}:
            logger.warning("Invalid long_sample_policy=%r; using warn", raw)
            return "warn"
        return policy

    @staticmethod
    def _resolve_budget_policy(value: str | None) -> str:
        raw = os.environ.get("ENACTIVE_BATCH_MEMORY_BUDGET_POLICY") or value or "off"
        policy = str(raw).strip().lower()
        aliases = {
            "0": "off",
            "false": "off",
            "no": "off",
            "none": "off",
            "log": "warn",
            "skip": "drop",
        }
        policy = aliases.get(policy, policy)
        if policy not in {"off", "warn", "drop", "error"}:
            logger.warning("Invalid batch_memory_budget_policy=%r; using off", raw)
            return "off"
        return policy

    @staticmethod
    def _len_sequence(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.numel())
        try:
            return len(value)
        except TypeError:
            return 0

    @staticmethod
    def _as_list(value: Any) -> list:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        return [value]

    @staticmethod
    def _grid_token_count(rows: list[Any]) -> int:
        total = 0
        for row in rows:
            try:
                values = list(row)
                if len(values) >= 3:
                    total += int(values[0]) * int(values[1]) * int(values[2])
            except (TypeError, ValueError):
                continue
        return int(total)

    @staticmethod
    def _json_safe(value: Any, *, max_list: int = 64):
        if isinstance(value, dict):
            return {str(k): VLACoTrainDataCollator._json_safe(v, max_list=max_list) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [VLACoTrainDataCollator._json_safe(v, max_list=max_list) for v in list(value)[:max_list]]
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            if tensor.device.type != "cpu":
                tensor = tensor.cpu()
            flat = tensor.reshape(-1)
            return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "values": flat[:max_list].tolist()}
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    @classmethod
    def _feature_shape_summary(cls, feature: dict[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for key in ("understander_images", "understander_current_view_images", "generator_images"):
            value = feature.get(key)
            if value is not None:
                summary[key] = cls._json_safe(value, max_list=0)
        return summary

    @staticmethod
    def _feature_action_mask_valid(feature: dict[str, Any]) -> bool:
        action_input = feature.get("action_input")
        if action_input is None:
            return False
        if isinstance(action_input, dict):
            action_mask = action_input.get("action_mask")
        else:
            action_mask = getattr(action_input, "action_mask", None)
        if action_mask is None:
            return False
        try:
            return bool(to_tensor(action_mask).detach().float().sum().item() > 0)
        except Exception:
            return False

    @staticmethod
    def _feature_current_view_count(feature: dict[str, Any]) -> int:
        current_views = feature.get("understander_current_view_images")
        if current_views is None:
            return 0
        try:
            tensor = to_tensor(current_views)
        except Exception:
            return 0
        if tensor.ndim < 2:
            return 0
        return int(tensor.shape[1] if tensor.ndim >= 5 else tensor.shape[0])

    @classmethod
    def _feature_text(cls, value) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            if not value:
                return ""
            if len(value) == 1:
                return cls._feature_text(value[0])
            return "\n".join(text for item in value if (text := cls._feature_text(item)))
        return str(value).strip()

    @classmethod
    def _assistant_text_from_feature(cls, feature: Dict[str, Any]) -> str:
        for key in ("assistant_response", "vqa_answer", "answer", "response", "target_text"):
            text = cls._feature_text(cls._feature_value(feature, key))
            if text:
                return text
        return ""

    @classmethod
    def _training_target(cls, feature: Dict[str, Any], key: str) -> str:
        targets = cls._feature_value(feature, "training_targets")
        if not isinstance(targets, dict):
            return ""
        return cls._feature_text(targets.get(key))

    def set_action_norm_stats(self, action_min: list, action_max: list) -> None:
        """Store action normalization stats for quantizing past_actions in full_cot_hist_act mode."""
        self._action_min = action_min
        self._action_max = action_max

    def set_navigation_normalization(self, payload: dict) -> None:
        from enactive.core.common.navigation_normalization import NavigationNormalization

        self._navigation_normalization = NavigationNormalization.from_dict(payload)

    def set_action_tokenizer(self, tok) -> None:
        """Set action tokenizer for full_cot_hist_act mode and resolve token IDs."""
        self._action_tokenizer = tok
        # Resolve token name → LLM token ID mapping (must be called after add_tokens_to_tokenizer)
        if self.processor and hasattr(self.processor, "tokenizer"):
            llm_tok = self.processor.tokenizer
            self._fut_token_ids = [llm_tok.convert_tokens_to_ids(t) for t in tok.special_token_names]
            unk_id = getattr(llm_tok, "unk_token_id", None)
            bad = [tok.special_token_names[i] for i, tid in enumerate(self._fut_token_ids) if tid == unk_id]
            if bad:
                raise RuntimeError(
                    f"full_cot_hist_act: {len(bad)} action special tokens map to unk_token_id. "
                    f"Call add_tokens_to_tokenizer() and resize embeddings first. "
                    f"Missing: {bad[:3]}..."
                )
            # Resolve delimiter token IDs for structured sequence format
            self._delim_ids = {}
            if hasattr(tok, "delimiter_names"):
                for key, name in tok.delimiter_names.items():
                    tid = llm_tok.convert_tokens_to_ids(name)
                    if tid == unk_id:
                        raise RuntimeError(f"Delimiter token {name!r} maps to unk_token_id")
                    self._delim_ids[key] = tid

    def _normalize_past_actions(self, pa: torch.Tensor, task: str | None = None) -> torch.Tensor:
        """Normalize raw past actions [K, 4] to [-1, 1] using stored q01/q99 stats.

        Matches the q99 normalization in ``Normalizer``: values outside [q01, q99]
        are clipped to [-1, 1] after mapping.
        """
        table = getattr(self, "_navigation_normalization", None)
        if table is not None:
            if task is None:  # VQA does not supply navigation history.
                return torch.zeros_like(pa)
            stats = table[task]
            return normalize_past_actions(pa, stats.action_q01, stats.action_q99)
        return normalize_past_actions(pa, self._action_min, self._action_max)

    def _extract_text_instructions(self, features: List[Dict[str, Any]]) -> List[str]:
        """
        从 features 中提取文本指令，并根据配置应用 Template。
        """
        return extract_text_instructions(
            features,
            lang_key=self.lang_key,
            include_goal_text_labels=self.include_goal_text_labels,
            user_prompt_template=self.user_prompt_template,
        )

    def _cast_batch_to_dtype(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        将 batch 中的浮点数 Tensor 转换为目标 dtype (bf16/fp16)。
        """
        if getattr(self, "_processing_device", None) is None:
            return cast_batch_to_dtype(batch, self.target_dtype)
        # Raw pixels must retain their original precision until the image
        # processor runs. Compute precision belongs to the vision execution.
        images = {
            key: batch.pop(key)
            for key in (
                "understander_images",
                "generator_images",
                "understander_current_view_images",
            )
            if key in batch
        }
        cast_batch_to_dtype(batch, self.target_dtype)
        batch.update(images)
        return batch

    # ------------------------------------------------------------------
    # VLM input phase (text/prompt assembly → tokenization → label building
    # → tensor collation). Orchestrated by _process_vlm_inputs.
    # ------------------------------------------------------------------

    def _build_prompt_texts(
        self,
        batch: Dict[str, Any],
        texts: List[str],
        np_images: List,
        np_videos: List,
        np_video_seqs: List,
        np_current_view_images: List,
        goal_texts: List[str],
        features: List[Dict[str, Any]],
        hist_codes_per_sample: List,
        sub_modes_per_sample: List[int],
        per_sample_labels: List[bool],
    ):
        """逐样本组装 prompt/full 对话文本（含 CoT/summary/context-mix 处理）与视觉输入。"""
        # Determine if we are in video+image mode
        use_video_mode = np_video_seqs is not None

        text_prompts = []
        text_fulls = []
        batch_images = []  # List[List[np.ndarray]]  per-sample image list
        batch_video_seqs = []  # List[List[np.ndarray]]  per-sample video frame list (or None)
        batch_visual_memory_video_seqs = []
        visual_memory_sample_indices = []

        for idx, text in enumerate(texts):
            lm_only_prompt = self._is_lm_only_feature(features[idx])
            force_image_prompt = bool(features[idx].get("force_image_prompt", False) or lm_only_prompt)
            prompt_image_count = features[idx].get("vqa_prompt_image_count", None)

            if use_video_mode:
                # Video+Image mode: history as video, current as image
                prompt_frames = list(np_video_seqs[idx]) + [np_images[idx]]
            else:
                # Original image-only mode
                if np_videos is not None and idx < len(np_videos):
                    prompt_frames = list(np_videos[idx])
                elif np_images is not None and idx < len(np_images):
                    prompt_frames = [np_images[idx]]
                else:
                    prompt_frames = []

            if force_image_prompt and prompt_frames:
                try:
                    count = max(1, min(int(prompt_image_count), len(prompt_frames)))
                except (TypeError, ValueError):
                    count = 1
                prompt_frames = prompt_frames[-count:]

            current_view_images = None
            if np_current_view_images is not None and idx < len(np_current_view_images):
                sample_current_views = np_current_view_images[idx]
                if sample_current_views is not None:
                    current_view_images = list(sample_current_views)

            # full_cot_hist_act placeholders are replaced with token IDs after tokenization.
            hist_token_str = ""
            if self._apply_context_mix and not lm_only_prompt and hist_codes_per_sample and self._action_tokenizer:
                hist_codes = hist_codes_per_sample[idx] if idx < len(hist_codes_per_sample) else None
                if hist_codes:
                    dn = self._action_tokenizer.delimiter_names
                    hist_placeholder = dn["hist_placeholder"]
                    hist_token_str = dn["hist_start"] + hist_placeholder * len(hist_codes) + dn["hist_end"]

            summary_ctx = ""
            if self._format_summary_context is not None:
                raw_summary = (
                    self._training_target(features[idx], "high_policy_summary_context")
                    if self.language_target == "high_policy_text"
                    else features[idx].get("cot_summary_context", "")
                )
                if isinstance(raw_summary, list):
                    raw_summary = raw_summary[0] if raw_summary else ""
                summary_ctx = self._format_summary_context(raw_summary or "")

            prompt_state = (
                None if lm_only_prompt
                else batch["action_input"]["state"][idx, -1, :self.understander_state_prompt_dims]
            )
            if uses_und_state(self.state_input_mode) and prompt_state is not None:
                state_ctx = format_understander_state_prompt(
                    self.prompt_adapter,
                    prompt_state,
                    dims=self.understander_state_prompt_dims,
                )
                if state_ctx:
                    summary_ctx = f"{summary_ctx}\n\n{state_ctx}"

            context_sub_mode = sub_modes_per_sample[idx] if sub_modes_per_sample else 1
            sub_mode = prompt_sub_mode_for_context_mode(context_sub_mode) if context_sub_mode is not None else None
            sample_use_video_mode = bool(
                (use_video_mode or self.current_image_only_when_video_mode)
                and not force_image_prompt
                and features[idx].get("visual_memory_pixel_values_videos") is None
            )
            use_current_only_prompt = bool(
                sample_use_video_mode
                and (
                    self.current_image_only_when_video_mode
                    or (self.enable_geometry_memory and self.geometry_current_image_only)
                )
            )
            use_labels = per_sample_labels[idx]
            rendered = self.prompt_adapter.render_training_sample(
                processor=self.processor,
                instruction=text,
                frames=prompt_frames,
                current_view_images=current_view_images,
                current_view_names=self.current_view_names,
                state=prompt_state,
                summary_context=summary_ctx,
                hist_tokens=hist_token_str,
                sub_mode=sub_mode,
                use_video_mode=sample_use_video_mode,
                current_image_only=use_current_only_prompt,
                assistant_text=goal_texts[idx] if use_labels else None,
                geometry_tokens_enabled=self.enable_geometry_memory,
                cognitive_map_tokens_enabled=self.enable_cognitive_map,
                visual_memory_frames=prompt_frames if use_current_only_prompt else None,
                lm_only_prompt=lm_only_prompt,
            )
            text_prompts.append(rendered.prompt_text)
            text_fulls.append(rendered.full_text)
            batch_images.append(rendered.images)
            batch_video_seqs.extend(rendered.videos)
            if rendered.visual_memory_frames is not None:
                batch_visual_memory_video_seqs.append(rendered.visual_memory_frames)
                visual_memory_sample_indices.append(idx)

        return (
            text_prompts,
            text_fulls,
            batch_images,
            batch_video_seqs,
            batch_visual_memory_video_seqs,
            visual_memory_sample_indices,
        )

    def _tokenize_prompts(
        self,
        text_prompts: List[str],
        text_fulls: List[str],
        batch_images: List,
        batch_video_seqs: List,
        batch_visual_memory_video_seqs: List,
        any_has_labels: bool,
    ):
        """对 full / prompt / visual-memory 三组文本+视觉输入跑 processor。"""
        return self.prompt_adapter.tokenize_training_batch(
            processor=self.processor,
            device=getattr(self, "_processing_device", None),
            text_prompts=text_prompts,
            text_fulls=text_fulls,
            batch_images=batch_images,
            batch_video_seqs=batch_video_seqs,
            batch_visual_memory_video_seqs=batch_visual_memory_video_seqs,
            any_has_labels=any_has_labels,
            enable_prompt_only_branch_training=self.enable_prompt_only_branch_training,
        )

    def _long_sample_dump_path(self) -> Path | None:
        if not self.long_sample_dump_dir:
            return None
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        return Path(self.long_sample_dump_dir) / f"long_samples_rank_{rank}_local_{local_rank}_pid_{os.getpid()}.jsonl"

    def _write_long_sample_records(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        path = self._long_sample_dump_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(self._json_safe(record), ensure_ascii=False))
                    f.write("\n")
        except Exception as exc:
            logger.warning("Failed to write long-sample dump to %s: %s", path, exc)

    def _batch_memory_budget_dump_path(self) -> Path | None:
        if not self.batch_memory_budget_dump_dir:
            return None
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        return (
            Path(self.batch_memory_budget_dump_dir) / f"budget_rank_{rank}_local_{local_rank}_pid_{os.getpid()}.jsonl"
        )

    def _write_batch_memory_budget_record(self, record: dict[str, Any]) -> None:
        path = self._batch_memory_budget_dump_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self._json_safe(record), ensure_ascii=False))
                f.write("\n")
        except Exception as exc:
            logger.warning("Failed to write batch-memory-budget dump to %s: %s", path, exc)

    def _split_grid_rows_by_counts(self, rows: Any, counts: list[int]) -> list[list[Any]]:
        row_list = self._as_list(rows)
        split: list[list[Any]] = []
        offset = 0
        for count in counts:
            count = max(0, int(count))
            split.append(row_list[offset : offset + count])
            offset += count
        return split

    def _long_sample_records(
        self,
        *,
        inputs_full,
        prompt_id_list,
        image_counts_per_sample: list[int],
        features: list[dict[str, Any]],
        text_fulls: list[str],
        text_prompts: list[str],
    ) -> list[dict[str, Any]]:
        if self.long_sample_policy == "off":
            return []

        input_ids = inputs_full.get("input_ids", [])
        image_grid_rows = self._split_grid_rows_by_counts(
            inputs_full.get("image_grid_thw"),
            image_counts_per_sample,
        )
        prompt_ids = prompt_id_list or []
        records: list[dict[str, Any]] = []
        now = time.time()
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        for idx, ids in enumerate(input_ids):
            token_len = self._len_sequence(ids)
            prompt_len = self._len_sequence(prompt_ids[idx]) if idx < len(prompt_ids) else None
            sample_grid_rows = image_grid_rows[idx] if idx < len(image_grid_rows) else []
            image_grid_tokens = self._grid_token_count(sample_grid_rows)
            reasons = []
            if self.long_sample_max_tokens and token_len > self.long_sample_max_tokens:
                reasons.append(f"input_tokens>{self.long_sample_max_tokens}")
            if self.long_sample_max_image_grid_tokens and image_grid_tokens > self.long_sample_max_image_grid_tokens:
                reasons.append(f"image_grid_tokens>{self.long_sample_max_image_grid_tokens}")
            if not reasons:
                continue
            feature = features[idx] if idx < len(features) else {}
            meta = feature.get("sample_meta") or feature.get("_sample_meta") or {}
            record: dict[str, Any] = {
                "event": "long_vla_sample",
                "time": now,
                "rank": rank,
                "local_rank": local_rank,
                "pid": os.getpid(),
                "sample_index": idx,
                "policy": self.long_sample_policy,
                "reasons": reasons,
                "input_tokens": int(token_len),
                "prompt_tokens": None if prompt_len is None else int(prompt_len),
                "text_full_chars": len(text_fulls[idx]) if idx < len(text_fulls) else None,
                "text_prompt_chars": len(text_prompts[idx]) if idx < len(text_prompts) else None,
                "image_count": int(image_counts_per_sample[idx]) if idx < len(image_counts_per_sample) else None,
                "image_grid_thw": sample_grid_rows,
                "image_grid_tokens": int(image_grid_tokens),
                "is_lm_only": bool(self._is_lm_only_feature(feature)),
                "sample_meta": meta,
                "feature_shapes": self._feature_shape_summary(feature),
            }
            if self.long_sample_dump_decoded_chars > 0 and idx < len(text_fulls):
                limit = int(self.long_sample_dump_decoded_chars)
                record["text_full_head"] = text_fulls[idx][:limit]
                record["text_full_tail"] = text_fulls[idx][-limit:]
            records.append(record)
        return records

    def _audit_long_samples(
        self,
        *,
        inputs_full,
        prompt_id_list,
        image_counts_per_sample: list[int],
        features: list[dict[str, Any]],
        text_fulls: list[str],
        text_prompts: list[str],
    ) -> None:
        records = self._long_sample_records(
            inputs_full=inputs_full,
            prompt_id_list=prompt_id_list,
            image_counts_per_sample=image_counts_per_sample,
            features=features,
            text_fulls=text_fulls,
            text_prompts=text_prompts,
        )
        if not records:
            return

        self._write_long_sample_records(records)
        summary = ", ".join(
            f"idx={r['sample_index']} tokens={r['input_tokens']} grid={r['image_grid_tokens']} "
            f"src={(r.get('sample_meta') or {}).get('source')}"
            for r in records[:8]
        )
        message = f"Detected {len(records)} overlong VLA sample(s): {summary}"
        if self.long_sample_policy == "error":
            raise RuntimeError(message)
        if self.long_sample_policy == "drop":
            bad = {int(record["sample_index"]) for record in records}
            keep = [idx for idx in range(len(features)) if idx not in bad]
            if not keep:
                raise RuntimeError(message + "; all samples in this microbatch are overlong")
            logger.warning("%s; dropping indices=%s", message, sorted(bad))
            raise _LongSampleDrop(keep, sorted(bad))
        logger.warning(message)

    def _split_visual_memory_rows_by_indices(
        self,
        rows: Any,
        sample_indices: list[int],
        batch_size: int,
    ) -> list[list[Any]]:
        per_sample = [[] for _ in range(batch_size)]
        row_list = self._as_list(rows)
        offset = 0
        for sample_index in sample_indices:
            if not (0 <= int(sample_index) < batch_size):
                continue
            if offset < len(row_list):
                per_sample[int(sample_index)].append(row_list[offset])
            offset += 1
        return per_sample

    def _batch_budget_sample_records(
        self,
        *,
        final_ids: list[Any],
        final_prompt_ids: list[Any],
        image_grid_rows: list[list[Any]],
        visual_memory_grid_rows: list[list[Any]],
        features: list[dict[str, Any]],
        text_fulls: list[str],
        text_prompts: list[str],
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for idx, ids in enumerate(final_ids):
            input_tokens = self._len_sequence(ids)
            prompt_tokens = self._len_sequence(final_prompt_ids[idx]) if idx < len(final_prompt_ids) else 0
            image_grid_tokens = self._grid_token_count(image_grid_rows[idx]) if idx < len(image_grid_rows) else 0
            visual_memory_grid_tokens = (
                self._grid_token_count(visual_memory_grid_rows[idx]) if idx < len(visual_memory_grid_rows) else 0
            )
            feature = features[idx] if idx < len(features) else {}
            generator_images = feature.get("generator_images") if self.consume_generator_images else None
            generator_frames = 0
            if generator_images is not None:
                try:
                    generator_frames = int(
                        to_tensor(generator_images).reshape(-1, *to_tensor(generator_images).shape[-3:]).shape[0]
                    )
                except Exception:
                    generator_frames = 0
            meta = feature.get("sample_meta") or feature.get("_sample_meta") or {}
            is_lm_only = bool(self._is_lm_only_feature(feature))
            has_action_supervision = bool((not is_lm_only) and self._feature_action_mask_valid(feature))
            current_view_count = self._feature_current_view_count(feature)
            record = {
                "sample_index": idx,
                "input_tokens": int(input_tokens),
                "prompt_tokens": int(prompt_tokens),
                "image_grid_tokens": int(image_grid_tokens),
                "visual_memory_grid_tokens": int(visual_memory_grid_tokens),
                "generator_frames": int(generator_frames),
                "text_full_chars": len(text_fulls[idx]) if idx < len(text_fulls) else None,
                "text_prompt_chars": len(text_prompts[idx]) if idx < len(text_prompts) else None,
                "is_lm_only": is_lm_only,
                "is_vqa_or_lm_only": is_lm_only,
                "has_action_supervision": has_action_supervision,
                "current_view_count": int(current_view_count),
                "is_multiview_sample": bool(current_view_count > 1),
                "sample_meta": meta,
                "feature_shapes": self._feature_shape_summary(feature),
            }
            if self.batch_memory_budget_dump_decoded_chars > 0 and idx < len(text_fulls):
                limit = int(self.batch_memory_budget_dump_decoded_chars)
                record["text_full_head"] = text_fulls[idx][:limit]
                record["text_full_tail"] = text_fulls[idx][-limit:]
            records.append(record)
        return records

    def _batch_budget_record(
        self,
        *,
        sample_records: list[dict[str, Any]],
        cost: int,
        policy: str,
        keep_indices: list[int] | None = None,
        bad_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        selected = sample_records if keep_indices is None else [sample_records[idx] for idx in keep_indices]
        batch_size = len(selected)
        max_input = max((int(record.get("input_tokens") or 0) for record in selected), default=0)
        max_prompt = max((int(record.get("prompt_tokens") or 0) for record in selected), default=0)
        protected_action_count = sum(bool(record.get("has_action_supervision")) for record in selected)
        lm_only_count = sum(bool(record.get("is_vqa_or_lm_only")) for record in selected)
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        return {
            "event": "vla_batch_memory_budget",
            "time": time.time(),
            "rank": rank,
            "local_rank": local_rank,
            "pid": os.getpid(),
            "policy": policy,
            "max_cost": int(self.batch_memory_budget_max_cost),
            "max_padded_input_tokens": int(self.batch_memory_budget_max_padded_input_tokens),
            "cost": int(cost),
            "batch_size": int(batch_size),
            "original_batch_size": int(len(sample_records)),
            "protected_action_samples": int(protected_action_count),
            "lm_only_samples": int(lm_only_count),
            "allow_action_drop": bool(self.batch_memory_budget_allow_action_drop),
            "min_action_samples": int(self.batch_memory_budget_min_action_samples),
            "max_input_tokens": int(max_input),
            "max_prompt_tokens": int(max_prompt),
            "image_grid_tokens": int(sum(int(record.get("image_grid_tokens") or 0) for record in selected)),
            "visual_memory_grid_tokens": int(
                sum(int(record.get("visual_memory_grid_tokens") or 0) for record in selected)
            ),
            "generator_frames": int(sum(int(record.get("generator_frames") or 0) for record in selected)),
            "keep_indices": None if keep_indices is None else [int(idx) for idx in keep_indices],
            "dropped_indices": [] if bad_indices is None else [int(idx) for idx in bad_indices],
            "samples": sample_records,
        }

    def _audit_batch_memory_budget(
        self,
        *,
        seqs: Dict[str, list],
        inputs_full,
        visual_memory_inputs,
        image_counts_per_sample: list[int],
        visual_memory_sample_indices: list[int],
        features: list[dict[str, Any]],
        text_fulls: list[str],
        text_prompts: list[str],
        context_sub_modes: list[int | None] | None,
    ) -> dict[str, Any] | None:
        policy = self.batch_memory_budget_policy
        max_cost = int(self.batch_memory_budget_max_cost)
        max_padded_input_tokens = int(self.batch_memory_budget_max_padded_input_tokens)
        if policy == "off" or (max_cost <= 0 and max_padded_input_tokens <= 0):
            return None
        final_ids = seqs.get("input_ids") or []
        final_prompt_ids = seqs.get("prompt_input_ids") or []
        if not final_ids:
            return None
        image_grid_rows = self._split_grid_rows_by_counts(inputs_full.get("image_grid_thw"), image_counts_per_sample)
        visual_memory_grid_rows = self._split_visual_memory_rows_by_indices(
            visual_memory_inputs.get("video_grid_thw") if visual_memory_inputs is not None else None,
            visual_memory_sample_indices,
            len(final_ids),
        )
        sample_records = self._batch_budget_sample_records(
            final_ids=final_ids,
            final_prompt_ids=final_prompt_ids,
            image_grid_rows=image_grid_rows,
            visual_memory_grid_rows=visual_memory_grid_rows,
            features=features,
            text_fulls=text_fulls,
            text_prompts=text_prompts,
        )
        cost = batch_budget_cost(sample_records)
        max_input = max((int(record.get("input_tokens") or 0) for record in sample_records), default=0)
        cost_within_limit = max_cost <= 0 or cost <= max_cost
        input_within_limit = max_padded_input_tokens <= 0 or max_input <= max_padded_input_tokens
        if cost_within_limit and input_within_limit:
            return self._batch_budget_record(sample_records=sample_records, cost=cost, policy=policy)
        if self._batch_memory_budget_drop_in_progress:
            record = self._batch_budget_record(sample_records=sample_records, cost=cost, policy=policy)
            record["decision"] = "post_drop_invariant_failed"
            self._write_batch_memory_budget_record(record)
            raise RuntimeError(
                "VLA batch memory budget post-drop invariant failed: "
                f"cost={cost} max_cost={max_cost} max_input={max_input} "
                f"max_padded_input_tokens={max_padded_input_tokens} batch={len(sample_records)}"
            )

        if policy == "error":
            record = self._batch_budget_record(sample_records=sample_records, cost=cost, policy=policy)
            self._write_batch_memory_budget_record(record)
            raise RuntimeError(
                "VLA batch memory budget exceeded: "
                f"cost={cost} max_cost={max_cost} max_input={max_input} "
                f"max_padded_input_tokens={max_padded_input_tokens} batch={len(sample_records)}"
            )
        if policy == "warn":
            record = self._batch_budget_record(sample_records=sample_records, cost=cost, policy=policy)
            self._write_batch_memory_budget_record(record)
            logger.warning(
                "VLA batch memory budget exceeded: cost=%s max_cost=%s max_input=%s "
                "max_padded_input_tokens=%s batch=%s",
                cost,
                max_cost,
                max_input,
                max_padded_input_tokens,
                len(sample_records),
            )
            return record
        keep, bad, new_cost = select_batch_budget_keep_indices(
            sample_records,
            max_cost=max_cost,
            max_padded_input_tokens=max_padded_input_tokens,
            min_samples=self.batch_memory_budget_min_samples,
            min_action_samples=self.batch_memory_budget_min_action_samples,
            allow_action_drop=self.batch_memory_budget_allow_action_drop,
        )
        kept_max_input = max(
            (int(sample_records[idx].get("input_tokens") or 0) for idx in keep),
            default=0,
        )
        kept_cost_over = max_cost > 0 and new_cost > max_cost
        kept_input_over = max_padded_input_tokens > 0 and kept_max_input > max_padded_input_tokens
        if kept_cost_over or kept_input_over:
            record = self._batch_budget_record(
                sample_records=sample_records,
                cost=cost,
                policy=policy,
                keep_indices=keep,
                bad_indices=bad,
            )
            record["decision"] = "protected_over_budget"
            record["kept_cost"] = int(new_cost)
            record["kept_max_input_tokens"] = int(kept_max_input)
            self._write_batch_memory_budget_record(record)
            protected_action = sum(bool(sample_records[idx].get("has_action_supervision")) for idx in keep)
            dropped_action = sum(bool(sample_records[idx].get("has_action_supervision")) for idx in bad)
            raise RuntimeError(
                "VLA batch memory budget exceeded after protected dropping: "
                f"cost={cost} kept_cost={new_cost} max_cost={max_cost} "
                f"max_input={max_input} kept_max_input={kept_max_input} "
                f"max_padded_input_tokens={max_padded_input_tokens} "
                f"kept={len(keep)}/{len(sample_records)} "
                f"protected_action={protected_action} dropped_action={dropped_action} "
                f"allow_action_drop={self.batch_memory_budget_allow_action_drop}"
            )
        if not bad:
            record = self._batch_budget_record(sample_records=sample_records, cost=cost, policy=policy)
            self._write_batch_memory_budget_record(record)
            return record
        record = self._batch_budget_record(
            sample_records=sample_records,
            cost=cost,
            policy=policy,
            keep_indices=keep,
            bad_indices=bad,
        )
        record["decision"] = "drop"
        record["kept_cost"] = int(new_cost)
        record["kept_max_input_tokens"] = int(kept_max_input)
        self._write_batch_memory_budget_record(record)
        raise _BatchMemoryBudgetDrop(keep, bad, record, context_sub_modes)

    def _build_token_sequences(
        self,
        full_id_list,
        prompt_id_list,
        per_sample_labels: List[bool],
        any_has_labels: bool,
        geometry_marker_ids: list[int],
        cognitive_map_marker_ids: list[int],
        hist_codes_per_sample: List,
        fut_codes_per_sample: List,
        im_end_id: int,
    ) -> Dict[str, list]:
        """逐样本构建 input_ids / labels / und_ar_mask / prompt 分支与 geometry spans。"""
        return build_token_sequences(
            full_id_list=full_id_list,
            prompt_id_list=prompt_id_list,
            per_sample_labels=per_sample_labels,
            any_has_labels=any_has_labels,
            geometry_marker_ids=geometry_marker_ids,
            cognitive_map_marker_ids=cognitive_map_marker_ids,
            hist_codes_per_sample=hist_codes_per_sample,
            fut_codes_per_sample=fut_codes_per_sample,
            im_end_id=im_end_id,
            apply_context_mix=self._apply_context_mix,
            fut_token_ids=self._fut_token_ids,
            delim_ids=getattr(self, "_delim_ids", {}),
            enable_prompt_only_branch_training=self.enable_prompt_only_branch_training,
        )

    def _assemble_vlm_batch(
        self,
        batch: Dict[str, Any],
        seqs: Dict[str, list],
        inputs_full,
        visual_memory_inputs,
        geometry_marker_ids: list[int],
        cognitive_map_marker_ids: list[int],
        image_counts_per_sample: List[int],
        visual_memory_sample_indices: List[int],
        pad_token_id: int,
        goal_texts: List[str],
        texts: List[str],
        features: List[Dict[str, Any]],
    ) -> None:
        """Padding + 把 token 序列与视觉张量写回 batch（tensor collation 阶段）。"""
        # ... (Batch Padding 逻辑保持不变) ...
        batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            seqs["input_ids"], batch_first=True, padding_value=pad_token_id
        )
        batch["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
            seqs["attention_mask"], batch_first=True, padding_value=0
        )
        if seqs["labels"]:
            batch["labels"] = torch.nn.utils.rnn.pad_sequence(seqs["labels"], batch_first=True, padding_value=-100)

        # full_cot_hist_act: collate per-sample und_ar_mask (0=bidir, 1=causal/CoT, 2=isolated/future)
        if seqs["und_ar_masks"]:
            und_ar_mask = torch.nn.utils.rnn.pad_sequence(seqs["und_ar_masks"], batch_first=True, padding_value=0)
            batch["und_ar_mask"] = und_ar_mask

        if self.enable_prompt_only_branch_training and seqs["prompt_input_ids"]:
            batch["prompt_input_ids"] = torch.nn.utils.rnn.pad_sequence(
                seqs["prompt_input_ids"], batch_first=True, padding_value=pad_token_id
            )
            batch["prompt_attention_mask"] = torch.nn.utils.rnn.pad_sequence(
                seqs["prompt_attention_mask"], batch_first=True, padding_value=0
            )

        if "pixel_values" in inputs_full and inputs_full["pixel_values"] is not None:
            pixel_values = inputs_full["pixel_values"]
            if isinstance(pixel_values, (list, tuple)):
                pixel_values = stack_or_cat(list(pixel_values))
            batch["pixel_values"] = pixel_values
        if "image_grid_thw" in inputs_full and inputs_full["image_grid_thw"] is not None:
            batch["image_grid_thw"] = inputs_full["image_grid_thw"]
            batch["visual_memory_image_counts_per_sample"] = torch.tensor(
                image_counts_per_sample,
                dtype=torch.long,
            )
        if "video_grid_thw" in inputs_full and inputs_full["video_grid_thw"] is not None:
            batch["video_grid_thw"] = inputs_full["video_grid_thw"]
        if "pixel_values_videos" in inputs_full and inputs_full["pixel_values_videos"] is not None:
            batch["pixel_values_videos"] = inputs_full["pixel_values_videos"]
        if self.enable_geometry_memory and geometry_marker_ids:
            if not all(span is not None for span in seqs["geometry_spans_full"]):
                raise RuntimeError(
                    "geometry memory is enabled but <geometry> marker was not found in every input_ids sample"
                )
            batch["geometry_token_spans"] = torch.tensor(seqs["geometry_spans_full"], dtype=torch.long)
            if all(span is not None for span in seqs["geometry_spans_prompt"]):
                batch["prompt_geometry_token_spans"] = torch.tensor(seqs["geometry_spans_prompt"], dtype=torch.long)
        if self.enable_cognitive_map and cognitive_map_marker_ids:
            if not all(span is not None for span in seqs["cognitive_map_spans_full"]):
                raise RuntimeError(
                    "cognitive_map is enabled but <cognitive_map> marker was not found in every input_ids sample"
                )
            batch["cognitive_map_token_spans"] = torch.tensor(seqs["cognitive_map_spans_full"], dtype=torch.long)
            if all(span is not None for span in seqs["cognitive_map_spans_prompt"]):
                batch["prompt_cognitive_map_token_spans"] = torch.tensor(
                    seqs["cognitive_map_spans_prompt"], dtype=torch.long
                )
        if visual_memory_inputs is not None:
            if (
                "pixel_values_videos" in visual_memory_inputs
                and visual_memory_inputs["pixel_values_videos"] is not None
            ):
                batch["visual_memory_pixel_values_videos"] = visual_memory_inputs["pixel_values_videos"]
            if "video_grid_thw" in visual_memory_inputs and visual_memory_inputs["video_grid_thw"] is not None:
                batch["visual_memory_video_grid_thw"] = visual_memory_inputs["video_grid_thw"]
                batch["visual_memory_sample_indices"] = torch.tensor(
                    visual_memory_sample_indices,
                    dtype=torch.long,
                )

        if goal_texts is not None:
            batch["goal_texts"] = goal_texts
        batch["instruction"] = texts
        if self._enable_summary:
            batch["cot_summary_contexts"] = [(f.get("cot_summary_context", "") or "") for f in features]

    def _process_vlm_inputs(
        self,
        batch: Dict[str, Any],
        texts: List[str],
        np_images: List,
        np_videos: List,
        goal_texts: List[str],
        features: List[Dict[str, Any]],
        np_video_seqs: List = None,
        per_sample_labels_override: List[bool] = None,
        fut_codes_per_sample: List = None,
        hist_codes_per_sample: List = None,
        sub_modes_per_sample: List[int] = None,
        np_current_view_images: List = None,
    ):
        """
        处理 VLM 输入：使用统一 PromptAdapter 构建 Prompt、Label 和媒体布局。
        新增：自动去除 Template 产生的末尾换行符。
        full_cot_hist_act: prepends hist token IDs and appends future code IDs to input_ids.
        """
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "right"

        pad_token_id = self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else 0
        im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")  # 获取 im_end ID
        has_ground_truth = self.include_goal_text_labels and goal_texts is not None
        # Per-sample label mask: context_mix decides whether each sample carries CoT labels.
        if per_sample_labels_override is not None:
            per_sample_labels = list(per_sample_labels_override)
        else:
            per_sample_labels = [has_ground_truth] * len(texts)
        any_has_labels = any(per_sample_labels)
        geometry_marker_ids = geometry_marker_token_ids(self.prompt_mod, self.processor.tokenizer)
        cognitive_map_marker_ids = cognitive_map_marker_token_ids(self.prompt_mod, self.processor.tokenizer)

        (
            text_prompts,
            text_fulls,
            batch_images,
            batch_video_seqs,
            batch_visual_memory_video_seqs,
            visual_memory_sample_indices,
        ) = self._build_prompt_texts(
            batch,
            texts,
            np_images,
            np_videos,
            np_video_seqs,
            np_current_view_images,
            goal_texts,
            features,
            hist_codes_per_sample,
            sub_modes_per_sample,
            per_sample_labels,
        )

        inputs_full, visual_memory_inputs, prompt_id_list, image_counts_per_sample = self._tokenize_prompts(
            text_prompts,
            text_fulls,
            batch_images,
            batch_video_seqs,
            batch_visual_memory_video_seqs,
            any_has_labels,
        )
        self._audit_long_samples(
            inputs_full=inputs_full,
            prompt_id_list=prompt_id_list,
            image_counts_per_sample=image_counts_per_sample,
            features=features,
            text_fulls=text_fulls,
            text_prompts=text_prompts,
        )

        seqs = self._build_token_sequences(
            inputs_full["input_ids"],
            prompt_id_list,
            per_sample_labels,
            any_has_labels,
            geometry_marker_ids,
            cognitive_map_marker_ids,
            hist_codes_per_sample,
            fut_codes_per_sample,
            im_end_id,
        )
        budget_record = self._audit_batch_memory_budget(
            seqs=seqs,
            inputs_full=inputs_full,
            visual_memory_inputs=visual_memory_inputs,
            image_counts_per_sample=image_counts_per_sample,
            visual_memory_sample_indices=visual_memory_sample_indices,
            features=features,
            text_fulls=text_fulls,
            text_prompts=text_prompts,
            context_sub_modes=sub_modes_per_sample,
        )

        self._assemble_vlm_batch(
            batch,
            seqs,
            inputs_full,
            visual_memory_inputs,
            geometry_marker_ids,
            cognitive_map_marker_ids,
            image_counts_per_sample,
            visual_memory_sample_indices,
            pad_token_id,
            goal_texts,
            texts,
            features,
        )
        if budget_record is not None:
            batch["batch_memory_budget_cost"] = torch.tensor(int(budget_record["cost"]), dtype=torch.long)
            batch["batch_memory_budget_max_cost"] = torch.tensor(
                int(budget_record["max_cost"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_input_tokens"] = torch.tensor(
                int(budget_record["max_input_tokens"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_max_padded_input_tokens"] = torch.tensor(
                int(budget_record["max_padded_input_tokens"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_original_batch_size"] = torch.tensor(
                int(budget_record["original_batch_size"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_effective_batch_size"] = torch.tensor(
                int(budget_record["batch_size"]),
                dtype=torch.long,
            )

    # ------------------------------------------------------------------
    # __call__ phases: per-sample tensor collation → goal text assembly →
    # context-mix sub-mode selection → dtype cast / shape assert →
    # understander frame prep → VLM input phase.
    # ------------------------------------------------------------------

    def _with_language_only_action_inputs(self, features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        missing = [
            index for index, feature in enumerate(features)
            if self._is_lm_only_feature(feature) and feature.get("action_input") is None
        ]
        if not missing:
            return features

        template = next(
            (
                feature["action_input"] for feature in features
                if feature.get("action_input") is not None and not self._is_lm_only_feature(feature)
            ),
            None,
        )
        if template is None:
            if self.vqa_action_input_shape is None:
                raise ValueError("A language-only batch requires the composed model's action input shape")
            state_dim, action_horizon, action_dim = self.vqa_action_input_shape
            placeholders = {
                "state": torch.zeros(1, 1, state_dim, dtype=torch.float32),
                "action": torch.zeros(1, action_horizon, action_dim, dtype=torch.float32),
                "action_mask": torch.zeros(1, action_horizon, action_dim, dtype=torch.float32),
                "embodiment_id": torch.zeros(1, dtype=torch.long),
            }
        else:
            fields = ("state", "action", "action_mask", "embodiment_id", "past_actions")
            placeholders = {key: torch.zeros_like(template[key]) for key in fields if template.get(key) is not None}
        result = list(features)
        for index in missing:
            result[index] = {**features[index], "action_input": placeholders}
        return result

    def _collate_sample_tensors(self, features: List[Dict[str, Any]]):
        """逐样本收集图像/状态/动作张量并拼成基础 batch（action-input 组装阶段）。"""
        batch_generator_images = []
        batch_understander_images = []
        batch_understander_current_view_images = []
        batch_state = []
        batch_generator_state = []
        batch_understander_state = []
        batch_action = []
        batch_action_mask = []
        batch_embodiment_id = []
        batch_discrete_action_target = []
        has_discrete_action_target = False
        batch_sample_meta = []

        for item in features:
            sample_meta = item.get("sample_meta") or item.get("_sample_meta") or {}
            if not isinstance(sample_meta, dict):
                sample_meta = {"source": str(sample_meta)}
            batch_sample_meta.append(dict(sample_meta))

            # Handle images
            # item['images'] shape: (1, T, C, H, W)
            generator_images = item.get("generator_images") if self.consume_generator_images else None
            if generator_images is not None:
                batch_generator_images.append(resize_video_tensor(generator_images, size=(224, 224)))
            understander_images = item["understander_images"]
            batch_understander_images.append(understander_images)
            current_view_images = item.get("understander_current_view_images")
            expected_current_views = len(self.current_view_names)
            if expected_current_views:
                current_view_images = self._coerce_current_view_images(
                    current_view_images,
                    fallback_understander_images=understander_images,
                    expected_views=expected_current_views,
                )
            batch_understander_current_view_images.append(current_view_images)

            # Handle action_input
            action_input = item["action_input"]
            batch_state.append(action_input["state"])
            batch_action.append(action_input["action"])
            batch_action_mask.append(action_input["action_mask"])
            batch_embodiment_id.append(action_input["embodiment_id"])
            discrete_action_target = action_input.get("discrete_action_target")
            if discrete_action_target is not None:
                has_discrete_action_target = True
            if discrete_action_target is None:
                discrete_action_target = torch.full((1,), -100, dtype=torch.long)
            batch_discrete_action_target.append(discrete_action_target.reshape(1).to(dtype=torch.long))

            world_state = item["world_state_m"]
            generator_state = world_state["generator_state"]
            understander_state = world_state["understander_state"]
            batch_generator_state.append(generator_state)
            batch_understander_state.append(understander_state)

        # Concatenate along batch dimension (dim 0)
        image_dtype = None if getattr(self, "_processing_device", None) is not None else self.target_dtype
        understander_images = cat_image_tensors(batch_understander_images, image_dtype)

        action_input = BatchFeature(
            {
                "state": torch.cat(batch_state, dim=0),
                "action": torch.cat(batch_action, dim=0),
                "action_mask": torch.cat(batch_action_mask, dim=0),
                "embodiment_id": torch.cat(batch_embodiment_id, dim=0),
            }
        )
        if getattr(self, "_navigation_normalization", None) is not None:
            for field in ("navigation_task", "normalization_task"):
                values = []
                for item in features:
                    ai = item["action_input"]
                    task = ai.get(field, [None])[0]
                    if task is None and bool(torch.any(ai["action_mask"] > 0)):
                        raise ValueError(f"Navigation action sample is missing {field}")
                    values.append(task)
                action_input[field] = values
        if has_discrete_action_target:
            action_input["discrete_action_target"] = torch.cat(batch_discrete_action_target, dim=0)

        # Collect past_actions if available (full_cot_hist_act mode — history action tokens)
        batch_past_actions = []
        for item in features:
            ai = item["action_input"]
            pa = ai.get("past_actions") if isinstance(ai, (dict, BatchFeature)) else getattr(ai, "past_actions", None)
            batch_past_actions.append(pa)
        if all(p is not None for p in batch_past_actions):
            action_input["past_actions"] = torch.cat(batch_past_actions, dim=0)  # [B, K, 4]
        batch_intervene_flags = []
        batch_dagger_loss_weights = []
        for item in features:
            ai = item["action_input"]
            get_ai = (
                ai.get
                if isinstance(ai, (dict, BatchFeature))
                else lambda key, default=None, _ai=ai: getattr(_ai, key, default)
            )
            batch_intervene_flags.append(get_ai("intervene_flags", None))
            batch_dagger_loss_weights.append(get_ai("dagger_loss_weights", None))
        if all(v is not None for v in batch_intervene_flags):
            action_input["intervene_flags"] = torch.cat(batch_intervene_flags, dim=0)
        if all(v is not None for v in batch_dagger_loss_weights):
            action_input["dagger_loss_weights"] = torch.cat(batch_dagger_loss_weights, dim=0)
        world_state_m = BatchFeature(
            {
                "generator_state": pad_and_stack_1d(batch_generator_state),
                "understander_state": pad_and_stack_1d(batch_understander_state),
            }
        )

        batch = {
            "understander_images": understander_images,
            "action_input": action_input,
            "world_state_m": world_state_m,
            "sample_meta": batch_sample_meta,
        }
        if len(batch_generator_images) == len(features):
            batch["generator_images"] = cat_image_tensors(batch_generator_images, image_dtype)
        if all(v is not None for v in batch_understander_current_view_images):
            batch["understander_current_view_images"] = cat_image_tensors(
                batch_understander_current_view_images,
                image_dtype,
            )
        # Run 27 P1: collect per-frame ego-motion pose deltas + frame gaps when
        # PrepareEnactiveTransform attached them. Both arrive as [1, N, *] tensors
        # per sample (batch dim already added in PrepareEnactiveTransform.apply).
        batch_pose_delta = [f.get("visual_memory_pose_delta") for f in features]
        if all(p is not None for p in batch_pose_delta):
            batch["visual_memory_pose_delta"] = torch.cat(batch_pose_delta, dim=0)
        batch_frame_gaps = [f.get("visual_memory_frame_gaps") for f in features]
        if all(g is not None for g in batch_frame_gaps):
            batch["visual_memory_frame_gaps"] = torch.cat(batch_frame_gaps, dim=0)
        for key in (
            "visual_memory_pixel_values_videos",
            "visual_memory_video_grid_thw",
            "visual_memory_view_indices",
        ):
            values = [feature.get(key) for feature in features]
            if any(value is not None for value in values):
                if not all(value is not None for value in values):
                    raise ValueError(f"Mixed visual-memory contracts in one batch: {key}")
                batch[key] = torch.cat(values, dim=0)
        if self.enable_geometry_memory:
            batch["geometry_memory_pixel_values"] = understander_images
            if "visual_memory_pose_delta" in batch:
                batch["geometry_memory_pose_delta"] = batch["visual_memory_pose_delta"]
            if "visual_memory_frame_gaps" in batch:
                batch["geometry_memory_frame_gaps"] = batch["visual_memory_frame_gaps"]

        if not self.action_targets_enabled:
            batch["action_input"]["action_mask"].zero_()

        return batch, batch_understander_current_view_images

    def _build_goal_texts(self, features: List[Dict[str, Any]], batch: Dict[str, Any]):
        """Prepare per-sample assistant supervision text.

        VLA samples use ``understander_goal`` + prompt ``format_point``.
        LM-only VQA samples directly provide ``assistant_response`` /
        ``vqa_answer``.  The returned label mask prevents mixed batches from
        appending an empty assistant answer for samples without supervision.
        """
        if self.language_target == "high_policy_text":
            cots = [self._training_target(feature, "high_policy_text") for feature in features]
            cot_summaries = [self._training_target(feature, "high_policy_summary") for feature in features]
        else:
            cots = [self._feature_text(self._feature_value(feature, "cot")) for feature in features]
            cot_summaries = [self._feature_text(self._feature_value(feature, "cot_summary")) for feature in features]
        css = list(cot_summaries)

        raw_goals = [self._feature_value(feature, "understander_goal") for feature in features]
        has_any_goal = any(goal is not None for goal in raw_goals)
        understander_goals_tensor = None
        if has_any_goal:
            goal_tensors = []
            for goal in raw_goals:
                if goal is None:
                    goal_tensors.append(torch.zeros(4, dtype=torch.float32))
                else:
                    goal_tensors.append(torch.as_tensor(goal, dtype=torch.float32).view(-1))
            max_goal_dim = max(int(t.numel()) for t in goal_tensors)
            padded_goals = []
            for tensor in goal_tensors:
                if tensor.numel() < max_goal_dim:
                    tensor = torch.nn.functional.pad(tensor, (0, max_goal_dim - tensor.numel()))
                padded_goals.append(tensor)
            understander_goals_tensor = torch.stack(padded_goals)
            batch["understander_goal"] = understander_goals_tensor

        goal_texts = None
        label_mask = None
        if self.include_goal_text_labels:
            built_texts = []
            label_mask = []
            for idx, feature in enumerate(features):
                if self.language_target == "high_policy_text":
                    target_text = self._training_target(feature, "high_policy_text")
                    built_texts.append(target_text)
                    label_mask.append(bool(target_text))
                    continue
                direct_text = self._assistant_text_from_feature(feature)
                if direct_text:
                    built_texts.append(direct_text)
                    label_mask.append(True)
                    continue

                if cots[idx] and self._format_cot_label is not None:
                    cot_label = self._feature_text(self._format_cot_label(cots[idx]))
                    built_texts.append(f"{cot_label}\n" if cot_label else "")
                    label_mask.append(bool(cot_label))
                    continue

                if (
                    understander_goals_tensor is not None
                    and raw_goals[idx] is not None
                    and self.format_point is not None
                ):
                    kw = {"cot": cots[idx], "include_answer": False}
                    if self._fp_has_cot_summary:
                        kw["cot_summary"] = cot_summaries[idx] or ""
                    built_texts.append(self.format_point(understander_goals_tensor[idx], **kw))
                    label_mask.append(True)
                    continue

                built_texts.append("")
                label_mask.append(False)
            if any(label_mask):
                goal_texts = built_texts

        return goal_texts, cots, cot_summaries, css, label_mask

    def _select_context_mix_modes(
        self,
        features: List[Dict[str, Any]],
        batch: Dict[str, Any],
        cots,
        cot_summaries,
        goal_texts,
        css,
        lm_label_mask=None,
    ):
        """Select a context mode independently for each sample.

        The ``*_gen`` modes reuse their base mode's prompt and labels. Their only
        semantic difference is a higher per-sample generator visibility threshold.
        """
        fut_codes_per_sample = None
        hist_codes_per_sample = None
        dct_per_sample_labels = None
        sub_modes_per_sample = None
        if not self._apply_context_mix:
            return fut_codes_per_sample, hist_codes_per_sample, dct_per_sample_labels, sub_modes_per_sample

        action_input = batch["action_input"]
        B_size = len(features)
        fut_codes_per_sample = []
        dct_per_sample_labels = []
        context_has_cot_per_sample = []
        context_has_summary_per_sample = []
        context_has_future_tokens_per_sample = []
        context_future_token_count_per_sample = []
        gen_block_threshold_per_sample = []
        raw_actions = action_input["action"]  # [B, T, D], float (already normalized)

        # Quantize past_actions (hist) using action tokenizer
        past_actions_batch = action_input.get("past_actions")  # [B, K, 4] raw
        if past_actions_batch is not None and self._action_tokenizer is not None:
            hist_codes_per_sample = []
            for i in range(B_size):
                if self._is_lm_only_feature(features[i]):
                    hist_codes_per_sample.append(None)
                    continue
                tasks = action_input.get("normalization_task")
                hist_norm = self._normalize_past_actions(past_actions_batch[i], tasks[i] if tasks else None)
                codes = self._action_tokenizer.encode_hist(hist_norm)
                hist_codes_per_sample.append(codes)

        sub_modes_per_sample = []
        context_sub_modes_override = self._context_sub_modes_override
        if context_sub_modes_override is not None and len(context_sub_modes_override) != B_size:
            raise RuntimeError(
                f"context sub-mode override length mismatch: expected={B_size} got={len(context_sub_modes_override)}"
            )
        for i in range(B_size):
            if self._is_lm_only_feature(features[i]):
                if context_sub_modes_override is not None and context_sub_modes_override[i] is not None:
                    raise RuntimeError("LM-only context sub-mode override must be None")
                sub_modes_per_sample.append(None)
                dct_per_sample_labels.append(
                    bool(lm_label_mask[i]) if lm_label_mask is not None and i < len(lm_label_mask) else bool(goal_texts)
                )
                fut_codes_per_sample.append(None)
                context_has_cot_per_sample.append(False)
                context_has_summary_per_sample.append(False)
                context_has_future_tokens_per_sample.append(False)
                context_future_token_count_per_sample.append(0)
                gen_block_threshold_per_sample.append(1)
                action_input["action_mask"][i] = 0
                continue

            # Check if this sample actually has CoT annotation
            has_cot = cots is not None and i < len(cots) and cots[i] is not None and str(cots[i]).strip() != ""
            if context_sub_modes_override is not None:
                sub_mode = context_sub_modes_override[i]
                if sub_mode not in CONTEXT_SAMPLE_MODES.values():
                    raise RuntimeError(f"invalid context sub-mode override at index {i}: {sub_mode!r}")
            else:
                cumprobs = self._context_mix_cumprobs if has_cot else self._noncot_context_mix_cumprobs
                if len(cumprobs) == 1:
                    # A deterministic mode has no stochastic target to stabilize
                    # and remains usable by diagnostics that omit sample metadata.
                    mode_name = cumprobs[0][1]
                else:
                    rng_key = require_training_rng_key(batch["sample_meta"][i])
                    context_draw = training_rng_uniform(rng_key, domain="context")
                    mode_name = self._sample_from_cumprobs(cumprobs, value=context_draw)
                sub_mode = CONTEXT_SAMPLE_MODES[mode_name]
            mode_spec = get_context_mode_spec(sub_mode)
            sub_modes_per_sample.append(sub_mode)
            # CoT-bearing modes use the full assistant label. Other modes keep
            # only an optional summary label.
            _has_summary_i = (
                self._format_summary_only is not None
                and cot_summaries is not None
                and i < len(cot_summaries)
                and cot_summaries[i]
                and str(cot_summaries[i]).strip() != ""
            )
            has_cot_label = mode_spec.has_cot_label
            has_lm_label = has_cot_label or _has_summary_i
            dct_per_sample_labels.append(has_lm_label)
            future_token_count = 0
            if mode_spec.has_future_tokens:
                if self._action_tokenizer is None:
                    raise RuntimeError(
                        f"context_mix mode {CONTEXT_MODE_NAMES[mode_spec.sub_mode]!r} "
                        "requires an action tokenizer. Call set_action_tokenizer() before training."
                    )
                codes = self._action_tokenizer.encode_future(raw_actions[i].float())
                fut_codes_per_sample.append(codes)
                future_token_count = len(codes) if codes is not None else 0
            else:
                fut_codes_per_sample.append(None)
            context_has_cot_per_sample.append(bool(has_cot))
            context_has_summary_per_sample.append(bool(_has_summary_i))
            context_has_future_tokens_per_sample.append(future_token_count > 0)
            context_future_token_count_per_sample.append(int(future_token_count))
            gen_block_threshold_per_sample.append(mode_spec.gen_block_threshold)

        # Modes without CoT replace full format_point output with summary-only text.
        if self._format_summary_only is not None and goal_texts is not None:
            for i, sm in enumerate(sub_modes_per_sample):
                if sm is None:
                    continue
                if not get_context_mode_spec(sm).has_cot_label and i < len(goal_texts):
                    cs = css[i] if i < len(css) else ""
                    summary_only = self._format_summary_only(cs or "")
                    goal_texts[i] = summary_only  # empty string if no summary

        # Preserve the base mode's action-loss behavior for *_gen variants.
        for i, sm in enumerate(sub_modes_per_sample):
            if sm is None:
                continue
            if not get_context_mode_spec(sm).action_loss_enabled:
                action_input["action_mask"][i] = 0

        batch["context_sub_mode"] = torch.tensor(
            [-1 if sm is None else int(sm) for sm in sub_modes_per_sample],
            dtype=torch.long,
        )
        batch["context_has_cot"] = torch.tensor(context_has_cot_per_sample, dtype=torch.bool)
        batch["context_has_summary"] = torch.tensor(context_has_summary_per_sample, dtype=torch.bool)
        batch["context_has_future_tokens"] = torch.tensor(context_has_future_tokens_per_sample, dtype=torch.bool)
        batch["context_future_token_count"] = torch.tensor(context_future_token_count_per_sample, dtype=torch.long)
        batch["context_lm_label_enabled"] = torch.tensor(dct_per_sample_labels, dtype=torch.bool)
        batch["gen_block_threshold"] = torch.tensor(gen_block_threshold_per_sample, dtype=torch.long)

        return fut_codes_per_sample, hist_codes_per_sample, dct_per_sample_labels, sub_modes_per_sample

    def _assert_batch_shapes(self, batch: Dict[str, Any]) -> None:
        """shape assert（仅当外部把 model 挂到 collator 上时生效）。"""
        model = getattr(self, "model", None)
        if model is not None:
            obs = batch.get("observation", None)
            if obs is not None and hasattr(obs, "vision_tokens"):
                vt = obs.vision_tokens
                assert vt.shape[-1] == model.kv_dim or vt.shape[-1] == model.query_dim, (
                    "Shape mismatch in vision_tokens"
                )
            cond = batch.get("condition", None)
            if cond is not None and hasattr(cond, "nav_embeddings"):
                nt = cond.nav_embeddings
                assert nt.shape[-1] == model.kv_dim or nt.shape[-1] == model.query_dim, (
                    "Shape mismatch in nav_embeddings"
                )

    def _prepare_understander_frames(self, batch: Dict[str, Any], batch_understander_current_view_images: List):
        """把 understander 图像张量转换为 processor 需要的 numpy/uint8 帧（图像/视频准备阶段）。"""
        return prepare_understander_frames(
            batch,
            batch_understander_current_view_images,
            current_view_names=self.current_view_names,
        )

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        if any(feature.get("visual_memory_states") is not None for feature in features):
            raise ValueError("Historical proprioception inputs are no longer supported")
        if self.defer_to_model_device and getattr(self, "_processing_device", None) is None:
            return defer_collation(features, collator_key=self._deferred_collator_key)
        if self._long_sample_drop_in_progress or self._batch_memory_budget_drop_in_progress:
            return self._collate_impl(features)
        try:
            return self._collate_impl(features)
        except _LongSampleDrop as exc:
            kept_features = [features[idx] for idx in exc.keep_indices]
            self._long_sample_drop_in_progress = True
            try:
                batch = self._collate_impl(kept_features)
            finally:
                self._long_sample_drop_in_progress = False
            batch["long_sample_dropped_indices"] = torch.tensor(exc.bad_indices, dtype=torch.long)
            batch["long_sample_original_batch_size"] = torch.tensor(len(features), dtype=torch.long)
            return batch
        except _BatchMemoryBudgetDrop as exc:
            kept_features = [features[idx] for idx in exc.keep_indices]
            self._batch_memory_budget_drop_in_progress = True
            if exc.context_sub_modes is None:
                self._context_sub_modes_override = None
            else:
                if len(exc.context_sub_modes) != len(features):
                    raise RuntimeError(
                        "batch memory budget context mode record length mismatch: "
                        f"expected={len(features)} got={len(exc.context_sub_modes)}"
                    )
                self._context_sub_modes_override = [exc.context_sub_modes[idx] for idx in exc.keep_indices]
            try:
                batch = self._collate_impl(kept_features)
            finally:
                self._batch_memory_budget_drop_in_progress = False
                self._context_sub_modes_override = None
            batch["batch_memory_budget_dropped_indices"] = torch.tensor(exc.bad_indices, dtype=torch.long)
            batch["batch_memory_budget_original_batch_size"] = torch.tensor(len(features), dtype=torch.long)
            batch["batch_memory_budget_original_cost"] = torch.tensor(int(exc.record["cost"]), dtype=torch.long)
            batch["batch_memory_budget_max_cost"] = torch.tensor(int(exc.record["max_cost"]), dtype=torch.long)
            batch["batch_memory_budget_original_input_tokens"] = torch.tensor(
                int(exc.record["max_input_tokens"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_max_padded_input_tokens"] = torch.tensor(
                int(exc.record["max_padded_input_tokens"]),
                dtype=torch.long,
            )
            batch["batch_memory_budget_effective_batch_size"] = torch.tensor(len(kept_features), dtype=torch.long)
            dropped_records = [
                exc.record.get("samples", [])[idx]
                for idx in exc.bad_indices
                if idx < len(exc.record.get("samples", []))
            ]
            batch["batch_memory_budget_dropped_action_samples"] = torch.tensor(
                sum(bool(record.get("has_action_supervision")) for record in dropped_records),
                dtype=torch.long,
            )
            batch["batch_memory_budget_dropped_lm_only_samples"] = torch.tensor(
                sum(bool(record.get("is_vqa_or_lm_only")) for record in dropped_records),
                dtype=torch.long,
            )
            return batch

    def for_worker(self):
        """Keep processor/modules and model adapters out of spawned workers."""
        return DeferredWorkerCollator(self._deferred_collator_key) if self.defer_to_model_device else self

    def prepare_on_device(self, features: List[Dict[str, Any]], *, device: torch.device) -> Dict[str, Any]:
        """Run image preparation on the model rank, never a DataLoader worker."""
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("Device image preprocessing must run on the model rank, not a DataLoader worker")
        previous = self._processing_device
        self._processing_device = torch.device(device)
        try:
            return self(features)
        finally:
            self._processing_device = previous

    def _collate_impl(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        image_device = self._processing_device or torch.device("cpu")
        features = [materialize_decoded_images(feature, device=image_device) for feature in features]
        if self.training_feature_adapter is not None:
            prepare = getattr(self.training_feature_adapter, "prepare_on_device", None)
            if self._processing_device is not None and callable(prepare):
                features = [prepare(feature, device=self._processing_device) for feature in features]
            elif self._processing_device is not None and self._processing_device.type != "cpu":
                raise ValueError("Training feature adapter must support prepare_on_device for GPU preprocessing")
            else:
                features = [self.training_feature_adapter(feature) for feature in features]
        if self._processing_device is not None:
            # Transfer image carriers before any collator resize or conversion.
            # Physical adapters own their nested camera layout separately.
            features = [
                {
                    **feature,
                    **{
                        key: value.to(device=self._processing_device, non_blocking=True)
                        for key in ("understander_images", "generator_images", "understander_current_view_images")
                        if isinstance(value := feature.get(key), torch.Tensor)
                    },
                }
                for feature in features
            ]
        features = self._with_language_only_action_inputs(features)
        if self._should_common_model_ready_collate(features):
            return self._collate_common_model_ready_features(features)
        if self._should_collate_model_ready(features):
            return self._collate_model_ready_features(features)

        # 1. 提取文本指令 (仅包含 "Your task is ...")
        texts = self._extract_text_instructions(features)

        # 2. 调用原始 Collator 处理基础数据
        batch, batch_understander_current_view_images = self._collate_sample_tensors(features)

        # 提取 understander goal 并准备 Ground Truth 文本
        goal_texts, cots, cot_summaries, css, lm_label_mask = self._build_goal_texts(features, batch)

        # full_cot_hist_act: per-sample sub-mode selection（无 context_mix 时全部为 None）
        (
            fut_codes_per_sample,
            hist_codes_per_sample,
            dct_per_sample_labels,
            sub_modes_per_sample,
        ) = self._select_context_mix_modes(
            features,
            batch,
            cots,
            cot_summaries,
            goal_texts,
            css,
            lm_label_mask=lm_label_mask,
        )

        # 2.1 转换数据类型
        batch = self._cast_batch_to_dtype(batch)

        # 2.2 shape assert
        self._assert_batch_shapes(batch)

        # 3. 处理 understander (VLM) 的输入
        if self.processor:
            (
                understander_np_images,
                understander_np_videos,
                understander_np_video_seqs,
                understander_np_current_view_images,
            ) = self._prepare_understander_frames(batch, batch_understander_current_view_images)

            per_sample_labels = dct_per_sample_labels
            if per_sample_labels is None and lm_label_mask is not None:
                per_sample_labels = lm_label_mask

            self._process_vlm_inputs(
                batch,
                texts,
                understander_np_images,
                understander_np_videos,
                goal_texts,
                features,
                np_video_seqs=understander_np_video_seqs,
                per_sample_labels_override=per_sample_labels,
                fut_codes_per_sample=fut_codes_per_sample,
                hist_codes_per_sample=hist_codes_per_sample,
                sub_modes_per_sample=sub_modes_per_sample,
                np_current_view_images=understander_np_current_view_images,
            )

        return self._adapt_training_batch(batch)
