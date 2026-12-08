"""RLinf policy adapter for Enactive action models."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from enactive.core.common.image_processing import (
    call_processor_on_device,
    image_to_chw_uint8,
    resize_uint8_image,
    to_image_tensor,
)
from enactive.core.common.spatial_sampling import history_max_transitions, resolve_sampling_rule
import torch
from torch import nn
from transformers import AutoProcessor, BatchFeature

from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds
from enactive.core.common.rank_logging import rank0_print
from enactive.runtime.inference.navigation.action_history_tokens import (
    canonicalize_hist_actions_like_training,
    interpolate_hist_actions_like_training,
)
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_canonical_history_target_path_length_m,
    resolve_canonical_sampling_rule,
    resolve_hist_key_action_horizon,
    resolve_hist_token_horizon,
    resolve_understander_image_size_from_checkpoint,
    resolve_understander_sampling_config,
)
from enactive.core.checkpoint.loading import find_action_tokenizer_config
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    resolve_visual_history_num_frames,
    validate_visual_history_views,
)
from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.modeling.models.common.registry import (
    infer_model_type_from_path,
    load_enactive_model,
)
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module
from enactive.training.rl.config import resolve_rl_visual_memory
from enactive.training.rl.policy_inputs import prepare_policy_action_tokenizer
from enactive.training.rl.rollout_base import build_action_rollout_adapter

_FLATTENED_MEDIA_KEYS = {
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "visual_memory_pixel_values_videos",
    "visual_memory_video_grid_thw",
}


class RolloutProcessor:
    """Build replayable policy inputs from RLinf environment observations."""

    def __init__(
        self,
        *,
        model: nn.Module,
        processor: Any,
        prompt_path: str,
        normalizer: Any,
        encoder_seq_length: int,
        embodiment_id: int,
        trajectory_representation: str,
        prompt_module: Any | None = None,
        history_buffer_len: int = 8,
        history_action_key_horizon: int = 8,
        history_token_horizon: int = 16,
        canonical_history_target_path_length_m: float | None = None,
        canonical_sampling_rule: dict | None = None,
        visual_memory_config: dict[str, Any] | None = None,
        visual_memory_history_diagnostics: dict[str, Any] | None = None,
        understander_image_height: int | None = None,
        understander_image_width: int | None = None,
        disable_past_actions: bool = False,
        log_processor_lengths: bool = False,
        processor_length_log_dir: str = "",
    ) -> None:
        self.model = model
        self.processor = processor
        self.prompt_module = prompt_module if prompt_module is not None else load_prompt_module(prompt_path)
        self.prompt_adapter = load_prompt_adapter(prompt_path)
        self.visual_memory_config = normalize_visual_memory_config(
            visual_memory_config
            if visual_memory_config is not None
            else getattr(getattr(self.model, "config", None), "visual_memory", None)
        )
        self.visual_memory_history_diagnostics = dict(visual_memory_history_diagnostics or {})
        self.max_history_frames = resolve_visual_history_num_frames(
            self.visual_memory_config,
        )
        validate_visual_history_views(
            self.visual_memory_config,
            current_views=("front",),
            history_views=("front",),
        )
        from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes

        visual_modes = resolve_visual_memory_modes(
            getattr(self.model, "config", None),
            num_understander_frames=self.max_history_frames,
        )
        self.prompt_adapter.validate_collator_options(
            include_goal_text_labels=False,
            enable_prompt_only_branch_training=False,
            context_mix=False,
            enable_summary=False,
            enable_geometry_memory=visual_modes.geometry_memory_enabled,
            enable_cognitive_map=visual_modes.cognitive_map_enabled,
        )
        self.history_buffer_len = max(1, int(history_buffer_len))
        self.history_action_key_horizon = max(1, int(history_action_key_horizon))
        self.history_token_horizon = max(1, int(history_token_horizon))
        self.canonical_history_target_path_length_m = (
            None if canonical_history_target_path_length_m is None else float(canonical_history_target_path_length_m)
        )
        self.canonical_sampling_rule = (
            resolve_sampling_rule(canonical_sampling_rule)
            if canonical_history_target_path_length_m is not None
            else None
        )
        self.history_sampling = resolve_understander_sampling_config(
            visual_memory_config=self.visual_memory_config,
        )
        self.understander_image_height = int(understander_image_height or 0)
        self.understander_image_width = int(understander_image_width or 0)
        self.use_history_action_tokens = self.prompt_adapter.uses_action_tokenizer and not bool(disable_past_actions)
        self.encoder_seq_length = int(encoder_seq_length)
        if self.encoder_seq_length < 1:
            raise ValueError("encoder_seq_length must be positive")
        tokenizer = getattr(self.processor, "tokenizer", None)
        self.pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        self.embodiment_id = int(embodiment_id)
        self.trajectory_representation = str(trajectory_representation).lower()
        if self.trajectory_representation not in {"step_delta", "chunk_anchor"}:
            raise ValueError("trajectory_representation must be step_delta or chunk_anchor")
        self.normalizer = normalizer
        self._histories: dict[str, HistoryBuffer] = {}
        self._length_logger = (
            _ProcessorLengthLogger(
                log_dir=processor_length_log_dir,
                encoder_seq_length=self.encoder_seq_length,
            )
            if log_processor_lengths
            else None
        )

    def prepare(self, env_obs: dict[str, Any]) -> tuple[dict[str, torch.Tensor], BatchFeature]:
        from enactive.core.prompt.markers import cognitive_map_token_spans_from_inputs
        from enactive.core.prompt.markers import geometry_token_spans_from_inputs
        from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes

        images = env_obs["main_images"]
        image_device = next(self.model.parameters()).device
        states = env_obs["states"]
        descriptions = list(env_obs["task_descriptions"])
        assignment_ids = [str(value) for value in env_obs.get("assignment_ids", range(len(descriptions)))]
        if len(descriptions) != len(assignment_ids):
            raise ValueError("task_descriptions and assignment_ids must align")
        _prune_assignment_histories(self._histories, assignment_ids)

        state = torch.zeros((len(descriptions), 1, 64), dtype=torch.float32)
        state[..., :4] = torch.as_tensor(states, dtype=torch.float32).reshape(len(descriptions), 1, -1)[..., :4]
        action_input = self.normalizer.normalize_action_input(
            BatchFeature(
                {
                    "state": state,
                    "embodiment_id": torch.full((len(descriptions),), self.embodiment_id, dtype=torch.long),
                }
            )
        )

        samples = []
        for index, assignment_id in enumerate(assignment_ids):
            frame = _decoded_history_image(images[index], device=image_device)
            state = _state_xyzyaw_numpy(states[index])
            history = self._histories.setdefault(assignment_id, self._new_history_buffer())
            history.understander_sampling = dict(self.history_sampling)
            history.update(frame, state, instruction=descriptions[index])
            frames = self._history_frames(history, fallback=frame)
            modes = resolve_visual_memory_modes(
                getattr(self.model, "config", None),
                num_understander_frames=len(frames),
            )

            def _build_default_sample(
                _index=index,
                _frames=frames,
                _modes=modes,
            ):
                rendered = self.prompt_adapter.render_sample(
                    processor=self.processor,
                    instruction=descriptions[_index],
                    frames=_frames,
                    use_video_mode=_modes.use_video_mode,
                    current_image_only=(_modes.use_video_vit_memory or _modes.geometry_current_image_only),
                    geometry_tokens_enabled=_modes.geometry_memory_enabled,
                    cognitive_map_tokens_enabled=_modes.cognitive_map_enabled,
                    inference=True,
                )
                model_inputs = call_processor_on_device(
                    self.processor,
                    device=image_device,
                    text=[rendered.prompt_text],
                    images=[rendered.images] if rendered.images else None,
                    videos=rendered.videos if rendered.videos else None,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                    add_special_tokens=self.prompt_adapter.processor_add_special_tokens,
                )
                memory_inputs = {}
                if _modes.use_video_vit_memory:
                    memory_inputs = call_processor_on_device(
                        self.processor,
                        device=image_device,
                        text=[""],
                        videos=[_frames],
                        return_tensors="pt",
                        padding=True,
                    )
                return (
                    None,
                    dict(model_inputs),
                    dict(memory_inputs),
                    _modes,
                    descriptions[_index],
                )

            _, sample, memory, modes, _ = self.prompt_adapter.build_single_inference_inputs(
                default_builder=_build_default_sample,
                processor=self.processor,
                instructions=[descriptions[index]],
                batch_images=[frames],
                states=[action_input["state"][index, -1]],
                device=image_device,
                visual_modes=modes,
            )
            sample = dict(sample)
            if self._length_logger is not None:
                self._length_logger.add(
                    int(sample["input_ids"].shape[1]),
                    assignment_id=assignment_id,
                )
            for key in ("pixel_values_videos", "video_grid_thw"):
                if key in memory:
                    sample[f"visual_memory_{key}"] = memory[key]
            if modes.geometry_memory_enabled:
                sample["geometry_memory_pixel_values"] = torch.stack(frames, dim=0)
            pose_delta, frame_gaps = self._history_motion_tensors(history)
            if pose_delta is not None:
                sample["visual_memory_pose_delta"] = pose_delta
                if modes.geometry_memory_enabled:
                    sample["geometry_memory_pose_delta"] = pose_delta
            if frame_gaps is not None:
                sample["visual_memory_frame_gaps"] = frame_gaps
                if modes.geometry_memory_enabled:
                    sample["geometry_memory_frame_gaps"] = frame_gaps
            if self.use_history_action_tokens:
                sample["past_actions"] = self._history_action_tokens(history)
            samples.append(sample)

        if self._length_logger is not None:
            self._length_logger.flush_batch()

        packed_inputs = _pack_processor_samples(
            samples,
            input_max_length=self.encoder_seq_length,
            pad_token_id=self.pad_token_id,
        )
        final_modes = resolve_visual_memory_modes(
            getattr(self.model, "config", None),
            num_understander_frames=self.max_history_frames,
        )
        if final_modes.geometry_memory_enabled:
            geometry_spans = geometry_token_spans_from_inputs(
                self.prompt_module,
                self.processor.tokenizer,
                packed_inputs["input_ids"],
                context="rl",
            )
            if geometry_spans is not None:
                packed_inputs["geometry_token_spans"] = geometry_spans
                packed_inputs["prompt_geometry_token_spans"] = geometry_spans.clone()
        if final_modes.cognitive_map_enabled:
            cognitive_map_spans = cognitive_map_token_spans_from_inputs(
                self.prompt_module,
                self.processor.tokenizer,
                packed_inputs["input_ids"],
                context="rl",
            )
            if cognitive_map_spans is not None:
                packed_inputs["cognitive_map_token_spans"] = cognitive_map_spans
                packed_inputs["prompt_cognitive_map_token_spans"] = cognitive_map_spans.clone()
        return packed_inputs, action_input

    def _new_history_buffer(self) -> HistoryBuffer:
        return HistoryBuffer(
            max_len=self.history_buffer_len,
            understander_memory_size=self.max_history_frames,
            action_max_len=self.history_action_key_horizon,
            understander_sampling=dict(self.history_sampling),
        )

    def _history_frames(self, history: HistoryBuffer, *, fallback: np.ndarray) -> list[torch.Tensor]:
        device = next(self.model.parameters()).device
        frames_np = list(history.get_understander_input() or [])
        if not frames_np:
            frames_np = [fallback]
        frames: list[torch.Tensor] = []
        for frame_np in frames_np:
            frame = to_image_tensor(frame_np, device=device)
            if self.understander_image_height > 0 and self.understander_image_width > 0:
                frame = resize_uint8_image(
                    frame,
                    (self.understander_image_height, self.understander_image_width),
                    interpolation="bilinear",
                )
            frames.append(frame)
        return frames

    def _history_motion_tensors(
        self,
        history: HistoryBuffer,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        pose_delta = history.get_understander_pose_deltas()
        frame_gaps = history.get_understander_frame_gaps()
        pose_tensor = None
        gaps_tensor = None
        if pose_delta is not None and np.asarray(pose_delta).size > 0:
            pose_tensor = torch.from_numpy(np.asarray(pose_delta, dtype=np.float32))
        if frame_gaps is not None and np.asarray(frame_gaps).size > 0:
            gaps_tensor = torch.from_numpy(np.asarray(frame_gaps, dtype=np.int64))
        return pose_tensor, gaps_tensor

    def _history_action_tokens(self, history: HistoryBuffer) -> torch.Tensor:
        if self.canonical_history_target_path_length_m is not None:
            raw_actions = history.get_past_actions_for_distance_np(
                self.canonical_history_target_path_length_m,
                max_actions=history_max_transitions(self.canonical_sampling_rule),
            )
            return canonicalize_hist_actions_like_training(
                torch.from_numpy(raw_actions).to(dtype=torch.float32),
                target_horizon=self.history_token_horizon,
                target_path_length_m=self.canonical_history_target_path_length_m,
                sampling_rule=self.canonical_sampling_rule,
            )
        raw_actions = history.get_past_actions_np(k=self.history_action_key_horizon)
        return interpolate_hist_actions_like_training(
            torch.from_numpy(raw_actions).to(dtype=torch.float32),
            target_horizon=self.history_token_horizon,
        )

    def denormalize_actions(
        self,
        normalized_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Return the physical continuous chunk sent to UE."""
        return self.normalizer.denormalize_action_pred(normalized_actions.detach().cpu().float())


class PolicyModelWrapper(nn.Module, BasePolicy):
    """Expose an action model through RLinf's embodied policy contract."""

    def __init__(
        self,
        *,
        model: nn.Module,
        rollout_processor: RolloutProcessor,
        num_inference_steps: int,
        num_action_chunks: int,
        valid_action_dim: int = 4,
        action_rollout_adapter: str = "flow_matching",
        noise_method: str = "flow_sde",
        noise_level: float = 0.5,
        noise_anneal: bool = False,
        noise_params: list[float] | None = None,
        noise_std_range: list[float] | None = None,
        joint_logprob: bool = True,
        trainable_scope: str = "expert",
        add_value_head: bool = False,
        value_type: str = "action_level",
        value_after_vlm: bool = False,
        value_pooling: str | None = None,
        value_head_hidden_sizes: list[int] | tuple[int, ...] = (512, 256, 128),
        value_head_activation: str = "relu",
        value_head_bias_last: bool = True,
        detach_critic_input: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        # This attribute name is part of the persisted RL state-dict ABI.
        self.policy_model = model
        self.rollout_processor = rollout_processor
        self.metadata = {
            "visual_memory": rollout_processor.visual_memory_config,
            "visual_memory_history_resolution": rollout_processor.visual_memory_history_diagnostics,
        }
        self.num_inference_steps = int(num_inference_steps)
        self.num_action_chunks = int(num_action_chunks)
        rollout_config = {
            "noise_method": noise_method,
            "noise_level": noise_level,
            "noise_anneal": noise_anneal,
            "noise_params": list(noise_params or [0.7, 0.3, 400]),
            "noise_std_range": list(noise_std_range or [0.08, 0.16]),
        }
        self.action_rollout = build_action_rollout_adapter(
            action_rollout_adapter,
            model=self.policy_model,
            config=rollout_config,
        )
        self.flow_action_dim = int(self.action_rollout.action_dim)
        self.valid_action_dim = int(valid_action_dim)
        if not 0 < self.valid_action_dim <= self.flow_action_dim:
            raise ValueError("valid_action_dim must be positive and fit the loaded flow model action width")
        if self.num_action_chunks != self.action_rollout.action_horizon:
            raise ValueError("num_action_chunks must match the loaded flow model action horizon")
        action_dtype = next(self.policy_model.generator.parameters()).dtype
        self.noise_method = str(noise_method).lower()
        self.joint_logprob = bool(joint_logprob)
        self.add_value_head = bool(add_value_head)
        self.value_type = str(value_type).lower()
        if self.value_type not in {"action_level", "chunk_level"}:
            raise ValueError("value_type must be action_level or chunk_level")
        self.value_after_vlm = bool(value_after_vlm)
        default_pooling = "masked_mean" if self.value_after_vlm else "mean"
        self.value_pooling = str(value_pooling or default_pooling).lower()
        if self.value_pooling not in {"mean", "masked_mean", "first_token", "last_token"}:
            raise ValueError("value_pooling must be mean, masked_mean, first_token, or last_token")
        if not self.value_after_vlm and self.value_pooling == "masked_mean":
            raise ValueError("value_pooling=masked_mean requires value_after_vlm=True")
        self.detach_critic_input = bool(detach_critic_input)
        if self.add_value_head:
            value_input_dim = _resolve_value_input_dim(
                self.policy_model,
                value_after_vlm=self.value_after_vlm,
            )
            self.value_head = ValueHead(
                input_dim=value_input_dim,
                hidden_sizes=tuple(int(value) for value in value_head_hidden_sizes),
                output_dim=1,
                activation=str(value_head_activation),
                bias_last=bool(value_head_bias_last),
            ).to(dtype=action_dtype)
        scope = str(trainable_scope).lower()
        if scope not in {"expert", "all"}:
            raise ValueError("trainable_scope must be expert or all")
        self.trainable_scope = scope
        if scope == "expert":
            for parameter in self.policy_model.parameters():
                parameter.requires_grad_(False)
            for parameter in self.policy_model.generator.parameters():
                parameter.requires_grad_(True)
        self._log_trainable_summary()

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT or str(forward_type) == "default":
            return self.default_forward(**kwargs)
        raise NotImplementedError(f"unsupported forward_type: {forward_type}")

    def set_global_step(self, global_step: int) -> None:
        self.action_rollout.global_step = int(global_step)

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        **_: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        packed_inputs, action_input = self.rollout_processor.prepare(env_obs)
        device = next(self.policy_model.parameters()).device
        model_inputs = _unpack_processor_inputs({key: value.to(device) for key, value in packed_inputs.items()})
        action_input = BatchFeature({key: value.to(device) for key, value in action_input.items()})
        sample_actions = mode == "train"
        condition_result = self.policy_model.build_understander_condition(
            **model_inputs,
            prompt_input_ids=model_inputs.get("input_ids"),
            prompt_attention_mask=model_inputs.get("attention_mask"),
            infer_generate=False,
        )
        understander_condition = condition_result.get("understander_condition")
        if understander_condition is None:
            raise RuntimeError("RL rollout failed to build understander condition")
        generator_condition = BatchFeature({"nav_embeddings": understander_condition})
        if sample_actions:
            rollout = self.action_rollout.sample(
                condition=generator_condition,
                action_input=action_input,
                num_inference_steps=self.num_inference_steps,
                joint_logprob=self.joint_logprob,
            )
            normalized_actions = rollout.action_pred
        else:
            outputs = self.policy_model.generator.get_action(
                condition=generator_condition,
                images=None,
                action_input=action_input,
                num_inference_steps=self.num_inference_steps,
            )
            normalized_actions = outputs["action_pred"]
        if normalized_actions.shape[1] != self.num_action_chunks:
            raise ValueError(
                f"Action horizon mismatch: expected {self.num_action_chunks}, got {normalized_actions.shape[1]}"
            )
        physical_actions = self.rollout_processor.denormalize_actions(normalized_actions[..., : self.valid_action_dim])
        env_actions = physical_actions
        active_slots = torch.as_tensor(
            env_obs.get("action_slot_active", [True] * env_actions.shape[0]),
            dtype=torch.bool,
            device=normalized_actions.device,
        )
        action_valid_mask = active_slots.view(-1, 1).expand(
            -1,
            normalized_actions.shape[1],
        )
        if sample_actions:
            prev_logprobs = rollout.prev_logprobs.clone()
            prev_logprobs[..., self.valid_action_dim :] = 0.0
            forward_inputs = {
                "rl_chain_actions": rollout.chain_actions.detach(),
                "rl_transition_times": rollout.transition_times.detach(),
                "rl_denoise_step": rollout.denoise_steps.detach(),
                "rl_state": action_input["state"].detach(),
                "rl_embodiment_id": action_input["embodiment_id"].detach(),
                "action_valid_mask": action_valid_mask.detach(),
                **{f"model_{key}": value.detach() for key, value in packed_inputs.items()},
            }
            prev_values = self._predict_values_from_forward_inputs(forward_inputs)
        else:
            prev_logprobs = torch.zeros_like(normalized_actions, dtype=torch.float32)
            forward_inputs = {}
            prev_values = None
        return env_actions, {
            "prev_logprobs": prev_logprobs,
            "prev_values": prev_values,
            "forward_inputs": forward_inputs,
        }

    @torch.no_grad()
    def _predict_values_from_forward_inputs(
        self,
        forward_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        if getattr(self, "value_head", None) is None:
            return None
        device = next(self.policy_model.parameters()).device
        device_inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in forward_inputs.items()
        }
        return self.default_forward(device_inputs)["values"].detach()

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        started = time.perf_counter()
        packed_inputs = {
            key.removeprefix("model_"): value for key, value in forward_inputs.items() if key.startswith("model_")
        }
        model_inputs = _unpack_processor_inputs(packed_inputs)
        condition_result = self.policy_model.build_understander_condition(
            **model_inputs,
            prompt_input_ids=model_inputs.get("input_ids"),
            prompt_attention_mask=model_inputs.get("attention_mask"),
            infer_generate=False,
        )
        understander_condition = condition_result.get("understander_condition")
        if understander_condition is None:
            raise RuntimeError("RL replay failed to build understander condition")
        understander_elapsed = time.perf_counter() - started
        generator_condition = BatchFeature({"nav_embeddings": understander_condition})
        action_input = BatchFeature(
            {
                "state": forward_inputs["rl_state"],
                "embodiment_id": forward_inputs["rl_embodiment_id"],
            }
        )
        replay = self.action_rollout.replay(
            condition=generator_condition,
            action_input=action_input,
            chain_actions=forward_inputs["rl_chain_actions"],
            transition_times=forward_inputs["rl_transition_times"],
            denoise_steps=forward_inputs["rl_denoise_step"].long(),
            joint_logprob=self.joint_logprob,
        )
        replay_elapsed = time.perf_counter() - started - understander_elapsed
        logprobs = replay["logprobs"]
        logprobs = logprobs.clone()
        logprobs[..., self.valid_action_dim :] = 0.0
        entropy = replay["entropy"].clone()
        entropy[..., self.valid_action_dim :] = 0.0
        value_input = self._critic_input(
            understander_condition=understander_condition,
            gen_hidden=replay.get("gen_hidden"),
        )
        values = self._compute_values(value_input, logprobs)
        rank0_print(
            "[RL] actor_forward "
            f"trainable_scope={self.trainable_scope} understander_s={understander_elapsed:.3f} "
            f"replay_s={replay_elapsed:.3f} batch={logprobs.shape[0]}"
        )
        return {
            "logprobs": logprobs,
            "values": values,
            "entropy": entropy,
        }

    def _critic_input(
        self,
        *,
        understander_condition: BatchFeature | dict[str, torch.Tensor],
        gen_hidden: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.value_after_vlm:
            value_input = _pool_understander_condition(
                understander_condition,
                pooling=self.value_pooling,
            )
        else:
            if gen_hidden is None:
                if getattr(self, "value_head", None) is not None:
                    raise RuntimeError(
                        "PPO value_after_vlm=False requires the RL flow "
                        "adapter to return gen_hidden for the generator critic input"
                    )
                value_input = _pool_understander_condition(
                    understander_condition,
                    pooling="masked_mean",
                )
            else:
                value_input = _pool_hidden_sequence(gen_hidden, pooling=self.value_pooling)
        if self.detach_critic_input:
            value_input = value_input.detach()
        return value_input

    def _compute_values(
        self,
        value_input: torch.Tensor,
        logprobs: torch.Tensor,
    ) -> torch.Tensor | None:
        value_head = getattr(self, "value_head", None)
        if value_head is None:
            return None
        raw_values = value_head(value_input.to(next(value_head.parameters()).dtype))
        raw_values = raw_values.to(dtype=torch.float32)
        if self.value_type == "chunk_level":
            return raw_values
        return raw_values.expand(-1, logprobs.shape[1]).contiguous()

    def _log_trainable_summary(self) -> None:
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in self.parameters())
        rank0_print(
            "[RL] "
            f"trainable_scope={self.trainable_scope} "
            f"noise_method={self.noise_method} joint_logprob={self.joint_logprob} "
            f"trainable_params={trainable} total_params={total}"
        )


def build_policy_model(cfg: Any, torch_dtype=None) -> PolicyModelWrapper:
    """Build an RLinf-compatible policy from model configuration."""
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer, NavigationNormalizers

    model_path = str(cfg.model_path)
    rollout_cfg = _cfg_get(cfg, "rollout")
    if not rollout_cfg or any(key not in rollout_cfg for key in ("num_inference_steps", "valid_action_dim", "action_rollout_adapter")):
        raise ValueError("Policy model requires a resolved rollout contract. Regenerate the RLinf config from source.")
    visual_memory_history_diagnostics: dict[str, Any] = {}
    visual_memory_config = resolve_rl_visual_memory(
        cfg,
        model_path,
        diagnostics=visual_memory_history_diagnostics,
    )
    model = _load_policy_model_for_rl(cfg, torch_dtype=torch_dtype)
    if hasattr(model, "set_visual_memory_config"):
        model.set_visual_memory_config(visual_memory_config)
    else:
        model.config.visual_memory = visual_memory_config
    validate_compute_precision = getattr(model, "validate_compute_precision", None)
    if callable(validate_compute_precision):
        validate_compute_precision(str(_cfg_get(cfg, "compute_precision", "bf16")))
    processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=True)
    prompt_path = str(cfg.prompt_path)
    prompt_module = load_prompt_module(prompt_path)
    num_understander_images = resolve_visual_history_num_frames(
        visual_memory_config,
    )
    validate_visual_history_views(
        visual_memory_config,
        current_views=tuple(getattr(prompt_module, "CURRENT_VIEW_NAMES", ()) or ("front",)),
        history_views=("front",),
    )
    if hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=getattr(model.config, "visual_memory", None),
            num_frames=num_understander_images,
        )
    elif hasattr(model, "understander_backend"):
        model.understander_backend.prepare_processor_for_visual_memory(
            processor,
            visual_memory=getattr(model.config, "visual_memory", None),
            num_frames=num_understander_images,
        )
    image_height, image_width = resolve_understander_image_size_from_checkpoint(model_path)
    history_key_horizon = resolve_hist_key_action_horizon(model_path, default=8)
    history_token_horizon = resolve_hist_token_horizon(model_path)
    canonical_history_m = resolve_canonical_history_target_path_length_m(model_path)
    normalization_task = cfg.get("navigation_normalization_task")
    trajectory_representation = str(cfg.get("trajectory_representation", "step_delta"))
    if normalization_task:
        normalizer = NavigationNormalizers(model_path).for_task(normalization_task)
    else:
        normalizer = MetadataNormalizer(
            cfg.metadata_path,
            device="cpu",
            dtype=torch.float32,
            action_norm_mode=cfg.get("action_norm_mode"),
            trajectory_representation=trajectory_representation,
            reduce_action_horizon_stats=bool(cfg.get("reduce_action_horizon_stats", False)),
        )
    rollout_processor = RolloutProcessor(
        model=model,
        processor=processor,
        prompt_path=prompt_path,
        normalizer=normalizer,
        encoder_seq_length=int(cfg.encoder_seq_length),
        embodiment_id=int(cfg.get("embodiment_id", 0)),
        trajectory_representation=trajectory_representation,
        prompt_module=prompt_module,
        history_buffer_len=int(cfg.get("history_buffer_len", history_key_horizon)),
        history_action_key_horizon=history_key_horizon,
        history_token_horizon=history_token_horizon,
        canonical_history_target_path_length_m=canonical_history_m,
        canonical_sampling_rule=resolve_canonical_sampling_rule(model_path),
        visual_memory_config=visual_memory_config,
        visual_memory_history_diagnostics=visual_memory_history_diagnostics,
        understander_image_height=image_height,
        understander_image_width=image_width,
        disable_past_actions=bool(cfg.get("disable_past_actions", False)),
        log_processor_lengths=bool(cfg.get("log_processor_lengths", False)),
        processor_length_log_dir=str(cfg.get("processor_length_log_dir", "")),
    )
    _prepare_history_action_tokens(
        model=model,
        processor=processor,
        rollout_processor=rollout_processor,
        model_path=model_path,
        action_dim=int(cfg.action_dim),
    )
    return PolicyModelWrapper(
        model=model,
        rollout_processor=rollout_processor,
        num_inference_steps=int(rollout_cfg["num_inference_steps"]),
        num_action_chunks=int(cfg.num_action_chunks),
        valid_action_dim=int(rollout_cfg["valid_action_dim"]),
        noise_method=str(_cfg_get(rollout_cfg, "noise_method", "flow_sde")),
        noise_level=float(_cfg_get(rollout_cfg, "noise_level", 0.5)),
        noise_anneal=bool(_cfg_get(rollout_cfg, "noise_anneal", False)),
        noise_params=list(_cfg_get(rollout_cfg, "noise_params", [0.7, 0.3, 400])),
        noise_std_range=list(_cfg_get(rollout_cfg, "noise_std_range", [0.08, 0.16])),
        joint_logprob=bool(_cfg_get(rollout_cfg, "joint_logprob", True)),
        trainable_scope=str(cfg.get("trainable_scope", "expert")),
        action_rollout_adapter=str(rollout_cfg["action_rollout_adapter"]),
        add_value_head=bool(cfg.get("add_value_head", False)),
        value_type=str(cfg.get("value_type", "action_level")),
        value_after_vlm=bool(cfg.get("value_after_vlm", False)),
        value_pooling=cfg.get("value_pooling", None),
        value_head_hidden_sizes=tuple(cfg.get("value_head_hidden_sizes", [512, 256, 128])),
        value_head_activation=str(cfg.get("value_head_activation", "relu")),
        value_head_bias_last=bool(cfg.get("value_head_bias_last", True)),
        detach_critic_input=bool(cfg.get("detach_critic_input", True)),
    )


def _prepare_history_action_tokens(
    *,
    model: nn.Module,
    processor: Any,
    rollout_processor: RolloutProcessor,
    model_path: str,
    action_dim: int,
) -> None:
    if not rollout_processor.use_history_action_tokens:
        return
    tokenizer_path = find_action_tokenizer_config(model_path)
    if tokenizer_path is None:
        raise FileNotFoundError(
            "RL policy history-action tokens require action_tokenizer_config.json "
            f"under {model_path} or its parent directory"
        )
    prepare_policy_action_tokenizer(model, processor, tokenizer_path)
    restore_history_action_bounds(
        model,
        rollout_processor.normalizer,
        action_dim=int(action_dim),
    )


def _load_policy_model_for_rl(cfg: Any, torch_dtype=None) -> nn.Module:
    model_path = str(_cfg_get(cfg, "model_path"))
    model_type = str(_cfg_get(cfg, "enactive_model_type", "") or "").strip().lower()
    if not model_type:
        model_type = infer_model_type_from_path(model_path)
    model = load_enactive_model(model_path, model_type=model_type, torch_dtype=torch_dtype)
    lora_config = _cfg_get(cfg, "lora_config", None)
    if lora_config and not getattr(model.config, "peft_config", None):
        from omegaconf import OmegaConf
        from enactive.training.rl.checkpoint import attach_policy_lora

        if OmegaConf.is_config(lora_config):
            lora_config = OmegaConf.to_container(lora_config, resolve=True)
        attach_policy_lora(model, lora_config)
    return model


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class _ProcessorLengthLogger:
    def __init__(self, *, log_dir: str, encoder_seq_length: int) -> None:
        self.encoder_seq_length = int(encoder_seq_length)
        self._pending: list[tuple[int, str]] = []
        base_dir = Path(str(log_dir).strip() or ".").expanduser()
        base_dir.mkdir(parents=True, exist_ok=True)
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or os.environ.get("ROLE_RANK") or "unknown"
        self.path = base_dir / f"processor_lengths_rank{rank}_pid{os.getpid()}.jsonl"

    def add(self, length: int, *, assignment_id: str) -> None:
        self._pending.append((int(length), str(assignment_id)))

    def flush_batch(self) -> None:
        if not self._pending:
            return
        lengths = [length for length, _ in self._pending]
        ordered = sorted(lengths)
        row = {
            "event": "processor_input_lengths",
            "time": time.time(),
            "pid": os.getpid(),
            "rank": os.environ.get("RANK", ""),
            "local_rank": os.environ.get("LOCAL_RANK", ""),
            "sample_count": len(lengths),
            "encoder_seq_length": self.encoder_seq_length,
            "min": ordered[0],
            "p50": _percentile_nearest_rank(ordered, 0.50),
            "p95": _percentile_nearest_rank(ordered, 0.95),
            "p99": _percentile_nearest_rank(ordered, 0.99),
            "max": ordered[-1],
            "mean": float(sum(lengths) / len(lengths)),
            "overflow_count": sum(1 for length in lengths if length > self.encoder_seq_length),
            "assignment_ids": [assignment_id for _, assignment_id in self._pending],
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
        self._pending.clear()


def _percentile_nearest_rank(ordered: list[int], q: float) -> int:
    if not ordered:
        return 0
    index = int(np.ceil(float(q) * len(ordered))) - 1
    return ordered[min(max(index, 0), len(ordered) - 1)]


def _pack_processor_samples(
    samples: list[dict[str, torch.Tensor]],
    *,
    input_max_length: int,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    packed = {}
    max_length = int(input_max_length)
    if max_length < 1:
        raise ValueError("input_max_length must be positive")
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if key in {"input_ids", "attention_mask"}:
            pad_value = int(pad_token_id) if key == "input_ids" else 0
            padded = []
            for value in values:
                if value.shape[1] > max_length:
                    raise ValueError(
                        f"processor sample {key} length {value.shape[1]} exceeds encoder_seq_length={max_length}"
                    )
                pad = max_length - value.shape[1]
                padded.append(torch.nn.functional.pad(value, (pad, 0), value=pad_value))
            packed[key] = torch.cat(padded, dim=0)
        else:
            packed[key] = torch.stack(values, dim=0)
    return packed


def _unpack_processor_inputs(
    packed: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    unpacked = {}
    for key, value in packed.items():
        if key in _FLATTENED_MEDIA_KEYS and value.ndim >= 2:
            unpacked[key] = value.flatten(0, 1)
        else:
            unpacked[key] = value
    return unpacked


def _prune_assignment_histories(histories: dict[str, Any], active_assignment_ids: list[str]) -> None:
    active = set(active_assignment_ids)
    for assignment_id in list(histories):
        if assignment_id not in active:
            histories.pop(assignment_id)


def _decoded_history_image(image: Any, *, device: torch.device) -> np.ndarray:
    """Store decoded RGB history on CPU; quantize non-byte inputs on the model device."""
    if getattr(image, "dtype", None) in (torch.uint8, np.dtype(np.uint8)):
        # Canonical simulator observations need only layout/ownership transfer.
        frame = to_image_tensor(image, device="cpu")
    else:
        frame = image_to_chw_uint8(image, device=device).cpu()
    return frame.permute(1, 2, 0).contiguous().numpy()


def _state_xyzyaw_numpy(value: Any) -> np.ndarray:
    state = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    out = torch.zeros(4, dtype=torch.float32)
    out[: min(4, state.numel())] = state[:4]
    return out.detach().cpu().numpy()


def _history_motion_tensors(
    state_history: list[np.ndarray],
    *,
    num_frames: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not state_history:
        return None, None
    from enactive.core.common.understander_sampling import build_understander_sample

    states = np.stack(state_history, axis=0).astype(np.float32)
    sample = build_understander_sample(
        current_index=states.shape[0] - 1,
        max_length=states.shape[0],
        states=states,
        config={"mode": "frame_ebbinghaus"},
        num_frames=num_frames,
    )
    if sample.pose_delta is None:
        return None, None
    return (
        torch.from_numpy(sample.pose_delta.astype(np.float32)),
        torch.from_numpy(sample.frame_gaps.astype(np.int64)),
    )


def _resolve_value_input_dim(
    model: nn.Module,
    *,
    value_after_vlm: bool,
) -> int:
    attrs = ("_und_hidden_size",) if value_after_vlm else ("_generator_hidden_size", "_und_hidden_size")
    for attr in attrs:
        value = getattr(model, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError(f"cannot resolve Enactive value head input dim from {attrs}")


def _pool_understander_condition(
    understander_condition: Any,
    *,
    pooling: str = "masked_mean",
) -> torch.Tensor:
    if isinstance(understander_condition, BatchFeature):
        values = understander_condition
    elif isinstance(understander_condition, dict):
        values = understander_condition
    else:
        raise TypeError("understander_condition must be a BatchFeature or mapping")
    if "inputs_embeds" in values:
        hidden = values["inputs_embeds"]
    else:
        first_tensor = next(value for value in values.values() if isinstance(value, torch.Tensor))
        hidden = first_tensor
    if hidden.ndim == 2:
        return hidden
    if hidden.ndim != 3:
        raise ValueError(f"expected 2D or 3D understander condition, got shape {tuple(hidden.shape)}")
    if pooling in {"mean", "first_token", "last_token"}:
        return _pool_hidden_sequence(hidden, pooling=pooling)
    mask = values.get("und_pad_mask")
    if mask is None:
        mask = values.get("attention_mask")
    if mask is None:
        return hidden.mean(dim=1)
    mask = mask.to(dtype=torch.bool, device=hidden.device)
    weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _pool_hidden_sequence(hidden: torch.Tensor, *, pooling: str) -> torch.Tensor:
    if hidden.ndim == 2:
        return hidden
    if hidden.ndim != 3:
        raise ValueError(f"expected 2D or 3D hidden states, got shape {tuple(hidden.shape)}")
    if pooling == "mean":
        return hidden.mean(dim=1)
    if pooling == "first_token":
        return hidden[:, 0]
    if pooling == "last_token":
        return hidden[:, -1]
    raise ValueError(f"unsupported value_pooling={pooling!r}")


__all__ = [
    "PolicyModelWrapper",
    "RolloutProcessor",
    "build_policy_model",
    "_load_policy_model_for_rl",
]
