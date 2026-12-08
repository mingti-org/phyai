"""Non-module execution hooks; all tensors are owned by the policy host.

Generator implementations override only the hooks whose tensor or lifecycle
contracts differ. Shared training, checkpoint and online APIs stay on the host.
"""

from __future__ import annotations

from typing import Any

import torch


from enactive.modeling.components.generator_memory.policy import (
    advance_policy_state,
    initial_policy_state,
    validate_policy_state,
)
from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from enactive.modeling.models.common.enactive_base import EnactiveBase


class LayerwiseExecution:
    cpu_input_names = frozenset()
    supports_action_horizon_retarget = False
    checkpoint_missing_key_allowlist = ()

    @classmethod
    def apply_training_action_horizon_contract(cls, config, *, action_horizon):
        return EnactiveBase.apply_training_action_horizon_contract.__func__(
            cls,
            config,
            action_horizon=action_horizon,
        )

    @classmethod
    def load_checkpoint(cls, model_class, path, **kwargs):
        return EnactiveBase.from_pretrained.__func__(
            model_class,
            path,
            _checkpoint_missing_key_allowlist=cls.checkpoint_missing_key_allowlist,
            **kwargs,
        )

    @staticmethod
    def shape_invariant_checkpoint_contract(model, config=None):
        return EnactiveBase.shape_invariant_checkpoint_contract(model, config)

    @staticmethod
    def validate_training_action_horizon(model, action_horizon):
        return EnactiveBase.validate_training_action_horizon(model, action_horizon)

    @staticmethod
    def configure_representation_training(model, *, enabled):
        return EnactiveBase.configure_representation_training(model, enabled=enabled)

    @staticmethod
    def extract_rl_observation(model, **kwargs):
        raise ValueError("This component does not expose RL representation features")

    @staticmethod
    def extract_rl_observation_batch(model, **kwargs):
        raise ValueError("This component does not expose batched RL representation features")

    @staticmethod
    def export_rl_policy(model, **kwargs):
        raise ValueError("This component does not support an attached RL actor")

    @staticmethod
    def apply_training_overrides(model, model_args):
        return EnactiveBase.apply_training_overrides(model, model_args)

    @staticmethod
    def configure_training(model, policy):
        if str(policy.train_architecture).strip().lower() != "memory_only":
            return EnactiveBase.configure_training(model, policy)
        memory = model.generator_memory_module()
        if memory is None:
            raise ValueError("train_architecture='memory_only' requires generator memory")
        if policy.tune_understander or policy.tune_generator or policy.tune_bridge:
            raise ValueError("memory_only requires tune_vlm=false, tune_dit=false, and tune_bridge=false")
        if policy.use_understander_lora:
            raise ValueError("memory_only does not support understander LoRA")
        model._validate_training_modules()
        model.requires_grad_(False)
        memory.requires_grad_(True)
        model.gradient_checkpointing_disable()
        if policy.use_gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
                understander=bool(policy.gradient_checkpointing_understander),
                generator=bool(policy.gradient_checkpointing_generator),
            )
        model.train()

    @staticmethod
    def set_visual_memory_config(model, config):
        return EnactiveBase.set_visual_memory_config(model, config)

    @staticmethod
    def prepare_understander_processor_for_visual_memory(model, *args, **kwargs):
        return EnactiveBase.prepare_understander_processor_for_visual_memory(model, *args, **kwargs)

    @staticmethod
    def gradient_checkpointing_enable(model, *args, **kwargs):
        return EnactiveBase.gradient_checkpointing_enable(model, *args, **kwargs)

    @staticmethod
    def gradient_checkpointing_disable(model):
        return EnactiveBase.gradient_checkpointing_disable(model)

    @staticmethod
    def _set_gradient_checkpointing(model, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value

    @staticmethod
    def resolve_action_dim(model):
        return EnactiveBase.resolve_action_dim(model)

    @staticmethod
    def validate_training_action_dim(model, requested):
        return EnactiveBase.validate_training_action_dim(model, requested)

    @staticmethod
    def _update_generator_config(model, values):
        return EnactiveBase._update_generator_config(model, values)

    @staticmethod
    def configure_action_training(model, overrides, *, key_action_horizon=None, nondefault_options=None):
        return EnactiveBase.configure_action_training(
            model,
            overrides,
            key_action_horizon=key_action_horizon,
            nondefault_options=nondefault_options,
        )

    @staticmethod
    def _configure_action_modules(model, policy):
        return EnactiveBase._configure_action_modules(model, policy)

    @staticmethod
    def set_action_normalization(model, stats):
        return EnactiveBase.set_action_normalization(model, stats)

    @staticmethod
    def action_normalization_bounds(model):
        return EnactiveBase.action_normalization_bounds(model)

    @staticmethod
    def count_lm_valid_tokens(model, batch):
        return EnactiveBase.count_lm_valid_tokens(model, batch)

    @staticmethod
    def prepare_cpu_training_inputs(model, inputs):
        return {}

    @staticmethod
    def adapt_model_inputs(model, inputs, *, training, image_training_augmentation=None):
        return inputs

    @staticmethod
    def build_training_feature_adapter(model, **kwargs):
        return None

    @staticmethod
    def configure_policy_input_runtime(model, **kwargs):
        return EnactiveBase.configure_policy_input_runtime(model, **kwargs)

    @staticmethod
    def configure_inference_runtime(model, **kwargs):
        return EnactiveBase.configure_inference_runtime(model, **kwargs)

    @staticmethod
    def build_policy_inputs(model, **kwargs):
        return EnactiveBase.build_policy_inputs(model, **kwargs)

    @staticmethod
    def build_policy_inputs_batch(model: EnactiveBase, **kwargs: Any) -> dict[str, Any]:
        return EnactiveBase.build_policy_inputs_batch(model, **kwargs)

    @staticmethod
    def infer_policy(model, inputs):
        return EnactiveBase.infer_policy(model, inputs)

    @staticmethod
    def decode_policy_actions(model, output, **kwargs):
        return EnactiveBase.decode_policy_actions(model, output, **kwargs)

    @staticmethod
    def policy_inference_kwargs(model):
        if getattr(model.config, "policy_input", None) is None:
            return {}
        return {
            "num_inference_steps": model._default_policy_num_inference_steps,
            "action_dim": model._default_policy_model_action_dim,
        }

    @staticmethod
    def action_prefix_training_max_delay_steps(model):
        return 0

    @staticmethod
    def supports_policy_action_prefix_guidance(model):
        return False

    @staticmethod
    def encode_policy_action_prefix(model, *args, **kwargs):
        raise ValueError("Selected generator does not support action prefix guidance")

    @staticmethod
    def get_runtime_diagnostics(model, **kwargs):
        return {}

    @staticmethod
    def configure_generator_memory(model, config):
        raise NotImplementedError("Generator core must install its memory component")

    @staticmethod
    def generator_memory_module(model):
        raise NotImplementedError("Generator core must expose its memory component")

    @staticmethod
    def initial_fast_state(model, batch_size, *, device=None):
        memory = model.generator_memory_module()
        if memory is None:
            raise ValueError("Fast state requires generator memory")
        return memory.initial_state(batch_size, device=device)

    @staticmethod
    def initial_policy_state(model, batch_size, *, device=None):
        return initial_policy_state(model, batch_size, device=device)

    @staticmethod
    @torch.no_grad()
    def get_action(model, *args, policy_state=None, memory_bypass=False, **kwargs):
        if type(memory_bypass) is not bool:
            raise TypeError("memory_bypass must be bool")
        if not model.stream_capabilities.supports_stateful_policy:
            if policy_state is not None or memory_bypass:
                raise ValueError("policy_state and memory_bypass require generator memory")
            return EnactiveBase.get_action(model, *args, **kwargs)
        batch_size = validate_policy_state(model, policy_state)
        outputs = EnactiveBase.get_action(
            model,
            *args,
            memory_state=policy_state.memory_state,
            memory_active_mask=torch.ones(batch_size, dtype=torch.bool, device=policy_state.temporal_position.device),
            memory_temporal_position=policy_state.temporal_position,
            memory_bypass=memory_bypass,
            **kwargs,
        )
        if not bool(outputs.get("valid", True)):
            outputs["policy_state"] = policy_state
            return outputs
        candidate = outputs.pop("memory_state", None)
        if not isinstance(candidate, GeneratorMemoryState):
            raise RuntimeError("Policy action did not return a generator memory candidate")
        outputs["policy_state"] = advance_policy_state(model, policy_state, candidate)
        return outputs

    @staticmethod
    def build_training_step_adapter(model, **kwargs):
        if not model.stream_capabilities.supports_stateful_policy:
            return None
        from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter

        return EpisodeSequenceBackwardAdapter(**kwargs)

    @staticmethod
    def validate_sequence_training(
        model,
        data_config,
        runtime_args,
        training_args,
        *,
        action_weight: float,
        language_weight: float,
        representation_weight: float,
    ) -> None:
        if not model.stream_capabilities.supports_stateful_policy:
            if data_config.get("sequence") is not None:
                raise ValueError("Selected component does not support sequence training")
            return
        if (data_config.get("sequence") or {}).get("mode") != "full_episode":
            raise ValueError("Generator memory requires data.sequence.mode=full_episode")
        if (action_weight <= 0 and representation_weight <= 0) or language_weight != 0:
            raise ValueError("Recurrent sequence training requires action or representation loss without language loss")
        history = model.config.visual_memory.get("history") or {}
        if history and (
            int(history.get("num_frames", 1)) != 1
            or (history.get("sampling") or {}).get("mode") != "latest"
        ):
            raise ValueError("Recurrent student uses current observations and explicit generator memory")

    @staticmethod
    def validate_distillation_teacher(model, teacher, **kwargs):
        raise ValueError("Selected component does not support policy distillation")

    @staticmethod
    def wrap_training_collator(
        model,
        *,
        base_collator,
        collation_contract,
        sequence_tbptt_segment_length=None,
        teacher_collator=None,
        prompt_path=None,
    ):
        if not model.stream_capabilities.supports_stateful_policy:
            if collation_contract != "single_step":
                raise ValueError("Selected component requires single_step collation")
            return base_collator
        if collation_contract != "trajectory_sequence":
            raise ValueError("Generator memory requires trajectory_sequence collation")
        if sequence_tbptt_segment_length is None:
            raise ValueError("trajectory_sequence collation requires sequence_tbptt_segment_length")
        from enactive.core.common.trajectory_sequence_collator import TrajectorySequenceCollator
        from enactive.core.common.trajectory_distillation_collator import (
            CurrentObservationCollator,
            TrajectoryDistillationCollator,
        )

        if prompt_path is not None:
            from enactive.core.prompt.config import load_prompt_module

            layout = getattr(load_prompt_module(prompt_path), "USER_CONTENT_LAYOUT", ())
            if any(entry.get("type") in {"video", "images", "image"} for entry in layout):
                raise ValueError("Recurrent student prompt must use current_views without history slots")
        student = CurrentObservationCollator(base_collator)
        if teacher_collator is not None:
            return TrajectoryDistillationCollator(
                student,
                teacher_collator,
                tbptt_segment_length=sequence_tbptt_segment_length,
            )
        return TrajectorySequenceCollator(student, tbptt_segment_length=sequence_tbptt_segment_length)

    @staticmethod
    def validate_optimizer_precision(model, optimizer_precision, *, is_deepspeed=False):
        if model.stream_capabilities.supports_stateful_policy:
            supported = {"fp32"} if is_deepspeed else {"bf16", "fp32"}
            if optimizer_precision not in supported:
                raise ValueError(f"Generator memory supports optimizer_precision in {sorted(supported)}")

    @staticmethod
    def _apply_action_sampling_postprocess(model, run_once, **kwargs):
        if model.stream_capabilities.supports_stateful_policy:

            def reduce_auxiliary(samples, weights):
                result = {
                    "memory_state": GeneratorMemoryState.weighted_sum(
                        [sample["memory_state"] for sample in samples],
                        weights,
                    )
                }
                if "memory_inner_loss" in samples[0]:
                    result["memory_inner_loss"] = sum(
                        weight * sample["memory_inner_loss"] for sample, weight in zip(samples, weights, strict=True)
                    )
                return result

            kwargs["reduce_auxiliary"] = reduce_auxiliary
        return EnactiveBase._apply_action_sampling_postprocess(model, run_once, **kwargs)
