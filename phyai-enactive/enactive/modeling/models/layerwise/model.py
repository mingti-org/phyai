"""Layer-conditioned policy: one model and parameter namespace for every core."""

from __future__ import annotations

import inspect
from typing import Any

import torch

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.vlm.names import resolve_understander_backend_name
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.layerwise.components import (
    build_generator_core,
    generator_core_from_config,
    generator_core_spec,
    resolve_generator_core_spec,
)
from enactive.modeling.models.layerwise.config import LayerwiseConfig


class LayerwiseModel(EnactiveBase):
    config_class = LayerwiseConfig
    supports_gradient_checkpointing = True
    training_consumes_generator_images = False

    def __init__(self, config, **kwargs):
        if not isinstance(config, LayerwiseConfig):
            config = LayerwiseConfig.from_dict(config.to_dict())
        self._configure_execution(config)
        super().__init__(config)
        self._execution.initialize(self, config, **kwargs)

    def _configure_execution(self, config):
        """Refresh execution metadata after construction or explicit memory installation."""
        spec = resolve_generator_core_spec(config)
        if spec.supported_understander_backends:
            vlm_config = getattr(config, "vlm_config", None)
            backend = resolve_understander_backend_name(
                getattr(config, "understander_backend", None),
                vlm_config.get("backend") if isinstance(vlm_config, dict) else None,
            )
            if backend not in spec.supported_understander_backends:
                raise ValueError(
                    f"Selected generator composition does not support understander backend {backend!r}; "
                    f"expected {sorted(spec.supported_understander_backends)}"
                )
        # Capabilities must exist before the base validates observation history
        # and attention. Execution components never register parameters.
        self._execution = build_generator_core(spec.name)
        self.stream_capabilities = spec.capabilities
        self.supported_generator_attention_layouts = spec.generator_attention.layouts
        self.supported_generator_visibility_modes = spec.generator_attention.visibility_modes
        self.training_input_strategy = spec.training_input_strategy
        self.model_ready_training_samples = spec.training_input_strategy == "model_ready"
        self.training_consumes_generator_images = spec.training_consumes_generator_images
        self.training_uses_common_action_tokenizer = spec.training_uses_common_action_tokenizer
        self.supports_fsdp_training = spec.supports_fsdp_training
        self.supports_gradient_checkpointing = spec.supports_gradient_checkpointing
        self.supports_action_horizon_retarget = spec.supports_action_horizon_retarget
        self.supports_legacy_fsdp_consolidation = spec.supports_legacy_fsdp_consolidation
        self.supports_video_vit_distillation = spec.supports_video_vit_distillation

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        config = kwargs.pop("config", None)
        saved_config = cls.config_class.from_pretrained(path)
        if config is None:
            config = saved_config
        if generator_core_from_config(config) != generator_core_from_config(saved_config):
            raise ValueError("Requested generator_core does not match checkpoint config.json")
        if normalize_generator_memory_config(getattr(config, "generator_memory", None)) != (
            normalize_generator_memory_config(getattr(saved_config, "generator_memory", None))
        ):
            raise ValueError("Requested generator_memory does not match checkpoint config.json")
        core = build_generator_core(config.generator_core)
        return core.load_checkpoint(cls, path, config=config, **kwargs)

    @classmethod
    def prepare_training_load_config(cls, path, model_args, *, action_horizon=None):
        config = cls.config_class.from_pretrained(path)
        requested = getattr(model_args, "generator_core", None)
        if requested is not None and generator_core_spec(requested).name != config.generator_core:
            raise ValueError("Requested generator_core does not match checkpoint config.json")
        core = build_generator_core(config.generator_core)
        return core.prepare_training_load_config(path, model_args, action_horizon=action_horizon)

    @classmethod
    def apply_training_action_horizon_contract(cls, config, *, action_horizon):
        core = build_generator_core(generator_core_from_config(config))
        return core.apply_training_action_horizon_contract(config, action_horizon=action_horizon)

    @classmethod
    def prepare_init_export_contract(cls, model_args, data_args, **kwargs):
        key = generator_core_from_config(model_args)
        core = build_generator_core(key)
        export, validation = core.prepare_init_export_contract(model_args, data_args, **kwargs)
        export["generator_core"] = key
        return export, validation

    @classmethod
    def export_init_checkpoint(cls, *, generator_core, **kwargs):
        return build_generator_core(generator_core).export_init_checkpoint(**kwargs)

    def forward(self, *args, **inputs):
        # The registered component packs modalities, executes the layer-wise
        # KV path, and calculates its losses. The host is the sole nn.Module.
        return self._execution.forward(self, *args, **inputs)

    def get_action(self, *args, **kwargs):
        return self._execution.get_action(self, *args, **kwargs)

    def get_understander_decoder_layers(self) -> tuple[torch.nn.Module, ...]:
        layers = getattr(self.understander, "layers", None)
        if layers is not None:
            return tuple(layers)
        return super().get_understander_decoder_layers()

    def initial_fast_state(self, *args, **kwargs):
        return self._execution.initial_fast_state(self, *args, **kwargs)

    def generator_memory_module(self):
        """Return the selected core's registered memory without registering it twice."""
        return self._execution.generator_memory_module(self)

    def initial_policy_state(self, *args, **kwargs):
        return self._execution.initial_policy_state(self, *args, **kwargs)

    def analysis_memory_context_factory(self, *args, **kwargs):
        return self._execution.analysis_memory_context_factory(self, *args, **kwargs)

    def build_training_step_adapter(self, **kwargs):
        return self._execution.build_training_step_adapter(self, **kwargs)

    def validate_sequence_training(self, data_config, runtime_args, training_args, **kwargs):
        return self._execution.validate_sequence_training(self, data_config, runtime_args, training_args, **kwargs)

    def validate_distillation_teacher(self, teacher, **kwargs):
        return self._execution.validate_distillation_teacher(self, teacher, **kwargs)

    def wrap_training_collator(self, **kwargs):
        return self._execution.wrap_training_collator(self, **kwargs)

    def validate_optimizer_precision(self, optimizer_precision, *, is_deepspeed=False):
        return self._execution.validate_optimizer_precision(self, optimizer_precision, is_deepspeed=is_deepspeed)

    def _apply_action_sampling_postprocess(self, run_once, **kwargs):
        return self._execution._apply_action_sampling_postprocess(self, run_once, **kwargs)

    def count_lm_valid_tokens(self, batch):
        return self._execution.count_lm_valid_tokens(self, batch)

    @property
    def forward_input_names(self):
        """Expose the selected tensor input contract to generic batch filtering."""
        return frozenset(
            name
            for name, parameter in inspect.signature(self._execution.forward).parameters.items()
            if name != "self"
            and parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )

    @property
    def cpu_input_names(self):
        return self._execution.cpu_input_names

    def prepare_cpu_training_inputs(self, inputs: dict) -> dict:
        return self._execution.prepare_cpu_training_inputs(self, inputs)

    def build_understander_condition(self, **inputs):
        return self._execution.build_understander_condition(self, **inputs)

    def generate_policy_action(self, understander_condition, **inputs):
        return self._execution.generate_policy_action(self, understander_condition, **inputs)

    def _align_sequence_for_memory_replacements(self, *args, **kwargs):
        return self._execution._align_sequence_for_memory_replacements(self, *args, **kwargs)

    def _apply_cognitive_map_to_und_context(self, *args, **kwargs):
        return self._execution._apply_cognitive_map_to_und_context(self, *args, **kwargs)

    def _configure_pi_model_numerics(self, *args, **kwargs):
        return self._execution._configure_pi_model_numerics(self, *args, **kwargs)

    def _extend_prompt_mask_for_und(self, *args, **kwargs):
        return self._execution._extend_prompt_mask_for_und(self, *args, **kwargs)

    def _forward_vla_inner(self, *args, **kwargs):
        return self._execution._forward_vla_inner(self, *args, **kwargs)

    def _freeze_vae(self, *args, **kwargs):
        return self._execution._freeze_vae(self, *args, **kwargs)

    def _generate_coord_sequences(self, *args, **kwargs):
        return self._execution._generate_coord_sequences(self, *args, **kwargs)

    def _insert_understander_tokens(self, *args, **kwargs):
        return self._execution._insert_understander_tokens(self, *args, **kwargs)

    def _load_components(self, *args, **kwargs):
        return self._execution._load_components(self, *args, **kwargs)

    def _load_vlm_weights(self, *args, **kwargs):
        return self._execution._load_vlm_weights(self, *args, **kwargs)

    def _pool_cognitive_map_visual_features(self, *args, **kwargs):
        return self._execution._pool_cognitive_map_visual_features(self, *args, **kwargs)

    def _refresh_understander_context(self, *args, **kwargs):
        return self._execution._refresh_understander_context(self, *args, **kwargs)

    def _refresh_vae_norm_stats(self, *args, **kwargs):
        return self._execution._refresh_vae_norm_stats(self, *args, **kwargs)

    def _select_action_context_inputs(self, *args, **kwargs):
        return self._execution._select_action_context_inputs(self, *args, **kwargs)

    def _set_gradient_checkpointing(self, *args, **kwargs):
        return self._execution._set_gradient_checkpointing(self, *args, **kwargs)

    @property
    def action_prefix_training_max_delay_steps(self):
        return self._execution.action_prefix_training_max_delay_steps(self)

    def adapt_model_inputs(self, *args, **kwargs):
        return self._execution.adapt_model_inputs(self, *args, **kwargs)

    def cuda_graph_training_input_preparer(self, prefix_length):
        prepare = getattr(self._execution, "cuda_graph_training_input_preparer", None)
        if prepare is None:
            raise ValueError("This layerwise execution does not support CUDA Graph training")
        return prepare(self, prefix_length)

    def configure_representation_training(self, *, enabled):
        return self._execution.configure_representation_training(self, enabled=enabled)

    def extract_rl_observation(self, **kwargs):
        return self._execution.extract_rl_observation(self, **kwargs)

    def extract_rl_observation_batch(self, **kwargs):
        return self._execution.extract_rl_observation_batch(self, **kwargs)

    def export_rl_policy(self, **kwargs):
        return self._execution.export_rl_policy(self, **kwargs)

    def apply_training_overrides(self, *args, **kwargs):
        return self._execution.apply_training_overrides(self, *args, **kwargs)

    def build_policy_inputs(self, *args, **kwargs):
        return self._execution.build_policy_inputs(self, *args, **kwargs)

    def build_policy_inputs_batch(self, **kwargs: Any) -> dict[str, Any]:
        if "build_policy_inputs" in self.__dict__ or type(self).build_policy_inputs is not LayerwiseModel.build_policy_inputs:
            return super().build_policy_inputs_batch(**kwargs)
        return self._execution.build_policy_inputs_batch(self, **kwargs)

    def build_training_batch_adapter(self, *args, **kwargs):
        return self._execution.build_training_batch_adapter(self, *args, **kwargs)

    def build_training_feature_adapter(self, *args, **kwargs):
        return self._execution.build_training_feature_adapter(self, *args, **kwargs)

    def configure_policy_input_runtime(self, *args, **kwargs):
        return self._execution.configure_policy_input_runtime(self, *args, **kwargs)

    def configure_inference_runtime(self, *args, **kwargs):
        return self._execution.configure_inference_runtime(self, *args, **kwargs)

    def configure_training(self, *args, **kwargs):
        return self._execution.configure_training(self, *args, **kwargs)

    def configure_prefix_checkpointing(self, skip_layers: tuple[int, ...]) -> None:
        configure = getattr(self._execution, "configure_prefix_checkpointing", None)
        if callable(configure):
            configure(self, skip_layers)
        elif skip_layers:
            raise ValueError("gradient_checkpointing_prefix_skip_layers requires split layerwise action-flow training")

    def decode_policy_actions(self, *args, **kwargs):
        return self._execution.decode_policy_actions(self, *args, **kwargs)

    def encode_policy_action_prefix(self, *args, **kwargs):
        return self._execution.encode_policy_action_prefix(self, *args, **kwargs)

    def get_runtime_diagnostics(self, *args, **kwargs):
        return self._execution.get_runtime_diagnostics(self, *args, **kwargs)

    def gradient_checkpointing_disable(self, *args, **kwargs):
        return self._execution.gradient_checkpointing_disable(self, *args, **kwargs)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        return self._execution.gradient_checkpointing_enable(self, *args, **kwargs)

    def infer_policy(self, *args, **kwargs):
        return self._execution.infer_policy(self, *args, **kwargs)

    @property
    def policy_inference_kwargs(self):
        return self._execution.policy_inference_kwargs(self)

    def prepare_understander_processor_for_visual_memory(self, *args, **kwargs):
        return self._execution.prepare_understander_processor_for_visual_memory(self, *args, **kwargs)

    def refresh_understander_binding(self, *args, **kwargs):
        return self._execution.refresh_understander_binding(self, *args, **kwargs)

    def validate_training_action_dim(self, requested):
        return self._execution.validate_training_action_dim(self, requested)

    def _update_generator_config(self, values):
        return self._execution._update_generator_config(self, values)

    def configure_action_training(self, overrides, *, key_action_horizon=None, nondefault_options=None):
        return self._execution.configure_action_training(
            self,
            overrides,
            key_action_horizon=key_action_horizon,
            nondefault_options=nondefault_options,
        )

    def _configure_action_modules(self, policy):
        return self._execution._configure_action_modules(self, policy)

    def set_action_normalization(self, stats):
        return self._execution.set_action_normalization(self, stats)

    def action_normalization_bounds(self):
        return self._execution.action_normalization_bounds(self)

    def resolve_action_dim(self, *args, **kwargs):
        return self._execution.resolve_action_dim(self, *args, **kwargs)

    def set_visual_memory_config(self, *args, **kwargs):
        return self._execution.set_visual_memory_config(self, *args, **kwargs)

    def shape_invariant_checkpoint_contract(self, *args, **kwargs):
        return self._execution.shape_invariant_checkpoint_contract(self, *args, **kwargs)

    @property
    def supports_policy_action_prefix_conditioning(self):
        return self.stream_capabilities.supports_action_prefix_conditioning

    @property
    def supports_policy_action_prefix_guidance(self):
        return (
            self.stream_capabilities.supports_action_prefix_guidance
            and self._execution.supports_policy_action_prefix_guidance(self)
        )

    def validate_training_action_horizon(self, *args, **kwargs):
        return self._execution.validate_training_action_horizon(self, *args, **kwargs)

    def _ensure_attention_mask(self, *args, **kwargs):
        return self._execution._ensure_attention_mask(*args, **kwargs)

    def _shift_marker_spans_after_replacement(self, *args, **kwargs):
        return self._execution._shift_marker_spans_after_replacement(*args, **kwargs)

    def _build_vae(self, *args, **kwargs):
        return self._execution._build_vae(*args, **kwargs)

    def _transformer_kwargs(self, *args, **kwargs):
        return self._execution._transformer_kwargs(*args, **kwargs)
