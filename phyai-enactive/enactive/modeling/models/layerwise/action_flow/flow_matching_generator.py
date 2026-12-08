from __future__ import annotations

import time as time_module

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.components.vlm.layer_call import call_decoder_layer, install_decoder_call_boundary

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.ttt import (
    GeneratorMemoryContext,
    GeneratorMemoryState,
    TTTGeneratorMemory,
)
from enactive.modeling.models.common.flow_matching_config import (
    ADARMS_LAYOUT_SPLIT_PER_NORM,
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    FlowmatchingGeneratorConfig,
    normalize_adarms_layout,
    normalize_flow_matching_padding_mode,
)
from enactive.modeling.models.common.diagnostics import record_tensor_diagnostic
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from enactive.modeling.ops.config import OperatorSelection
from enactive.modeling.ops.attention_spec import ATTENTION_POSTSCALED_FP32_EAGER
from enactive.modeling.models.common.flow_matching_loss import (
    compute_flow_matching_action_losses,
    trajectory_mode_from_config,
)
from enactive.modeling.models.common.flow_matching_state import (
    configure_flow_matching_norm_stats,
    flow_matching_action_bounds,
    get_abs_loss_state,
    initialize_flow_matching_state,
    set_abs_loss_state,
)
from enactive.modeling.models.common.rtc_training import sample_rtc_training_prefix_lengths
from enactive.modeling.models.common.attention import (
    SDPAMask,
    build_mot_generator_attention_mask,
    build_self_attention_mask,
    repeat_kv_heads,
)
from enactive.modeling.models.common.mot_attention import mot_attention_bhsd
from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.components.vlm.decoder import configure_understander_condition_kv
from enactive.modeling.models.common.training_features import detach_kv_cache, knowledge_insulation_enabled
from enactive.modeling.models.common.layout_config import (
    JOINT_TRAINING_ATTENTION_EXECUTIONS,
    normalize_training_attention_execution,
)
from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype
from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.modeling.ops.attention import ATTENTION
from enactive.modeling.models.layerwise.action_flow.flow_matching_inference import FlowMatchingInferenceMixin


def _rms_norm_no_affine_f32(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free RMSNorm before the final output-dtype cast."""
    float_states = hidden_states.float()
    return F.rms_norm(
        float_states,
        normalized_shape=(int(float_states.shape[-1]),),
        weight=None,
        eps=eps,
    )


def _rms_norm_no_affine(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free RMSNorm; variance computed in fp32 for numerical safety."""
    return _rms_norm_no_affine_f32(hidden_states, eps).to(hidden_states.dtype)


class ParameterFreeRMSNorm(nn.Module):
    """RMSNorm without learned affine parameters."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _rms_norm_no_affine(hidden_states, self.variance_epsilon)

    def extra_repr(self) -> str:
        return f"eps={self.variance_epsilon}"


def make_attn_mask(input_mask: torch.Tensor, mask_ar: torch.Tensor) -> torch.Tensor:
    return build_self_attention_mask(input_mask, mask_ar)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    return repeat_kv_heads(hidden_states, n_rep)


def create_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    *,
    calculation_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the generic flow-matching timestep embedding."""

    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim not in (1, 2):
        raise ValueError("time is expected to have shape (batch,) or (batch, sequence)")

    fraction = torch.linspace(
        0.0,
        1.0,
        dimension // 2,
        dtype=calculation_dtype,
        device=time.device,
    )
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * torch.pi
    if time.ndim == 1:
        sin_input = scaling_factor[None, :] * time.to(dtype=calculation_dtype)[:, None]
        return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    sin_input = scaling_factor[None, None, :] * time.to(dtype=calculation_dtype)[..., None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)


def _linear_fp32(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Keep continuous action boundary projections numerically stable."""

    inputs = hidden_states.float()
    weight, bias = layer.weight, layer.bias
    if weight.dtype == torch.float32 and (bias is None or bias.dtype == torch.float32):
        return layer(inputs)
    return F.linear(inputs, weight.float(), bias.float() if bias is not None else None)


def _is_und_context(data) -> bool:
    return hasattr(data, "get") and data.get("inputs_embeds") is not None and data.get("position_ids") is not None



class LayerwiseFlowMatchingGenerator(FlowMatchingInferenceMixin, nn.Module):
    config_class = FlowmatchingGeneratorConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: FlowmatchingGeneratorConfig):
        super().__init__()
        self.config = config
        if config.flow_randomness not in {"sample_seed", "process_rng"}:
            raise ValueError("flow_randomness must be sample_seed or process_rng")
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.num_timestep_buckets = config.num_timestep_buckets

        self.generator_model: nn.Module | None = None
        self.generator_memory: TTTGeneratorMemory | None = None
        self.state_proj: nn.Linear | None = None
        self.action_in_proj: nn.Linear | None = None
        self.action_time_mlp_in: nn.Linear | None = None
        self.action_time_mlp_out: nn.Linear | None = None
        self.adarms_proj: nn.ModuleList | None = None
        self.adarms_input_proj: nn.ModuleList | None = None
        self.adarms_post_proj: nn.ModuleList | None = None
        self.adarms_final_proj: nn.Linear | None = None
        self.action_out_proj: nn.Linear | None = None
        self.und_hidden_size: int | None = None
        self.generator_hidden_size: int | None = None
        self.gradient_checkpointing = False
        self.prefix_gradient_checkpointing: bool | None = None
        self._prefix_checkpoint_skip_layers: frozenset[int] = frozenset()
        self.gradient_checkpointing_kwargs = {"use_reentrant": False}
        # Inference compilation is a process-local deployment choice.  Keep the
        # compiled callable outside checkpoint/config state and leave eager
        # execution as the default so training and dynamic prefix-guidance
        # paths are unchanged.
        self._compiled_read_suffix = None
        initialize_flow_matching_state(self)
        self.__dict__["_und_model"] = None
        self.__dict__["_decoder_adapter"] = None

        self.tune_projector = bool(getattr(config, "tune_projector", True))
        self.tune_diffusion_model = bool(getattr(config, "tune_diffusion_model", True))

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict | None = None,
        *,
        prefix: bool | None = None,
        suffix: bool = True,
    ) -> None:
        if suffix and self.generator_memory is not None and (gradient_checkpointing_kwargs or {}).get("use_reentrant", False):
            raise ValueError("Generator memory requires non-reentrant gradient checkpointing")
        self.gradient_checkpointing = suffix
        self.prefix_gradient_checkpointing = prefix
        self.gradient_checkpointing_kwargs = {
            "use_reentrant": False,
            **(gradient_checkpointing_kwargs or {}),
        }

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        self.prefix_gradient_checkpointing = None
        self._prefix_checkpoint_skip_layers = frozenset()

    def configure_prefix_checkpointing(self, skip_layers: tuple[int, ...]) -> None:
        if skip_layers:
            execution = normalize_training_attention_execution(getattr(self.config, "training_attention_execution", None))
            if execution != "split":
                raise ValueError("gradient_checkpointing_prefix_skip_layers requires split attention execution")
            if not self._checkpoint_prefix():
                raise ValueError("gradient_checkpointing_prefix_skip_layers requires understander checkpointing")
            layer_count = len(self._decoder().layers(self._ensure_bound()))
            if any(type(index) is not int or not 0 <= index < layer_count for index in skip_layers):
                raise ValueError(f"gradient_checkpointing_prefix_skip_layers expects layer indices in [0, {layer_count})")
        self._prefix_checkpoint_skip_layers = frozenset(skip_layers)

    def _checkpoint_prefix(self) -> bool:
        if self.prefix_gradient_checkpointing is None:
            return self.gradient_checkpointing
        return self.prefix_gradient_checkpointing

    def configure_generator_memory(self, config: object) -> None:
        """Install optional memory after the decoder has established its dimensions."""
        config = normalize_generator_memory_config(config)
        if self.generator_memory is not None and self.generator_memory.config != config:
            raise ValueError("generator memory cannot be reconfigured with different settings")
        if config["type"] == "none":
            return
        self._ensure_bound()
        decoder = self._decoder()
        layers = list(decoder.layers(self.generator_model))
        if not layers or any(decoder.is_linear_attention_layer(layer) for layer in layers):
            raise ValueError("TTT generator memory requires full-attention generator layers")
        if self.gradient_checkpointing and self.gradient_checkpointing_kwargs.get("use_reentrant", False):
            raise ValueError("Generator memory requires non-reentrant gradient checkpointing")
        if self._compiled_read_suffix is not None:
            raise ValueError("TTT generator memory does not support inference compilation")
        if self.generator_memory is not None:
            if (
                len(self.generator_memory.layers) != len(layers)
                or self.generator_memory.layers[0].hidden_size != self.generator_hidden_size
            ):
                raise ValueError("generator memory dimensions no longer match the bound decoder")
            return
        reference = self.action_in_proj.weight
        self.generator_memory = TTTGeneratorMemory(
            config,
            num_layers=len(layers),
            hidden_size=int(self.generator_hidden_size),
            initializer_std=float(getattr(getattr(self.generator_model, "config", None), "initializer_range", 0.02)),
            device=reference.device,
            dtype=reference.dtype,
        )

    def initial_fast_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> GeneratorMemoryState:
        if self.generator_memory is None:
            raise RuntimeError("initial_fast_state requires generator memory")
        return self.generator_memory.initial_state(batch_size, device=device)

    def _new_memory_context(self, **kwargs) -> GeneratorMemoryContext:
        if self.generator_memory is None:
            raise RuntimeError("memory state requires configured generator memory")
        mask = kwargs.get("action_dimension_mask")
        expected_shape = (int(self.config.action_horizon), int(self.config.action_dim))
        if mask is not None and (
            not isinstance(mask, torch.Tensor) or mask.ndim != 3 or tuple(mask.shape[1:]) != expected_shape
        ):
            raise ValueError(f"action_dimension_mask must match the model action shape {expected_shape}")
        return self.generator_memory.new_context(**kwargs)

    def _maybe_checkpoint(self, function, *inputs, memory_context=None, layer_idx=None, enabled=None):
        """Checkpoint one decoder execution unit."""

        if enabled is None:
            enabled = self.gradient_checkpointing
        if not (self.training and enabled):
            if memory_context is not None:
                return function(*inputs, _memory_context=memory_context)
            return function(*inputs)
        if memory_context is not None:
            return memory_context.checkpoint_layer(
                lambda context, *values: function(*values, _memory_context=context),
                *inputs,
                layer_idx=layer_idx,
            )
        return checkpoint(
            function,
            *inputs,
            use_reentrant=bool(self.gradient_checkpointing_kwargs.get("use_reentrant", False)),
            preserve_rng_state=False,
        )

    def _adarms_layout(self) -> str:
        layout = normalize_adarms_layout(getattr(self.config, "adarms_layout", None))
        self.config.adarms_layout = layout
        return layout

    def _use_split_adarms(self) -> bool:
        return self._adarms_layout() == ADARMS_LAYOUT_SPLIT_PER_NORM

    def _mot_attention_selection(self) -> OperatorSelection:
        ops = getattr(self.config, "operators", None) or {}
        return normalize_optional_operator_selection("mot_attention", ops.get("mot_attention"), default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)

    def _joint_training_attention(self) -> bool:
        return (
            normalize_training_attention_execution(getattr(self.config, "training_attention_execution", None))
            in JOINT_TRAINING_ATTENTION_EXECUTIONS
        )

    def _validate_joint_attention(self) -> None:
        if (
            self.training
            and (self.gradient_checkpointing or self._checkpoint_prefix())
            and self.gradient_checkpointing_kwargs.get("use_reentrant", False)
        ):
            raise ValueError(
                "training_attention_execution='joint' requires checkpoint use_reentrant=False; "
                "reentrant checkpointing materializes gradients for unused prefix outputs"
            )
        if not self._use_split_adarms():
            raise ValueError("training_attention_execution='joint' requires adarms_layout='split_per_norm'")
        if knowledge_insulation_enabled(self.config):
            raise ValueError("training_attention_execution='joint' requires knowledge_insulation=False")
        if self.generator_memory is not None:
            raise ValueError("training_attention_execution='joint' does not support generator memory")
        if self._mot_attention_selection() == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
            raise ValueError(
                "training_attention_execution='joint' requires "
                "qk_softmax_fp32/torch_eager or scaled_dot_product/torch_sdpa attention"
            )
        decoder = self._decoder()
        for layer in (*decoder.layers(self._ensure_bound()), *decoder.layers(self.generator_model)):
            if decoder.is_linear_attention_layer(layer):
                raise ValueError("training_attention_execution='joint' requires full attention at every layer")
            attention = decoder._required_attr(layer, decoder.self_attn_path)
            if getattr(attention, "sliding_window", None) is not None:
                raise ValueError("training_attention_execution='joint' does not support sliding-window attention")
            for owner in (attention, getattr(attention, "config", None)):
                if getattr(owner, "attn_logit_softcapping", None) is not None:
                    raise ValueError("training_attention_execution='joint' does not support attention softcapping")

    def _joint_attention(
        self,
        prefix_layer: nn.Module,
        suffix_layer: nn.Module,
        prefix_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        suffix_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        full_mask: torch.Tensor | SDPAMask,
        *,
        joint_rotary_embeddings=None,
    ) -> torch.Tensor:
        """One attention graph shares K/V cotangent accumulation across both streams."""
        decoder = self._decoder()
        for prefix, suffix in zip(prefix_qkv, suffix_qkv, strict=True):
            if prefix.shape[:2] != suffix.shape[:2] or prefix.shape[3:] != suffix.shape[3:]:
                raise ValueError("Joint attention requires matching batch, head counts and head dimensions")
            if prefix.dtype != suffix.dtype or prefix.device != suffix.device:
                raise ValueError("Joint attention requires matching stream dtypes and devices")
        groups = decoder.num_key_value_groups(prefix_layer)
        if groups != decoder.num_key_value_groups(suffix_layer):
            raise ValueError("Joint attention requires matching key/value groups")
        scales = [getattr(getattr(layer, "self_attn", None), "scaling", None) for layer in (prefix_layer, suffix_layer)]
        scales = [prefix_qkv[0].shape[-1] ** -0.5 if scale is None else float(scale) for scale in scales]
        if scales[0] != scales[1]:
            raise ValueError("Joint attention requires matching query scales")
        query, key, value = [torch.cat(pair, dim=2) for pair in zip(prefix_qkv, suffix_qkv, strict=True)]
        if joint_rotary_embeddings is not None:
            query, key = decoder.apply_rotary(prefix_layer, query, key, joint_rotary_embeddings)
        return mot_attention_bhsd(
            query,
            key,
            value,
            full_mask,
            num_key_value_groups=groups,
            query_scale=scales[0],
            mot_attention=self._mot_attention_selection(),
        )

    def configure_inference_compilation(self, mode: str = "none") -> dict[str, str]:
        """Prepare an optional compiled suffix for fixed-shape inference.

        The prefix encoder remains eager because it owns mutable KV-cache
        containers and model-family dispatch.  Only the tensor-only suffix is
        compiled, after the ``BatchFeature`` boundary has been normalized by
        the inference loop.  This keeps compilation opt-in and process-local;
        it never changes checkpoint state or the training path.
        """

        mode = str(mode).strip().lower()
        if self.generator_memory is not None and mode != "none":
            raise ValueError("TTT generator memory does not support inference compilation")
        if mode not in {"none", "default", "reduce-overhead"}:
            raise ValueError(f"inference.compile_mode must be one of none, default, reduce-overhead; got {mode!r}")
        if mode == "none":
            self._compiled_read_suffix = None
            return {"compile_mode": mode}
        if self.training:
            raise ValueError("Inference compilation cannot be enabled while the flow model is training")
        if int(getattr(self.config, "rtc_training_max_delay_steps", 0) or 0) > 0:
            raise ValueError(
                "Inference compilation is disabled for RTC-trained flow models; "
                "prefix guidance has dynamic control flow"
            )
        self._ensure_bound()
        compile_fn = getattr(torch, "compile", None)
        if not callable(compile_fn):
            raise RuntimeError("inference compilation requires a torch build with torch.compile")
        # ``torch.compile`` is lazy: loading the server remains cheap and the
        # first fixed-shape request pays the one-time graph compilation cost.
        self._compiled_read_suffix = compile_fn(
            self._read_suffix,
            fullgraph=True,
            dynamic=False,
            mode=mode,
        )
        return {"compile_mode": mode}

    def _prepare_pi_inputs(
        self,
        und_context: BatchFeature,
        gen_tokens: torch.Tensor | None = None,
    ) -> tuple[BatchFeature, torch.Tensor | None]:
        """Normalize stream tensors to the active generic runtime compute dtype."""

        inputs_embeds = und_context["inputs_embeds"]
        compute_dtype = resolve_runtime_compute_dtype(
            inputs_embeds,
            module=getattr(self, "generator_model", None),
        )
        prepared = BatchFeature(dict(und_context))
        prepared["inputs_embeds"] = inputs_embeds.to(dtype=compute_dtype)
        deepstack = und_context.get("deepstack_visual_embeds")
        if deepstack is not None:
            prepared["deepstack_visual_embeds"] = [
                value.to(device=inputs_embeds.device, dtype=compute_dtype) for value in deepstack
            ]
        if gen_tokens is not None:
            gen_tokens = gen_tokens.to(dtype=compute_dtype)
        return prepared, gen_tokens

    def _project_action_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.action_out_proj is None:
            raise RuntimeError("LayerwiseFlowMatchingGenerator is not initialized. bind_vlm(...) must run first.")
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return _linear_fp32(self.action_out_proj, hidden_states)

    def _project_adarms(self, layer: nn.Linear, condition: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=condition.device.type, enabled=False):
            return _linear_fp32(layer, condition)

    def _suffix_attention(
        self,
        layer: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Read prefix KV and suffix KV with the shared Pi-like path."""

        decoder = self._decoder()
        return mot_attention_bhsd(
            query,
            key,
            value,
            attention_mask,
            num_key_value_groups=decoder.num_key_value_groups(layer),
            query_scale=getattr(getattr(layer, "self_attn", None), "scaling", None),
            mot_attention=self._mot_attention_selection(),
        )

    def _prefix_attention_selection(self) -> OperatorSelection:
        ops = getattr(self.config, "operators", None) or {}
        explicit = normalize_optional_operator_selection("prefix_attention", ops.get("prefix_attention"), default=ATTENTION_PROVIDER_DEFAULT_INHERIT)
        if explicit != ATTENTION_PROVIDER_DEFAULT_INHERIT:
            return explicit
        decoder_adapter = self.__dict__.get("_decoder_adapter")
        config = getattr(getattr(decoder_adapter, "und_model", None), "config", None)
        if config is not None:
            implementation = getattr(config, "_attn_implementation", None)
            if implementation is None:
                implementation = getattr(config, "_attn_implementation_internal", None)
            if isinstance(implementation, dict):
                implementation = implementation.get("text_config", implementation.get("", None))
            normalized = str(implementation or "").strip().lower().replace("-", "_")
            if normalized == "eager":
                return ATTENTION_POSTSCALED_FP32_EAGER
            if normalized == "sdpa":
                return ATTENTION_SCALED_DOT_PRODUCT_SDPA
            if normalized == "flash_attention_2":
                return ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2
        return self._mot_attention_selection()

    def _prefix_attention(
        self,
        layer: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        implementation = self._prefix_attention_selection()
        decoder = self._decoder()
        return ATTENTION.resolve(implementation)(
            query,
            key,
            value,
            attention_mask,
            num_key_value_groups=decoder.num_key_value_groups(layer),
            query_scale=getattr(getattr(layer, "self_attn", None), "scaling", None),
        ).output

    def _prefix_suffix_attention(
        self,
        prefix_layer: nn.Module,
        suffix_layer: nn.Module,
        prefix_query: torch.Tensor,
        suffix_query: torch.Tensor,
        prefix_key: torch.Tensor,
        prefix_value: torch.Tensor,
        suffix_key: torch.Tensor,
        suffix_value: torch.Tensor,
        full_mask: torch.Tensor,
        prefix_length: int,
    ) -> torch.Tensor:
        """Run both diagnostic query roles through the same Pi-like attention path."""

        if full_mask.ndim == 4:
            full_mask = full_mask[:, 0]
        suffix_mask = full_mask[:, prefix_length:, :]
        prefix_mask = full_mask[:, :prefix_length, :prefix_length]
        prefix_output = self._prefix_attention(
            prefix_layer,
            prefix_query,
            prefix_key,
            prefix_value,
            prefix_mask,
        )
        suffix_output = self._suffix_attention(
            suffix_layer,
            suffix_query,
            torch.cat([prefix_key, suffix_key], dim=2),
            torch.cat([prefix_value, suffix_value], dim=2),
            suffix_mask,
        )
        if prefix_output.shape[2] != suffix_output.shape[2]:
            raise ValueError(
                "Pi prefix/suffix diagnostic attention requires matching query head counts; "
                f"got {prefix_output.shape[2]} and {suffix_output.shape[2]}"
            )
        return torch.cat([prefix_output, suffix_output], dim=1)

    def validate_layout_modules(self) -> None:
        """Fail fast when the configured adaRMS layout and modules disagree."""
        if self.generator_model is None:
            return
        if self._use_split_adarms():
            required = {
                "adarms_input_proj": self.adarms_input_proj,
                "adarms_post_proj": self.adarms_post_proj,
                "adarms_final_proj": self.adarms_final_proj,
            }
        else:
            required = {"adarms_proj": self.adarms_proj}
        missing = [name for name, module in required.items() if module is None]
        if missing:
            raise RuntimeError(
                "adarms_layout does not match the initialized generator modules: "
                f"layout={self.config.adarms_layout!r}, missing={missing}. "
                "Re-export or load a checkpoint built with the same adarms_layout."
            )

    @staticmethod
    def _replace_module(root: nn.Module, path: str, module: nn.Module) -> None:
        parent = root
        parts = path.split(".")
        for attr in parts[:-1]:
            parent = getattr(parent, attr)
        setattr(parent, parts[-1], module)

    @staticmethod
    def _norm_eps(module: nn.Module | None, fallback: float = 1e-6) -> float:
        if module is None:
            return float(fallback)
        for attr in ("variance_epsilon", "eps", "epsilon"):
            value = getattr(module, attr, None)
            if value is not None:
                return float(value)
        return float(fallback)

    def _materialize_layout_modules(self, decoder_adapter) -> None:
        if not self._use_split_adarms() or self.generator_model is None:
            return
        for layer in decoder_adapter.layers(self.generator_model):
            input_norm = decoder_adapter._required_attr(layer, decoder_adapter.input_norm_path)
            post_norm = decoder_adapter._required_attr(layer, decoder_adapter.post_attention_norm_path)
            self._replace_module(
                layer,
                decoder_adapter.input_norm_path,
                ParameterFreeRMSNorm(eps=self._norm_eps(input_norm, self._split_norm_eps(layer))),
            )
            self._replace_module(
                layer,
                decoder_adapter.post_attention_norm_path,
                ParameterFreeRMSNorm(eps=self._norm_eps(post_norm, self._split_norm_eps(layer))),
            )
        final_norm = decoder_adapter._required_attr(self.generator_model, decoder_adapter.final_norm_path)
        self._replace_module(
            self.generator_model,
            decoder_adapter.final_norm_path,
            ParameterFreeRMSNorm(eps=self._norm_eps(final_norm, self._split_norm_eps(self.generator_model))),
        )

    def bind_vlm(self, vlm_model, refresh_generator: bool = False, decoder_adapter=None) -> None:
        if decoder_adapter is None:
            decoder_adapter = build_understander_backend(None).create_layer_aligned_decoder_adapter(vlm_model)
        und_model = decoder_adapter.und_model
        self.__dict__["_decoder_adapter"] = decoder_adapter
        self.__dict__["_und_model"] = und_model
        self._prefix_has_adapters = hasattr(vlm_model, "peft_config")
        if bool(getattr(decoder_adapter, "requires_causal_understander", False)):
            self.config.vlm_und_causal = True
        if self.generator_model is None or refresh_generator:
            self.generator_model = decoder_adapter.create_generator_model(
                self.config,
                existing_generator=self.generator_model,
                refresh_generator=refresh_generator,
            )
        und_hidden_size = decoder_adapter.hidden_size(und_model)
        for und_layer, gen_layer in zip(
            decoder_adapter.layers(und_model), decoder_adapter.layers(self.generator_model), strict=True
        ):
            if decoder_adapter.is_linear_attention_layer(und_layer) and not decoder_adapter.is_linear_attention_layer(
                gen_layer
            ):
                configure_understander_condition_kv(
                    decoder_adapter._required_attr(gen_layer, decoder_adapter.self_attn_path),
                    hidden_size=und_hidden_size,
                    key_proj=decoder_adapter._required_attr(gen_layer, decoder_adapter.k_proj_path),
                    value_proj=decoder_adapter._required_attr(gen_layer, decoder_adapter.v_proj_path),
                )
        self._materialize_layout_modules(decoder_adapter)

        if (
            self.state_proj is None
            or self.action_in_proj is None
            or self.action_time_mlp_in is None
            or self.action_time_mlp_out is None
            or self.action_out_proj is None
        ):
            und_h = decoder_adapter.hidden_size(und_model)
            gen_h = decoder_adapter.hidden_size(self.generator_model)  # may differ from und
            self.und_hidden_size = und_h
            self.generator_hidden_size = gen_h
            self.state_proj = nn.Linear(self.config.max_state_dim, gen_h)
            self.action_in_proj = nn.Linear(self.config.action_dim, gen_h)
            # adaRMS time path: sinusoidal(gen_h) → mlp → adarms_cond[B, gen_h]
            self.action_time_mlp_in = nn.Linear(gen_h, gen_h)
            self.action_time_mlp_out = nn.Linear(gen_h, gen_h)
            # adaRMS time path: either fused per layer or split by norm site.
            # zeros init → generator starts as identity (gate=0 ⇒ sublayer output gated off)
            num_gen_layers = len(decoder_adapter.layers(self.generator_model))
            if self._use_split_adarms():
                self.adarms_input_proj = nn.ModuleList([nn.Linear(gen_h, 3 * gen_h) for _ in range(num_gen_layers)])
                self.adarms_post_proj = nn.ModuleList([nn.Linear(gen_h, 3 * gen_h) for _ in range(num_gen_layers)])
                self.adarms_final_proj = nn.Linear(gen_h, 3 * gen_h)
                for proj in list(self.adarms_input_proj) + list(self.adarms_post_proj) + [self.adarms_final_proj]:
                    nn.init.zeros_(proj.weight)
                    nn.init.zeros_(proj.bias)
            else:
                self.adarms_proj = nn.ModuleList([nn.Linear(gen_h, 6 * gen_h) for _ in range(num_gen_layers)])
                for proj in self.adarms_proj:
                    nn.init.zeros_(proj.weight)
                    nn.init.zeros_(proj.bias)
            self.action_out_proj = nn.Linear(gen_h, self.config.action_dim)

        self.validate_layout_modules()

        # Route und/gen layer forward through layer.__call__ so FSDP hooks fire.
        # Done before HF Trainer's accelerator.prepare wraps the model.
        if getattr(decoder_adapter, "supports_fsdp_layer_forward", False):
            install_decoder_call_boundary(decoder_adapter.layers(und_model))
            install_decoder_call_boundary(decoder_adapter.layers(self.generator_model))

    def _ensure_bound(self):
        und_model = self.__dict__.get("_und_model")
        decoder_adapter = self.__dict__.get("_decoder_adapter")
        if und_model is None or decoder_adapter is None or self.generator_model is None:
            raise RuntimeError(
                "LayerwiseFlowMatchingGenerator is not bound to a VLM backend. Call bind_vlm(...) first."
            )
        return und_model

    def _decoder(self):
        decoder_adapter = self.__dict__.get("_decoder_adapter")
        if decoder_adapter is None:
            raise RuntimeError(
                "LayerwiseFlowMatchingGenerator is not bound to a VLM decoder adapter. Call bind_vlm(...) first."
            )
        return decoder_adapter

    def _get_und_context(self, condition: BatchFeature) -> BatchFeature:
        und_context = condition.get("pi_und_context")
        if not _is_und_context(und_context):
            und_context = condition.get("nav_embeddings")
        if not _is_und_context(und_context):
            raise ValueError(
                "generator_core='action_flow' expects packed VLM understanding context, not final hidden states."
            )
        if isinstance(und_context, BatchFeature):
            return und_context
        return BatchFeature(und_context)

    def _vlm_und_causal(self) -> bool:
        decoder_adapter = self.__dict__.get("_decoder_adapter")
        if bool(getattr(decoder_adapter, "requires_causal_understander", False)):
            return True
        return bool(getattr(self.config, "vlm_und_causal", False))

    @staticmethod
    def _get_und_ar_mask(condition: BatchFeature) -> torch.Tensor | None:
        return condition.get("und_ar_mask")

    def _compute_qkv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        adarms_scale: torch.Tensor | None = None,
        adarms_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._decoder().compute_qkv(
            layer,
            hidden_states,
            position_embeddings,
            adarms_scale=adarms_scale,
            adarms_shift=adarms_shift,
        )

    @staticmethod
    def _align_adarms_term(
        term: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if term.ndim == 2:
            return term[:, None, :]
        if term.ndim != 3 or term.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                "adaRMS modulation must have shape [B, C] or match hidden states "
                f"[B, L, C]; got modulation={tuple(term.shape)}, "
                f"hidden_states={tuple(hidden_states.shape)}"
            )
        return term

    @staticmethod
    def _apply_split_adarms(
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        *,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift, gate = modulation.chunk(3, dim=-1)
        scale = LayerwiseFlowMatchingGenerator._align_adarms_term(scale, hidden_states)
        shift = LayerwiseFlowMatchingGenerator._align_adarms_term(shift, hidden_states)
        gate = LayerwiseFlowMatchingGenerator._align_adarms_term(gate, hidden_states)
        normed = _rms_norm_no_affine_f32(hidden_states, eps)
        normed = normed * (1.0 + scale.float()) + shift.float()
        # FP32 modulation weights must not promote the residual activation.
        return normed.to(hidden_states.dtype), gate.to(hidden_states.dtype)

    def _split_norm_eps(self, layer_or_model: nn.Module) -> float:
        cfg = getattr(layer_or_model, "config", None)
        if cfg is None and hasattr(layer_or_model, "self_attn"):
            cfg = getattr(getattr(layer_or_model, "self_attn"), "config", None)
        return float(getattr(cfg, "rms_norm_eps", 1e-6))

    def _split_gen_final_norm(self, gen_hidden: torch.Tensor, adarms_cond: torch.Tensor) -> torch.Tensor:
        if self.adarms_final_proj is None:
            raise RuntimeError(
                "adarms_layout='split_per_norm' requires adarms_final_proj. Re-bind or re-export the model."
            )
        modulation = self._project_adarms(self.adarms_final_proj, adarms_cond)
        normalized, _ = self._apply_split_adarms(
            gen_hidden,
            modulation,
            eps=self._split_norm_eps(self.generator_model),
        )
        return normalized

    def _fused_adarms_chunks(self, layer_idx: int, adarms_cond: torch.Tensor):
        if self.adarms_proj is None:
            raise RuntimeError("adarms_layout='fused_per_layer' requires adarms_proj. Re-bind or re-export the model.")
        return self._project_adarms(self.adarms_proj[layer_idx], adarms_cond).chunk(6, dim=-1)

    def _apply_und_deepstack(
        self,
        hidden_states: torch.Tensor,
        ds_indices: torch.Tensor | None,
        ds_embed: torch.Tensor | None,
    ) -> torch.Tensor:
        if ds_indices is None or ds_embed is None:
            return hidden_states
        # Row indices are prepared once from the final [batch, sequence] mask.
        # Keep the empty selection in the graph so empty DeepStack inputs still
        # receive their original zero gradients instead of becoming unused.
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).clone()
        selected = flat_hidden.index_select(0, ds_indices) + ds_embed
        flat_hidden.index_copy_(0, ds_indices, selected)
        return flat_hidden.reshape_as(hidden_states)

    def _und_only_mask(self, und_pad_mask: torch.Tensor) -> torch.Tensor:
        return und_pad_mask[:, None, :] & und_pad_mask[:, :, None]

    @staticmethod
    def _understander_attention_mask(und_context: BatchFeature) -> torch.Tensor | None:
        mask = und_context.get("understander_attention_mask")
        if mask is None:
            return None
        expected = (
            int(und_context["und_pad_mask"].shape[0]),
            int(und_context["und_pad_mask"].shape[1]),
            int(und_context["und_pad_mask"].shape[1]),
        )
        if tuple(mask.shape) != expected:
            raise ValueError(
                "understander_attention_mask must have shape [B, U, U], "
                f"got {tuple(mask.shape)} for expected={expected}"
            )
        return mask.to(device=und_context["und_pad_mask"].device, dtype=torch.bool)

    def _compute_und_offset(self, und_context: BatchFeature) -> torch.Tensor:
        position_ids = und_context["position_ids"]
        und_pad_mask = und_context["und_pad_mask"]
        if position_ids.ndim == 3:
            masked_positions = position_ids.masked_fill(~und_pad_mask.unsqueeze(0), -1)
            return masked_positions.amax(dim=(0, 2)).to(dtype=torch.long) + 1
        if position_ids.ndim == 2:
            masked_positions = position_ids.masked_fill(~und_pad_mask, -1)
            return masked_positions.amax(dim=1).to(dtype=torch.long) + 1
        raise ValueError(f"Unsupported und position_ids shape: {tuple(position_ids.shape)}")

    def _build_gen_position_ids(self, und_context: BatchFeature, gen_len: int) -> torch.Tensor:
        und_offset = self._compute_und_offset(und_context)
        seq = torch.arange(gen_len, device=und_offset.device, dtype=torch.long)[None, :]
        gen_position_ids = und_offset[:, None] + seq
        und_position_ids = und_context["position_ids"]
        if und_position_ids.ndim == 3:
            return gen_position_ids.unsqueeze(0).expand(und_position_ids.shape[0], -1, -1)
        if und_position_ids.ndim == 2:
            return gen_position_ids
        raise ValueError(f"Unsupported und position_ids shape: {tuple(und_position_ids.shape)}")

    def _build_action_gen(
        self, noisy_actions: torch.Tensor, t_continuous: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.action_in_proj is None or self.action_time_mlp_in is None or self.action_time_mlp_out is None:
            raise RuntimeError("LayerwiseFlowMatchingGenerator is not initialized. bind_vlm(...) must run first.")

        # Continuous action projection and the sinusoidal/time-MLP/adaRMS
        # conditioning path run in FP32 (matching OpenPI PyTorch), while
        # action_features enters the decoder in action_dtype and
        # _apply_split_adarms casts modulated hidden states/gates back to
        # activation dtype.
        action_dtype = self.action_in_proj.weight.dtype
        with torch.autocast(device_type=noisy_actions.device.type, enabled=False):
            action_features = _linear_fp32(self.action_in_proj, noisy_actions).to(dtype=action_dtype)
            time_embedding = create_sinusoidal_pos_embedding(
                t_continuous,
                dimension=action_features.shape[-1],
                min_period=4e-3,
                max_period=4.0,
                calculation_dtype=torch.float32,
            )
            time_hidden = F.silu(_linear_fp32(self.action_time_mlp_in, time_embedding))
            adarms_cond = F.silu(_linear_fp32(self.action_time_mlp_out, time_hidden))
        if adarms_cond.ndim == 3 and uses_gen_state(getattr(self.config, "state_input_mode", "gen")):
            # The state token is not part of the RTC action prefix. Its denoising
            # condition follows the postfix timestep, which is always the last row.
            adarms_cond = torch.cat([adarms_cond[:, -1:, :], adarms_cond], dim=1)
        return action_features, adarms_cond

    def _prepare_action_gen_input(
        self,
        noisy_actions: torch.Tensor,
        *,
        generator_memory_context: object | None,
    ) -> torch.Tensor:
        if self.generator_memory is not None:
            return self.generator_memory.prepare_action_input(noisy_actions, generator_memory_context)
        return noisy_actions

    def _generator_prefix_tokens(
        self,
        action_features: torch.Tensor,
        *,
        generator_memory_context: object | None,
    ) -> torch.Tensor:
        if self.generator_memory is not None:
            return self.generator_memory.prefix_tokens(action_features, generator_memory_context)
        return action_features.new_empty((action_features.shape[0], 0, action_features.shape[-1]))

    def _select_action_hidden(
        self,
        generator_hidden: torch.Tensor,
        *,
        action_token_count: int,
        generator_memory_context: object | None,
    ) -> torch.Tensor:
        del generator_memory_context
        if action_token_count <= 0 or action_token_count > generator_hidden.shape[1]:
            raise ValueError(
                "action_token_count must select a non-empty suffix of generator_hidden: "
                f"count={action_token_count}, tokens={generator_hidden.shape[1]}"
            )
        return generator_hidden[:, -action_token_count:, :]

    def _post_attention_generator_hidden(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        token_mask: torch.Tensor,
        generator_memory_context: object | None,
    ) -> torch.Tensor:
        if self.generator_memory is not None:
            return self.generator_memory.after_attention(
                hidden_states,
                layer_idx,
                token_mask=token_mask,
                context=generator_memory_context,
            )
        return hidden_states

    def _build_gen_tokens(
        self,
        und_context: BatchFeature,
        state: torch.Tensor,
        action_features: torch.Tensor,
        *,
        generator_memory_context: object | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.state_proj is None:
            raise RuntimeError("LayerwiseFlowMatchingGenerator is not initialized. bind_vlm(...) must run first.")

        prefix_tokens = self._generator_prefix_tokens(
            action_features,
            generator_memory_context=generator_memory_context,
        )
        token_parts = [prefix_tokens]
        if uses_gen_state(getattr(self.config, "state_input_mode", "gen")):
            if state.dtype != self.state_proj.weight.dtype:
                state = state.to(dtype=self.state_proj.weight.dtype)
            state_token = self.state_proj(state[:, -1:, :])
            token_parts.append(state_token)
        token_parts.append(action_features)
        gen_tokens = torch.cat(token_parts, dim=1)
        gen_input_mask = torch.ones(gen_tokens.shape[:2], dtype=torch.bool, device=gen_tokens.device)
        if self.generator_memory is not None:
            self.generator_memory.mask_tokens(
                gen_input_mask,
                state_token_count=int(uses_gen_state(getattr(self.config, "state_input_mode", "gen"))),
                context=generator_memory_context,
            )
        gen_position_ids = self._build_gen_position_ids(und_context, gen_tokens.shape[1])
        return gen_tokens, gen_input_mask, gen_position_ids

    def _append_to_und_context(self, und_context: BatchFeature, extra_embeds: torch.Tensor) -> BatchFeature:
        """Append extra token embeddings to und_context (inputs_embeds, und_pad_mask, position_ids).

        Args:
            und_context: existing und BatchFeature
            extra_embeds: [B, N, H] embeddings to append
        Returns:
            new BatchFeature with extra_embeds appended
        """
        old_embeds = und_context["inputs_embeds"]  # [B, L, H]
        B, L, H = old_embeds.shape
        N = extra_embeds.shape[1]

        new_embeds = torch.cat([old_embeds, extra_embeds.to(dtype=old_embeds.dtype, device=old_embeds.device)], dim=1)

        old_pad = und_context["und_pad_mask"]  # [B, L]
        extra_pad = torch.ones(B, N, dtype=old_pad.dtype, device=old_pad.device)
        new_pad = torch.cat([old_pad, extra_pad], dim=1)  # [B, L+N]

        old_pos = und_context["position_ids"]
        if old_pos.ndim == 3:
            max_pos = old_pos.amax(dim=2, keepdim=True)
            extra_pos = max_pos + torch.arange(1, N + 1, device=old_pos.device, dtype=old_pos.dtype).view(1, 1, N)
            new_pos = torch.cat([old_pos, extra_pos], dim=2)
        elif old_pos.ndim == 2:
            max_pos = old_pos.amax(dim=1, keepdim=True)
            extra_pos = max_pos + torch.arange(1, N + 1, device=old_pos.device, dtype=old_pos.dtype).view(1, N)
            new_pos = torch.cat([old_pos, extra_pos], dim=1)
        else:
            raise ValueError(f"Unsupported und position_ids shape: {tuple(old_pos.shape)}")

        result = BatchFeature(dict(und_context))
        result["inputs_embeds"] = new_embeds
        result["und_pad_mask"] = new_pad
        result["position_ids"] = new_pos
        return result

    def _full_und_layer_body(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        ds_indices: torch.Tensor | None,
        ds_embed: torch.Tensor | None,
        return_hidden: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Emit prefix KV and advance the hidden state when it has a consumer."""

        decoder = self._decoder()
        if not return_hidden:
            return hidden_states, decoder.compute_kv(layer, hidden_states, position_embeddings)
        residual = hidden_states
        query, key, value = self._compute_qkv(layer, hidden_states, position_embeddings)
        attn_output = self._prefix_attention(
            layer,
            query,
            key,
            value,
            attention_mask,
        )
        attn_output = attn_output.reshape(hidden_states.shape[0], hidden_states.shape[1], -1)
        hidden_states, normed_post_attn = decoder.post_attention_residual_norm(
            layer,
            residual,
            decoder.attention_output(layer, attn_output),
        )
        hidden_states = hidden_states + decoder.mlp(layer, normed_post_attn)
        hidden_states = self._apply_und_deepstack(hidden_states, ds_indices, ds_embed)
        return hidden_states, (key, value)

    def _run_prefix_suffix_layer(
        self,
        und_layer: nn.Module,
        gen_layer: nn.Module,
        und_hidden: torch.Tensor,
        gen_hidden: torch.Tensor,
        layer_idx: int,
        ds_embed_layer: torch.Tensor | None,
        *,
        adarms_cond: torch.Tensor,
        und_position_embeddings,
        gen_position_embeddings,
        full_mask: torch.Tensor,
        und_len: int,
        ds_indices: torch.Tensor | None,
        generator_memory_context: object | None = None,
        generator_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one diagnostic prefix/suffix block with the canonical ordering."""

        if full_mask.ndim == 4:
            full_mask = full_mask[:, 0]
        prefix_mask = full_mask[:, :und_len, :und_len]
        suffix_mask = full_mask[:, und_len:, :]
        und_hidden, und_kv = self._full_und_layer_body(
            und_layer,
            und_hidden,
            position_embeddings=und_position_embeddings,
            attention_mask=prefix_mask,
            ds_indices=ds_indices,
            ds_embed=ds_embed_layer,
        )
        gen_hidden = self._conditioned_gen_layer_body(
            gen_layer,
            gen_hidden,
            und_kv,
            layer_idx,
            adarms_cond=adarms_cond,
            gen_position_embeddings=gen_position_embeddings,
            attention_mask=suffix_mask,
            generator_memory_context=generator_memory_context,
            generator_token_mask=generator_token_mask,
        )
        return und_hidden, gen_hidden

    def _joint_prefix_suffix_layer(
        self,
        und_layer: nn.Module,
        gen_layer: nn.Module,
        und_hidden: torch.Tensor,
        gen_hidden: torch.Tensor,
        layer_idx: int,
        *,
        adarms_cond: torch.Tensor,
        und_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        gen_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        full_mask: torch.Tensor | SDPAMask,
        ds_indices: torch.Tensor | None = None,
        ds_embed: torch.Tensor | None = None,
        joint_rotary_embeddings=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-attention split-AdaRMS block, with a shared attention backward graph."""
        decoder = self._decoder()
        join_rotary = joint_rotary_embeddings is not None
        if join_rotary:
            prefix_qkv = decoder.compute_qkv(und_layer, und_hidden, und_position_embeddings, rotate=False)
        else:
            prefix_qkv = self._compute_qkv(und_layer, und_hidden, und_position_embeddings)
        gen_normed, gate_attn = self._apply_split_adarms(
            gen_hidden,
            self._project_adarms(self.adarms_input_proj[layer_idx], adarms_cond),
            eps=self._split_norm_eps(gen_layer),
        )
        if join_rotary:
            suffix_qkv = decoder.compute_qkv_from_normed(gen_layer, gen_normed, gen_position_embeddings, rotate=False)
        else:
            suffix_qkv = decoder.compute_qkv_from_normed(gen_layer, gen_normed, gen_position_embeddings)
        if join_rotary and not decoder.can_join_rotary_tensors(
            und_layer,
            *prefix_qkv[:2],
            *suffix_qkv[:2],
        ):
            prefix_qkv = (*decoder.apply_rotary(und_layer, *prefix_qkv[:2], und_position_embeddings), prefix_qkv[2])
            suffix_qkv = (*decoder.apply_rotary(gen_layer, *suffix_qkv[:2], gen_position_embeddings), suffix_qkv[2])
            join_rotary = False
        if join_rotary:
            attended = self._joint_attention(
                und_layer,
                gen_layer,
                prefix_qkv,
                suffix_qkv,
                full_mask,
                joint_rotary_embeddings=joint_rotary_embeddings,
            )
        else:
            attended = self._joint_attention(und_layer, gen_layer, prefix_qkv, suffix_qkv, full_mask)
        prefix_length = und_hidden.shape[1]
        prefix_output = attended[:, :prefix_length].reshape(*und_hidden.shape[:2], -1)
        suffix_output = attended[:, prefix_length:].reshape(*gen_hidden.shape[:2], -1)
        und_hidden, und_post_normed = decoder.post_attention_residual_norm(
            und_layer,
            und_hidden,
            decoder.attention_output(und_layer, prefix_output),
        )
        und_hidden = und_hidden + decoder.mlp(und_layer, und_post_normed)
        und_hidden = self._apply_und_deepstack(und_hidden, ds_indices, ds_embed)
        gen_hidden = self._split_gen_layer_output(
            gen_layer,
            gen_hidden,
            suffix_output,
            gate_attn,
            layer_idx,
            adarms_cond=adarms_cond,
        )
        return und_hidden, gen_hidden

    def _linear_und_layer_body(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        ds_indices: torch.Tensor | None,
        ds_embed: torch.Tensor | None,
    ) -> torch.Tensor:
        decoder = self._decoder()
        residual = hidden_states
        normed = decoder._required_attr(layer, decoder.input_norm_path)(hidden_states)
        token_mixer = decoder.linear_attention(layer, normed, attention_mask=attention_mask)
        hidden_states = residual + token_mixer
        hidden_states = hidden_states + decoder.mlp(
            layer,
            decoder.post_attention_norm(layer, hidden_states),
        )
        return self._apply_und_deepstack(hidden_states, ds_indices, ds_embed)

    def _conditioned_linear_und_layer_body(
        self,
        und_layer: nn.Module,
        condition_layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ds_indices: torch.Tensor | None,
        ds_embed: torch.Tensor | None,
        insulate_action_gradients: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run a linear understander layer and expose generator-side condition K/V."""

        decoder = self._decoder()
        residual = hidden_states
        normed = decoder._required_attr(und_layer, decoder.input_norm_path)(hidden_states)
        condition_input = normed.detach() if insulate_action_gradients else normed
        condition_kv = decoder.compute_condition_kv_from_normed(
            condition_layer,
            condition_input,
            position_embeddings,
        )
        token_mixer = decoder.linear_attention(und_layer, normed, attention_mask=attention_mask)
        hidden_states = residual + token_mixer
        hidden_states = hidden_states + decoder.mlp(
            und_layer,
            decoder.post_attention_norm(und_layer, hidden_states),
        )
        hidden_states = self._apply_und_deepstack(hidden_states, ds_indices, ds_embed)
        return hidden_states, condition_kv

    def _linear_gen_layer_body(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        adarms_cond: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        decoder = self._decoder()
        residual = hidden_states
        if self._use_split_adarms():
            if self.adarms_input_proj is None or self.adarms_post_proj is None:
                raise RuntimeError("adarms_layout='split_per_norm' requires split adarms projections.")
            normed, gate_attn = self._apply_split_adarms(
                hidden_states,
                self._project_adarms(self.adarms_input_proj[layer_idx], adarms_cond),
                eps=self._split_norm_eps(layer),
            )
        else:
            scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn = self._fused_adarms_chunks(
                layer_idx,
                adarms_cond,
            )
            normed = decoder._required_attr(layer, decoder.input_norm_path)(hidden_states)
            scale_attn = self._align_adarms_term(scale_attn, hidden_states)
            shift_attn = self._align_adarms_term(shift_attn, hidden_states)
            normed = (normed.float() * (1 + scale_attn.float()) + shift_attn.float()).to(hidden_states.dtype)

        token_mixer = decoder.linear_attention(layer, normed, attention_mask=attention_mask)
        gate_attn = self._align_adarms_term(gate_attn, hidden_states).to(hidden_states.dtype)
        hidden_states = residual + gate_attn * token_mixer
        residual = hidden_states
        if self._use_split_adarms():
            normed, gate_ffn = self._apply_split_adarms(
                hidden_states,
                self._project_adarms(self.adarms_post_proj[layer_idx], adarms_cond),
                eps=self._split_norm_eps(layer),
            )
            return residual + gate_ffn * decoder.split_adarms_mlp_output(layer, normed)

        normed = decoder.post_attention_norm(layer, hidden_states)
        scale_ffn = self._align_adarms_term(scale_ffn, hidden_states)
        shift_ffn = self._align_adarms_term(shift_ffn, hidden_states)
        gate_ffn = self._align_adarms_term(gate_ffn, hidden_states).to(hidden_states.dtype)
        normed = (normed.float() * (1 + scale_ffn.float()) + shift_ffn.float()).to(hidden_states.dtype)
        return residual + gate_ffn * decoder.mlp(layer, normed)

    def _conditioned_gen_layer_body(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        und_kv: tuple[torch.Tensor, torch.Tensor],
        layer_idx: int,
        *,
        adarms_cond: torch.Tensor,
        gen_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        generator_memory_context: object | None = None,
        generator_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one full-attention generator layer over understander and generator K/V."""

        decoder = self._decoder()
        gen_residual = hidden_states
        use_split_adarms = self._use_split_adarms()
        if use_split_adarms:
            if self.adarms_input_proj is None or self.adarms_post_proj is None:
                raise RuntimeError("adarms_layout='split_per_norm' requires split adarms projections.")
            gen_normed, gate_attn = self._apply_split_adarms(
                hidden_states,
                self._project_adarms(self.adarms_input_proj[layer_idx], adarms_cond),
                eps=self._split_norm_eps(layer),
            )
            scale_attn = shift_attn = None
            scale_ffn = shift_ffn = gate_ffn_fused = None
        else:
            scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn_fused = self._fused_adarms_chunks(
                layer_idx,
                adarms_cond,
            )
            gen_normed = hidden_states

        if use_split_adarms:
            q_gen, k_gen, v_gen = decoder.compute_qkv_from_normed(
                layer,
                gen_normed,
                gen_position_embeddings,
            )
        else:
            q_gen, k_gen, v_gen = self._compute_qkv(
                layer,
                gen_normed,
                gen_position_embeddings,
                adarms_scale=scale_attn,
                adarms_shift=shift_attn,
            )

        und_k, und_v = und_kv
        attn_output = self._suffix_attention(
            layer,
            q_gen,
            torch.cat([und_k, k_gen], dim=2),
            torch.cat([und_v, v_gen], dim=2),
            attention_mask,
        )
        attn_output = attn_output.reshape(hidden_states.shape[0], hidden_states.shape[1], -1)

        if use_split_adarms:
            return self._split_gen_layer_output(
                layer,
                gen_residual,
                attn_output,
                gate_attn,
                layer_idx,
                adarms_cond=adarms_cond,
                generator_memory_context=generator_memory_context,
                generator_token_mask=generator_token_mask,
            )

        gate_attn = self._align_adarms_term(gate_attn, hidden_states).to(hidden_states.dtype)
        scale_ffn = self._align_adarms_term(scale_ffn, hidden_states)
        shift_ffn = self._align_adarms_term(shift_ffn, hidden_states)
        gate_ffn_fused = self._align_adarms_term(gate_ffn_fused, hidden_states).to(hidden_states.dtype)
        output = self._gated_residual(gen_residual, decoder.attention_output(layer, attn_output), gate_attn)
        output = self._post_attention_generator_hidden(
            output,
            layer_idx,
            token_mask=generator_token_mask,
            generator_memory_context=generator_memory_context,
        )
        pre_ffn = decoder.post_attention_norm(layer, output)
        pre_ffn = (pre_ffn.float() * (1 + scale_ffn.float()) + shift_ffn.float()).to(output.dtype)
        return self._gated_residual(output, decoder.mlp(layer, pre_ffn), gate_ffn_fused)

    def _gated_residual(
        self,
        residual: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        from enactive.modeling.ops.arithmetic_spec import GATED_RESIDUAL_EAGER
        from enactive.modeling.ops.arithmetic import GATED_RESIDUAL

        ops = getattr(self.config, "operators", None) or {}
        selection = normalize_optional_operator_selection("gated_residual", ops.get("gated_residual"), default=GATED_RESIDUAL_EAGER)
        return GATED_RESIDUAL.resolve(selection)(residual, value, gate)

    def _split_gen_layer_output(
        self,
        layer: nn.Module,
        residual: torch.Tensor,
        attn_output: torch.Tensor,
        gate_attn: torch.Tensor,
        layer_idx: int,
        *,
        adarms_cond: torch.Tensor,
        generator_memory_context: object | None = None,
        generator_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shared residual and FFN arithmetic for split and joint attention execution."""
        decoder = self._decoder()
        output = self._gated_residual(residual, decoder.split_adarms_attention_output(layer, attn_output), gate_attn)
        output = self._post_attention_generator_hidden(
            output,
            layer_idx,
            token_mask=generator_token_mask,
            generator_memory_context=generator_memory_context,
        )
        pre_ffn, gate_ffn = self._apply_split_adarms(
            output,
            self._project_adarms(self.adarms_post_proj[layer_idx], adarms_cond),
            eps=self._split_norm_eps(layer),
        )
        return self._gated_residual(output, decoder.split_adarms_mlp_output(layer, pre_ffn), gate_ffn)

    def _conditioned_gen_attention_weights(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        und_kv: tuple[torch.Tensor, torch.Tensor],
        layer_idx: int,
        *,
        adarms_cond: torch.Tensor,
        gen_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute analysis-only generator attention without changing layer output."""

        decoder = self._decoder()
        if self._use_split_adarms():
            if self.adarms_input_proj is None:
                raise RuntimeError("adarms_layout='split_per_norm' requires split adarms projections.")
            gen_normed, _ = self._apply_split_adarms(
                hidden_states,
                self._project_adarms(self.adarms_input_proj[layer_idx], adarms_cond),
                eps=self._split_norm_eps(layer),
            )
            q_gen, k_gen, _ = decoder.compute_qkv_from_normed(
                layer,
                gen_normed,
                gen_position_embeddings,
            )
        else:
            scale_attn, shift_attn, *_ = self._fused_adarms_chunks(
                layer_idx,
                adarms_cond,
            )
            q_gen, k_gen, _ = self._compute_qkv(
                layer,
                hidden_states,
                gen_position_embeddings,
                adarms_scale=scale_attn,
                adarms_shift=shift_attn,
            )

        und_k, _ = und_kv
        groups = decoder.num_key_value_groups(layer)
        key = repeat_kv_heads(torch.cat([und_k, k_gen], dim=2), groups)
        scaling = getattr(getattr(layer, "self_attn", None), "scaling", None)
        if scaling is None:
            scaling = q_gen.shape[-1] ** -0.5
        scores = torch.matmul(
            (q_gen * float(scaling)).float(),
            key.transpose(-2, -1).float(),
        )
        if attention_mask is not None:
            scores = scores.masked_fill(
                ~attention_mask[:, None, :, :],
                torch.finfo(scores.dtype).min,
            )
        return torch.softmax(scores, dim=-1, dtype=torch.float32).detach().cpu()

    def _run_joint_prefix_suffix(
        self,
        und_context: BatchFeature,
        gen_tokens: torch.Tensor,
        gen_input_mask: torch.Tensor,
        gen_position_ids: torch.Tensor,
        adarms_cond: torch.Tensor,
        *,
        return_und_hidden: bool = False,
        und_ar_mask: torch.Tensor | None = None,
        gen_block_threshold: int | torch.Tensor = 1,
        generator_memory_context: object | None = None,
        _inputs_normalized: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Layer-interleaved loss forward; cached inference deliberately has its own split graph."""
        self._validate_joint_attention()
        if generator_memory_context is not None:
            raise ValueError("Joint training attention does not support generator memory contexts")
        if not _inputs_normalized:
            und_context, gen_tokens = self._prepare_pi_inputs(und_context, gen_tokens)
        gen_hidden = gen_tokens
        decoder = self._decoder()
        und_model = self._ensure_bound()
        und_hidden = und_context["inputs_embeds"]
        und_pad_mask = und_context["und_pad_mask"]
        und_mask = self._understander_attention_mask(und_context)
        if und_mask is None:
            if self._vlm_und_causal():
                und_mask = make_attn_mask(und_pad_mask, torch.ones_like(und_pad_mask))
            elif und_ar_mask is not None:
                und_mask = make_attn_mask(und_pad_mask, und_ar_mask.clamp(max=1))
            else:
                und_mask = self._und_only_mask(und_pad_mask)
        gen_ar = torch.zeros_like(gen_input_mask)
        gen_ar[:, 0] = 1
        gen_mask = make_attn_mask(gen_input_mask, gen_ar)
        suffix_mask = build_mot_generator_attention_mask(
            und_len=und_hidden.shape[1],
            gen_len=gen_hidden.shape[1],
            und_ar_mask=und_ar_mask,
            und_pad_mask=und_pad_mask,
            gen_attn_mask=gen_mask,
            gen_block_threshold=gen_block_threshold,
            device=gen_hidden.device,
        )
        if suffix_mask is None:
            suffix_mask = torch.cat((und_pad_mask[:, None].expand(-1, gen_hidden.shape[1], -1), gen_mask), dim=-1)
        prefix_mask = F.pad(und_mask, (0, gen_hidden.shape[1]), value=False)
        full_mask = torch.cat((prefix_mask, suffix_mask), dim=1)
        if self._mot_attention_selection() == ATTENTION_SCALED_DOT_PRODUCT_SDPA:
            full_mask = SDPAMask(full_mask)
        und_positions = decoder.rotary_embeddings(und_model, und_hidden, und_context["position_ids"])
        gen_positions = decoder.rotary_embeddings(self.generator_model, gen_hidden, gen_position_ids)
        layer_pairs = tuple(zip(decoder.layers(und_model), decoder.layers(self.generator_model), strict=True))
        joint_positions = decoder.join_rotary_embeddings(
            und_positions,
            gen_positions,
            layer_pairs=layer_pairs,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        ds_embeds = und_context.get("deepstack_visual_embeds")
        ds_indices = und_context.get("deepstack_visual_pos_masks", und_context.get("visual_pos_masks"))
        if ds_embeds and ds_indices is not None:
            ds_indices = torch.nonzero(ds_indices.to(und_hidden.device).reshape(-1), as_tuple=False).flatten()
            ds_embeds = [value.to(device=und_hidden.device, dtype=und_hidden.dtype) for value in ds_embeds]
        else:
            ds_indices = ds_embeds = None
        use_layer_call = bool(getattr(decoder, "supports_fsdp_layer_forward", False))
        for index, (und_layer, gen_layer) in enumerate(layer_pairs):
            ds_embed = ds_embeds[index] if ds_embeds is not None and index < len(ds_embeds) else None

            def step(prefix, suffix, condition, deepstack, _und=und_layer, _gen=gen_layer, _index=index):
                def body(current_und, current_gen, prefix_hidden, suffix_hidden):
                    return self._joint_prefix_suffix_layer(
                        current_und,
                        current_gen,
                        prefix_hidden,
                        suffix_hidden,
                        _index,
                        adarms_cond=condition,
                        und_position_embeddings=und_positions,
                        gen_position_embeddings=gen_positions,
                        full_mask=full_mask,
                        ds_indices=ds_indices,
                        ds_embed=deepstack,
                        joint_rotary_embeddings=joint_positions,
                    )

                if not use_layer_call:
                    return body(_und, _gen, prefix, suffix)

                def prefix_body(current_und, prefix_hidden):
                    def suffix_body(current_gen, suffix_hidden):
                        return body(current_und, current_gen, prefix_hidden, suffix_hidden)

                    return call_decoder_layer(_gen, suffix, suffix_body, position_embeddings=gen_positions)

                return call_decoder_layer(_und, prefix, prefix_body, position_embeddings=und_positions)

            und_hidden, gen_hidden = self._maybe_checkpoint(
                step,
                und_hidden,
                gen_hidden,
                adarms_cond,
                ds_embed,
                enabled=self.gradient_checkpointing or self._checkpoint_prefix(),
            )
        gen_output = self._split_gen_final_norm(gen_hidden, adarms_cond)
        if return_und_hidden:
            return gen_output, decoder.final_norm(und_model, und_hidden)
        return gen_output

    def _run_prefix_suffix(
        self,
        und_context: BatchFeature,
        gen_tokens: torch.Tensor,
        gen_input_mask: torch.Tensor,
        gen_position_ids: torch.Tensor,
        adarms_cond: torch.Tensor,
        return_und_hidden: bool = False,
        und_ar_mask: torch.Tensor | None = None,
        gen_block_threshold: int | torch.Tensor = 1,
        generator_memory_context: object | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the configured loss-forward topology.

        Split execution uses an ephemeral prefix cache. Joint execution shares
        each layer's attention graph. Rollout uses the cache stages directly.
        """
        if self._joint_training_attention():
            return self._run_joint_prefix_suffix(
                und_context,
                gen_tokens,
                gen_input_mask,
                gen_position_ids,
                adarms_cond,
                return_und_hidden=return_und_hidden,
                und_ar_mask=und_ar_mask,
                gen_block_threshold=gen_block_threshold,
                generator_memory_context=generator_memory_context,
            )
        prepared_context, prepared_gen_tokens = self._prepare_pi_inputs(
            und_context,
            gen_tokens,
        )
        record_tensor_diagnostic("prefix_tokens_0", prepared_context["inputs_embeds"][0])
        record_tensor_diagnostic("suffix_tokens_0", prepared_gen_tokens[0])
        record_tensor_diagnostic("adarms_cond_0", adarms_cond[0])

        und_cache, und_output, fa2_unmasked_eligible = self._encode_prefix(
            prepared_context,
            und_ar_mask=und_ar_mask,
            return_hidden=return_und_hidden,
            insulate_action_gradients=False,
        )
        gen_output = self._read_suffix(
            und_context=prepared_context,
            und_cache=und_cache,
            gen_tokens=prepared_gen_tokens,
            gen_input_mask=gen_input_mask,
            gen_position_ids=gen_position_ids,
            adarms_cond=adarms_cond,
            fa2_unmasked_eligible=fa2_unmasked_eligible,
            und_ar_mask=und_ar_mask,
            gen_block_threshold=gen_block_threshold,
            generator_memory_context=generator_memory_context,
        )
        record_tensor_diagnostic("suffix_out_0", gen_output[0])
        if return_und_hidden:
            record_tensor_diagnostic("prefix_out_0", und_output[0])
            return gen_output, und_output
        return gen_output

    def _encode_prefix(
        self,
        und_context: BatchFeature,
        und_ar_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        insulate_action_gradients: bool = False,
    ) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor] | None],
        torch.Tensor | None,
        bool,
    ]:
        """Encode the prefix into per-layer KV for the suffix reader.

        Understander-owned cache entries are detached. Hybrid decoders may
        project detached understander states with generator-owned K/V layers;
        those projected cache entries remain trainable by the action loss.

        The final result marks whether this cache can be consumed without an
        attention mask by the batch-1 FlashAttention2 generator path. The cache
        producer owns this decision because it knows whether padding was
        removed; consumers must not infer it from cache tensor shapes.
        """
        und_model = self._ensure_bound()
        und_context, _ = self._prepare_pi_inputs(und_context)
        decoder = self._decoder()
        und_hidden = und_context["inputs_embeds"]
        und_pad_mask = und_context["und_pad_mask"]
        understander_attention_mask = self._understander_attention_mask(und_context)
        vlm_und_causal = self._vlm_und_causal()
        if understander_attention_mask is not None:
            und_mask = understander_attention_mask
        elif vlm_und_causal:
            und_ar = torch.ones_like(und_pad_mask)
            und_mask = make_attn_mask(und_pad_mask, und_ar)
        elif und_ar_mask is not None:
            # GigaBrain-style: P(0)=bidir, CoT(1)=causal, F(2→clamp→1)=causal
            und_mask = make_attn_mask(und_pad_mask, und_ar_mask.clamp(max=1))
        else:
            und_mask = self._und_only_mask(und_pad_mask)
        fa2_unmasked_eligible = False
        und_position_ids = und_context["position_ids"]
        if (
            self._mot_attention_selection() == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2
            and not vlm_und_causal
            and und_ar_mask is None
            and understander_attention_mask is None
            and und_hidden.shape[0] == 1
            and not return_hidden
        ):
            compact_indices = torch.nonzero(und_pad_mask[0], as_tuple=False).flatten()
            und_hidden = und_hidden.index_select(1, compact_indices)
            if und_position_ids.ndim == 2:
                und_position_ids = und_position_ids.index_select(1, compact_indices)
            elif und_position_ids.ndim == 3:
                und_position_ids = und_position_ids.index_select(2, compact_indices)
            else:
                raise ValueError(f"Unsupported und position_ids shape: {tuple(und_position_ids.shape)}")
            und_pad_mask = torch.ones(
                und_hidden.shape[:2],
                dtype=torch.bool,
                device=und_hidden.device,
            )
            und_mask = None
            fa2_unmasked_eligible = True
        und_position_embeddings = decoder.rotary_embeddings(und_model, und_hidden, und_position_ids)

        if (
            self._use_split_adarms()
            and not bool(getattr(decoder, "supports_hybrid_attention", False))
            and und_ar_mask is None
            and not self._vlm_und_causal()
            and normalize_optional_operator_selection("prefix_attention", (getattr(self.config, "operators", None) or {}).get("prefix_attention"), default=ATTENTION_PROVIDER_DEFAULT_INHERIT) == ATTENTION_PROVIDER_DEFAULT_INHERIT
            and self._mot_attention_selection() != ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2
            and und_context.get("deepstack_visual_embeds") is None
            and und_context.get("visual_pos_masks") is None
            and not self.training
        ):
            attention_mask = torch.where(und_mask[:, None, :, :], 0.0, -2.3819763e38)
            outputs = und_model.forward(
                inputs_embeds=und_hidden,
                attention_mask=attention_mask,
                position_ids=und_context["position_ids"],
                past_key_values=None,
                use_cache=True,
            )
            und_cache = [(k, v) for k, v in outputs.past_key_values]
            if insulate_action_gradients:
                und_cache = detach_kv_cache(und_cache)
            und_output = outputs.last_hidden_state if return_hidden else None
            return und_cache, und_output, fa2_unmasked_eligible

        # P2: Pre-process deepstack embeds
        _ds_embeds_raw = und_context.get("deepstack_visual_embeds")
        _ds_indices_raw = und_context.get("deepstack_visual_pos_masks", und_context.get("visual_pos_masks"))
        if _ds_embeds_raw and _ds_indices_raw is not None:
            _ds_indices = _ds_indices_raw.to(device=und_hidden.device)
            if fa2_unmasked_eligible:
                _ds_indices = _ds_indices.index_select(_ds_indices.ndim - 1, compact_indices)
            _ds_indices = torch.nonzero(_ds_indices.reshape(-1), as_tuple=False).flatten()
            _ds_embeds = [e.to(device=und_hidden.device, dtype=und_hidden.dtype) for e in _ds_embeds_raw]
        else:
            _ds_indices = None
            _ds_embeds = None

        if und_mask is not None and self._prefix_attention_selection() == ATTENTION_SCALED_DOT_PRODUCT_SDPA:
            und_mask = SDPAMask(und_mask)

        und_cache = []
        use_layer_call = bool(getattr(decoder, "supports_fsdp_layer_forward", False))

        def _finalize_cache_entry(cache_entry, *, detach: bool = insulate_action_gradients):
            if cache_entry is None:
                return None
            return detach_kv_cache(cache_entry) if detach else cache_entry

        und_layers = decoder.layers(und_model)
        checkpoint_prefix_enabled = self._checkpoint_prefix()
        for layer_idx, (und_layer, gen_layer) in enumerate(
            zip(und_layers, decoder.layers(self.generator_model), strict=True)
        ):
            checkpoint_prefix = checkpoint_prefix_enabled and layer_idx not in self._prefix_checkpoint_skip_layers
            ds_embed_layer = _ds_embeds[layer_idx] if _ds_embeds is not None and layer_idx < len(_ds_embeds) else None

            if decoder.is_linear_attention_layer(und_layer):
                if not decoder.is_linear_attention_layer(gen_layer):
                    if use_layer_call:

                        def _conditioned_step(
                            current_hidden,
                            _und_layer=und_layer,
                            _gen_layer=gen_layer,
                            _mask=und_pad_mask,
                            _pos=und_position_embeddings,
                            _dsi=_ds_indices,
                            _dse=ds_embed_layer,
                        ):
                            def _under_body(current_und_layer, under_hidden):
                                def _gen_body(current_gen_layer, _ignored_hidden):
                                    return self._conditioned_linear_und_layer_body(
                                        current_und_layer,
                                        current_gen_layer,
                                        under_hidden,
                                        attention_mask=_mask,
                                        position_embeddings=_pos,
                                        ds_indices=_dsi,
                                        ds_embed=_dse,
                                        insulate_action_gradients=insulate_action_gradients,
                                    )

                                return call_decoder_layer(
                                    _gen_layer,
                                    under_hidden,
                                    _gen_body,
                                    position_embeddings=_pos,
                                )

                            return call_decoder_layer(
                                _und_layer,
                                current_hidden,
                                _under_body,
                            )

                        und_hidden, condition_kv = self._maybe_checkpoint(
                            _conditioned_step,
                            und_hidden,
                            enabled=checkpoint_prefix,
                        )
                    else:

                        def _conditioned_step(
                            current_hidden,
                            _und_layer=und_layer,
                            _gen_layer=gen_layer,
                            _dsi=_ds_indices,
                            _dse=ds_embed_layer,
                        ):
                            return self._conditioned_linear_und_layer_body(
                                _und_layer,
                                _gen_layer,
                                current_hidden,
                                attention_mask=und_pad_mask,
                                position_embeddings=und_position_embeddings,
                                ds_indices=_dsi,
                                ds_embed=_dse,
                                insulate_action_gradients=insulate_action_gradients,
                            )

                        und_hidden, condition_kv = self._maybe_checkpoint(
                            _conditioned_step,
                            und_hidden,
                            enabled=checkpoint_prefix,
                        )
                    # This projection belongs to the generator and must keep its
                    # action-loss gradient under Knowledge Insulation.
                    und_cache.append(_finalize_cache_entry(condition_kv, detach=False))
                    continue

                if use_layer_call:

                    def _linear_und_step_with_checkpoint(
                        current_hidden,
                        _layer=und_layer,
                        _mask=und_pad_mask,
                        _dsi=_ds_indices,
                        _dse=ds_embed_layer,
                    ):
                        def _body(current_layer, layer_hidden):
                            return self._linear_und_layer_body(
                                current_layer,
                                layer_hidden,
                                attention_mask=_mask,
                                ds_indices=_dsi,
                                ds_embed=_dse,
                            )

                        return call_decoder_layer(_layer, current_hidden, _body)

                    und_hidden = self._maybe_checkpoint(
                        _linear_und_step_with_checkpoint,
                        und_hidden,
                        enabled=checkpoint_prefix,
                    )
                else:

                    def _linear_und_step_with_checkpoint(
                        current_hidden,
                        _layer=und_layer,
                        _dsi=_ds_indices,
                        _dse=ds_embed_layer,
                    ):
                        return self._linear_und_layer_body(
                            _layer,
                            current_hidden,
                            attention_mask=und_pad_mask,
                            ds_indices=_dsi,
                            ds_embed=_dse,
                        )

                    und_hidden = self._maybe_checkpoint(
                        _linear_und_step_with_checkpoint,
                        und_hidden,
                        enabled=checkpoint_prefix,
                    )
                und_cache.append(None)
                continue

            need_hidden = (
                not self.training or return_hidden or self._prefix_has_adapters or layer_idx + 1 < len(und_layers)
            )
            if use_layer_call:

                def _und_step(
                    current_layer,
                    layer_hidden,
                    _pos=und_position_embeddings,
                    _attn_mask=und_mask,
                    _dsi=_ds_indices,
                    _dse=ds_embed_layer,
                    _need_hidden=need_hidden,
                ):
                    return self._full_und_layer_body(
                        current_layer,
                        layer_hidden,
                        position_embeddings=_pos,
                        attention_mask=_attn_mask,
                        ds_indices=_dsi,
                        ds_embed=_dse,
                        return_hidden=_need_hidden,
                    )

                def _full_und_step_with_checkpoint(
                    current_hidden,
                    _layer=und_layer,
                    _body=_und_step,
                    _pos=und_position_embeddings,
                ):
                    return call_decoder_layer(
                        _layer,
                        current_hidden,
                        _body,
                        position_embeddings=_pos,
                    )

                und_hidden, cache_entry = self._maybe_checkpoint(
                    _full_und_step_with_checkpoint,
                    und_hidden,
                    enabled=checkpoint_prefix,
                )
                und_cache.append(_finalize_cache_entry(cache_entry))
            else:

                def _full_und_step_with_checkpoint(
                    current_hidden,
                    _layer=und_layer,
                    _pos=und_position_embeddings,
                    _mask=und_mask,
                    _dsi=_ds_indices,
                    _dse=ds_embed_layer,
                    _need_hidden=need_hidden,
                ):
                    return self._full_und_layer_body(
                        _layer,
                        current_hidden,
                        position_embeddings=_pos,
                        attention_mask=_mask,
                        ds_indices=_dsi,
                        ds_embed=_dse,
                        return_hidden=_need_hidden,
                    )

                und_hidden, cache_entry = self._maybe_checkpoint(
                    _full_und_step_with_checkpoint,
                    und_hidden,
                    enabled=checkpoint_prefix,
                )
                und_cache.append(_finalize_cache_entry(cache_entry))

        und_output = decoder.final_norm(und_model, und_hidden) if return_hidden else None
        return und_cache, und_output, fa2_unmasked_eligible

    def _read_suffix(
        self,
        und_context: BatchFeature,
        und_cache,
        gen_tokens: torch.Tensor,
        gen_input_mask: torch.Tensor,
        gen_position_ids: torch.Tensor,
        adarms_cond: torch.Tensor,
        *,
        fa2_unmasked_eligible: bool,
        und_ar_mask: torch.Tensor | None = None,
        gen_block_threshold: int | torch.Tensor = 1,
        attention_capture_layers: set[int] | None = None,
        attention_weights: dict[int, torch.Tensor] | None = None,
        _inputs_normalized: bool = False,
        generator_memory_context: object | None = None,
    ) -> torch.Tensor:
        """Read the encoded prefix KV with the action suffix."""

        if (attention_capture_layers is None) != (attention_weights is None):
            raise ValueError("attention_capture_layers and attention_weights must be provided together")
        self._ensure_bound()
        if not _inputs_normalized:
            und_context, gen_tokens = self._prepare_pi_inputs(und_context, gen_tokens)
        decoder = self._decoder()
        und_pad_mask = und_context["und_pad_mask"]
        gen_hidden = gen_tokens

        if (
            adarms_cond.ndim == 3
            and generator_memory_context is not None
            and not generator_memory_context.memory_bypass
        ):
            # Registers, like state tokens, use the unconditioned postfix time;
            # only the known action prefix receives the RTC zero-time condition.
            count = self.generator_memory.register_tokens.shape[0]
            adarms_cond = torch.cat([adarms_cond[:, -1:, :].expand(-1, count, -1), adarms_cond], dim=1)

        # Match training: gen is bidirectional (parallel denoising), only position 0 is block boundary.
        gen_ar = torch.zeros_like(gen_input_mask)
        gen_ar[:, 0] = 1
        gen_attn_mask = make_attn_mask(gen_input_mask, gen_ar)
        full_mask = build_mot_generator_attention_mask(
            und_len=und_pad_mask.shape[1],
            gen_len=gen_tokens.shape[1],
            und_ar_mask=und_ar_mask,
            und_pad_mask=und_pad_mask,
            gen_attn_mask=gen_attn_mask,
            gen_block_threshold=gen_block_threshold,
            device=gen_tokens.device,
        )
        if full_mask is None:
            full_mask = torch.cat(
                [
                    und_pad_mask[:, None, :].expand(-1, gen_tokens.shape[1], -1),
                    gen_attn_mask,
                ],
                dim=-1,
            )
        layer_attention_mask = full_mask
        if fa2_unmasked_eligible and generator_memory_context is None:
            if self._mot_attention_selection() != ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
                raise ValueError(
                    "fa2_unmasked_eligible requires "
                    "operators.mot_attention=scaled_dot_product/flash_attention_2"
                )
            if gen_tokens.shape[0] != 1 or und_ar_mask is not None:
                raise ValueError("fa2_unmasked_eligible requires batch_size=1 and und_ar_mask=None")
            # _encode_prefix has already removed padding once per layer. This
            # is also valid when the original prefix had no padding, where cache
            # length equality cannot reveal eligibility.
            layer_attention_mask = None
        gen_position_embeddings = decoder.rotary_embeddings(self.generator_model, gen_tokens, gen_position_ids)
        prepared_attention_mask = layer_attention_mask
        if (
            layer_attention_mask is not None
            and self._mot_attention_selection() == ATTENTION_SCALED_DOT_PRODUCT_SDPA
        ):
            prepared_attention_mask = SDPAMask(layer_attention_mask)

        use_layer_call = bool(getattr(decoder, "supports_fsdp_layer_forward", False))

        for layer_idx, (gen_layer, cache_entry) in enumerate(
            zip(decoder.layers(self.generator_model), und_cache, strict=True)
        ):
            if decoder.is_linear_attention_layer(gen_layer):
                if attention_capture_layers is not None and layer_idx in attention_capture_layers:
                    raise ValueError(f"attention capture does not support linear generator layer {layer_idx}")
                if cache_entry is not None:
                    raise RuntimeError(f"Hybrid Pi linear layer {layer_idx} received an unexpected KV cache")
                if use_layer_call:

                    def _linear_gen_step_with_checkpoint(
                        current_hidden,
                        _layer=gen_layer,
                        _idx=layer_idx,
                        _mask=gen_input_mask,
                    ):
                        def _body(current_layer, layer_hidden):
                            return self._linear_gen_layer_body(
                                current_layer,
                                layer_hidden,
                                _idx,
                                adarms_cond=adarms_cond,
                                attention_mask=_mask,
                            )

                        return call_decoder_layer(_layer, current_hidden, _body)

                    gen_hidden = self._maybe_checkpoint(
                        _linear_gen_step_with_checkpoint,
                        gen_hidden,
                    )
                else:

                    def _linear_gen_step_with_checkpoint(
                        current_hidden,
                        _layer=gen_layer,
                        _idx=layer_idx,
                    ):
                        return self._linear_gen_layer_body(
                            _layer,
                            current_hidden,
                            _idx,
                            adarms_cond=adarms_cond,
                            attention_mask=gen_input_mask,
                        )

                    gen_hidden = self._maybe_checkpoint(
                        _linear_gen_step_with_checkpoint,
                        gen_hidden,
                    )
                continue
            if cache_entry is None:
                raise RuntimeError(f"Hybrid Pi full-attention layer {layer_idx} is missing its KV cache")
            und_k, und_v = cache_entry
            if attention_capture_layers is not None and layer_idx in attention_capture_layers:
                attention_weights[layer_idx] = self._conditioned_gen_attention_weights(
                    gen_layer,
                    gen_hidden,
                    (und_k, und_v),
                    layer_idx,
                    adarms_cond=adarms_cond,
                    gen_position_embeddings=gen_position_embeddings,
                    attention_mask=layer_attention_mask,
                )
            if use_layer_call:

                def _gen_step_with_checkpoint(
                    current_hidden,
                    _layer=gen_layer,
                    _prefix_k=und_k,
                    _prefix_v=und_v,
                    _idx=layer_idx,
                    _pos=gen_position_embeddings,
                    _mask=prepared_attention_mask,
                    _memory_context=None,
                ):
                    def _body(current_layer, layer_hidden):
                        return self._conditioned_gen_layer_body(
                            current_layer,
                            layer_hidden,
                            (_prefix_k, _prefix_v),
                            _idx,
                            adarms_cond=adarms_cond,
                            gen_position_embeddings=_pos,
                            attention_mask=_mask,
                            generator_memory_context=_memory_context,
                            generator_token_mask=gen_input_mask,
                        )

                    return call_decoder_layer(
                        _layer,
                        current_hidden,
                        _body,
                        position_embeddings=_pos,
                    )

                gen_hidden = self._maybe_checkpoint(
                    _gen_step_with_checkpoint,
                    gen_hidden,
                    memory_context=generator_memory_context,
                    layer_idx=layer_idx,
                )
            else:

                def _gen_step_with_checkpoint(
                    current_hidden,
                    _layer=gen_layer,
                    _prefix_k=und_k,
                    _prefix_v=und_v,
                    _idx=layer_idx,
                    _pos=gen_position_embeddings,
                    _mask=prepared_attention_mask,
                    _memory_context=None,
                ):
                    return self._conditioned_gen_layer_body(
                        _layer,
                        current_hidden,
                        (_prefix_k, _prefix_v),
                        _idx,
                        adarms_cond=adarms_cond,
                        gen_position_embeddings=_pos,
                        attention_mask=_mask,
                        generator_memory_context=_memory_context,
                        generator_token_mask=gen_input_mask,
                    )

                gen_hidden = self._maybe_checkpoint(
                    _gen_step_with_checkpoint,
                    gen_hidden,
                    memory_context=generator_memory_context,
                    layer_idx=layer_idx,
                )

        if self._use_split_adarms():
            return self._split_gen_final_norm(gen_hidden, adarms_cond)
        return decoder.final_norm(self.generator_model, gen_hidden)

    def _duplicate_und_context(self, und_context: BatchFeature) -> BatchFeature:
        position_ids = und_context["position_ids"]
        if position_ids.ndim == 3:
            duplicated_position_ids = torch.cat([position_ids, position_ids], dim=1)
        elif position_ids.ndim == 2:
            duplicated_position_ids = torch.cat([position_ids, position_ids], dim=0)
        else:
            raise ValueError(f"Unsupported und position_ids shape: {tuple(position_ids.shape)}")
        duplicated = {
            "inputs_embeds": torch.cat([und_context["inputs_embeds"], und_context["inputs_embeds"]], dim=0),
            "position_ids": duplicated_position_ids,
            "und_pad_mask": torch.cat([und_context["und_pad_mask"], und_context["und_pad_mask"]], dim=0),
            "visual_pos_masks": None,
            "deepstack_visual_pos_masks": None,
            "deepstack_visual_embeds": None,
        }
        if und_context.get("visual_pos_masks") is not None:
            duplicated["visual_pos_masks"] = torch.cat(
                [und_context["visual_pos_masks"], und_context["visual_pos_masks"]],
                dim=0,
            )
        if und_context.get("deepstack_visual_pos_masks") is not None:
            duplicated["deepstack_visual_pos_masks"] = torch.cat(
                [und_context["deepstack_visual_pos_masks"], und_context["deepstack_visual_pos_masks"]],
                dim=0,
            )
        if und_context.get("deepstack_visual_embeds") is not None:
            duplicated["deepstack_visual_embeds"] = [
                torch.cat([deepstack_embed, deepstack_embed], dim=0)
                for deepstack_embed in und_context["deepstack_visual_embeds"]
            ]
        if und_context.get("understander_attention_mask") is not None:
            mask = und_context["understander_attention_mask"]
            duplicated["understander_attention_mask"] = torch.cat([mask, mask], dim=0)
        return BatchFeature(duplicated)

    def _zero_und_context(self, und_context: BatchFeature) -> BatchFeature:
        zeroed = {
            "inputs_embeds": torch.zeros_like(und_context["inputs_embeds"]),
            "position_ids": und_context["position_ids"],
            "und_pad_mask": und_context["und_pad_mask"],
            "visual_pos_masks": und_context.get("visual_pos_masks"),
            "deepstack_visual_pos_masks": und_context.get("deepstack_visual_pos_masks"),
            "deepstack_visual_embeds": None,
        }
        if und_context.get("deepstack_visual_embeds") is not None:
            zeroed["deepstack_visual_embeds"] = [
                torch.zeros_like(deepstack_embed) for deepstack_embed in und_context["deepstack_visual_embeds"]
            ]
        return BatchFeature(zeroed)

    @staticmethod
    def _seed_values(seeds: torch.Tensor | None, *, batch_size: int, name: str) -> list[int]:
        if seeds is None:
            raise ValueError(f"Pi training requires sample-stable {name} seeds")
        values = seeds.detach().reshape(-1).to(device="cpu", dtype=torch.long).tolist()
        if len(values) != int(batch_size):
            raise ValueError(f"{name} seed count must match batch size: {len(values)} != {batch_size}")
        return [int(value) for value in values]

    def sample_time(self, seeds: torch.Tensor, *, batch_size: int, device, dtype):
        alpha = float(self.config.noise_beta_alpha)
        beta = float(self.config.noise_beta_beta)
        if getattr(self.config, "flow_randomness", "sample_seed") == "process_rng":
            sample = torch.distributions.Beta(torch.tensor(alpha), torch.tensor(beta)).sample((batch_size,))
            sample = sample.to(device=device, dtype=torch.float32)
            return (sample * 0.999 + 0.001).to(dtype=dtype)
        seed_values = self._seed_values(seeds, batch_size=batch_size, name="flow-time")
        sample = torch.tensor(
            [np.random.default_rng(seed).beta(alpha, beta) for seed in seed_values],
            device=device,
            dtype=torch.float32,
        )
        return (sample * 0.999 + 0.001).to(dtype=dtype)

    def sample_noise(
        self,
        seeds: torch.Tensor,
        *,
        shape: torch.Size,
        device: torch.device,
    ) -> torch.Tensor:
        if getattr(self.config, "flow_randomness", "sample_seed") == "process_rng":
            return torch.randn(tuple(shape), device=device, dtype=torch.float32)
        seed_values = self._seed_values(seeds, batch_size=shape[0], name="flow-noise")
        samples = []
        for seed in seed_values:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            samples.append(
                torch.randn(
                    tuple(shape[1:]),
                    generator=generator,
                    device=device,
                    dtype=torch.float32,
                )
            )
        return torch.stack(samples, dim=0)

    def action_normalization_bounds(self):
        return flow_matching_action_bounds(self)

    def set_flow_matching_norm_stats(self, stats: dict | None):
        configure_flow_matching_norm_stats(self, stats, component=type(self).__name__)

    def _trajectory_mode(self) -> str:
        return trajectory_mode_from_config(self.config)

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model

        # Generator tuning owns its optional memory as well as the decoder.
        self.requires_grad_(bool(tune_diffusion_model))
        for module in (
            self.state_proj,
            self.action_in_proj,
            self.action_time_mlp_in,
            self.action_time_mlp_out,
            self.adarms_proj,
            self.adarms_input_proj,
            self.adarms_post_proj,
            self.adarms_final_proj,
            self.action_out_proj,
        ):
            if module is not None:
                module.requires_grad_(bool(tune_projector))

        self.validate_layout_modules()

    def forward(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        noise_seeds: torch.Tensor | None = None,
        time_seeds: torch.Tensor | None = None,
        rtc_prefix_seeds: torch.Tensor | None = None,
        *,
        memory_state: GeneratorMemoryState | None = None,
        memory_active_mask: torch.Tensor | None = None,
        memory_temporal_position: torch.Tensor | None = None,
        memory_create_graph: bool = False,
        memory_bypass: bool = False,
        action_loss_sample_mask: torch.Tensor | None = None,
        return_pred_velocity: bool = False,
        return_loss_per_sample: bool = False,
    ) -> BatchFeature:
        del observation
        self._ensure_bound()
        generator_memory_context = None
        if self.generator_memory is not None:
            generator_memory_context = self._new_memory_context(
                state=memory_state,
                active_mask=memory_active_mask,
                temporal_position=memory_temporal_position,
                create_graph=memory_create_graph,
                bypass=memory_bypass,
                action_dimension_mask=action_input.action_mask.to(dtype=torch.bool),
            )
        elif (
            any(
                value is not None
                for value in (
                    memory_state,
                    memory_active_mask,
                    memory_temporal_position,
                )
            )
            or memory_create_graph
            or memory_bypass
        ):
            raise ValueError("memory arguments require configured generator memory")
        und_context = self._get_und_context(condition)
        actions = action_input.action
        profile_enabled = bool(getattr(self, "_enactive_profile_step_enabled", False))
        profile_times: dict[str, float] = {}

        def _profile_tick(name: str) -> None:
            if profile_enabled:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                profile_times[name] = time_module.perf_counter()

        _profile_tick("start")

        # Noise/time sampling and flow mixing run in float32 (matching OpenPI),
        # then downcast once for the network/loss. Sampling in actions.dtype
        # (bf16 under mixed-precision training) would quantize the interpolation
        # and the time fed into the sinusoidal embedding. ``noise``/``time``
        # accept external tensors for reproducibility/parity experiments.
        actions_f32 = actions.to(dtype=torch.float32)
        valid_dim_mask_f32 = action_input.action_mask.to(device=actions.device, dtype=torch.float32)
        actions_f32 = actions_f32 * valid_dim_mask_f32
        training_noise_std = float(getattr(self.config, "training_noise_std", 1.0))
        if noise is None:
            if training_noise_std == 0.0:
                noise = torch.zeros_like(actions_f32)
            else:
                noise = (
                    self.sample_noise(
                        noise_seeds,
                        shape=actions.shape,
                        device=actions.device,
                    )
                    * training_noise_std
                )
        else:
            noise = noise.to(device=actions.device, dtype=torch.float32)
        if time is None:
            sample_t = self.sample_time(
                time_seeds,
                batch_size=actions.shape[0],
                device=actions.device,
                dtype=torch.float32,
            )
        else:
            sample_t = time.to(device=actions.device, dtype=torch.float32).reshape(actions.shape[0])

        rtc_max_delay = int(getattr(self.config, "rtc_training_max_delay_steps", 0))
        rtc_prefix_lengths = None
        supervision_step_mask = None
        if rtc_max_delay > 0:
            rtc_prefix_lengths = sample_rtc_training_prefix_lengths(
                valid_dim_mask_f32,
                rtc_max_delay,
                seeds=rtc_prefix_seeds,
            )
            step_index = torch.arange(
                actions.shape[1],
                device=actions.device,
            ).view(1, -1)
            rtc_prefix_mask = step_index < rtc_prefix_lengths[:, None]
            token_t = sample_t[:, None].expand(-1, actions.shape[1]).clone()
            token_t.masked_fill_(rtc_prefix_mask, 0.0)
            mixing_t = token_t[:, :, None]
            adarms_t = token_t
            supervision_step_mask = ~rtc_prefix_mask
        else:
            # Keep the historical scalar-time path intact when RTC is disabled.
            mixing_t = sample_t[:, None, None]
            adarms_t = sample_t

        noisy_trajectory_f32 = mixing_t * noise + (1 - mixing_t) * actions_f32
        if (
            normalize_flow_matching_padding_mode(getattr(self.config, "flow_matching_padding_mode", None))
            == FLOW_MATCHING_PADDING_MODE_VALID_ONLY
        ):
            noisy_trajectory_f32 = noisy_trajectory_f32 * valid_dim_mask_f32
        noisy_trajectory = noisy_trajectory_f32.to(dtype=actions.dtype)
        velocity = (noise - actions_f32).to(dtype=actions.dtype)

        action_features, adarms_cond = self._build_action_gen(
            self._prepare_action_gen_input(
                noisy_trajectory,
                generator_memory_context=generator_memory_context,
            ),
            adarms_t,
        )

        # full_cot_hist_act: hist tokens are quantized discrete codes prepended by the collator;
        # standard VLM embedding lookup handles them — no override needed here.

        # und_ar_mask: provided by _forward_vla_inner() via condition (covers future token positions
        # for full_cot_hist_act, or CoT positions for T/T mode). None → no masking.
        und_ar_mask = self._get_und_ar_mask(condition)
        gen_block_threshold = condition.get("gen_block_threshold", 1)

        gen_tokens, gen_input_mask, gen_position_ids = self._build_gen_tokens(
            und_context=und_context,
            state=action_input.state,
            action_features=action_features,
            generator_memory_context=generator_memory_context,
        )
        # Optional caller-side auxiliary losses need und hidden states. The
        # generator returns them but does not own CE/logit losses.
        und_aux_labels = condition.get("und_aux_labels")
        return_und_hidden = und_aux_labels is not None or bool(condition.get("return_und_hidden", False))

        # Training topology is independent of attention arithmetic and precision.
        enable_ki = knowledge_insulation_enabled(self.config)
        _profile_tick("prepared")

        prepared_context, prepared_gen_tokens = self._prepare_pi_inputs(
            und_context,
            gen_tokens,
        )
        record_tensor_diagnostic("prefix_tokens_0", prepared_context["inputs_embeds"][0])
        record_tensor_diagnostic("suffix_tokens_0", prepared_gen_tokens[0])
        record_tensor_diagnostic("adarms_cond_0", adarms_cond[0])
        if self._joint_training_attention():
            result = self._run_joint_prefix_suffix(
                prepared_context,
                prepared_gen_tokens,
                gen_input_mask,
                gen_position_ids,
                adarms_cond,
                return_und_hidden=return_und_hidden,
                und_ar_mask=und_ar_mask,
                gen_block_threshold=gen_block_threshold,
                generator_memory_context=generator_memory_context,
                _inputs_normalized=True,
            )
            if return_und_hidden:
                gen_output, und_output = result
            else:
                gen_output, und_output = result, None
        else:
            cache_result = self._encode_prefix(
                prepared_context,
                und_ar_mask=und_ar_mask,
                return_hidden=return_und_hidden,
                insulate_action_gradients=enable_ki,
            )
            und_cache, und_output, fa2_unmasked_eligible = cache_result
            _profile_tick("und_cache")
            gen_output = self._read_suffix(
                und_context=prepared_context,
                und_cache=und_cache,
                gen_tokens=prepared_gen_tokens,
                gen_input_mask=gen_input_mask,
                gen_position_ids=gen_position_ids,
                adarms_cond=adarms_cond,
                fa2_unmasked_eligible=fa2_unmasked_eligible,
                und_ar_mask=und_ar_mask,
                gen_block_threshold=gen_block_threshold,
                generator_memory_context=generator_memory_context,
            )
        _profile_tick("gen_core")
        record_tensor_diagnostic("suffix_out_0", gen_output[0])
        if return_und_hidden:
            record_tensor_diagnostic("prefix_out_0", und_output[0])

        action_output = self._project_action_output(
            self._select_action_hidden(
                gen_output,
                action_token_count=actions.shape[1],
                generator_memory_context=generator_memory_context,
            )
        )
        record_tensor_diagnostic("pred_velocity_0", action_output[0])
        record_tensor_diagnostic("target_velocity_0", velocity[0])
        record_tensor_diagnostic(
            "loss_terms",
            (action_output.float() - velocity.float()).square().mean(dim=-1),
        )
        trajectory_mode = self._trajectory_mode()
        use_adaptive_scale = bool(self.use_abs_loss) and trajectory_mode != "absolute"
        if use_adaptive_scale:
            abs_loss_scale, abs_scale_step = get_abs_loss_state(self)
        else:
            abs_loss_scale, abs_scale_step = self._abs_loss_scale_buf, 0
        data, abs_loss_scale, abs_scale_step = compute_flow_matching_action_losses(
            pred_velocity=action_output,
            target_velocity=velocity,
            action_mask=action_input.action_mask,
            config=self.config,
            trajectory_mode=trajectory_mode,
            use_aux_abs_loss=use_adaptive_scale,
            noisy_trajectory=noisy_trajectory,
            clean_actions=actions,
            t=mixing_t.to(dtype=actions.dtype),
            action_min=getattr(self, "action_min", None),
            action_max=getattr(self, "action_max", None),
            traj_min=getattr(self, "traj_min", None),
            traj_max=getattr(self, "traj_max", None),
            abs_loss_scale=abs_loss_scale,
            abs_scale_step=abs_scale_step,
            training=bool(self.training),
            supervision_step_mask=supervision_step_mask,
            sample_t=sample_t,
            supervision_sample_mask=action_loss_sample_mask,
            return_loss_per_sample=return_loss_per_sample,
        )
        if return_pred_velocity:
            data["pred_velocity"] = action_output
        if rtc_prefix_lengths is not None:
            data["fm_rtc_prefix_length"] = rtc_prefix_lengths.detach()
        if use_adaptive_scale:
            set_abs_loss_state(self, abs_loss_scale, abs_scale_step)

        if return_und_hidden:
            data["und_output"] = und_output
            if und_aux_labels is not None:
                data["und_aux_labels"] = und_aux_labels
        _profile_tick("end")
        if profile_enabled:
            und_cache_end = profile_times.get("und_cache", profile_times["prepared"])
            self._enactive_last_forward_profile = {
                "flow_forward_s": profile_times["end"] - profile_times["start"],
                "flow_preprocess_s": profile_times["prepared"] - profile_times["start"],
                "flow_und_cache_s": und_cache_end - profile_times["prepared"],
                "flow_gen_core_s": profile_times["gen_core"] - und_cache_end,
                "flow_loss_s": profile_times["end"] - profile_times["gen_core"],
                "flow_path": "joint" if self._joint_training_attention() else "prefix_suffix",
                "knowledge_insulation": enable_ki,
                "flow_und_tokens": int(und_context["und_pad_mask"].sum().item()),
                "flow_gen_tokens": int(gen_input_mask.sum().item()),
            }
            self._enactive_profile_step_enabled = False
        if self.generator_memory is not None:
            data["memory_state"] = generator_memory_context.candidate_state()
            data["memory_inner_loss"] = generator_memory_context.inner_loss()
        return BatchFeature(data=data)
