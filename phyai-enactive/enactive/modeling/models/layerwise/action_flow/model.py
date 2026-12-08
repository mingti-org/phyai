from __future__ import annotations

import re
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import BatchFeature

from enactive.modeling.models.layerwise.action_flow.generator_config import ActionFlowGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.generator import ActionFlowGenerator
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.policy import (
    GeneratorPolicyState,
    validate_policy_state,
)
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
    normalize_generator_attention_layout,
)
from enactive.modeling.models.common.flow_matching_config import (
    flow_matching_padding_mode_from_model_config,
    flow_matching_loss_reduction_from_model_config,
    normalize_flow_matching_loss_reduction,
)
from enactive.modeling.models.layerwise.components import generator_core_spec
from enactive.modeling.models.layerwise.execution import LayerwiseExecution
from enactive.modeling.models.common.training_features import UnderstanderVisibility
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import PIXEL_NORM_TENSOR_RESCALE_EAGER
from enactive.modeling.models.common.layout_config import (
    normalize_training_attention_execution,
    resolve_saved_training_attention_execution,
)
from enactive.modeling.models.layerwise.action_flow.runtime import (
    adapt_openpi_pi05_batch,
    adapt_pi_training_batch,
    build_pi05_training_feature_adapter,
    build_mot_understander_condition,
    build_pi05_policy_inputs,
    build_pi05_policy_inputs_batch,
    configure_pi05_policy_input_runtime,
    decode_pi05_policy_actions,
    encode_pi_policy_action_prefix,
    generate_mot_policy_action,
    generate_memory_policy_action,
    infer_action_flow_policy,
    pi05_policy_inference_kwargs,
)
from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.components.visual_memory import normalize_visual_memory_config


class ActionFlowCore(LayerwiseExecution):
    """Action suffix execution; static hooks receive the owning policy host.

    This component is not a model and owns no parameters. Its tensor modules
    are registered directly on LayerwiseModel.
    """

    generator_core = "action_flow"
    generator_class = ActionFlowGenerator
    cpu_input_names = frozenset({"flow_noise_seeds", "flow_time_seeds"})
    config_class = ActionFlowConfig
    supports_action_horizon_retarget = generator_core_spec("action_flow").supports_action_horizon_retarget

    @staticmethod
    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs=None, understander: bool = True, generator: bool = True
    ):
        LayerwiseExecution.gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs, understander=understander, generator=generator
        )
        self.generator.flow_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs, prefix=understander, suffix=generator
        )

    @staticmethod
    def configure_prefix_checkpointing(self, skip_layers: tuple[int, ...]) -> None:
        self.generator.flow_model.configure_prefix_checkpointing(skip_layers)

    @staticmethod
    def prepare_cpu_training_inputs(self, inputs):
        return self.understander_backend.prepare_cpu_training_layout(self.understander, inputs)

    @staticmethod
    def resolve_action_dim(self) -> int:
        return int(self.config.dit_config["generator_cfg"]["action_dim"])

    @staticmethod
    def validate_training_action_dim(self, requested: int) -> None:
        from enactive.modeling.models.common.flow_action_config import validate_flow_action_dim

        validate_flow_action_dim(self.config, self.generator.config, self.generator.flow_model.config, requested)

    @staticmethod
    def _update_generator_config(self, values) -> None:
        from enactive.modeling.models.common.flow_action_config import update_flow_action_config

        update_flow_action_config(self.config, self.generator.config, self.generator.flow_model.config, values)

    @staticmethod
    def configure_action_training(self, overrides, *, key_action_horizon=None, nondefault_options=None) -> None:
        values = dict(overrides)
        if self.decoder_adapter.requires_causal_understander:
            values["vlm_und_causal"] = True
        self._update_generator_config(values)
        if key_action_horizon is not None:
            self.config.dit_config["key_action_horizon"] = int(key_action_horizon)

    @staticmethod
    def _configure_action_modules(self, policy) -> None:
        self.generator.flow_model.set_trainable_parameters(
            tune_projector=bool(policy.tune_generator),
            tune_diffusion_model=bool(policy.tune_generator),
        )

    @staticmethod
    def set_action_normalization(self, stats) -> None:
        self.generator.flow_model.set_flow_matching_norm_stats(stats)

    @staticmethod
    def action_normalization_bounds(self):
        return self.generator.flow_model.action_normalization_bounds()

    @staticmethod
    def shape_invariant_checkpoint_contract(self, config: object | None = None) -> dict[str, object]:
        source = self.config if config is None else config
        memory = (
            source.get("generator_memory") if isinstance(source, dict) else getattr(source, "generator_memory", None)
        )
        if isinstance(source, dict):
            generator = ((source.get("dit_config") or {}).get("generator_cfg") or {})
            execution = resolve_saved_training_attention_execution(
                source.get("training_attention_execution"), generator.get("training_attention_execution"),
            )
        else:
            execution = source.training_attention_execution
        return {
            "generator_memory": normalize_generator_memory_config(memory),
            "training_attention_execution": execution,
            "flow_matching_padding_mode": flow_matching_padding_mode_from_model_config(source),
            "flow_matching_loss_reduction": flow_matching_loss_reduction_from_model_config(source),
        }

    @classmethod
    def export_init_checkpoint(cls, **kwargs) -> str:
        from enactive.modeling.models.layerwise.action_flow.init_export import export_action_flow_init

        return export_action_flow_init(**kwargs)

    @classmethod
    def prepare_training_load_config(
        cls,
        path: str,
        model_args: Any,
        *,
        action_horizon: int | None = None,
    ) -> ActionFlowConfig:
        config = cls.config_class.from_pretrained(path)
        requested_memory = getattr(model_args, "generator_memory", None)
        if (
            requested_memory is not None
            and normalize_generator_memory_config(requested_memory) != config.generator_memory
        ):
            raise ValueError(
                "generator_memory is checkpoint-owned; export a new initialization checkpoint to change it"
            )
        generator_cfg = config.dit_config.get("generator_cfg", {})
        source_config = config.vlm_config.get("vl_config", {})
        text_config = source_config.get("text_config", source_config)
        for name, source_name in (
            ("generator_hidden_size", "hidden_size"),
            ("generator_intermediate_size", "intermediate_size"),
        ):
            requested = getattr(model_args, name, None)
            saved = generator_cfg.get(name)
            saved = text_config.get(source_name) if saved is None else saved
            if requested is not None and (saved is None or int(requested) != int(saved)):
                raise ValueError(
                    f"{name} is checkpoint-owned: checkpoint={saved}, requested={requested}. "
                    "Export a new initialization checkpoint to change generator dimensions."
                )
        requested_adarms = getattr(model_args, "adarms_layout", None)
        if requested_adarms is not None:
            from enactive.modeling.models.common.flow_matching_config import normalize_adarms_layout

            saved_adarms = normalize_adarms_layout(generator_cfg.get("adarms_layout"))
            if normalize_adarms_layout(requested_adarms) != saved_adarms:
                raise ValueError(
                    "adarms_layout is checkpoint-owned: "
                    f"checkpoint={saved_adarms!r}, requested={requested_adarms!r}. "
                    "Export a new initialization checkpoint to change the normalization structure."
                )
        cls.apply_training_action_horizon_contract(
            config,
            action_horizon=action_horizon,
        )
        requested_layout = getattr(model_args, "generator_attention_layout", None)
        if requested_layout is not None:
            attention_layout = normalize_generator_attention_layout(
                requested_layout,
                default=config.generator_attention_layout,
            )
            config.generator_attention_layout = attention_layout
            config.dit_config.setdefault("generator_cfg", {})["generator_attention_layout"] = attention_layout
        if config.generator_memory["type"] != "none" and config.generator_attention_layout != "full":
            raise ValueError("Generator memory requires generator_attention_layout='full'")
        config.apply_operators_override(getattr(model_args, "operators", None))
        config.apply_vision_qkv_layout_override(getattr(model_args, "vision_qkv_layout", None))
        config.apply_training_attention_override(getattr(model_args, "training_attention_execution", None))
        config.apply_flow_matching_loss_reduction_override(getattr(model_args, "flow_matching_loss_reduction", None))
        requested_vlm = getattr(model_args, "vlm_config", None)
        if requested_vlm is not None:
            import json
            from collections.abc import Mapping

            if isinstance(requested_vlm, str):
                requested_vlm = json.loads(requested_vlm)
            if not isinstance(requested_vlm, Mapping) or set(requested_vlm) - {
                "attn_implementation", "vision_attention_contract_version"
            }:
                raise ValueError(
                    "Existing checkpoint vlm_config accepts only attention loading settings; "
                    "source VLM dimensions and other structure are checkpoint-owned"
                )
            updated_vlm = dict(config.vlm_config)
            if "attn_implementation" in requested_vlm:
                attention = requested_vlm["attn_implementation"]
                saved_attention = updated_vlm.get("attn_implementation")
                if not isinstance(saved_attention, Mapping):
                    saved_attention = {"": saved_attention} if saved_attention is not None else {}
                if isinstance(attention, Mapping):
                    attention = {**saved_attention, **attention}
                elif "vision_config" in saved_attention:
                    vision_config = saved_attention["vision_config"]
                    attention = {"": attention, "vision_config": vision_config} if attention is not None else {
                        "vision_config": vision_config
                    }
                updated_vlm["attn_implementation"] = attention
            if "vision_attention_contract_version" in requested_vlm:
                updated_vlm["vision_attention_contract_version"] = requested_vlm["vision_attention_contract_version"]
            config.vlm_config = updated_vlm
        config.validate_vision_attention_contract()
        return config

    @staticmethod
    def validate_training_action_horizon(self, action_horizon: int) -> None:
        expected = int(action_horizon)
        values = {
            "config": getattr(self.config, "action_horizon", None),
            "config.generator": self.config.dit_config.get("generator_cfg", {}).get("action_horizon"),
            "generator": getattr(self.generator.flow_model, "action_horizon", None),
            "generator.config": getattr(
                self.generator.flow_model.config,
                "action_horizon",
                None,
            ),
        }
        mismatches = {key: value for key, value in values.items() if value is None or int(value) != expected}
        if mismatches:
            raise ValueError(
                f"LayerwiseModel Horizon retarget did not reach every generator owner: "
                f"expected={expected}, mismatches={mismatches}"
            )

    @classmethod
    def prepare_init_export_contract(
        cls,
        model_args: Any,
        data_args: Any,
        *,
        action_dim: int,
        action_horizon: int,
        torch_dtype: torch.dtype,
        runtime_args=None,
    ) -> tuple[dict, dict]:
        from enactive.modeling.models.common.flow_matching_config import normalize_adarms_layout
        from enactive.modeling.models.common.state_input import normalize_state_input_mode
        from enactive.core.prompt.config import load_prompt_adapter
        from enactive.core.prompt.context_mix import (
            context_mix_requires_future_tokens,
            context_mix_uses_only_none,
            parse_context_mix,
        )

        spec = generator_core_spec(cls.generator_core).operators
        requested_operators = normalize_operators(getattr(model_args, "operators", None), allowed=spec.supported)
        requested_memory = getattr(model_args, "generator_memory", None)
        generator_memory = normalize_generator_memory_config(requested_memory)
        representation = {key: getattr(model_args, key, None) for key in ("rlt", "rlt_head")}
        source = getattr(model_args, "source_checkpoint", None)
        if source:
            import json

            visual_memory = getattr(model_args, "visual_memory", None)
            if isinstance(visual_memory, str):
                visual_memory = json.loads(visual_memory)
            expected = {"action_horizon": int(action_horizon)}
            structural_overrides = {}
            if (value := getattr(model_args, "training_attention_execution", None)) is not None:
                structural_overrides["training_attention_execution"] = normalize_training_attention_execution(value)
            if (value := getattr(model_args, "flow_matching_loss_reduction", None)) is not None:
                structural_overrides["flow_matching_loss_reduction"] = normalize_flow_matching_loss_reduction(value)
            expected.update(structural_overrides)
            expected.update({f"operators.{name}": sel.to_dict() for name, sel in requested_operators.items()})
            requested_projection = getattr(model_args, "vision_qkv_layout", None)
            if requested_projection is not None:
                requested_projection = normalize_vision_qkv_layout(requested_projection)
                expected["vision_qkv_layout"] = requested_projection
            if requested_memory is not None:
                expected["generator_memory"] = generator_memory
            return {
                "source_checkpoint": str(source),
                **representation,
                "vision_qkv_layout": requested_projection,
                "operators": operators_to_dicts(requested_operators) if requested_operators else None,
                **structural_overrides,
                "generator_memory": generator_memory if requested_memory is not None else None,
                "generator_attention_layout": getattr(model_args, "generator_attention_layout", None),
                "prompt_path": data_args.prompt_path,
                "visual_memory": visual_memory,
                "inference_context_mix": getattr(runtime_args, "context_mix", None),
                "action_horizon": int(action_horizon),
                "torch_dtype": torch_dtype,
                "verify": False,
            }, {"expected_config_values": expected}
        vlm_path = getattr(model_args, "vlm_path", None)
        if vlm_path is None or not str(vlm_path).strip():
            raise ValueError("vlm_path is required to auto-export a pi init checkpoint")
        prompt_adapter = load_prompt_adapter(data_args.prompt_path)
        context_mix = getattr(runtime_args, "context_mix", None)
        parsed_context_mix = parse_context_mix(context_mix or "")
        action_tokenizer_enabled = bool(
            context_mix_requires_future_tokens(parsed_context_mix)
            or (
                prompt_adapter.uses_action_tokenizer
                and parsed_context_mix
                and not context_mix_uses_only_none(parsed_context_mix)
            )
        )
        adarms_layout = normalize_adarms_layout(model_args.adarms_layout)
        attention_layout = normalize_generator_attention_layout(
            getattr(model_args, "generator_attention_layout", None),
            default="full" if generator_memory["type"] != "none" else GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
        )
        resolved_operators = {**spec.default_operators(), **requested_operators}
        resolved_operator_dicts = operators_to_dicts(resolved_operators)
        vision_qkv_layout = normalize_vision_qkv_layout(getattr(model_args, "vision_qkv_layout", None))
        flow_matching_loss_reduction = normalize_flow_matching_loss_reduction(
            getattr(model_args, "flow_matching_loss_reduction", None),
        )
        training_attention_execution = normalize_training_attention_execution(
            getattr(model_args, "training_attention_execution", None),
        )
        return {
            "generator_memory": generator_memory,
            **representation,
            "understander_backend": model_args.understander_backend or "auto",
            "vlm_path": vlm_path,
            "prompt_path": data_args.prompt_path,
            "action_dim": int(action_dim),
            "action_horizon": int(action_horizon),
            "state_input_mode": normalize_state_input_mode(model_args.state_input_mode),
            "adarms_layout": adarms_layout,
            "generator_attention_layout": attention_layout,
            "operators": resolved_operator_dicts,
            "vision_qkv_layout": vision_qkv_layout,
            "flow_matching_loss_reduction": flow_matching_loss_reduction,
            "training_attention_execution": training_attention_execution,
            "generator_hidden_size": model_args.generator_hidden_size,
            "generator_intermediate_size": model_args.generator_intermediate_size,
            "fast_tokenizer_type": (getattr(runtime_args, "fast_tokenizer_type", 'nvidia') if action_tokenizer_enabled else None),
            "fast_num_bins": getattr(runtime_args, "fast_num_bins", 1000),
            "fast_bpe_dir": getattr(runtime_args, "fast_bpe_dir", None) or None,
            "enable_summary": getattr(runtime_args, "enable_summary", False),
            "torch_dtype": torch_dtype,
            "verify": False,
        }, {
            "expected_config_values": {
                **{f"operators.{name}": pair for name, pair in resolved_operator_dicts.items()},
                "generator_memory": generator_memory,
                "action_horizon": int(action_horizon),
                "dit_config.generator_cfg.action_horizon": int(action_horizon),
                "dit_config.generator_cfg.adarms_layout": adarms_layout,
                "generator_attention_layout": attention_layout,
                "vision_qkv_layout": vision_qkv_layout,
                "flow_matching_loss_reduction": flow_matching_loss_reduction,
                "training_attention_execution": training_attention_execution,
            },
        }

    @staticmethod
    def initialize(self, config: ActionFlowConfig, **_kwargs):
        self.config = config

        target_dtype = config.dtype
        if isinstance(target_dtype, str) and target_dtype != "auto":
            target_dtype = getattr(torch, target_dtype) if hasattr(torch, target_dtype) else torch.float32
        elif target_dtype is None or target_dtype == "auto":
            target_dtype = torch.float32

        rank0_print(f"[LayerwiseModel] Model initializing with target dtype: {target_dtype}")

        # VLM — shared init from EnactiveBase
        self._init_understander(config)

        self.config.understander_backend = getattr(config, "understander_backend", "qwen3_vl")
        self.decoder_adapter = self.understander_backend.create_layer_aligned_decoder_adapter(self.understander)
        architecture = self.understander_backend.get_layer_aligned_decoder_spec(self.understander)

        dit_cfg_obj = ActionFlowGeneratorConfig(**config.dit_config)
        und_hidden_size = int(architecture.hidden_size)
        und_embedding_dim = int(
            getattr(
                dit_cfg_obj.generator_cfg,
                "und_embedding_dim",
                und_hidden_size,
            )
        )
        setattr(dit_cfg_obj.generator_cfg, "und_embedding_dim", und_embedding_dim)
        self.vlm_layer_index = -1
        rank0_print(
            f"[LayerwiseModel] Pi mode: understander_backend={self.understander_backend.name}, und dim={und_embedding_dim}"
        )

        self.bridge = nn.Identity()
        self.bridge_type = "disabled"

        self.generator = self._execution.generator_class(dit_cfg_obj)
        self.config.visual_memory = normalize_visual_memory_config(getattr(config, "visual_memory", None))
        # Stash the understanding hidden dim so set_geometry_memory_config can rebuild
        # the projector post-construction (trainer overrides geometry_memory
        # config AFTER LayerwiseModel.__init__ because the init checkpoint usually has
        # geometry_memory.type=none baked in).
        self._und_hidden_size = und_hidden_size
        self.set_geometry_memory_config(getattr(config, "geometry_memory", None))
        self.set_cognitive_map_config(getattr(config, "cognitive_map", None))
        rank0_print(f"[LayerwiseModel] visual_memory.type={self.config.visual_memory['type']}")
        self._init_understander_runtime(
            visual_memory=self.config.visual_memory,
            geometry_memory=self.config.geometry_memory,
        )
        self.generator.bind_vlm(self.understander, decoder_adapter=self.decoder_adapter)
        self.generator.flow_model.configure_generator_memory(config.generator_memory)
        self._configure_pi_model_numerics()
        self.generator.to(dtype=target_dtype)

        self._target_dtype = target_dtype
        self._generator_hidden_size = int(
            getattr(dit_cfg_obj.generator_cfg, "generator_hidden_size", None) or self._und_hidden_size
        )
        from enactive.modeling.models.layerwise.action_flow.representation import initialize_representation

        initialize_representation(self, config.rlt, actor_config=config.rlt_actor)
        self.generator.discrete_action_classifier = None
        self.set_discrete_action_classifier_config(getattr(config, "discrete_action_classifier", None))

    @staticmethod
    def _generator_forward_kwargs(self, kwargs):
        names = ("return_pred_velocity", "return_loss_per_sample", "action_loss_sample_mask")
        memory_names = ("memory_state", "memory_active_mask", "memory_temporal_position", "memory_create_graph")
        if self.stream_capabilities.supports_stateful_policy:
            missing = [name for name in memory_names if name not in kwargs]
            if missing:
                raise ValueError(f"Recurrent action flow requires explicit memory inputs: {missing}")
        elif any(name in kwargs for name in memory_names) or kwargs.get("memory_bypass", False):
            raise ValueError("Memory inputs require configured generator memory")
        return {name: kwargs[name] for name in (*names, *memory_names, "memory_bypass") if name in kwargs}

    @staticmethod
    def apply_training_overrides(self, model_args):
        LayerwiseExecution.apply_training_overrides(self, model_args)
        from enactive.modeling.models.layerwise.action_flow.representation import configure_representation_declarations

        configure_representation_declarations(
            self, rlt=getattr(model_args, "rlt", None), rlt_head=getattr(model_args, "rlt_head", None),
        )

    @staticmethod
    def configure_representation_training(self, *, enabled):
        from enactive.modeling.models.layerwise.action_flow.representation import configure_representation_training

        configure_representation_training(self, enabled=enabled)

    @staticmethod
    def extract_rl_observation_batch(self, **kwargs):
        from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation_batch

        return extract_rl_observation_batch(self, **kwargs)

    @staticmethod
    def extract_rl_observation(
        self,
        *,
        instruction,
        rgb_views,
        proprio_state,
        policy_state=None,
        visual_memory_frames=None,
        visual_memory_states=None,
        visual_memory_frame_gaps=None,
    ):
        from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation

        return extract_rl_observation(
            self,
            instruction=instruction,
            rgb_views=rgb_views,
            proprio_state=proprio_state,
            policy_state=policy_state,
            visual_memory_frames=visual_memory_frames,
            visual_memory_states=visual_memory_states,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
        )

    @staticmethod
    def export_rl_policy(self, *, output_dir, actor_config, actor_state, feature_checkpoint, num_inference_steps,
                         expected_prompt_sha256=None):
        from enactive.modeling.models.layerwise.action_flow.rlt_checkpoint import export_rlt_policy

        return export_rlt_policy(
            self,
            output_dir=output_dir,
            actor_config=actor_config,
            actor_state=actor_state,
            feature_checkpoint=feature_checkpoint,
            num_inference_steps=num_inference_steps,
            expected_prompt_sha256=expected_prompt_sha256,
        )

    @staticmethod
    def set_visual_memory_config(self, visual_memory_config):
        EnactiveBase.set_visual_memory_config(self, visual_memory_config)

    @staticmethod
    def refresh_understander_binding(self, refresh_generator: bool = False) -> None:
        """Rebind the action-flow generator after the understander module is replaced."""
        self.decoder_adapter = self.understander_backend.create_layer_aligned_decoder_adapter(self.understander)
        self._init_understander_runtime(
            visual_memory=self.config.visual_memory,
            geometry_memory=self.config.geometry_memory,
        )
        self.generator.bind_vlm(
            self.understander,
            refresh_generator=bool(refresh_generator),
            decoder_adapter=self.decoder_adapter,
        )
        self.generator.flow_model.configure_generator_memory(self.config.generator_memory)
        self._configure_pi_model_numerics()

    @staticmethod
    def _configure_pi_model_numerics(self) -> None:
        """Apply generic Pi settings and backend-owned VLM formulas."""
        pixel_mode = self.config.operator("pixel_normalization")
        if pixel_mode != PIXEL_NORM_TENSOR_RESCALE_EAGER and not self.understander_backend.supports_pi_model_numerical_capability(
            "pixel_normalization_fp32_divide"
        ):
            raise ValueError(
                f"operators.pixel_normalization={pixel_mode.key!r} requires the selected understander "
                "backend capability 'pixel_normalization_fp32_divide'"
            )
        flow_model = self.generator.flow_model
        flow_model.config.operators = {
            name: dict(self.config.operators[name])
            for name in ("mot_attention", "prefix_attention", "gated_residual")
            if name in self.config.operators
        }
        flow_model.config.training_attention_execution = self.config.apply_training_attention_override()
        flow_model.config.flow_matching_loss_reduction = self.config.apply_flow_matching_loss_reduction_override()
        self.understander_backend.configure_pi_model_numerics(
            self.understander,
            generator_model=getattr(flow_model, "generator_model", None),
            operators=self.config.operators,
            vision_qkv_layout=self.config.apply_vision_qkv_layout_override(),
        )

    @staticmethod
    def _extend_prompt_mask_for_und(
        self,
        *,
        und_context: BatchFeature,
        prompt_attention_mask: torch.Tensor,
        fill_value: int = 0,
    ) -> torch.Tensor:
        und_len = int(und_context["und_pad_mask"].shape[1])
        mask_len = int(prompt_attention_mask.shape[1])
        if mask_len == und_len:
            return prompt_attention_mask
        if mask_len < und_len:
            pad = torch.full(
                (prompt_attention_mask.shape[0], und_len - mask_len),
                int(fill_value),
                dtype=prompt_attention_mask.dtype,
                device=prompt_attention_mask.device,
            )
            return torch.cat([prompt_attention_mask, pad], dim=1)
        raise ValueError(f"prompt mask length {mask_len} exceeds und length {und_len}")

    @staticmethod
    def _insert_understander_tokens(
        self,
        und_context: BatchFeature,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        token_spans: Optional[torch.Tensor] = None,
        token_count_key: str = "cognitive_map_token_count",
    ) -> BatchFeature:
        old_embeds = und_context["inputs_embeds"]
        tokens = tokens.to(device=old_embeds.device, dtype=old_embeds.dtype)
        batch, num_tokens = tokens.shape[:2]
        if token_mask is None:
            token_mask = torch.ones((batch, num_tokens), dtype=torch.bool, device=old_embeds.device)
        else:
            token_mask = token_mask.to(device=old_embeds.device, dtype=torch.bool)

        if token_spans is not None:
            token_spans = token_spans.to(device=old_embeds.device, dtype=torch.long)
            if token_spans.shape != (batch, 2):
                raise ValueError(
                    f"understander token spans must have shape {(batch, 2)}, got {tuple(token_spans.shape)}"
                )
            runtime = getattr(self, "understander_runtime", None)
            runtime = getattr(runtime, "context_builder", runtime)
            if runtime is None or not hasattr(runtime, "_replace_geometry_marker_tokens"):
                raise ValueError("understander_runtime does not support prefix token insertion")
            visual_pos_masks = und_context.get("visual_pos_masks")
            new_embeds, new_positions, new_pad_mask, new_visual_masks = runtime._replace_geometry_marker_tokens(
                inputs_embeds=old_embeds,
                position_ids=und_context["position_ids"],
                und_pad_mask=und_context["und_pad_mask"],
                visual_pos_masks=visual_pos_masks,
                geometry_inputs_embeds=tokens,
                geometry_attention_mask=token_mask,
                geometry_token_spans=token_spans,
                geometry_mark_as_visual=False,
            )
            result = BatchFeature(dict(und_context))
            result["inputs_embeds"] = new_embeds
            result["position_ids"] = new_positions
            result["und_pad_mask"] = new_pad_mask
            if visual_pos_masks is not None:
                result["visual_pos_masks"] = new_visual_masks
            deepstack_mask = und_context.get("deepstack_visual_pos_masks")
            if deepstack_mask is not None:
                aligned_deepstack = runtime.align_mask_for_geometry_tokens(
                    sequence_mask=deepstack_mask,
                    geometry_token_spans=token_spans,
                    geometry_token_count=int(num_tokens),
                    fill_value=False,
                )
                result["deepstack_visual_pos_masks"] = aligned_deepstack
            result[token_count_key] = int(num_tokens)
            return self._refresh_understander_context(result)

        result = BatchFeature(dict(und_context))
        result["inputs_embeds"] = torch.cat([old_embeds, tokens], dim=1)
        result["und_pad_mask"] = torch.cat(
            [und_context["und_pad_mask"], token_mask],
            dim=1,
        )

        position_ids = und_context["position_ids"]
        if position_ids.ndim == 3:
            max_pos = position_ids.masked_fill(
                ~und_context["und_pad_mask"].bool().unsqueeze(0), -1
            ).amax(dim=2, keepdim=True)
            extra_pos = max_pos + torch.arange(
                1,
                num_tokens + 1,
                device=position_ids.device,
                dtype=position_ids.dtype,
            ).view(1, 1, num_tokens)
            result["position_ids"] = torch.cat(
                [position_ids, extra_pos.expand(position_ids.shape[0], batch, -1)],
                dim=2,
            )
        elif position_ids.ndim == 2:
            max_pos = position_ids.masked_fill(
                ~und_context["und_pad_mask"].bool(), -1
            ).amax(dim=1, keepdim=True)
            extra_pos = max_pos + torch.arange(
                1,
                num_tokens + 1,
                device=position_ids.device,
                dtype=position_ids.dtype,
            ).view(1, num_tokens)
            result["position_ids"] = torch.cat([position_ids, extra_pos], dim=1)
        else:
            raise ValueError(f"Unsupported und position_ids shape: {tuple(position_ids.shape)}")

        for mask_key in ("visual_pos_masks", "deepstack_visual_pos_masks"):
            mask = und_context.get(mask_key)
            if mask is not None:
                extra = torch.zeros((batch, num_tokens), dtype=torch.bool, device=mask.device)
                result[mask_key] = torch.cat([mask.to(dtype=torch.bool), extra], dim=1)
        result[token_count_key] = int(num_tokens)
        return self._refresh_understander_context(result)

    @staticmethod
    def _refresh_understander_context(self, context: BatchFeature) -> BatchFeature:
        runtime = getattr(self, "understander_runtime", None)
        if runtime is None or not hasattr(runtime, "refresh_context"):
            return context
        return runtime.refresh_context(context)

    @staticmethod
    def _shift_marker_spans_after_replacement(
        spans: Optional[torch.Tensor],
        *,
        replaced_spans: Optional[torch.Tensor],
        replacement_count: Optional[int],
    ) -> Optional[torch.Tensor]:
        if spans is None or replaced_spans is None or replacement_count is None:
            return spans
        shifted = spans.clone()
        delta = int(replacement_count) - (replaced_spans[:, 1] - replaced_spans[:, 0])
        after_replaced = shifted[:, 0] >= replaced_spans[:, 1]
        if bool(after_replaced.any().item()):
            shifted[after_replaced] = shifted[after_replaced] + delta[after_replaced].unsqueeze(-1)
        overlap = (shifted[:, 0] < replaced_spans[:, 1]) & (shifted[:, 1] > replaced_spans[:, 0])
        if bool(overlap.any().item()):
            raise ValueError("CognitiveMap marker span overlaps geometry marker span")
        return shifted

    @staticmethod
    def _align_sequence_for_memory_replacements(
        self,
        sequence: Optional[torch.Tensor],
        *,
        und_len: int,
        geometry_token_spans: Optional[torch.Tensor],
        geometry_token_count: Optional[int],
        cognitive_map_token_spans: Optional[torch.Tensor],
        cognitive_map_token_count: Optional[int],
        fill_value: int,
        mask_position_before_span: bool = False,
        prefix_tokens: int = 0,
    ) -> Optional[torch.Tensor]:
        if sequence is None:
            return None
        und_len -= prefix_tokens
        aligned = sequence
        if geometry_token_spans is not None and geometry_token_count is not None:
            span_len = int((geometry_token_spans[0, 1] - geometry_token_spans[0, 0]).item())
            intermediate_len = int(sequence.shape[1]) + int(geometry_token_count) - span_len
            aligned = self._align_sequence_for_geometry_und(
                aligned,
                und_len=intermediate_len,
                geometry_token_spans=geometry_token_spans,
                geometry_token_count=geometry_token_count,
                fill_value=fill_value,
                mask_position_before_span=mask_position_before_span,
            )
        if cognitive_map_token_spans is not None and cognitive_map_token_count is not None:
            aligned = self._align_sequence_for_geometry_und(
                aligned,
                und_len=und_len,
                geometry_token_spans=cognitive_map_token_spans,
                geometry_token_count=cognitive_map_token_count,
                fill_value=fill_value,
                mask_position_before_span=mask_position_before_span,
            )
        elif int(aligned.shape[1]) != int(und_len):
            aligned = self._align_sequence_for_geometry_und(
                aligned,
                und_len=und_len,
                geometry_token_spans=None,
                geometry_token_count=None,
                fill_value=fill_value,
                mask_position_before_span=mask_position_before_span,
            )
        return torch.nn.functional.pad(aligned, (prefix_tokens, 0), value=fill_value) if prefix_tokens else aligned

    @staticmethod
    def _pool_cognitive_map_visual_features(
        self,
        *,
        visual_memory_pixel_values_videos,
        visual_memory_video_grid_thw,
        batch_size,
        visual_memory_sample_indices=None,
        visual_memory_view_indices=None,
    ):
        from enactive.modeling.components.cognitive_map import pool_cognitive_map_visual_features

        return pool_cognitive_map_visual_features(
            getattr(self.config, "cognitive_map", {}) or {},
            model=self.understander,
            visual_memory_host=self.understander_runtime.visual_memory_host,
            pixel_values_videos=visual_memory_pixel_values_videos,
            video_grid_thw=visual_memory_video_grid_thw,
            batch_size=batch_size,
            sample_indices=visual_memory_sample_indices,
            view_indices=visual_memory_view_indices,
        )

    @staticmethod
    def _apply_cognitive_map_to_und_context(
        self,
        und_context: BatchFeature,
        *,
        visual_memory_pose_delta: Optional[torch.Tensor],
        visual_memory_frame_gaps: Optional[torch.Tensor],
        visual_memory_pixel_values_videos: Optional[torch.Tensor],
        visual_memory_video_grid_thw: Optional[torch.Tensor],
        cognitive_map_token_spans: Optional[torch.Tensor] = None,
        visual_memory_sample_indices=None,
        visual_memory_view_indices=None,
    ) -> BatchFeature:
        cfg = getattr(self.config, "cognitive_map", {}) or {}
        if not bool(cfg.get("enabled", False)):
            return und_context
        encoder = getattr(self, "cognitive_map", None)
        if encoder is None:
            return und_context
        if visual_memory_pose_delta is None:
            if cognitive_map_token_spans is not None:
                raise ValueError("cognitive_map is enabled but visual_memory_pose_delta is missing")
            return und_context

        visual_features = self._pool_cognitive_map_visual_features(
            visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
            visual_memory_video_grid_thw=visual_memory_video_grid_thw,
            batch_size=int(visual_memory_pose_delta.shape[0]),
            visual_memory_sample_indices=visual_memory_sample_indices,
            visual_memory_view_indices=visual_memory_view_indices,
        )
        output = encoder(
            pose_delta=visual_memory_pose_delta,
            frame_gaps=visual_memory_frame_gaps,
            visual_features=visual_features,
        )
        if output.tokens is None:
            if cognitive_map_token_spans is not None:
                raise ValueError("cognitive_map is enabled but CognitiveMap encoder returned no tokens")
            return und_context
        return self._insert_understander_tokens(
            und_context,
            output.tokens,
            token_mask=output.token_mask,
            token_spans=cognitive_map_token_spans,
        )

    @staticmethod
    def get_runtime_diagnostics(self, *, global_step: int | None = None) -> dict[str, float]:
        runtime = getattr(self, "understander_runtime", None)
        if runtime is None:
            return {}
        return runtime.runtime_diagnostics(global_step=global_step)

    @staticmethod
    def _ensure_attention_mask(
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if attention_mask is not None:
            return attention_mask
        return torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)

    @staticmethod
    def _select_action_context_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        prompt_input_ids: Optional[torch.Tensor] = None,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        generated_input_ids: Optional[torch.Tensor] = None,
        generated_attention_mask: Optional[torch.Tensor] = None,
        generator_prompt_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_attention_mask = self._ensure_attention_mask(input_ids, attention_mask)
        use_prompt_only_context = bool(generator_prompt_only)

        if use_prompt_only_context:
            if prompt_input_ids is not None:
                if prompt_attention_mask is not None:
                    return prompt_input_ids, prompt_attention_mask
                return prompt_input_ids, torch.ones_like(
                    prompt_input_ids,
                    dtype=base_attention_mask.dtype,
                    device=prompt_input_ids.device,
                )

            rank0_print(
                "[LayerwiseModel] Warning: generator_prompt_only=True but prompt_input_ids is None; "
                "fallback to original input_ids (pre-generation prompt)."
            )
            return input_ids, base_attention_mask

        if generated_input_ids is not None:
            if generated_attention_mask is not None:
                return generated_input_ids, generated_attention_mask
            return generated_input_ids, torch.ones_like(
                generated_input_ids,
                dtype=base_attention_mask.dtype,
                device=generated_input_ids.device,
            )

        return input_ids, base_attention_mask

    @staticmethod
    def _generate_coord_sequences(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        visual_memory_pixel_values_videos: Optional[torch.Tensor] = None,
        visual_memory_video_grid_thw: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], list[Optional[str]]]:
        # Filter out kwargs not supported by model.generate
        _generate_unsupported = {
            "num_samples",
            "smooth_sigma",
            "num_inference_steps",
            "chunk_ensemble",
            "act_lambda",
            "generator_images",
            "action_input",
            "generator_state",
            "understander_state",
        }
        kwargs = {k: v for k, v in kwargs.items() if k not in _generate_unsupported}
        tokenizer = self.understander_processor.tokenizer
        effective_attention_mask = self._ensure_attention_mask(input_ids, attention_mask)

        terminators = (
            [tokenizer.eos_token_id] if isinstance(tokenizer.eos_token_id, int) else list(tokenizer.eos_token_id or [])
        )
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            terminators.append(im_end)

        generation_inputs = self.understander_backend.generation_kwargs(
            input_ids=input_ids,
            attention_mask=effective_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
        )
        gen_output = self.understander.generate(
            **generation_inputs,
            max_new_tokens=256,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=False,
            eos_token_id=terminators,
            pad_token_id=tokenizer.pad_token_id,
            **kwargs,
        )
        generated_sequences = gen_output.sequences

        if tokenizer.pad_token_id is not None:
            generated_attention_mask = (generated_sequences != tokenizer.pad_token_id).to(
                effective_attention_mask.dtype
            )
        else:
            generated_attention_mask = torch.ones_like(
                generated_sequences,
                dtype=effective_attention_mask.dtype,
                device=generated_sequences.device,
            )

        new_tokens = generated_sequences[:, input_ids.shape[1] :]
        raw_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        loaded_pattern = self._load_prompt_config()
        default_pattern = r"(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)"
        pattern = loaded_pattern if loaded_pattern else default_pattern
        matched_texts = []
        for raw_text in raw_texts:
            matched = re.search(pattern, raw_text, re.DOTALL | re.IGNORECASE)
            matched_texts.append(matched.group(0) if matched else None)

        return generated_sequences, generated_attention_mask, raw_texts, matched_texts

    @staticmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        labels: torch.Tensor = None,
        prompt_input_ids: torch.Tensor = None,
        prompt_attention_mask: torch.Tensor = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        visual_memory_pixel_values_videos: Optional[torch.Tensor] = None,
        visual_memory_video_grid_thw: Optional[torch.Tensor] = None,
        # Run 27 P1
        visual_memory_pose_delta: Optional[torch.Tensor] = None,
        visual_memory_frame_gaps: Optional[torch.Tensor] = None,
        visual_memory_global_step: Optional[int] = None,
        visual_memory_image_counts_per_sample: Optional[torch.Tensor] = None,
        visual_memory_sample_indices: Optional[torch.Tensor] = None,
        visual_memory_view_indices: Optional[torch.Tensor] = None,
        visual_memory_states: Optional[torch.Tensor] = None,
        geometry_inputs_embeds: Optional[torch.Tensor] = None,
        geometry_attention_mask: Optional[torch.Tensor] = None,
        geometry_token_type_ids: Optional[torch.Tensor] = None,
        geometry_token_spans: Optional[torch.Tensor] = None,
        geometry_mark_as_visual: bool = False,
        prompt_geometry_token_spans: Optional[torch.Tensor] = None,
        cognitive_map_token_spans: Optional[torch.Tensor] = None,
        prompt_cognitive_map_token_spans: Optional[torch.Tensor] = None,
        geometry_memory_pixel_values: Optional[torch.Tensor] = None,
        geometry_memory_pose_delta: Optional[torch.Tensor] = None,
        geometry_memory_frame_gaps: Optional[torch.Tensor] = None,
        geometry_memory_arc_gap_m: Optional[torch.Tensor] = None,
        geometry_memory_intrinsics: Optional[torch.Tensor] = None,
        generator_images: torch.Tensor = None,
        action_input: BatchFeature = None,
        run_generator: bool = True,
        und_ar_mask: Optional[torch.Tensor] = None,
        gen_block_threshold: int | torch.Tensor = 1,
        generator_prompt_only: bool = False,
        infer_generate: bool = False,
        compute_lm_loss: bool = True,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
        flow_noise_seeds: Optional[torch.Tensor] = None,
        flow_time_seeds: Optional[torch.Tensor] = None,
        flow_rtc_prefix_seeds: Optional[torch.Tensor] = None,
        return_lm_logits: bool = False,
        return_lm_statistics: bool = False,
        **kwargs,
    ):
        del infer_generate
        flow_draw_bits = kwargs.pop("_flow_draw_bits", None)
        if flow_draw_bits is not None:
            if "noise" in flow_draw_bits:
                noise = flow_draw_bits["noise"].view(torch.float32)
            if "time" in flow_draw_bits:
                time = flow_draw_bits["time"].view(torch.float32)
        return self._forward_vla_inner(
            compute_lm=bool(compute_lm_loss),
            return_lm_logits=bool(return_lm_logits),
            return_lm_statistics=bool(return_lm_statistics),
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            prompt_input_ids=prompt_input_ids,
            prompt_attention_mask=prompt_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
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
            visual_memory_states=visual_memory_states,
            geometry_inputs_embeds=geometry_inputs_embeds,
            geometry_attention_mask=geometry_attention_mask,
            geometry_token_type_ids=geometry_token_type_ids,
            geometry_token_spans=geometry_token_spans,
            geometry_mark_as_visual=geometry_mark_as_visual,
            cognitive_map_token_spans=cognitive_map_token_spans,
            prompt_cognitive_map_token_spans=prompt_cognitive_map_token_spans,
            geometry_memory_pixel_values=geometry_memory_pixel_values,
            geometry_memory_pose_delta=geometry_memory_pose_delta,
            geometry_memory_frame_gaps=geometry_memory_frame_gaps,
            geometry_memory_arc_gap_m=geometry_memory_arc_gap_m,
            geometry_memory_intrinsics=geometry_memory_intrinsics,
            generator_images=generator_images,
            action_input=action_input,
            run_generator=run_generator,
            und_ar_mask=und_ar_mask,
            gen_block_threshold=gen_block_threshold,
            generator_prompt_only=generator_prompt_only,
            noise=noise,
            flow_time=time,
            flow_noise_seeds=flow_noise_seeds,
            flow_time_seeds=flow_time_seeds,
            flow_rtc_prefix_seeds=flow_rtc_prefix_seeds,
            **kwargs,
        )

    @staticmethod
    def _forward_vla_inner(
        self,
        compute_lm: bool,
        input_ids,
        attention_mask,
        position_ids,
        labels,
        prompt_input_ids,
        prompt_attention_mask,
        pixel_values,
        image_grid_thw,
        video_grid_thw,
        pixel_values_videos,
        generator_images,
        action_input,
        run_generator,
        und_ar_mask=None,
        gen_block_threshold: int | torch.Tensor = 1,
        generator_prompt_only=False,
        visual_memory_pixel_values_videos=None,
        visual_memory_video_grid_thw=None,
        # Run 27 P1
        visual_memory_pose_delta=None,
        visual_memory_frame_gaps=None,
        visual_memory_global_step=None,
        visual_memory_image_counts_per_sample=None,
        visual_memory_sample_indices=None,
        visual_memory_view_indices=None,
        visual_memory_states=None,
        geometry_inputs_embeds=None,
        geometry_attention_mask=None,
        geometry_token_type_ids=None,
        geometry_token_spans=None,
        geometry_mark_as_visual=False,
        prompt_geometry_token_spans=None,
        cognitive_map_token_spans=None,
        prompt_cognitive_map_token_spans=None,
        geometry_memory_pixel_values=None,
        geometry_memory_pose_delta=None,
        geometry_memory_frame_gaps=None,
        geometry_memory_arc_gap_m=None,
        geometry_memory_intrinsics=None,
        return_lm_logits: bool = False,
        return_lm_statistics: bool = False,
        noise=None,
        flow_time=None,
        flow_noise_seeds=None,
        flow_time_seeds=None,
        flow_rtc_prefix_seeds=None,
        **kwargs,
    ):
        if visual_memory_states is not None:
            raise ValueError("Historical proprio inputs have been removed; provide current proprio_state only")
        if not run_generator:
            return {
                "loss": torch.tensor(0.0, device=input_ids.device),
                "loss_lm": torch.tensor(0.0, device=input_ids.device),
                "loss_action": torch.tensor(0.0, device=input_ids.device),
            }

        profile_enabled = bool(getattr(self, "_enactive_profile_step_enabled", False))
        profile_times: dict[str, float] = {}

        def _profile_tick(name: str) -> None:
            if profile_enabled:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                profile_times[name] = time.perf_counter()

        _profile_tick("start")

        # T/T mode (GigaBrain-style):
        # - VLM processes full sequence (prompt + CoT + coords) for LM loss
        # - generator only sees prompt-portion und KV (PROMPT_ONLY)
        use_prompt_only_context = bool(generator_prompt_only)

        if geometry_inputs_embeds is None and geometry_memory_pixel_values is not None:
            geometry_inputs = self._project_geometry_memory(
                geometry_memory_pixel_values=geometry_memory_pixel_values,
                geometry_memory_pose_delta=geometry_memory_pose_delta,
                geometry_memory_frame_gaps=geometry_memory_frame_gaps,
                geometry_memory_arc_gap_m=geometry_memory_arc_gap_m,
                geometry_memory_intrinsics=geometry_memory_intrinsics,
                target_device=input_ids.device,
            )
            geometry_inputs_embeds = geometry_inputs.get("geometry_inputs_embeds")
            geometry_attention_mask = geometry_inputs.get("geometry_attention_mask", geometry_attention_mask)
            geometry_mark_as_visual = bool(geometry_inputs.get("geometry_mark_as_visual", geometry_mark_as_visual))
        geometry_token_count = None
        if geometry_inputs_embeds is not None:
            geometry_token_count = int(geometry_inputs_embeds.shape[1])
        cognitive_map_token_spans = self._shift_marker_spans_after_replacement(
            cognitive_map_token_spans,
            replaced_spans=geometry_token_spans,
            replacement_count=geometry_token_count,
        )

        und_context = self.understander_runtime.build_context(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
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
        und_context = self._apply_cognitive_map_to_und_context(
            und_context,
            visual_memory_pose_delta=visual_memory_pose_delta,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
            visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
            visual_memory_video_grid_thw=visual_memory_video_grid_thw,
            cognitive_map_token_spans=cognitive_map_token_spans,
            visual_memory_sample_indices=visual_memory_sample_indices,
            visual_memory_view_indices=visual_memory_view_indices,
        )
        _profile_tick("context")
        und_len = int(und_context["und_pad_mask"].shape[1])
        cognitive_map_token_count = None
        if cognitive_map_token_spans is not None:
            cognitive_map_token_count = int(und_context.get("cognitive_map_token_count", 0) or 0)
            if cognitive_map_token_count <= 0:
                raise ValueError("cognitive_map_token_spans were provided but no CognitiveMap tokens were inserted")

        if und_ar_mask is not None:
            und_ar_mask = self._align_sequence_for_memory_replacements(
                und_ar_mask,
                und_len=und_len,
                geometry_token_spans=geometry_token_spans,
                geometry_token_count=geometry_token_count,
                cognitive_map_token_spans=cognitive_map_token_spans,
                cognitive_map_token_count=cognitive_map_token_count,
                fill_value=0,
                prefix_tokens=0,
            )
        condition = BatchFeature(
            {
                "pi_und_context": und_context,
                "nav_embeddings": und_context,
            }
        )
        discrete_classifier = self._discrete_action_classifier()
        if discrete_classifier is not None or getattr(self, "_representation_training_enabled", False):
            condition["return_und_hidden"] = True

        # und_ar_mask: covers CoT / future token positions.
        #   0 = bidirectional, generator-visible  (prompt / images / hist tokens)
        #   1 = causal, generator-visibility depends on gen_block_threshold
        #   2 = causal future VQ / T/T coordinate labels
        # gen_block_threshold: minimum ar value that triggers generator blocking.
        # It may contain one value per sample for mixed context batches.
        #   1 → CoT(1) + future(2) blocked
        #   2 → CoT(1) visible, future(2) blocked
        #   3 → CoT(1) + future(2) visible
        if und_ar_mask is not None:
            condition.update(
                UnderstanderVisibility(
                    und_ar_mask=und_ar_mask,
                    gen_block_threshold=gen_block_threshold,
                ).condition_payload()
            )
        elif use_prompt_only_context and prompt_attention_mask is not None:
            # T/T mode: prompt=0 (bidir), coords=2 (causal + generator-blocked)
            prompt_lens = prompt_attention_mask.sum(dim=1)
            seq_positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            und_ar_mask = (seq_positions[None, :] >= prompt_lens[:, None]).long() * 2
            und_ar_mask = self._extend_prompt_mask_for_und(
                und_context=und_context,
                prompt_attention_mask=und_ar_mask,
                fill_value=0,
            )
            condition.update(
                UnderstanderVisibility(
                    und_ar_mask=und_ar_mask,
                    gen_block_threshold=1,
                ).condition_payload()
            )
        elif not use_prompt_only_context and prompt_attention_mask is not None:
            # full_cot_gen / full_cot_cache: CoT=1 (causal, generator-visible)
            # full_no_cot: prompt_len == seq_len → all 0 (no effect)
            prompt_lens = prompt_attention_mask.sum(dim=1)
            seq_positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            und_ar_mask = (seq_positions[None, :] >= prompt_lens[:, None]).long()
            und_ar_mask = self._extend_prompt_mask_for_und(
                und_context=und_context,
                prompt_attention_mask=und_ar_mask,
                fill_value=0,
            )
            condition.update(
                UnderstanderVisibility(
                    und_ar_mask=und_ar_mask,
                    gen_block_threshold=2,  # only block ar>=2 (none in these modes)
                ).condition_payload()
            )

        # LM loss: use collator labels (prompt=-100, coords=real tokens)
        # Collator labels are NOT shifted; apply next-token shift + image mask here
        # Fallback to auto-constructed labels when collator labels unavailable (eval)
        if compute_lm:
            lm_labels = self._shift_lm_labels_for_und(
                input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
            )
            condition["und_aux_labels"] = self._align_sequence_for_memory_replacements(
                lm_labels,
                und_len=und_len,
                geometry_token_spans=geometry_token_spans,
                geometry_token_count=geometry_token_count,
                cognitive_map_token_spans=cognitive_map_token_spans,
                cognitive_map_token_count=cognitive_map_token_count,
                fill_value=-100,
                mask_position_before_span=True,
                prefix_tokens=0,
            )

        _profile_tick("generator_start")
        flow_model = getattr(self.generator, "flow_model", None)
        if profile_enabled and flow_model is not None:
            flow_model._enactive_profile_step_enabled = True
        outputs = self.generator(
            condition=condition,
            images=generator_images,
            action_input=action_input,
            noise=noise,
            time=flow_time,
            noise_seeds=flow_noise_seeds,
            time_seeds=flow_time_seeds,
            rtc_prefix_seeds=flow_rtc_prefix_seeds,
            **self._execution._generator_forward_kwargs(self, kwargs),
        )
        _profile_tick("generator")
        outputs["loss_action"] = outputs["loss"]

        und_output = outputs.pop("und_output", None)
        und_aux_labels = outputs.pop("und_aux_labels", None)
        lm_outputs = self._compute_und_lm_outputs(
            und_output=und_output,
            lm_labels=und_aux_labels,
            return_lm_logits=bool(return_lm_logits),
            return_lm_statistics=bool(return_lm_statistics),
        )
        outputs.update(lm_outputs)
        loss_lm = outputs.get("loss_lm")
        if loss_lm is not None:
            outputs["loss"] = outputs["loss_action"] + loss_lm
        if getattr(self, "_representation_training_enabled", False):
            from enactive.modeling.models.layerwise.action_flow.representation import reconstruction_outputs

            reconstruction_outputs(self, outputs, und_output, und_context["und_pad_mask"])
        self._compute_discrete_action_outputs(
            outputs=outputs,
            und_output=und_output,
            und_pad_mask=und_context["und_pad_mask"],
            action_input=action_input,
            und_ar_mask=condition.get("und_ar_mask"),
            gen_block_threshold=condition.get("gen_block_threshold", 1),
        )
        _profile_tick("end")
        if profile_enabled:
            profile = {
                "model_forward_inner_s": profile_times["end"] - profile_times["start"],
                "model_build_context_s": profile_times["context"] - profile_times["start"],
                "model_condition_prep_s": profile_times["generator_start"] - profile_times["context"],
                "model_generator_s": profile_times["generator"] - profile_times["generator_start"],
                "model_postprocess_s": profile_times["end"] - profile_times["generator"],
                "model_und_len": und_len,
            }
            flow_profile = getattr(flow_model, "_enactive_last_forward_profile", None)
            if isinstance(flow_profile, dict):
                profile.update(flow_profile)
            self._enactive_last_forward_profile = profile
            self._enactive_profile_step_enabled = False
        # DDP _post_forward → _tree_flatten_with_rref does NOT recurse into
        # UserDict subclasses (BatchFeature). Returning a plain dict so each
        # tensor inside is flattened individually and wrapped by _DDPSink.apply
        # → _DDPSink.backward fires → Reducer._delay_all_reduce queued → static
        # graph completes its first iteration → comm_hook actually runs.
        return dict(outputs)

    @staticmethod
    def build_understander_condition(self, **kwargs: Any) -> dict[str, Any]:
        for name in ("memory_state", "memory_active_mask", "memory_temporal_position", "memory_bypass"):
            kwargs.pop(name, None)
        return build_mot_understander_condition(self, kwargs)

    @staticmethod
    def generate_policy_action(self, understander_condition, **kwargs: Any) -> BatchFeature:
        if self.stream_capabilities.supports_stateful_policy:
            return generate_memory_policy_action(self, understander_condition, **kwargs)
        return generate_mot_policy_action(self, understander_condition, **kwargs)

    @staticmethod
    def adapt_model_inputs(
        self,
        inputs: dict[str, Any],
        *,
        training: bool,
        image_training_augmentation: str | None = None,
    ) -> dict[str, Any]:
        return adapt_openpi_pi05_batch(
            self,
            inputs,
            training=training,
            image_training_augmentation=image_training_augmentation,
        )

    @staticmethod
    def cuda_graph_training_input_preparer(self, prefix_length):
        from enactive.modeling.models.layerwise.action_flow.runtime import build_cuda_graph_training_preparer

        return build_cuda_graph_training_preparer(self, prefix_length)

    @staticmethod
    def build_training_feature_adapter(
        self,
        *,
        sample_contract: str,
        checkpoint_metadata=None,
        policy_tokenizer_path,
        norm_stats,
        prompt_collator_enabled: bool = False,
        prompt_collator_requires_cot: bool = False,
    ):
        return build_pi05_training_feature_adapter(
            self,
            sample_contract=sample_contract,
            policy_tokenizer_path=policy_tokenizer_path,
            norm_stats=norm_stats,
            prompt_collator_enabled=prompt_collator_enabled,
            prompt_collator_requires_cot=prompt_collator_requires_cot,
        )

    @staticmethod
    def build_training_batch_adapter(self, **_kwargs):
        return adapt_pi_training_batch

    @staticmethod
    def configure_policy_input_runtime(
        self,
        *,
        checkpoint,
        manifest: dict[str, Any],
        num_inference_steps: int,
        prompt_path=None,
    ) -> dict[str, Any]:
        if getattr(self.config, "policy_input", None) is not None:
            metadata = LayerwiseExecution.configure_policy_input_runtime(
                self,
                checkpoint=checkpoint,
                manifest=manifest,
                num_inference_steps=num_inference_steps,
                prompt_path=prompt_path,
            )
            if getattr(self, "rlt_actor", None) is not None:
                metadata.update(
                    policy_action_horizon=self.rlt_actor.chunk_size,
                    default_execute_horizon=self.rlt_actor.chunk_size,
                    supports_rtc=False,
                )
            return metadata
        return configure_pi05_policy_input_runtime(
            self,
            checkpoint=checkpoint,
            manifest=manifest,
            num_inference_steps=num_inference_steps,
            prompt_path=prompt_path,
        )

    @staticmethod
    def configure_inference_runtime(
        self,
        *,
        compile_mode: str = "none",
        training: bool = False,
    ) -> dict[str, str]:
        mode = str(compile_mode).strip().lower()
        if mode != "none" and (training or bool(getattr(self, "training", False))):
            raise ValueError("Inference compilation cannot be enabled while the model is training")
        flow_model = getattr(getattr(self, "generator", None), "flow_model", None)
        configure = getattr(flow_model, "configure_inference_compilation", None)
        if not callable(configure):
            if mode == "none":
                return {"compile_mode": mode}
            raise ValueError(
                "Action-flow checkpoint does not expose configure_inference_compilation; "
                f"cannot enable inference.compile_mode={mode!r}"
            )
        configure(mode)
        return {"compile_mode": mode}

    @staticmethod
    def build_policy_inputs(
        self,
        *,
        instruction: str,
        rgb_views,
        proprio_state,
        device: torch.device,
        visual_memory_frames=None,
        visual_memory_states=None,
        visual_memory_frame_gaps=None,
    ) -> dict[str, Any]:
        if getattr(self.config, "policy_input", None) is not None:
            inputs = LayerwiseExecution.build_policy_inputs(
                self,
                instruction=instruction,
                rgb_views=rgb_views,
                proprio_state=proprio_state,
                device=device,
                visual_memory_frames=visual_memory_frames,
                visual_memory_states=visual_memory_states,
                visual_memory_frame_gaps=visual_memory_frame_gaps,
            )
            if getattr(self, "rlt_actor", None) is not None:
                inputs["action_input"]["physical_state"] = torch.as_tensor(
                    np.array(proprio_state, copy=True), dtype=torch.float32, device=device
                )[None]
            return inputs
        return build_pi05_policy_inputs(
            self,
            instruction=instruction,
            rgb_views=rgb_views,
            proprio_state=proprio_state,
            device=device,
            visual_memory_frames=visual_memory_frames,
            visual_memory_states=visual_memory_states,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
        )

    @staticmethod
    def build_policy_inputs_batch(self, **kwargs: Any) -> dict[str, Any]:
        if getattr(self.config, "policy_input", None) is not None:
            return LayerwiseExecution.build_policy_inputs_batch(self, **kwargs)
        return build_pi05_policy_inputs_batch(self, **kwargs)

    @staticmethod
    def policy_inference_kwargs(self) -> dict[str, Any]:
        if getattr(self.config, "policy_input", None) is not None:
            return LayerwiseExecution.policy_inference_kwargs(self)
        return pi05_policy_inference_kwargs(self)

    @staticmethod
    def infer_policy(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return infer_action_flow_policy(self, inputs)

    @staticmethod
    def action_prefix_training_max_delay_steps(self) -> int:
        flow_config = getattr(
            getattr(getattr(self, "generator", None), "flow_model", None),
            "config",
            None,
        )
        return int(getattr(flow_config, "rtc_training_max_delay_steps", 0) or 0)

    @staticmethod
    def supports_policy_action_prefix_guidance(self) -> bool:
        return self.stream_capabilities.supports_action_prefix_guidance

    @staticmethod
    def encode_policy_action_prefix(
        self,
        actions,
        *,
        proprio_state=None,
        device: torch.device,
        normalizer=None,
    ) -> torch.Tensor:
        if getattr(self.config, "policy_input", None) is not None:
            from enactive.modeling.models.common.policy_runtime import encode_default_policy_action_prefix

            return encode_default_policy_action_prefix(
                self, actions, device=device, normalizer=normalizer, proprio_state=proprio_state
            )
        return encode_pi_policy_action_prefix(
            self,
            actions,
            proprio_state=proprio_state,
            device=device,
            normalizer=normalizer,
        )

    @staticmethod
    def decode_policy_actions(
        self,
        output: dict[str, Any],
        *,
        proprio_state,
    ) -> np.ndarray:
        if getattr(self.config, "policy_input", None) is not None:
            return LayerwiseExecution.decode_policy_actions(self, output, proprio_state=proprio_state)
        return decode_pi05_policy_actions(
            self,
            output,
            proprio_state=proprio_state,
        )

    @staticmethod
    def configure_generator_memory(self, config):
        self.generator.flow_model.configure_generator_memory(config)

    @staticmethod
    def generator_memory_module(self):
        return self.generator.flow_model.generator_memory

    @staticmethod
    def analysis_memory_context_factory(
        self, policy_state: GeneratorPolicyState, *, action_dim: int, memory_bypass: bool = False
    ):
        """Replay from explicit pre-action memory without publishing a candidate."""
        batch_size = validate_policy_state(self, policy_state)
        return self.generator.flow_model.inference_memory_context_factory(
            memory_state=policy_state.memory_state,
            memory_active_mask=torch.ones(batch_size, dtype=torch.bool, device=policy_state.temporal_position.device),
            memory_temporal_position=policy_state.temporal_position,
            memory_valid_action_dim=action_dim,
            memory_bypass=memory_bypass,
        )

    @staticmethod
    def validate_distillation_teacher(self, teacher, *, history_num_frames=None):
        if not self.stream_capabilities.supports_stateful_policy:
            return LayerwiseExecution.validate_distillation_teacher(
                self, teacher, history_num_frames=history_num_frames
            )
        if history_num_frames is not None and history_num_frames <= 1:
            raise ValueError("Distillation teacher requires an explicit historical visual context")
        if (
            not isinstance(teacher.generator, ActionFlowGenerator)
            or teacher.generator.flow_model.generator_memory is not None
        ):
            raise ValueError("Distillation requires a stateless action-flow teacher")
        teacher_config = teacher.generator.flow_model.config
        if int(getattr(teacher_config, "rtc_training_max_delay_steps", 0)) > 0:
            raise ValueError("Distillation teacher must disable RTC to share the flow query")
        for name in ("action_dim", "action_horizon", "max_state_dim", "state_input_mode", "use_absolute_trajectory"):
            if getattr(teacher_config, name, None) != getattr(self.generator.flow_model.config, name, None):
                raise ValueError(f"Teacher/student action contract differs: {name}")
