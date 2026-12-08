from __future__ import annotations

from copy import deepcopy
from inspect import Parameter, signature

from transformers import PretrainedConfig

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
    FlowmatchingGeneratorConfig,
    find_retired_training_rtc_fields,
    normalize_flow_matching_padding_mode,
)
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    normalize_conditioned_action_core,
    validate_conditioned_guidance_scale,
)


# Conditioning dim the standalone generator is pretrained for. The generator is
# trained generator-only (before any understander exists), so this is a fixed
# interface contract, not a value derivable from a backbone. Full-policy init
# preserves this width and lets its Q-Former/MLP map the VLM's hidden states
# into the generator's condition space. Only an identity projector requires
# the VLM and generator condition widths to match.
CONDITIONED_GENERATOR_CONDITION_DIM = 2048


def default_attention_heads(width: int, preferred: int = 32) -> int:
    if width <= 0:
        raise ValueError(f"Attention width must be positive, got {width}")
    return next(heads for heads in range(min(width, preferred), 0, -1) if width % heads == 0)


def _constructor_defaults(component: type) -> dict:
    return {
        name: deepcopy(parameter.default)
        for name, parameter in signature(component.__init__).parameters.items()
        if parameter.default is not Parameter.empty and not name.startswith("_")
    }


def cross_attention_dit_defaults(*, und_embedding_dim: int | None = None) -> dict:
    """Fresh cross-core structure. VLM-dependent dimensions stay null until binding."""
    from enactive.modeling.models.conditioned.cross_attention_dit import CrossAttentionDiT, SelfAttentionTransformer

    vl_heads = None if und_embedding_dim is None else default_attention_heads(und_embedding_dim)
    diffusion = {
        **_constructor_defaults(CrossAttentionDiT),
        "attention_head_dim": 48,
        "cross_attention_dim": und_embedding_dim,
        "dropout": 0.2,
        "interleave_self_attention": True,
        "num_attention_heads": 32,
        "num_layers": 16,
        "output_dim": FlowmatchingGeneratorConfig.hidden_size,
        "positional_embeddings": None,
    }
    generator = {
        "add_pos_embed": FlowmatchingGeneratorConfig.add_pos_embed,
        "und_embedding_dim": und_embedding_dim,
        "diffusion_model_cfg": diffusion,
        "hidden_size": diffusion["output_dim"],
        "input_embedding_dim": diffusion["num_attention_heads"] * diffusion["attention_head_dim"],
        "max_seq_len": FlowmatchingGeneratorConfig.max_seq_len,
        "max_state_dim": 64,
        "max_num_embodiments": FlowmatchingGeneratorConfig.max_num_embodiments,
        "expand_batch": FlowmatchingGeneratorConfig.expand_batch,
        "cfg_scale": FlowmatchingGeneratorConfig.cfg_scale,
        "noise_beta_alpha": FlowmatchingGeneratorConfig.noise_beta_alpha,
        "noise_beta_beta": FlowmatchingGeneratorConfig.noise_beta_beta,
        "noise_s": FlowmatchingGeneratorConfig.noise_s,
        "num_inference_timesteps": 4,
        "num_timestep_buckets": FlowmatchingGeneratorConfig.num_timestep_buckets,
        "num_target_vision_tokens": FlowmatchingGeneratorConfig.num_target_vision_tokens,
        "use_vlln": FlowmatchingGeneratorConfig.use_vlln,
        "vl_self_attention_cfg": {
            **_constructor_defaults(SelfAttentionTransformer),
            "attention_head_dim": None if vl_heads is None else und_embedding_dim // vl_heads,
            "dropout": 0.2,
            "num_attention_heads": vl_heads,
            "num_layers": 4,
            "positional_embeddings": None,
        },
        "q_sources": ["vision", "state", "action"],
        "kv_sources": ["condition"],
    }
    component = _constructor_defaults(ConditionedGeneratorConfig)
    component.pop("action_core")
    return {
        **component,
        "generator_cfg": generator,
        "num_vision_tokens": generator["num_target_vision_tokens"],
        "num_condition_tokens": generator["num_target_vision_tokens"],
        "q_former_layers": 1,
        "q_former_heads": default_attention_heads(generator["input_embedding_dim"]),
    }


def build_cross_attention_dit_config(
    *, und_embedding_dim: int, model_dtype: str, action_horizon: int = 32,
    action_dim: int = 32, dinov2_encoder_name: str = "vits",
) -> dict:
    structure = cross_attention_dit_defaults(und_embedding_dim=und_embedding_dim)
    structure["dinov2_encoder_name"] = dinov2_encoder_name
    structure["generator_cfg"].update(
        action_dim=int(action_dim), action_horizon=int(action_horizon), model_dtype=model_dtype,
        max_action_dim=32, tune_diffusion_model=True, tune_projector=True,
    )
    return structure


def default_conditioned_generator_raw(
    *, und_embedding_dim: int, model_dtype: str, action_horizon: int = 32,
) -> dict:
    """Materialize the generator portion of a fresh cross-core component."""
    return build_cross_attention_dit_config(
        und_embedding_dim=und_embedding_dim, model_dtype=model_dtype, action_horizon=action_horizon,
    )["generator_cfg"]


def joint_attention_dit_defaults(*, und_embedding_dim: int | None = None, action_dim: int | None = None) -> dict:
    """Fresh joint-core structure. The default state width follows the action width."""
    num_heads, head_dim = 24, 64
    return {"generator_cfg": {
        "max_state_dim": action_dim,
        "und_embedding_dim": und_embedding_dim,
        "cfg_scale": 1.0,
        "num_timestep_buckets": FlowmatchingGeneratorConfig.num_timestep_buckets,
        "num_inference_timesteps": 10,
        "joint_hidden_dim": num_heads * head_dim,
        "joint_num_blocks": 6,
        "joint_num_attention_heads": num_heads,
        "joint_attention_head_dim": head_dim,
        "joint_time_dim": 256,
    }}


def _drop_architectures(value):
    if isinstance(value, dict):
        return {key: _drop_architectures(child) for key, child in value.items() if str(key).lower() != "architectures"}
    if isinstance(value, list):
        return [_drop_architectures(item) for item in value]
    return value


class ConditionedGeneratorConfig(PretrainedConfig):
    model_type = "conditioned_flow_matching_generator"

    def __init__(
        self,
        generator_cfg: FlowmatchingGeneratorConfig | dict | None = None,
        action_core: str = CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
        num_vision_tokens: int = 32,
        num_condition_tokens: int = 32,
        dinov2_encoder_name: str = "vits",
        q_former_layers: int = 4,
        q_former_heads: int = 32,
        q_former_dropout: float = 0.2,
        **kwargs,
    ):
        assert_brand_neutral_checkpoint_payload(
            {
                "generator_cfg": generator_cfg.to_dict()
                if isinstance(generator_cfg, PretrainedConfig)
                else generator_cfg,
                **kwargs,
            },
            artifact_name="conditioned generator config",
        )
        retired_rtc_fields = find_retired_training_rtc_fields(kwargs)
        if retired_rtc_fields:
            raise ValueError(
                "Retired training RTC fields are not accepted by Conditioned generator code: "
                f"{retired_rtc_fields}. Use rtc_training_max_delay_steps; "
                "migrate old checkpoints with tools/checkpoint/migrate_artifact_schema.py."
            )
        super().__init__(**kwargs)
        if isinstance(generator_cfg, dict):
            generator_cfg = dict(generator_cfg)
            generator_cfg.pop("norm_stats", None)
            self.generator_cfg = FlowmatchingGeneratorConfig(**generator_cfg)
        else:
            self.generator_cfg = generator_cfg or FlowmatchingGeneratorConfig()
        padding_mode = normalize_flow_matching_padding_mode(
            getattr(self.generator_cfg, "flow_matching_padding_mode", None)
        )
        if padding_mode != FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE:
            raise ValueError(
                "ConditionedGeneratorConfig currently supports only "
                "flow_matching_padding_mode='padded_denoise'"
            )
        if "generator_type" in kwargs:
            raise ValueError(
                "generator_type is retired; migrate the checkpoint to action_core"
            )
        self.action_core = normalize_conditioned_action_core(action_core)
        if self.action_core == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT:
            validate_conditioned_guidance_scale(self.action_core, vars(self.generator_cfg).get("cfg_scale"))
            self.generator_cfg.cfg_scale = 1.0
        self.num_vision_tokens = num_vision_tokens
        self.num_condition_tokens = num_condition_tokens
        self.dinov2_encoder_name = dinov2_encoder_name
        self.q_former_layers = q_former_layers
        self.q_former_heads = q_former_heads
        self.q_former_dropout = q_former_dropout

    def to_diff_dict(self) -> dict:
        """Keep the component ABI's action horizon explicit on disk."""

        payload = _drop_architectures(super().to_diff_dict())
        generator_payload = payload.get("generator_cfg")
        if not isinstance(generator_payload, dict):
            generator_payload = _drop_architectures(self.generator_cfg.to_diff_dict())
            payload["generator_cfg"] = generator_payload
        generator_payload["action_horizon"] = int(self.generator_cfg.action_horizon)
        return payload

    def to_dict(self) -> dict:
        payload = _drop_architectures(super().to_dict())
        assert_brand_neutral_checkpoint_payload(
            payload, artifact_name="conditioned generator config"
        )
        return payload


__all__ = [
    "CONDITIONED_GENERATOR_CONDITION_DIM",
    "ConditionedGeneratorConfig",
    "build_cross_attention_dit_config",
    "cross_attention_dit_defaults",
    "default_attention_heads",
    "default_conditioned_generator_raw",
    "joint_attention_dit_defaults",
]
