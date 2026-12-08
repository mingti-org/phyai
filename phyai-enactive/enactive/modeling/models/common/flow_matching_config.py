from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from transformers import PretrainedConfig

from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
    normalize_generator_attention_layout,
)
from enactive.modeling.models.common.state_input import normalize_state_input_mode
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.common.operator_config import reject_retired_mot_configuration_fields
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import GATED_RESIDUAL_EAGER
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


ADARMS_LAYOUT_FUSED_PER_LAYER = "fused_per_layer"
ADARMS_LAYOUT_SPLIT_PER_NORM = "split_per_norm"
FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE = "padded_denoise"
FLOW_MATCHING_PADDING_MODE_VALID_ONLY = "valid_only"
GENERATOR_ATTENTION_MODE_FULL = GENERATOR_ATTENTION_LAYOUT_FULL
GENERATOR_ATTENTION_MODE_MATCH_UNDERSTANDER = GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER

_ADARMS_LAYOUT_VALUES = {
    ADARMS_LAYOUT_FUSED_PER_LAYER,
    ADARMS_LAYOUT_SPLIT_PER_NORM,
}
_FLOW_MATCHING_PADDING_MODE_VALUES = {
    FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
}

LEGACY_PI_TRAINING_RTC_FIELDS = frozenset(
    {
        "pi0_use_training_rtc",
        "rtc_train_max_delay",
        "rtc_train_delay_sampling",
    }
)
RETIRED_RTC_SAMPLING_FIELD = "rtc_training_delay_sampling"
RETIRED_TRAINING_RTC_FIELDS = LEGACY_PI_TRAINING_RTC_FIELDS | {RETIRED_RTC_SAMPLING_FIELD}


def find_retired_training_rtc_fields(
    *configs: Mapping[str, object] | None,
) -> tuple[str, ...]:
    """Find retired RTC names at any nested config level."""

    found: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            found.update(RETIRED_TRAINING_RTC_FIELDS.intersection(value))
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    for config in configs:
        if config is not None:
            visit(config)
    return tuple(sorted(found))


def normalize_adarms_layout(value: str | None) -> str:
    """Return the configured adaRMS layout name."""

    raw = ADARMS_LAYOUT_SPLIT_PER_NORM if value is None else str(value).strip().lower()
    if raw not in _ADARMS_LAYOUT_VALUES:
        valid = ", ".join(sorted(_ADARMS_LAYOUT_VALUES))
        raise ValueError(f"adarms_layout must be one of {valid}; got {value!r}")
    return raw


def normalize_flow_matching_padding_mode(value: str | None) -> str:
    """Return the checkpoint-owned padded-action flow-matching behavior."""

    raw = FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE if value is None else str(value).strip().lower()
    if raw not in _FLOW_MATCHING_PADDING_MODE_VALUES:
        valid = ", ".join(sorted(_FLOW_MATCHING_PADDING_MODE_VALUES))
        raise ValueError(f"flow_matching_padding_mode must be one of {valid}; got {value!r}")
    return raw


def normalize_flow_matching_loss_reduction(value: str | None) -> str:
    """Select the reduction arithmetic without changing effective loss masks."""
    normalized = "masked_mean" if value is None else str(value).strip().lower()
    if normalized not in {"masked_mean", "dense_mean"}:
        raise ValueError(f"flow_matching_loss_reduction must be masked_mean or dense_mean; got {value!r}")
    return normalized


def flow_matching_padding_mode_from_model_config(config: object) -> str:
    """Resolve the effective padding mode from a model or generator config."""

    if isinstance(config, Mapping):
        dit_config = config.get("dit_config")
    else:
        dit_config = getattr(config, "dit_config", None)
    generator_config = dit_config.get("generator_cfg") if isinstance(dit_config, Mapping) else None
    if isinstance(generator_config, Mapping):
        value = generator_config.get("flow_matching_padding_mode")
    elif generator_config is not None:
        value = getattr(generator_config, "flow_matching_padding_mode", None)
    elif isinstance(config, Mapping):
        value = config.get("flow_matching_padding_mode")
    else:
        value = getattr(config, "flow_matching_padding_mode", None)
    return normalize_flow_matching_padding_mode(value)


def flow_matching_loss_reduction_from_model_config(config: object) -> str:
    """Resolve the effective loss reduction from a model or generator config."""

    top_level = (
        config.get("flow_matching_loss_reduction")
        if isinstance(config, Mapping)
        else getattr(config, "flow_matching_loss_reduction", None)
    )
    if top_level is not None:
        return normalize_flow_matching_loss_reduction(top_level)
    if isinstance(config, Mapping):
        dit_config = config.get("dit_config")
    else:
        dit_config = getattr(config, "dit_config", None)
    generator_config = dit_config.get("generator_cfg") if isinstance(dit_config, Mapping) else None
    if isinstance(generator_config, Mapping):
        value = generator_config.get("flow_matching_loss_reduction")
    elif generator_config is not None:
        value = getattr(generator_config, "flow_matching_loss_reduction", None)
    elif isinstance(config, Mapping):
        value = config.get("flow_matching_loss_reduction")
    else:
        value = getattr(config, "flow_matching_loss_reduction", None)
    return normalize_flow_matching_loss_reduction(value)


@dataclass
class FlowmatchingGeneratorConfig(PretrainedConfig):
    """Shared generator configuration used by conditioned and action-flow generators."""

    add_pos_embed: bool = field(default=True, metadata={"help": "Whether to add positional embedding"})
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})
    diffusion_model_cfg: dict[str, object] | None = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(default=1536, metadata={"help": "Input embedding channel dimension."})
    und_embedding_dim: int = field(default=1536, metadata={"help": "Understanding stream embedding channel dimension."})
    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Padded/full action dimension used by the generator."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    max_state_dim: int = field(default=None, metadata={"help": "Max state dimension."})
    state_input_mode: str = field(
        default="gen",
        metadata={
            "help": (
                "Action-flow generator state placement: 'gen' keeps the continuous state token "
                "in the generation/action stream before action tokens; 'und' removes "
                "that gen token and expects state to be discretized into the understanding "
                "stream prompt; 'both' enables both paths for ablation."
            )
        },
    )
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    flow_randomness: str = field(
        default="sample_seed",
        metadata={"help": "Flow draw source: sample_seed or process_rng (device Gaussian, CPU Beta)."},
    )
    noise_s: float = field(default=0.999, metadata={"help": "Flow matching noise Beta distribution s."})
    training_noise_std: float = field(
        default=1.0,
        metadata={
            "help": (
                "Standard deviation of the Gaussian endpoint used during flow-matching training. "
                "1.0 keeps the original stochastic PI objective; lower values probe low-variance "
                "or deterministic generator training."
            )
        },
    )
    flow_matching_loss_reduction: str = field(
        default="masked_mean",
        metadata={
            "help": "Loss reduction: masked_mean preserves weighted sum/count; dense_mean requires an all-one effective mask."
        },
    )
    flow_matching_padding_mode: str = field(
        default=FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
        metadata={
            "help": (
                "Padded action behavior for flow matching. padded_denoise supervises the full "
                "model width; valid_only masks padded dimensions before the network and excludes "
                "them from the loss. Pi supports both modes; conditioned currently accepts only "
                "padded_denoise."
            )
        },
    )
    rtc_training_max_delay_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Maximum clean action-prefix length sampled during trained real-time chunking. "
                "0 disables RTC conditioning; positive values sample uniformly from [0, value]."
            )
        },
    )
    num_timestep_buckets: int = field(default=1000, metadata={"help": "Number of timestep discretization buckets."})
    num_inference_timesteps: int = field(
        default=None, metadata={"help": "Number of inference steps for noise diffusion."}
    )
    inference_init_mode: str = field(
        default="gaussian",
        metadata={
            "help": "Initial latent for flow inference: gaussian (default) or zero for deterministic consensus probing."
        },
    )
    cfg_scale: float = field(default=2.0, metadata={"help": "Classifier-free guidance scale used during inference."})
    pi0_use_cfg: bool = field(
        default=False,
        metadata={"help": "Enable CFG branch in pi mode inference. Default False for strict openpi behavior."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(default=True, metadata={"help": "Whether to tune the diffusion model."})
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})
    q_sources: tuple[str, ...] = field(
        default_factory=lambda: ("state", "vision", "action"),
        metadata={"help": "Ordered sources used as transformer queries."},
    )
    kv_sources: tuple[str, ...] = field(
        default_factory=lambda: ("condition",),
        metadata={"help": "Ordered sources used as transformer keys/values."},
    )
    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)
    vl_self_attention_cfg: dict[str, object] | None = field(default=None)
    num_target_vision_tokens: int = field(default=32, metadata={"help": "Number of target vision tokens."})
    generator_hidden_size: int | None = field(
        default=None, metadata={"help": "Hidden size for pi mode generator. None=same as und."}
    )
    generator_intermediate_size: int | None = field(
        default=None, metadata={"help": "FFN intermediate size for pi mode generator. None=same as und."}
    )
    generator_attention_layout: str = field(
        default=GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
        metadata={
            "help": (
                "Generator attention layout. match_understander preserves the backend decoder layout; "
                "full builds a full-attention generator at every layer while leaving the understander unchanged."
            )
        },
    )
    operators: dict = field(
        default_factory=lambda: operators_to_dicts({
            "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            "prefix_attention": ATTENTION_PROVIDER_DEFAULT_INHERIT,
            "gated_residual": GATED_RESIDUAL_EAGER,
        }),
        metadata={"help": "Two-part generator operator selections ({numerics, backend})."},
    )
    training_attention_execution: str = field(
        default="split",
        metadata={
            "help": "Loss forward attention: split or joint. Joint execution combines compatible rotary inputs automatically. Cached inference remains split."
        },
    )
    adarms_layout: str = field(
        default=ADARMS_LAYOUT_SPLIT_PER_NORM,
        metadata={
            "help": (
                "Pi adaptive RMSNorm layout. fused_per_layer uses the existing Enactive "
                "per-layer 6H projection. split_per_norm uses separate input/post/final "
                "3H projections matching OpenPI pi0.5 weight layout."
            )
        },
    )
    enable_relative_aux_abs_loss: bool = field(
        default=False,
        metadata={
            "help": "Enable the auxiliary absolute-trajectory loss that is only used during relative/delta_pose training."
        },
    )
    relative_aux_abs_loss_apply_above_t_min: bool = field(
        default=False,
        metadata={
            "help": "Gate the relative-mode auxiliary absolute-trajectory loss to samples with t >= relative_aux_abs_loss_t_min."
        },
    )
    relative_aux_abs_loss_t_min: float = field(
        default=0.6,
        metadata={"help": "Minimum flow-matching t for enabling the relative-mode auxiliary absolute-trajectory loss."},
    )
    relative_aux_abs_loss_use_timestep_reweight: bool = field(
        default=False,
        metadata={"help": "Reweight the relative-mode auxiliary absolute-trajectory loss across the horizon."},
    )
    relative_aux_abs_loss_use_circular_yaw: bool = field(
        default=False,
        metadata={"help": "Use wrapped angular error for yaw in the relative-mode auxiliary absolute-trajectory loss."},
    )
    abs_loss_update_interval: int = field(
        default=10,
        metadata={
            "help": "Forward-step interval for adapting the relative-mode auxiliary absolute-trajectory loss scale."
        },
    )
    abs_loss_scale_beta: float = field(
        default=0.3,
        metadata={"help": "EMA beta for adapting the relative-mode auxiliary absolute-trajectory loss scale."},
    )
    abs_loss_scale_max: float = field(
        default=10.0,
        metadata={"help": "Maximum raw adaptive scale for the relative-mode auxiliary absolute-trajectory loss."},
    )
    abs_loss_scale_warmup_steps: int = field(
        default=0,
        metadata={
            "help": "Training forward steps used to ramp in the effective auxiliary absolute-trajectory loss scale."
        },
    )
    relative_loss_use_timestep_reweight: bool = field(
        default=False,
        metadata={"help": "Reweight the relative/delta_pose flow-matching loss so later steps get higher weight."},
    )
    relative_loss_small_action_boost: float = field(
        default=0.0,
        metadata={"help": "Extra weight for relative/delta_pose steps where GT velocity is near-zero."},
    )
    relative_velocity_smooth_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the relative/delta_pose velocity smoothness penalty on consecutive steps."},
    )
    relative_aux_endpoint_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Extra endpoint XYZ trajectory loss weight in normalized absolute-trajectory space."},
    )
    relative_aux_heading_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Extra final yaw/heading loss weight using circular degrees normalized by traj yaw range."},
    )
    relative_aux_yaw_range_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Extra loss on predicted vs GT absolute yaw range."},
    )
    use_absolute_trajectory: bool = field(
        default=False,
        metadata={
            "help": "Target trajectory space for action learning: False (relative delta_pose) or True (absolute abs_pose)."
        },
    )

    def __getitem__(self, key):
        return getattr(self, key)

    def __init__(self, **kwargs):
        retired_rtc_fields = find_retired_training_rtc_fields(kwargs)
        if retired_rtc_fields:
            raise ValueError(
                "Retired training RTC fields are not accepted: "
                f"{retired_rtc_fields}. Use rtc_training_max_delay_steps; "
                "migrate old checkpoints with tools/checkpoint/migrate_artifact_schema.py."
            )
        if "generator_attention_mode" in kwargs:
            raise ValueError("generator_attention_mode is unsupported; use generator_attention_layout")
        reject_retired_mot_configuration_fields(kwargs)
        attention_layout = normalize_generator_attention_layout(
            kwargs.pop("generator_attention_layout", None),
        )
        kwargs["generator_attention_layout"] = attention_layout
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)
        if getattr(self, "action_dim", None) is None:
            self.action_dim = 32
        if getattr(self, "action_horizon", None) is None:
            self.action_horizon = 16
        if getattr(self, "max_state_dim", None) is None:
            self.max_state_dim = 64
        self.state_input_mode = normalize_state_input_mode(getattr(self, "state_input_mode", "gen"))
        self.adarms_layout = normalize_adarms_layout(getattr(self, "adarms_layout", None))
        self.generator_attention_layout = attention_layout
        self.training_attention_execution = normalize_training_attention_execution(
            getattr(self, "training_attention_execution", None)
        )
        default_ops = {
            "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            "prefix_attention": ATTENTION_PROVIDER_DEFAULT_INHERIT,
            "gated_residual": GATED_RESIDUAL_EAGER,
        }
        incoming_ops = kwargs.get("operators", getattr(self, "operators", None))
        merged_ops = dict(default_ops)
        if incoming_ops is not None:
            merged_ops.update(
                normalize_operators(incoming_ops, allowed=("mot_attention", "prefix_attention", "gated_residual"))
            )
        self.operators = operators_to_dicts(merged_ops)
        self.inference_init_mode = str(getattr(self, "inference_init_mode", "gaussian")).strip().lower()
        if self.inference_init_mode not in ("gaussian", "zero"):
            raise ValueError(
                f"inference_init_mode must be one of 'gaussian' or 'zero', got {self.inference_init_mode!r}"
            )
        self.training_noise_std = float(getattr(self, "training_noise_std", 1.0))
        if self.training_noise_std < 0:
            raise ValueError(f"training_noise_std must be >= 0, got {self.training_noise_std}")
        self.flow_matching_loss_reduction = normalize_flow_matching_loss_reduction(
            getattr(self, "flow_matching_loss_reduction", None),
        )
        self.flow_matching_padding_mode = normalize_flow_matching_padding_mode(
            getattr(self, "flow_matching_padding_mode", None)
        )
        self.rtc_training_max_delay_steps = int(getattr(self, "rtc_training_max_delay_steps", 0))
        if not 0 <= self.rtc_training_max_delay_steps < self.action_horizon:
            raise ValueError(
                "rtc_training_max_delay_steps must satisfy "
                f"0 <= value < action_horizon ({self.action_horizon}), got "
                f"{self.rtc_training_max_delay_steps}"
            )
        if getattr(self, "und_embedding_dim", None) is None:
            self.und_embedding_dim = 1536
        if getattr(self, "hidden_size", None) is None:
            self.hidden_size = 1024
        self.use_absolute_trajectory = bool(getattr(self, "use_absolute_trajectory", False))

        dm_cfg = getattr(self, "diffusion_model_cfg", None)
        if dm_cfg is not None and not isinstance(dm_cfg, Mapping):
            raise TypeError("diffusion_model_cfg must be a mapping or None")
        if dm_cfg is not None:
            dm_dict = dict(dm_cfg)
        else:
            dm_dict = {
                "attention_head_dim": 48,
                "cross_attention_dim": self.und_embedding_dim,
                "dropout": 0.1,
                "final_dropout": True,
                "interleave_self_attention": False,
                "norm_type": "ada_norm",
                "num_attention_heads": 24,
                "num_layers": 8,
                "output_dim": self.hidden_size,
                "positional_embeddings": "sinusoidal",
            }
        self.diffusion_model_cfg = dm_dict

        vl_cfg = getattr(self, "vl_self_attention_cfg", None)
        if vl_cfg is not None and not isinstance(vl_cfg, Mapping):
            raise TypeError("vl_self_attention_cfg must be a mapping or None")
        if vl_cfg is not None:
            vl_dict = dict(vl_cfg)
        elif self.use_vlln:
            num_heads = 32
            head_dim = max(1, self.und_embedding_dim // num_heads)
            if num_heads * head_dim != self.und_embedding_dim:
                head_dim = 48
                num_heads = max(1, self.und_embedding_dim // head_dim)
            vl_dict = {
                "num_attention_heads": num_heads,
                "attention_head_dim": head_dim,
                "dropout": 0.1,
                "final_dropout": True,
                "num_layers": 4,
                "positional_embeddings": None,
            }
        else:
            vl_dict = None
        self.vl_self_attention_cfg = vl_dict

        allowed_sources = {"action", "vision", "state", "condition"}

        def _normalize_sources(values, default):
            if values is None:
                return default
            normalized = tuple(values)
            for src in normalized:
                if src not in allowed_sources:
                    raise ValueError(f"Unsupported attention source '{src}'. Allowed: {sorted(allowed_sources)}")
            return normalized

        self.q_sources = _normalize_sources(getattr(self, "q_sources", None), ("state", "vision", "action"))
        self.kv_sources = _normalize_sources(getattr(self, "kv_sources", None), ("condition",))
