"""HfArgumentParser schema for Enactive training.

Shared by the unified Enactive training entry. Fields cover the union of model
families; a given trainer/model contract reads only the ones it needs. Lives
here (not in the entry point) so the entry stays model-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Annotated, Optional

import torch
from transformers import TrainingArguments

from enactive.modeling.ops.config import normalize_operators


@dataclass
class EnactiveTrainingArguments(TrainingArguments):
    """TrainingArguments with CLI-safe scheduler keyword parsing."""

    init: Optional[str] = field(default=None, metadata={"help": "Explicit policy checkpoint for a fresh run."})

    # The unified CLI materializes this to an integer. Keeping ``auto``
    # parseable also lets the low-level training entry derive it from WORLD_SIZE.
    per_device_train_batch_size: str = field(
        default="8",
        metadata={"help": "Per-device train batch size or 'auto' for global-batch derivation."},
    )
    # HfArgumentParser cannot parse TrainingArguments' Union[dict, str] field
    # from argv. The base __post_init__ converts this JSON string back to dict.
    lr_scheduler_kwargs: str = field(
        default="{}",
        metadata={"help": "JSON keyword arguments passed to the selected learning-rate scheduler."},
    )

    @property
    def device(self) -> torch.device:
        """Use PyTorch's unindexed CPU storage location for CPU ranks."""
        device = super().device
        return torch.device("cpu") if device.type == "cpu" and device.index is not None else device


@dataclass
class ComponentExportArguments:
    """Initialization material used only by checkpoint preparation."""

    tokenizer_path: Optional[str] = field(default=None, metadata={"help": "Generator UMT5 tokenizer path/name."})
    source_checkpoint: Optional[str] = field(
        default=None,
        metadata={"help": "Local source policy checkpoint for initialization export."},
    )
    force_export_init: bool = field(
        default=False, metadata={"help": "Rebuild an existing intermediate conditioned generator checkpoint."}
    )
    vlm_path: Optional[str] = field(
        default=None, metadata={"help": "Source VLM checkpoint path used to export Enactive init checkpoints."}
    )
    vae_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Source Cosmos3/Wan VAE directory used to export video/action flow initialization checkpoints."
        },
    )
    source_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Top-level Cosmos3-Nano reference snapshot used for video-only initialization export."},
    )
    generator_init: Optional[str] = field(
        default=None,
        metadata={
            "help": "Video/action flow generator init policy: scratch or qwen. Omit to preserve a source policy or use scratch for a new generator."
        },
    )
    init_export_max_shard_size: str = field(
        default="5GB", metadata={"help": "Max safetensors shard size for exported initialization checkpoints."}
    )
    generator_tokenizer_path: Optional[str] = field(
        default=None,
        metadata={"help": "Generator only: source tokenizer directory to bundle into exported init checkpoints."},
    )
    generator_text_encoder_path: Optional[str] = field(default=None, metadata={"help": "Wan text encoder source weights for export."})
    generator_image_encoder_path: Optional[str] = field(default=None, metadata={"help": "Wan image encoder source weights for export."})
    generator_wan22_dir: Optional[str] = field(
        default=None, metadata={"help": "Generator only: local Wan2.2-TI2V-5B bundle directory for 5B init export."}
    )
    generator_skip_weights: bool = field(
        default=False,
        metadata={"help": "Generator only: build a shape-only init checkpoint without loading Wan priors."},
    )
    conditioned_generator_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Existing conditioned generator DiT checkpoint used when exporting full conditioned init."
        },
    )
    conditioned_generator_output_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Output path for exported conditioned generator DiT when conditioned_generator_path is not provided."
        },
    )
    gr00t_checkpoint: Optional[str] = field(
        default=None, metadata={"help": "GR00T checkpoint used to export conditioned generator DiT."}
    )
    depth_anything_checkpoint: Optional[str] = field(
        default=None, metadata={"help": "DepthAnythingV2 checkpoint used to export conditioned generator DiT."}
    )
    dinov2_encoder_name: str = field(
        default="vits", metadata={"help": "DINOv2 encoder name used when exporting conditioned generator DiT."}
    )


def _yaml_for(*scopes: str) -> dict:
    return {"yaml_scopes": scopes}


_YAML_JSON = {"yaml_json": True}
_EXECUTION_STRUCTURE = {"yaml_requires_structural_field": True}
_VLM = _yaml_for("layerwise", "conditioned", "understander")
_LAYERWISE = _yaml_for("layerwise")
_ACTION_FLOW = _yaml_for("layerwise/action_flow")
_VIDEO_ACTION_FLOW = _yaml_for("layerwise/video_action_flow")
_CONDITIONED = _yaml_for("conditioned")
_GENERATOR = _yaml_for("generator")
_VISUAL_MEMORY_SELECTOR = _yaml_for("conditioned", "supports_visual_memory")
_VISUAL_MEMORY = _yaml_for("supports_visual_memory")
_COGNITIVE_MAP = _yaml_for("supports_cognitive_map")


@dataclass
class ModelArguments:
    """Model composition and numerical contract."""

    understander_architecture: Annotated[Optional[str], _VLM, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": (
                "Understander structural architecture overrides as JSON (YAML mapping). "
                "Canonical sections are text_config and vision_config; values must describe "
                "structural attributes and are checked against the checkpoint/source VLM."
            )
        },
    )
    vlm_config: Annotated[Optional[str], _ACTION_FLOW, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "VLM loading overrides as JSON (YAML mapping). Existing action-flow checkpoints accept text attention loading settings; source dimensions remain checkpoint-owned."
        },
    )
    rlt: Annotated[Optional[str], _EXECUTION_STRUCTURE, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "Representation-token config as JSON, including sdpa_backend=auto|math; runtime owns loss weights and precision."
        },
    )
    rlt_head: Annotated[Optional[str], _EXECUTION_STRUCTURE, _YAML_JSON] = field(
        default=None,
        metadata={"help": "Deferred RLT Actor–Critic component declaration; Stage 1 saves its structure, not head weights."},
    )
    disable_xformers: Annotated[bool, _yaml_for()] = field(
        default=False,
        metadata={"help": "Legacy command-line compatibility flag ignored by train_enactive."},
    )
    inference_init_mode: Annotated[str, _ACTION_FLOW] = field(
        default="gaussian",
        metadata={"help": "PI inference initial latent mode saved into generator config: gaussian or zero."},
    )
    bridge_use_per_token_output_proj: Annotated[Optional[bool], _CONDITIONED] = field(
        default=None,
        metadata={
            "help": "Optional bridge projection architecture override. If omitted, inherit the loaded checkpoint; an explicit value must match the checkpoint architecture."
        },
    )
    bridge_use_two_stream: Annotated[Optional[bool], _CONDITIONED] = field(
        default=None,
        metadata={
            "help": "Whether Q-Former queries are hard-split into visual/text streams. True=separate visual/text streams, False=one shared stream. If omitted, infer from checkpoint config."
        },
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "Architecture identity: layerwise, conditioned, generator, or understander. If omitted, infer from checkpoint config.json."
        },
    )
    action_token_max_length: Annotated[Optional[int], _yaml_for("understander")] = field(
        default=None,
        metadata={"help": "Maximum autoregressive action-token sequence length for the understander architecture. Defaults to UnderstanderConfig."},
    )
    generator_core: Annotated[Optional[str], _LAYERWISE] = field(
        default=None,
        metadata={
            "help": "Registered layerwise generator core: action_flow or video_action_flow; restored from checkpoint when omitted."
        },
    )
    # --- Model-specific training fields (generator / video-action-flow; ignored when not applicable) ---
    embodiment_tag: Annotated[Optional[str], _GENERATOR] = field(
        default=None, metadata={"help": "Generator embodiment tag, e.g. 'oxe_droid'."}
    )
    compute_dtype: Annotated[Optional[str], _VIDEO_ACTION_FLOW] = field(
        default=None,
        metadata={
            "help": "Layerwise Video Action Flow checkpoint construction dtype. Runtime owns training compute precision."
        },
    )
    action_horizon: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Retired model-side field. Set action_horizon only in the Data YAML; "
                "training resolves and persists it into the checkpoint."
            )
        },
    )
    inject_rel_pose_generator: Annotated[Optional[bool], _ACTION_FLOW] = field(
        default=None,
        metadata={
            "help": "Layerwise Action Flow relative pose input. If omitted, follow the checkpoint config.json."
        },
    )
    action_dim: int = field(
        default=32,
        metadata={"help": "Padded/full action dimension used by the policy architecture."},
    )
    state_input_mode: Annotated[str, _VLM] = field(
        default="gen",
        metadata={
            "help": (
                "Shared state placement contract: "
                "gen=current continuous generator-side state when the model implements it; "
                "und=pi0.5-style discrete state text in VLM understanding prompt; "
                "both=enable both sides for ablation."
            )
        },
    )
    adarms_layout: Annotated[str, _ACTION_FLOW] = field(
        default="split_per_norm",
        metadata={
            "help": (
                "Pi adaptive RMSNorm layout: fused_per_layer=existing Enactive fused 6H "
                "per-layer projection; split_per_norm=OpenPI pi0.5-compatible split "
                "input/post/final 3H projections."
            )
        },
    )
    generator_attention_layout: Annotated[Optional[str], _LAYERWISE] = field(
        default=None,
        metadata={
            "help": (
                "Generator layer layout. action_flow supports match_understander/full; video_action_flow supports full."
            )
        },
    )
    generator_visibility_mode: Annotated[Optional[str], _VIDEO_ACTION_FLOW] = field(
        default=None,
        metadata={
            "help": (
                "Generator token visibility policy. video_action_flow supports all_visible, "
                "condition_block_causal, and world_action_cascade."
            )
        },
    )

    operators: Annotated[Optional[str], _EXECUTION_STRUCTURE, _YAML_JSON] = field(
        default=None,
        metadata={"help": "Model operator selections as JSON (YAML mapping of numerics/backend pairs). Omitted selections preserve checkpoint values."},
    )
    vision_qkv_layout: Annotated[Optional[str], _EXECUTION_STRUCTURE] = field(
        default=None,
        metadata={
            "help": (
                "Checkpoint-owned PaliGemma vision QKV projection layout: separate or packed. "
                "Omit to preserve the checkpoint value; new models default to separate."
            )
        },
    )
    flow_matching_loss_reduction: Annotated[Optional[str], _EXECUTION_STRUCTURE] = field(
        default=None,
        metadata={
            "help": "Action-flow loss reduction: masked_mean or dense_mean (all-one effective mask required). Omit to preserve checkpoint; new default masked_mean."
        },
    )
    training_attention_execution: Annotated[Optional[str], _EXECUTION_STRUCTURE] = field(
        default=None,
        metadata={
            "help": (
                "Layerwise training attention execution for action_flow and video_action_flow: split or joint. "
                "Omit to preserve the checkpoint value; new models default to split. Cached inference stays split."
            )
        },
    )
    generator_hidden_size: Annotated[Optional[int], _LAYERWISE] = field(
        default=None,
        metadata={"help": "Optional action-flow generator hidden size override. OpenPI pi0.5 Gemma-300M uses 1024."},
    )
    generator_intermediate_size: Annotated[Optional[int], _LAYERWISE] = field(
        default=None,
        metadata={"help": "Optional action-flow generator FFN size override. OpenPI pi0.5 Gemma-300M uses 4096."},
    )
    generator_memory: Annotated[Optional[str], _LAYERWISE, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "Generator-memory JSON mapping: {type: none} or {type: ttt, ...}. Omit to preserve checkpoint memory."
        },
    )
    visual_memory_type: Annotated[str, _VISUAL_MEMORY_SELECTOR] = field(
        default="native",
        metadata={
            "help": (
                "Shared visual memory path: native keeps each VLM's own image/video feature path; "
                "video_vit enables backend-specific temporal ViT memory when supported."
            )
        },
    )
    visual_memory: Annotated[Optional[str], _VISUAL_MEMORY_SELECTOR, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": (
                "Canonical visual memory mapping, including camera history sampling/views; "
                "use this single contract for navigation and manipulation."
            )
        },
    )

    video_vit_temporal_weight_sharing: Annotated[str, _VISUAL_MEMORY] = field(
        default="independent",
        metadata={"help": "Temporal attention parameters: independent copies or shared with the spatial block."},
    )
    video_vit_temporal_placement: Annotated[str, _VISUAL_MEMORY] = field(
        default="after_spatial",
        metadata={
            "help": "Residual temporal attention placement: before_spatial or after_spatial; replacement modes keep their own placement."
        },
    )
    video_vit_pose_dim: Annotated[int, _VISUAL_MEMORY] = field(
        default=4,
        metadata={
            "help": "Existing temporal pose projection width; 0 disables pose conditioning independently of attention sharing."
        },
    )
    video_vit_temporal_attention_every: Annotated[int, _VISUAL_MEMORY] = field(
        default=4,
        metadata={"help": "video_vit only: insert temporal attention every N ViT layers."},
    )
    video_vit_temporal_causal: Annotated[bool, _VISUAL_MEMORY] = field(
        default=True,
        metadata={"help": "video_vit only: use causal temporal attention over frames."},
    )
    video_vit_temporal_attn_mode: Annotated[str, _VISUAL_MEMORY] = field(
        default="joint_causal_replace",
        metadata={
            "help": (
                "video_vit only: temporal attention topology. "
                "same_patch=residual same-patch attention; "
                "joint_causal=residual cross-time/cross-position attention; "
                "joint_causal_replace=replace spatial attention on temporal layers with full temporal block."
            )
        },
    )
    video_vit_cross_frame_bias_start: Annotated[float, _VISUAL_MEMORY] = field(
        default=-10.0,
        metadata={"help": "video_vit joint modes: initial additive logit bias for legal cross-frame attention links."},
    )
    video_vit_cross_frame_bias_hold_steps: Annotated[int, _VISUAL_MEMORY] = field(
        default=1500,
        metadata={
            "help": "video_vit joint modes: keep cross-frame bias at the start value for this many optimizer steps."
        },
    )
    video_vit_cross_frame_bias_warmup_steps: Annotated[int, _VISUAL_MEMORY] = field(
        default=2500,
        metadata={
            "help": "video_vit joint modes: linearly warm cross-frame bias from start value to 0 over this many steps."
        },
    )
    video_vit_output_mode: Annotated[str, _VISUAL_MEMORY] = field(
        default="current_only",
        metadata={
            "help": "video_vit only: current_only sends only the temporally fused current visual tokens to the LLM."
        },
    )
    video_vit_current_dropout_prob: Annotated[float, _VISUAL_MEMORY] = field(
        default=0.0,
        metadata={
            "help": (
                "video_vit only: per-sample Bernoulli probability of dropping (zeroing) "
                "the entire video_vit current-image feature stack at the und builder. "
                "Only fires when self.training is True. Run33c uses 0.20 to force the "
                "Action-flow generator to ground on VGGT geometry registers in ~20%% of "
                "batches, preventing VGGT-deadweight collapse observed in Run33b."
            )
        },
    )
    geometry_memory: Annotated[Optional[str], _yaml_for("supports_geometry_memory"), _YAML_JSON] = field(
        default=None,
        metadata={
            "help": (
                "Geometry-memory config as a JSON/YAML mapping, e.g. "
                "{type: vggt_omega, model_path: output/VGGT-Omega}. "
                "Omit to disable; all geometry options belong in this mapping."
            )
        },
    )
    discrete_action_classifier_enabled: Annotated[bool, _yaml_for("supports_discrete_action_classifier")] = field(
        default=False,
        metadata={
            "help": "Enable an auxiliary four-way next Habitat action classifier. Default off preserves existing behavior."
        },
    )
    cognitive_map: Annotated[Optional[str], _COGNITIVE_MAP, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": (
                "Preferred cognitive-map config. Use true/false for the default slot_mlp switch, "
                "or a JSON/YAML mapping for advanced options. Legacy cognitive_map_* fields remain supported."
            )
        },
    )
    cognitive_map_enabled: Annotated[bool, _COGNITIVE_MAP] = field(
        default=False,
        metadata={
            "help": "Legacy: enable slot-aware CognitiveMap-v0 continuous tokens. Prefer cognitive_map true/false."
        },
    )
    cognitive_map_type: Annotated[str, _COGNITIVE_MAP] = field(
        default="none",
        metadata={"help": "Legacy: cognitive map encoder type. Prefer cognitive_map true or cognitive_map.type."},
    )
    cognitive_map_num_slots: Annotated[int, _COGNITIVE_MAP] = field(
        default=8,
        metadata={"help": "CognitiveMap-v0 fixed map slots K."},
    )
    cognitive_map_num_tokens: Annotated[int, _COGNITIVE_MAP] = field(
        default=4,
        metadata={"help": "Number of CognitiveMap tokens appended to the understander stream."},
    )
    cognitive_map_visual_dim: Annotated[int, _COGNITIVE_MAP] = field(
        default=256,
        metadata={"help": "Projected historical visual descriptor width per map slot."},
    )
    cognitive_map_grid_dim: Annotated[int, _COGNITIVE_MAP] = field(
        default=48,
        metadata={"help": "Sin/cos grid code width per map slot."},
    )
    cognitive_map_meta_dim: Annotated[int, _COGNITIVE_MAP] = field(
        default=8,
        metadata={"help": "Scalar metadata width per map slot."},
    )
    cognitive_map_hidden_dim: Annotated[int, _COGNITIVE_MAP] = field(
        default=256,
        metadata={"help": "Hidden width of the slot-aware CognitiveMap-v0 MLP."},
    )
    cognitive_map_dropout: Annotated[float, _COGNITIVE_MAP] = field(
        default=0.0,
        metadata={"help": "Dropout inside the CognitiveMap-v0 MLP."},
    )
    cognitive_map_zero_current_visual: Annotated[bool, _COGNITIVE_MAP] = field(
        default=True,
        metadata={
            "help": "Zero the current/recent slot visual descriptor so CognitiveMap tokens must use historical visual evidence."
        },
    )
    cognitive_map_freeze_visual_vit: Annotated[bool, _COGNITIVE_MAP] = field(
        default=True,
        metadata={
            "help": "Run the reused Qwen3-VL ViT path under no_grad. Default true keeps the original ViT weights fixed for CognitiveMap descriptors."
        },
    )
    cognitive_map_use_visual: Annotated[bool, _COGNITIVE_MAP] = field(
        default=True,
        metadata={"help": "Use historical visual descriptors in CognitiveMap-v0."},
    )
    cognitive_map_use_grid: Annotated[bool, _COGNITIVE_MAP] = field(
        default=True,
        metadata={"help": "Use grid code in CognitiveMap-v0."},
    )
    cognitive_map_use_pose: Annotated[bool, _COGNITIVE_MAP] = field(
        default=True,
        metadata={"help": "Use relative pose in CognitiveMap-v0."},
    )
    understander_backend: Annotated[str, _VLM] = field(
        default="auto",
        metadata={
            "help": "Understander backend adapter name. layerwise/conditioned auto infer from vlm_path; video_action_flow accepts auto/qwen3_vl/qwen3_5 native MoT adapters."
        },
    )
    understander_vit_enabled: Annotated[Optional[bool], _VIDEO_ACTION_FLOW] = field(
        default=None,
        metadata={
            "help": "Video/action flow: enable native VLM visual inputs independently of the selected understander backend."
        },
    )
    generator_vision_frames_per_block: Annotated[Optional[int], _VIDEO_ACTION_FLOW] = field(
        default=None,
        metadata={
            "help": "Generator condition_block_causal mask: latent target-video frames per block. Omit to preserve a source policy or use 1 for a new generator."
        },
    )
    generator_action_tokens_per_block: Annotated[Optional[int], _VIDEO_ACTION_FLOW] = field(
        default=None,
        metadata={"help": "Generator condition_block_causal mask: optional fixed action-token stride per block."},
    )
    latent_action: Annotated[Optional[str], _EXECUTION_STRUCTURE, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "video_action_flow only: JSON config for latent-action tokens. Mapping keys: enabled, dim, source, dream_forcing."
        },
    )
    action_factorization: Annotated[Optional[str], _EXECUTION_STRUCTURE, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "video_action_flow only: JSON config for mobility/manipulation action streams. Mapping keys: enabled, mobility_dim, manipulation_dim."
        },
    )
    generator_init_config: Annotated[Optional[str], _GENERATOR, _YAML_JSON] = field(
        default=None, metadata={"help": "Generator only: JSON-encoded model init structure from the model config YAML."}
    )
    dit_config: Annotated[Optional[str], _CONDITIONED, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "Conditioned generator structure as JSON (YAML mapping): generator_cfg plus vision projector fields. Without generator source weights, build this structure from scratch."
        },
    )
    bridge_config: Annotated[Optional[str], _CONDITIONED, _YAML_JSON] = field(
        default=None,
        metadata={
            "help": "Conditioned projector structure as JSON (YAML mapping), including q_former_num_heads/layers/dropout. VLM input width is inferred from its source config."
        },
    )
    num_latent_tokens: Annotated[Optional[int], _CONDITIONED] = field(
        default=None,
        metadata={
            "help": "Conditioned latent-source token count and Q-Former query count. Defaults to 4 for a new model; an existing checkpoint owns its value."
        },
    )
    conditioned_action_core: Annotated[Optional[str], _CONDITIONED] = field(
        default=None,
        metadata={"help": "Conditioned action core: cross_attention_dit or joint_attention_dit. Defaults to ConditionedConfig."},
    )
    conditioned_condition_source: Annotated[Optional[str], _CONDITIONED] = field(
        default=None,
        metadata={"help": "conditioned condition source: understander_hidden_states or latent_tokens. Defaults to ConditionedConfig."},
    )
    conditioned_condition_layer_index: Annotated[Optional[int], _CONDITIONED] = field(
        default=None,
        metadata={"help": "VLM hidden layer selected by the conditioned condition source. Defaults to ConditionedConfig (-1)."},
    )
    conditioned_condition_visual_layer_index: Annotated[Optional[int], _CONDITIONED] = field(
        default=None,
        metadata={
            "help": "Optional VLM layer used at visual-token positions by the conditioned hidden-state source. None keeps one uniform hidden layer; 14 preserves the historical chimeric Qwen3-VL source."
        },
    )
    conditioned_condition_projector: Annotated[Optional[str], _CONDITIONED] = field(
        default=None,
        metadata={"help": "conditioned condition projector: qformer, mlp, or identity. Defaults to ConditionedConfig."},
    )

    def __post_init__(self) -> None:
        if isinstance(self.operators, str):
            self.operators = json.loads(self.operators)
        normalize_operators(self.operators)


@dataclass
class CoTrainDataArguments:
    # --- VLA 数据配置 (机器人轨迹) - 有默认值的字段 ---
    vla_dataset_config_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the YAML file containing VLA dataset paths and configs."}
    )
    memory_size: int = field(default=8, metadata={"help": "Generator image history window size."})
    understander_memory_size: int = field(
        default=4,
        metadata={
            "help": "Internal legacy reader fallback. Prompt slots and Model visual history supply the resolved count."
        },
    )
    memory_step: int = field(default=4, metadata={"help": "Step size for history."})
    goal_step: int = field(default=24, metadata={"help": "Future step for goal."})

    prompt_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the Python input recipe selected by the runtime config."},
    )
    group_by_vla_length: bool = field(
        default=False,
        metadata={"help": "Group VLA samples with similar instruction/episode lengths into each DDP global batch."},
    )
    dataset_backend: str = field(
        default="auto",
        metadata={
            "help": (
                "Legacy command-line assertion for the reader kind. Data YAML routing derives from datasets[].adapter."
            )
        },
    )


@dataclass
class TrainingRuntimeArguments:
    """Training objectives and execution policy selected by the runtime recipe."""

    cuda_graph_prefix_length: Optional[int] = field(
        default=None,
        metadata={"help": "Fixed prefix token capacity for the optional CUDA Graph training strategy."},
    )

    discrete_action_classifier_loss_weight: float = field(
        default=0.3,
        metadata={"help": "Loss weight for the auxiliary four-way next-action classifier when enabled."},
    )

    image_training_augmentation: str = field(
        default="random",
        metadata={
            "help": "Training input image augmentation: random, fixed_crop, or none."
        },
    )

    tune_bridge: bool = field(default=True, metadata={"help": "Whether to tune the Projector (Bridge)."})
    tune_dit: bool = field(default=True, metadata={"help": "Whether to tune the generator DiT."})
    tune_vlm: bool = field(default=True, metadata={"help": "Whether to tune the understander (VLM)."})
    tune_understander_lora: bool = field(
        default=False, metadata={"help": "Whether to use LoRA for understander fine-tuning."}
    )
    lora_r: int = field(default=128, metadata={"help": "LoRA r value."})
    lora_alpha: int = field(default=256, metadata={"help": "LoRA alpha value."})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout value."})
    understander_action_grad_last_n_layers: int = field(
        default=-1,
        metadata={
            "help": "How action_loss updates understander: -1=full understander, 0=traj token embeddings only, N>0=last N layers + traj token embeddings."
        },
    )
    periodic_cuda_empty_cache: bool = field(
        default=False,
        metadata={
            "help": "Periodically call torch.cuda.empty_cache() during training. Disabled by default because it forces CUDA synchronization."
        },
    )
    empty_cuda_cache_before_log: bool = field(
        default=False,
        metadata={
            "help": "Release unused cached CUDA blocks before Trainer log/save/eval collectives. Useful when NCCL workspace headroom is tight."
        },
    )
    freeze_vlm_visual_encoder: bool = field(
        default=False,
        metadata={
            "help": "Freeze the VLM visual encoder (ViT) during training. Prevents visual features from drifting toward language-dominance. Recommended when chimeric hidden state is used."
        },
    )
    train_diagnostics_enabled: bool = field(
        default=False,
        metadata={
            "help": "Enable low-frequency VLA training diagnostics: batch/source stats, flow-matching loss slices, module grad/param/update norms, and spike dumps."
        },
    )
    train_diagnostics_interval: int = field(
        default=10, metadata={"help": "Micro-batch interval for lightweight batch and flow-matching diagnostics."}
    )
    train_diagnostics_norm_interval: int = field(
        default=100, metadata={"help": "Optimizer-step interval for module grad/param/update norm diagnostics."}
    )
    train_diagnostics_max_source_metrics: int = field(
        default=8, metadata={"help": "Maximum per-source metric entries emitted per diagnostic step."}
    )
    train_diagnostics_spike_dump: bool = field(
        default=True,
        metadata={"help": "When diagnostics are enabled, dump batch metadata and top trajectories for loss spikes."},
    )
    train_diagnostics_spike_threshold: float = field(
        default=50.0,
        metadata={
            "help": "Absolute total_loss threshold for spike dumps. Set <=0 to rely only on median/MAD detection."
        },
    )
    train_diagnostics_spike_mad_k: float = field(
        default=6.0,
        metadata={"help": "Dynamic spike detector: dump when total_loss exceeds rolling median plus K times MAD."},
    )
    train_diagnostics_clip_dump_threshold: float = field(
        default=0.0,
        metadata={
            "help": "Also dump hard batches when estimated grad clip scale is <= this value. <=0 disables low-clip hard-batch dumps."
        },
    )
    train_diagnostics_max_spike_dumps: int = field(
        default=50,
        metadata={
            "help": "Maximum number of spike dump directories retained by a process; new dumps evict the oldest ones."
        },
    )
    train_diagnostics_spike_dump_all_ranks: bool = field(
        default=False, metadata={"help": "Dump spike batches from every rank instead of only world process zero."}
    )
    train_diagnostics_output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional diagnostics output directory. Default is OUTPUT_DIR/training_diagnostics."},
    )
    train_diagnostics_update_sample_tensors_per_group: int = field(
        default=4,
        metadata={
            "help": "Number of trainable tensors sampled per module group for approximate update norm diagnostics."
        },
    )
    train_diagnostics_update_sample_elements: int = field(
        default=2048,
        metadata={"help": "Maximum elements sampled from each tensor for approximate update norm diagnostics."},
    )
    train_diagnostics_log_mode: str = field(
        default="minimal",
        metadata={
            "help": "Which diagnostic metrics to send to Trainer.log: minimal, compact, full, or none. Full metrics can still be written to JSONL."
        },
    )
    train_diagnostics_write_full_metrics: bool = field(
        default=True,
        metadata={
            "help": "Write full diagnostic metrics to OUTPUT_DIR/training_diagnostics/metrics_rank*.jsonl even when Trainer.log uses compact mode."
        },
    )
    train_diagnostics_ddp_rank_metrics_enabled: bool = field(
        default=True,
        metadata={
            "help": "Gather compact loss diagnostics across ranks. Disable when post-backward NCCL workspace headroom is too small."
        },
    )
    train_diagnostics_layer_metrics_enabled: bool = field(
        default=False,
        metadata={
            "help": "Capture sampled per-layer activation/gradient statistics and numerical-rank diagnostics. Adds low-frequency hook overhead."
        },
    )
    train_diagnostics_layer_metrics_interval: int = field(
        default=100,
        metadata={"help": "Optimizer-step interval for sampled per-layer activation and parameter-rank diagnostics."},
    )
    train_diagnostics_layer_metrics_max_modules: int = field(
        default=64,
        metadata={"help": "Maximum Linear/Norm modules instrumented for sampled layer diagnostics."},
    )
    train_diagnostics_layer_rank_max_dim: int = field(
        default=256,
        metadata={"help": "Maximum sampled matrix dimension used for numerical-rank estimates."},
    )
    train_diagnostics_layer_rank_max_params: int = field(
        default=32,
        metadata={"help": "Maximum trainable 2-D parameter matrices ranked per diagnostic interval."},
    )
    long_sample_policy: str = field(
        default="warn",
        metadata={
            "help": "Policy for overlong processor outputs in VLACoTrainDataCollator: off, warn, drop, or error."
        },
    )
    long_sample_max_tokens: int = field(
        default=200000,
        metadata={
            "help": "Warn/drop/error when one sample's post-processor input_ids exceeds this length. 0 disables token-length guard."
        },
    )
    long_sample_max_image_grid_tokens: int = field(
        default=0,
        metadata={"help": "Optional guard on per-sample sum(image_grid_thw product). 0 disables image-grid guard."},
    )
    long_sample_dump_decoded_chars: int = field(
        default=0,
        metadata={"help": "When >0, include head/tail text snippets for overlong samples in the JSONL dump."},
    )
    batch_memory_budget_policy: str = field(
        default="off",
        metadata={"help": "Policy for over-budget VLA collator batches: off, warn, drop, or error."},
    )
    batch_memory_budget_max_cost: int = field(
        default=0,
        metadata={
            "help": (
                "Maximum estimated per-rank collator cost before dropping heavy samples. "
                "Cost is padded input/prompt tokens plus visual grid tokens. 0 disables."
            )
        },
    )
    batch_memory_budget_max_padded_input_tokens: int = field(
        default=0,
        metadata={
            "help": (
                "Maximum post-processor input length allowed to determine local batch padding. "
                "This guards quadratic attention memory that the linear batch cost cannot model. "
                "0 disables the padded-length guard."
            )
        },
    )
    batch_memory_budget_min_samples: int = field(
        default=1,
        metadata={"help": "Minimum local samples to keep when batch_memory_budget_policy=drop."},
    )
    batch_memory_budget_min_action_samples: int = field(
        default=0,
        metadata={
            "help": (
                "Minimum action-supervised local samples to protect when "
                "batch_memory_budget_policy=drop. 0 disables this floor."
            )
        },
    )
    batch_memory_budget_allow_action_drop: bool = field(
        default=False,
        metadata={
            "help": (
                "Allow batch memory budget to drop action-supervised VLA samples. "
                "False protects VLA/action samples and drops only LM-only samples."
            )
        },
    )
    batch_memory_budget_dump_decoded_chars: int = field(
        default=256,
        metadata={"help": "When >0, include head/tail text snippets for over-budget batch sample records."},
    )
    context_mix: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Per-sample training context mixture, e.g. "
                "'cot_only=0.15,cot_fut=0.35,fut_only=0.35,none=0.15' or 'none=1.0'. "
                "The cot_only_gen/cot_fut_gen/fut_only_gen variants expose their assistant labels "
                "to the action generator. "
                "YAML mappings are also accepted by --train_runtime_config_path. "
                "If omitted, training runs without context_mix unless the runtime config sets it."
            )
        },
    )
    train_architecture: str = field(
        default="full",
        metadata={
            "help": "Generator training mode. Like tune_vlm/tune_understander_lora, this is a TRAINING choice — set it in the train_runtime config's `runtime:` block, not in the model config. 'full' = fine-tune the whole DiT (needs multi-GPU ZeRO-2 or CPU offload); 'lora' = freeze base DiT, train LoRA adapters + action/state + re-init img layers (small optimizer, fits one GPU without offload); 'memory_only' = train only enabled generator-memory parameters. Matches reference droid_training_{full_finetune_,}wan22.sh."
        },
    )
    fast_tokenizer_type: str = field(
        default="nvidia",
        metadata={
            "help": "Action tokenizer for context modes and autoregressive action policies: 'nvidia' (uniform binning, default) or 'pi_fast' (DCT + BPE)."
        },
    )
    fast_num_bins: int = field(
        default=1000,
        metadata={"help": "(nvidia only) Number of uniform bins for action quantization. Default 1000."},
    )
    fast_bpe_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "(pi_fast only) Path to BPE assets directory. If not set, uses Enactive's default VLN h16 BPE assets."
        },
    )
    enable_summary: bool = field(
        default=False,
        metadata={
            "help": "Enable cot_summary pipeline: input-side history injection, output-side <summary> labels, and inference autoregressive summary generation. "
            "When False (default), all summary code is inactive."
        },
    )
    use_gradient_checkpointing: bool = field(
        default=False, metadata={"help": "Enable gradient checkpointing to save memory."}
    )
    gradient_checkpointing_understander: bool = field(
        default=True,
        metadata={"help": "When use_gradient_checkpointing is true, enable checkpointing for the understander."},
    )
    gradient_checkpointing_generator: bool = field(
        default=True,
        metadata={"help": "When use_gradient_checkpointing is true, enable checkpointing for the generator."},
    )
    gradient_checkpointing_prefix_skip_layers: list[int] = field(
        default_factory=list,
        metadata={"help": "Zero-based language prefix layers to retain in split action-flow training."},
    )
    vlm_und_causal: Optional[bool] = field(
        default=None,
        metadata={"help": "VLM understanding-stream layers use causal attention instead of bidirectional."},
    )
    enable_relative_aux_abs_loss: bool = field(
        default=False,
        metadata={
            "help": "Enable the auxiliary absolute-trajectory loss used only during relative/delta_pose training."
        },
    )
    relative_aux_abs_loss_apply_above_t_min: bool = field(
        default=False,
        metadata={
            "help": "Gate the relative-mode auxiliary absolute-trajectory loss to samples with flow-matching t >= relative_aux_abs_loss_t_min."
        },
    )
    relative_aux_abs_loss_t_min: float = field(
        default=0.6,
        metadata={"help": "Minimum flow-matching t for enabling the relative-mode auxiliary absolute-trajectory loss."},
    )
    relative_aux_abs_loss_use_timestep_reweight: bool = field(
        default=False,
        metadata={
            "help": "Reweight the relative-mode auxiliary absolute-trajectory loss over the horizon to reduce early-step bias."
        },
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
    # --- General loss switches (both relative & absolute) ---
    loss_use_timestep_reweight: bool = field(
        default=False,
        metadata={
            "help": "Reweight flow-matching loss so later horizon steps get higher weight. Relative: reduces cumulative drift. Absolute: emphasizes harder far-horizon predictions."
        },
    )
    velocity_smooth_weight: float = field(
        default=0.0,
        metadata={
            "help": "Flow velocity smoothness penalty. Penalizes ||v_hat[t]-v_hat[t-1]||^2 between consecutive horizon steps. 0=disabled, recommended 0.1~0.5."
        },
    )
    loss_yaw_weight: float = field(
        default=1.0,
        metadata={
            "help": "Extra weight multiplier for yaw dimension (dim 3) in flow-matching loss and aux abs loss. 1.0=equal weight, 2.0=double yaw importance."
        },
    )
    relative_aux_endpoint_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "[Relative only] Extra endpoint XYZ trajectory loss weight in normalized absolute-trajectory space. 0=disabled."
        },
    )
    relative_aux_heading_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "[Relative only] Extra final yaw/heading loss weight using circular degrees normalized by traj yaw range. 0=disabled."
        },
    )
    relative_aux_yaw_range_loss_weight: float = field(
        default=0.0, metadata={"help": "[Relative only] Extra loss on predicted vs GT absolute yaw range. 0=disabled."}
    )
    # --- Relative-only loss switches (ignored in absolute mode) ---
    relative_loss_small_action_boost: float = field(
        default=0.0,
        metadata={
            "help": "[Relative only] Extra weight for near-stationary GT steps (physical velocity ~0). 0=disabled, recommended 1.0~3.0. Ignored in absolute mode."
        },
    )
    training_noise_std: float = field(
        default=1.0,
        metadata={
            "help": (
                "Standard deviation of the Gaussian endpoint used during PI flow-matching training. "
                "1.0 preserves the original objective; lower values are for low-variance generator probes."
            )
        },
    )
    rtc_training_max_delay_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Maximum clean action-prefix length for trained real-time chunking. "
                "0 disables RTC conditioning; D>0 samples a prefix uniformly from [0, D]."
            )
        },
    )
    enable_knowledge_insulation: bool = field(
        default=False,
        metadata={
            "help": "Knowledge Insulation: detach und KV cache so action_loss gradients do not backprop into VLM. LM loss still updates VLM."
        },
    )
    bridge_diversity_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight for bridge token diversity loss. Penalizes high pairwise cosine similarity between Q-Former output tokens. 0=disabled, recommended 0.05~0.2."
        },
    )
    bridge_branch_consistency_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Teacher-student consistency weight for dual-branch training. Uses the LM/full-context branch as a stop-grad teacher to regularize prompt-only action-side bridge embeddings. 0 disables it."
        },
    )
    accelerate_config_path: Optional[str] = field(
        default=None, metadata={"help": "Internal path to the materialized Accelerate YAML used by the launcher."}
    )

    online_policy_contract: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Online serving contract written to checkpoint_manifest.json: "
                "navigation or manipulation. This is artifact metadata, not model structure."
            )
        },
    )
    objectives: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "JSON objective contract expanded from runtime.objectives; explicitly selects "
                "action and language target/weights."
            )
        },
    )
    compute_precision: Optional[str] = field(
        default=None,
        metadata={
            "help": ("Training compute precision selected by runtime.compute_precision: fp32, bf16, fp16, or fp8.")
        },
    )
    parameter_precision: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Model loading precision: fp32, bf16, or fp16. "
                "Defaults to the compute precision, except FP8 defaults to FP32."
            )
        },
    )
    parameter_precision_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional JSON mapping from module or exact parameter/floating-buffer paths to "
                "storage precision; the longest matching path wins, for example "
                '{"understander":"bf16","understander.norm.weight":"fp32"}.'
            )
        },
    )
    reduction_precision: Optional[str] = field(
        default=None,
        metadata={
            "help": "Distributed gradient reduction dtype: fp32, bf16, or fp16. Defaults to optimizer_precision."
        },
    )
    export_precision: Optional[str] = field(
        default=None,
        metadata={
            "help": "Portable checkpoint parameter dtype: fp32, bf16, or fp16. Omit to preserve parameter_precision and component overrides; does not change training or resume state."
        },
    )
    parameter_ema_decay: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Optional optimizer-step, device-sharded FP32 parameter EMA decay; OpenPI pi0.5 LIBERO uses 0.999."
            )
        },
    )
    checkpoint_export_safetensors: bool = field(
        default=False,
        metadata={
            "help": (
                "For every periodic FSDP checkpoint, retain DCP resume state and also "
                "export portable model safetensors on global rank zero."
            )
        },
    )
    checkpoint_export_max_shard_size: str = field(
        default="5GB",
        metadata={"help": "Maximum shard size for periodic and final safetensors exports."},
    )
    expected_global_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Optional runtime assertion for optimizer-update global batch size."},
    )
    sequence_tbptt_segment_length: Optional[int] = field(
        default=None,
        metadata={
            "help": ("Optional fixed sequence-index TBPTT segment length. Required by trajectory_sequence collation.")
        },
    )
    policy_teacher_checkpoint: Optional[str] = field(
        default=None,
        metadata={"help": "Frozen policy checkpoint used for distillation."},
    )
    policy_teacher_prompt_path: Optional[str] = field(
        default=None,
        metadata={"help": "Prompt for the frozen teacher policy."},
    )
    policy_distillation_weight: float = field(
        default=0.0,
        metadata={"help": "Nonnegative policy distillation weight; zero does not load a teacher."},
    )
    optimizer_contract: Optional[str] = field(
        default="transformers_default",
        metadata={
            "help": (
                "Optimizer parameter-group policy. transformers_default uses Trainer defaults; "
                "adamw_all_parameters applies one AdamW group to every trainable parameter. "
                "The scheduler is always selected by training.lr_scheduler_type."
            )
        },
    )
    enable_ddp_gradient_as_bucket_view: bool = field(
        default=False,
        metadata={"help": "Enable DDP gradient_as_bucket_view as a runtime performance option."},
    )
    optimizer_precision: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optimizer/master parameter precision: fp32, bf16, or fp16; AdamW moments follow it. "
                "Defaults to FP32; set it to parameter_precision for native low-precision AdamW updates. "
                "AdaFactor requires FP32; other algorithms own their state dtype policies."
            )
        },
    )
