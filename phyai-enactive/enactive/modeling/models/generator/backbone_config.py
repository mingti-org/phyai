from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from transformers import PretrainedConfig

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload


@dataclass
class CausalVideoActionGeneratorConfig(PretrainedConfig):
    diffusion_model_cfg: dict = field(default=None, metadata={"help": "Diffusion model configuration."})
    tiled: bool = field(default=True, metadata={"help": "Whether to use tiled input."})
    tile_size_height: int = field(default=34, metadata={"help": "Tile size height."})
    tile_size_width: int = field(default=34, metadata={"help": "Tile size width."})
    tile_stride_height: int = field(default=18, metadata={"help": "Tile stride height."})
    tile_stride_width: int = field(default=16, metadata={"help": "Tile stride width."})
    num_frame_per_block: int = field(default=1, metadata={"help": "Number of frames per block."})
    num_frames: int = field(default=33, metadata={"help": "Number of conditioning video frames."})
    target_video_height: int | None = field(default=None, metadata={"help": "Target video height for resize."})
    target_video_width: int | None = field(default=None, metadata={"help": "Target video width."})
    lora_rank: int = field(default=4, metadata={"help": "LoRA rank."})
    lora_alpha: int = field(default=4, metadata={"help": "LoRA alpha."})
    lora_target_modules: str = field(default="q,k,v,o,ffn.0,ffn.2")
    init_lora_weights: str = field(default="kaiming", metadata={"help": "LoRA initialization method."})
    prior_initialized_modules: list[str] = field(
        default_factory=list,
        metadata={"help": "DiT modules initialized when adapting a prior; train and save them with LoRA."},
    )
    train_architecture: str = field(default="lora", metadata={"help": "Train architecture."})
    skip_component_loading: bool = field(
        default=False,
        metadata={"help": "Skip loading individual component weights when loading from full checkpoint."},
    )
    use_gradient_checkpointing: bool = field(default=True, metadata={"help": "Whether to use gradient checkpointing."})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(default=0.999, metadata={"help": "Flow matching noise Beta distribution s."})
    use_high_noise_emphasis: bool = field(
        default=False,
        metadata={"help": "Use Beta distribution biased towards high noise levels."},
    )
    high_noise_beta_alpha: float = field(default=3.0, metadata={"help": "Beta alpha for high noise emphasis."})
    decouple_video_action_noise: bool = field(
        default=False,
        metadata={"help": "Video uses Beta distribution, action uses independent uniform noise."},
    )
    video_noise_beta_alpha: float = field(default=3.0, metadata={"help": "Beta alpha for video noise."})
    video_noise_beta_beta: float = field(default=1.0, metadata={"help": "Beta beta for video noise."})
    decouple_inference_noise: bool = field(
        default=False,
        metadata={"help": "Use decoupled noise schedules during inference."},
    )
    video_inference_final_noise: float = field(
        default=0.8,
        metadata={"help": "Final noise level for video during decoupled inference."},
    )
    num_inference_timesteps: int = field(
        default=4,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(default=True, metadata={"help": "Whether to tune the diffusion model."})
    defer_lora_injection: bool = field(
        default=False,
        metadata={"help": "Defer LoRA injection until after pretrained weights are loaded."},
    )
    text_encoder_cfg: dict = field(default=None)
    image_encoder_cfg: dict = field(default=None)
    vae_cfg: dict = field(default=None)

    @classmethod
    def validate_fields(cls, values: Mapping[str, Any]) -> None:
        """Reject unused options while accepting Transformers serialization metadata."""
        supported = (
            {item.name for item in fields(cls)}
            | PretrainedConfig().to_dict().keys()
            | {"attn_implementation", "_commit_hash"}
        )
        unknown = set(values) - supported
        if unknown:
            raise ValueError(f"Unsupported generator configuration fields: {sorted(unknown)}")

    def __init__(self, **kwargs: Any) -> None:
        assert_brand_neutral_checkpoint_payload(
            kwargs, artifact_name=f"{type(self).__name__} constructor"
        )
        self.validate_fields(kwargs)
        kwargs.setdefault("prior_initialized_modules", [])
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        assert_brand_neutral_checkpoint_payload(output, artifact_name="generator config")
        return output
