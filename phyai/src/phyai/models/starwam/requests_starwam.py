"""Model-ready requests for StarWAM."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, kw_only=True)
class StarWAMRequest:
    """Cached text [B,L,D], normalized state, and one image or encoded frame."""

    context: Tensor | None = None
    input_ids: Tensor | None = None
    context_mask: Tensor | None = None
    proprio: Tensor | None = None
    first_frame_latents: Tensor | None = None
    input_image: Tensor | None = None
    num_video_frames: int = 9
    num_inference_steps: int = 10
    action_num_inference_steps: int | None = None
    seed: int | None = None
    action_noise: Tensor | None = None
    video_noise: Tensor | None = None

    def __post_init__(self) -> None:
        if (self.context is None) == (self.input_ids is None):
            raise ValueError("Supply exactly one of context and input_ids")
        if (self.first_frame_latents is None) == (self.input_image is None):
            raise ValueError(
                "Supply exactly one of input_image and first_frame_latents"
            )
        if self.num_inference_steps <= 0 or (
            self.action_num_inference_steps is not None
            and self.action_num_inference_steps <= 0
        ):
            raise ValueError("Inference step counts must be positive")
        if self.num_video_frames <= 0 or (self.num_video_frames - 1) % 4:
            raise ValueError("StarWAM requires 4n+1 video frames")


@dataclass(frozen=True)
class StarWAMResult:
    """Normalized actions [B,T,A] and optional generated latents [B,C,F,H,W]."""

    action: Tensor
    video_latents: Tensor | None = None
