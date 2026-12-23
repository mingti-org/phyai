"""Flow-matching inference for StarWAM."""

import torch
from torch import Tensor

from phyai.runtime.schedule import Scheduler
from phyai.models.starwam.requests_starwam import StarWAMResult, StarWAMRequest
from phyai.models.starwam.model_runner_starwam import StarWAMRunner
from phyai.models.starwam.configuration_starwam import StarWAMConfig


def flow_schedule(
    steps: int, shift: float, train_steps: int, frame: Tensor
) -> tuple[Tensor, Tensor]:
    grid = torch.linspace(1, 0, steps + 1, device=frame.device, dtype=torch.float32)
    sigma = shift * grid / (1 + (shift - 1) * grid)
    return (sigma[:-1] * train_steps).to(frame.dtype), sigma.diff().to(frame.dtype)


def inference_mode(config: StarWAMConfig) -> str:
    if config.framework == "mot":
        return (
            "joint"
            if config.action_video_conditioning == "full_video"
            else "first_frame"
        )
    if config.framework == "feature_conditioned":
        return config.feature_condition_input
    return "shared_dit"


class StarWAMScheduler(Scheduler):
    def __init__(self, runner: StarWAMRunner):
        self.runner = runner

    def setup(self) -> None:
        self.runner.setup()

    def close(self) -> None:
        self.runner.close()

    def noise(
        self, request: StarWAMRequest, frame: Tensor, frames: int, generate_video: bool
    ) -> tuple[Tensor | None, Tensor]:
        """Draw video and action noise in order from the same device generator."""
        config = self.runner.config
        device = frame.device
        generator = (
            None
            if request.seed is None
            else torch.Generator(device=device).manual_seed(request.seed)
        )

        def draw(shape: tuple[int, ...], supplied: Tensor | None) -> Tensor:
            if supplied is not None:
                if supplied.shape != shape:
                    raise ValueError(
                        f"Expected noise of shape {shape}, got {tuple(supplied.shape)}"
                    )
                return self.runner.tensor(supplied).clone()
            return torch.randn(
                shape, device=device, dtype=frame.dtype, generator=generator
            )

        batch, channels, _, height, width = frame.shape
        video = None
        if generate_video:
            video = draw((batch, channels, frames, height, width), request.video_noise)
            video[:, :, :1] = frame
        elif request.video_noise is not None:
            raise ValueError("This inference mode does not generate video")
        action = draw(
            (batch, config.chunk_size, config.action_dim), request.action_noise
        )
        return video, action

    @torch.inference_mode()
    def step(self, request: StarWAMRequest) -> StarWAMResult:
        self.runner.reset()
        try:
            return self.denoise(request)
        finally:
            self.runner.reset()

    def denoise(self, request: StarWAMRequest) -> StarWAMResult:
        config = self.runner.config
        mode = inference_mode(config)
        video_steps = request.num_inference_steps
        action_steps = request.action_num_inference_steps or video_steps
        if action_steps != video_steps and mode != "shared_dit":
            raise ValueError("Only Shared-DiT accepts an independent action step count")
        if mode == "generated_video":
            video_steps = config.feature_condition_inference_video_steps
        generate_video = mode not in {"first_frame", "observation"}
        frames = (request.num_video_frames - 1) // 4 + 1 if generate_video else 1
        frame = self.runner.first_frame(request)
        self.runner.prepare(request, frame, frames)
        video, action = self.noise(request, frame, frames, generate_video)
        batch = frame.shape[0]
        action_times, action_deltas = flow_schedule(
            action_steps, config.action_shift, config.num_train_timesteps, frame
        )
        if video is not None:
            video_times, video_deltas = flow_schedule(
                video_steps, config.video_shift, config.num_train_timesteps, frame
            )
            if mode in {"joint", "shared_dit"}:
                zero = frame.new_zeros(batch)
                for index in range(max(video_steps, action_steps)):
                    video_time = (
                        video_times[index].expand(batch)
                        if index < video_steps
                        else zero
                    )
                    action_time = (
                        action_times[index].expand(batch)
                        if index < action_steps
                        else zero
                    )
                    video_velocity, action_velocity = self.runner.joint(
                        video, video_time, action, action_time
                    )
                    if index < video_steps:
                        video = video + video_velocity * video_deltas[index]
                        video[:, :, :1] = frame
                    if index < action_steps:
                        action = action + action_velocity * action_deltas[index]
                return StarWAMResult(action, video)
            for index in range(video_steps):
                capture = mode == "generated_video" and index == video_steps - 1
                velocity = self.runner.video_step(
                    video, video_times[index].expand(batch), capture_features=capture
                )
                video = video + velocity * video_deltas[index]
                video[:, :, :1] = frame
        if mode == "observation":
            self.runner.video_step(
                frame, frame.new_zeros(batch), predict=False, capture_features=True
            )
        elif mode == "first_frame":
            self.runner.prefill(frame)
        for index in range(action_steps):
            velocity = self.runner.forward(action, action_times[index].expand(batch))
            action = action + velocity * action_deltas[index]
        return StarWAMResult(action, video)
