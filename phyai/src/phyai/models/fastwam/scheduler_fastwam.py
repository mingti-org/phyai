"""Flow-matching inference for FastWAM."""

import torch
from torch import Tensor

from phyai.runtime.schedule import Scheduler
from phyai.models.fastwam.requests_fastwam import FastWAMResult, FastWAMRequest
from phyai.models.fastwam.model_runner_fastwam import FastWAMRunner
from phyai.models.fastwam.configuration_fastwam import FastWAMConfig


def flow_schedule(
    steps: int, shift: float, train_steps: int, frame: Tensor
) -> tuple[Tensor, Tensor]:
    grid = torch.linspace(1, 0, steps + 1, device=frame.device, dtype=torch.float32)
    sigma = shift * grid / (1 + (shift - 1) * grid)
    return (sigma[:-1] * train_steps).to(frame.dtype), sigma.diff().to(frame.dtype)


def inference_mode(config: FastWAMConfig, request: FastWAMRequest) -> str:
    if request.action_infer_mode is not None:
        if config.mode != "optional_idm" or request.action_infer_mode not in {
            "first_frame",
            "idm",
        }:
            raise ValueError(
                "Only FastWAM Optional-IDM accepts a first_frame/idm mode override"
            )
        return request.action_infer_mode
    return "idm" if config.mode == "optional_idm" else config.mode


class FastWAMScheduler(Scheduler):
    def __init__(self, runner: FastWAMRunner):
        self.runner = runner

    def setup(self) -> None:
        self.runner.setup()

    def close(self) -> None:
        self.runner.close()

    def noise(
        self, request: FastWAMRequest, frame: Tensor, frames: int, generate_video: bool
    ) -> tuple[Tensor | None, Tensor]:
        """Restart the CPU generator for each stream, as in the original policy."""
        config = self.runner.config

        def draw(shape: tuple[int, ...], supplied: Tensor | None) -> Tensor:
            if supplied is not None:
                if supplied.shape != shape:
                    raise ValueError(
                        f"Expected noise of shape {shape}, got {tuple(supplied.shape)}"
                    )
                return self.runner.tensor(supplied).clone()
            generator = (
                None
                if request.seed is None
                else torch.Generator(device="cpu").manual_seed(request.seed)
            )
            return torch.randn(
                shape, device="cpu", dtype=torch.float32, generator=generator
            ).to(frame)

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
    def step(self, request: FastWAMRequest) -> FastWAMResult:
        self.runner.reset()
        try:
            return self.denoise(request)
        finally:
            self.runner.reset()

    def denoise(self, request: FastWAMRequest) -> FastWAMResult:
        config = self.runner.config
        mode = inference_mode(config, request)
        steps = request.num_inference_steps
        frame = self.runner.first_frame(request)
        batch = frame.shape[0]
        generate_video = mode != "first_frame"
        frames = (request.num_video_frames - 1) // 4 + 1 if generate_video else 1
        self.runner.prepare(request, frame, frames)
        video, action = self.noise(request, frame, frames, generate_video)
        action_times, action_deltas = flow_schedule(
            steps, config.action_shift, config.num_train_timesteps, frame
        )
        if video is not None:
            video_times, video_deltas = flow_schedule(
                steps, config.video_shift, config.num_train_timesteps, frame
            )
            for index in range(steps):
                video_time = video_times[index].expand(batch)
                if mode == "joint":
                    video_velocity, action_velocity = self.runner.joint(
                        video, video_time, action, action_times[index].expand(batch)
                    )
                    action = action + action_velocity * action_deltas[index]
                else:
                    video_velocity = self.runner.video_step(video, video_time)
                video = video + video_velocity * video_deltas[index]
                video[:, :, :1] = frame
            if mode == "joint":
                return FastWAMResult(action, video)
        self.runner.prefill(frame if video is None else video)
        for index in range(steps):
            velocity = self.runner.forward(action, action_times[index].expand(batch))
            action = action + velocity * action_deltas[index]
        return FastWAMResult(action, video)
