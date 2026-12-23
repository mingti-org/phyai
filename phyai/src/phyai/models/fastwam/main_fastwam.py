"""FastWAM engine plugin."""

from typing import ClassVar
from pathlib import Path
from dataclasses import field, dataclass

from torch import nn

from phyai.engine import Entry, Engine, EntryArgs
from phyai.engine_config import get_engine_config
from phyai.weights.loader import load_pretrained
from phyai.models.fastwam.vae_fastwam import (
    WanFrameEncoder,
    load_frame_encoder,
)
from phyai.models.fastwam.text_fastwam import FastWAMTextConfig, FastWAMTextEncoder
from phyai.models.fastwam.weights_fastwam import load_fastwam_weights
from phyai.models.fastwam.modeling_fastwam import FastWAMModel
from phyai.models.fastwam.requests_fastwam import FastWAMResult, FastWAMRequest
from phyai.models.fastwam.scheduler_fastwam import FastWAMScheduler
from phyai.models.fastwam.model_runner_fastwam import FastWAMRunner
from phyai.models.fastwam.configuration_fastwam import FastWAMConfig


@dataclass
class FastWAMArgs(EntryArgs):
    checkpoint: str | Path
    config: FastWAMConfig | str | Path = field(default_factory=FastWAMConfig)
    attention_backend: str = "flashinfer"
    vae_checkpoint: str | Path | None = None
    text_checkpoint: str | Path | None = None
    text_config: FastWAMTextConfig = field(default_factory=FastWAMTextConfig)


@Engine.register
class FastWAMEntry(Entry):
    name: ClassVar[str] = "fastwam"
    args_cls: ClassVar[type[EntryArgs]] = FastWAMArgs

    def __init__(self) -> None:
        self.scheduler: FastWAMScheduler | None = None

    def setup(self, args: FastWAMArgs) -> None:
        if self.scheduler is not None:
            raise RuntimeError("FastWAM entry is already set up")
        config = args.config
        if isinstance(config, (str, Path)):
            config = FastWAMConfig.from_json(config)
        if not isinstance(config, FastWAMConfig):
            raise TypeError(f"Expected {FastWAMConfig.__name__}")
        device = get_engine_config().device
        options = dict(
            dtype=device.params_dtype,
            device=device.target,
            backend=args.attention_backend,
        )
        model = FastWAMModel(config, **options)
        load_fastwam_weights(model, args.checkpoint)
        encoder = None
        if args.vae_checkpoint is not None:
            if config.in_channels != 48:
                raise ValueError("Wan2.2 TI2V VAE requires a 48-channel video expert")
            encoder = WanFrameEncoder(**options)
            load_frame_encoder(encoder, args.vae_checkpoint)
        text_encoder = None
        if args.text_checkpoint is not None:
            text_config = args.text_config
            if text_config.dim != config.text_dim:
                raise ValueError("Text encoder width must match the expert text width")
            text_encoder = FastWAMTextEncoder(
                text_config,
                dtype=device.params_dtype,
                device=device.target,
                backend=args.attention_backend,
            )
            load_pretrained(
                text_encoder,
                args.text_checkpoint,
                strict=True,
            )
        scheduler = FastWAMScheduler(FastWAMRunner(model, encoder, text_encoder))
        scheduler.setup()
        self.scheduler = scheduler

    def step(self, request: FastWAMRequest) -> FastWAMResult:
        if self.scheduler is None:
            raise RuntimeError("Call setup before FastWAM inference")
        return self.scheduler.step(request)

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
            self.scheduler = None

    def dump_targets(self) -> dict[str, nn.Module]:
        return (
            {"model": self.scheduler.runner.model} if self.scheduler is not None else {}
        )
