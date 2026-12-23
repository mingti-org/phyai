"""StarWAM engine plugin."""

from typing import ClassVar
from pathlib import Path
from dataclasses import field, dataclass

import torch
from torch import nn

from phyai.engine import Entry, Engine, EntryArgs
from phyai.engine_config import get_engine_config
from phyai.weights.loader import load_pretrained
from phyai.models.starwam.vae_starwam import (
    WanFrameEncoder,
    CosmosFrameEncoder,
    cosmos_vae_remap,
    load_frame_encoder,
)
from phyai.models.starwam.text_starwam import (
    StarWAMTextConfig,
    StarWAMTextEncoder,
    t5_weight_remap,
)
from phyai.models.starwam.modeling_cosmos import CosmosVideoDiT, CosmosSharedDiT
from phyai.models.starwam.weights_starwam import load_starwam_weights
from phyai.models.starwam.modeling_starwam import SharedDiT, FeatureWAM, StarWAMModel
from phyai.models.starwam.requests_starwam import StarWAMResult, StarWAMRequest
from phyai.models.starwam.scheduler_starwam import StarWAMScheduler
from phyai.models.starwam.model_runner_starwam import StarWAMRunner
from phyai.models.starwam.configuration_starwam import (
    StarWAMConfig,
    CosmosStarWAMConfig,
)


@dataclass
class StarWAMArgs(EntryArgs):
    checkpoint: str | Path
    config: StarWAMConfig | str | Path = field(default_factory=StarWAMConfig)
    attention_backend: str = "flashinfer"
    vae_checkpoint: str | Path | None = None
    text_checkpoint: str | Path | None = None
    text_config: StarWAMTextConfig = field(default_factory=StarWAMTextConfig)


@Engine.register
class StarWAMEntry(Entry):
    name: ClassVar[str] = "starwam"
    args_cls: ClassVar[type[EntryArgs]] = StarWAMArgs

    def __init__(self) -> None:
        self.scheduler: StarWAMScheduler | None = None

    def setup(self, args: StarWAMArgs) -> None:
        if self.scheduler is not None:
            raise RuntimeError("StarWAM entry is already set up")
        config = args.config
        if isinstance(config, (str, Path)):
            config = StarWAMConfig.from_json(config)
        if not isinstance(config, StarWAMConfig):
            raise TypeError(f"Expected {StarWAMConfig.__name__}")
        device = get_engine_config().device
        options = dict(
            dtype=device.params_dtype,
            device=device.target,
            backend=args.attention_backend,
        )
        architecture = StarWAMModel
        cosmos = isinstance(config, CosmosStarWAMConfig)
        if cosmos:
            options["video"] = CosmosVideoDiT(config, **options)
            if config.framework == "shared_dit":
                architecture = CosmosSharedDiT
        else:
            if config.framework == "shared_dit":
                architecture = SharedDiT
            elif config.framework == "feature_conditioned":
                architecture = FeatureWAM
        model = architecture(config, **options)
        load_starwam_weights(model, args.checkpoint, config)
        encoder = None
        if args.vae_checkpoint is not None and cosmos:
            encoder = CosmosFrameEncoder(
                args.vae_checkpoint,
                config.in_channels,
                dtype=device.params_dtype,
                device=device.target,
                backend=args.attention_backend,
            )
            load_pretrained(
                encoder, args.vae_checkpoint, remap=cosmos_vae_remap, strict=True
            )
        elif args.vae_checkpoint is not None:
            if config.in_channels != 48:
                raise ValueError("Wan2.2 TI2V VAE requires a 48-channel video expert")
            encoder = WanFrameEncoder(
                dtype=torch.float32,
                device=device.target,
                backend=args.attention_backend,
            )
            load_frame_encoder(encoder, args.vae_checkpoint)
        text_encoder = None
        if args.text_checkpoint is not None:
            text_config = (
                StarWAMTextConfig.from_t5_directory(args.text_checkpoint)
                if cosmos
                else args.text_config
            )
            if text_config.dim != config.text_dim:
                raise ValueError("Text encoder width must match the expert text width")
            text_encoder = StarWAMTextEncoder(
                text_config,
                dtype=device.params_dtype,
                device=device.target,
                backend=args.attention_backend,
            )
            load_pretrained(
                text_encoder,
                args.text_checkpoint,
                remap=t5_weight_remap if cosmos else None,
                strict=True,
            )
        scheduler = StarWAMScheduler(StarWAMRunner(model, encoder, text_encoder))
        scheduler.setup()
        self.scheduler = scheduler

    def step(self, request: StarWAMRequest) -> StarWAMResult:
        if self.scheduler is None:
            raise RuntimeError("Call setup before StarWAM inference")
        return self.scheduler.step(request)

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
            self.scheduler = None

    def dump_targets(self) -> dict[str, nn.Module]:
        return (
            {"model": self.scheduler.runner.model} if self.scheduler is not None else {}
        )
