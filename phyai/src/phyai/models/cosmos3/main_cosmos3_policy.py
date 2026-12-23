"""Cosmos3 action and policy plugin entry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import ClassVar

import torch

from phyai.engine import Engine, Entry, EntryArgs
from phyai.engine_config import ParallelConfig, get_engine_config, set_engine_config
from phyai.layers.quant.active import resolve_quant_plan, use_quant_plan
from phyai.models.cosmos3.configuration_cosmos3 import (
    Cosmos3Config,
    Cosmos3WanVAEConfig,
)
from phyai.models.cosmos3.modeling_cosmos3 import (
    Cosmos3Transformer,
    cosmos3_weight_remap,
)
from phyai.models.cosmos3.parallel_cosmos3 import validate_cosmos3_parallel
from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest
from phyai.models.cosmos3.sampler_unipc import resolve_use_karras_sigmas
from phyai.models.cosmos3.scheduler_rl_cosmos3 import Cosmos3RLScheduler
from phyai.models.cosmos3.weights_rl_cosmos3 import Cosmos3LoRAUpdate
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE, cosmos3_vae_weight_remap
from phyai.utils import get_logger, load_config
from phyai.weights import load_pretrained


logger = get_logger(__name__)


@dataclass
class Cosmos3PolicyArgs(EntryArgs):
    """Args bundle for the cosmos3 action/policy plugin."""

    checkpoint_dir: str | Path | None = None
    config: Cosmos3Config | None = None
    # Default flow_shift for the action-policy sampler.
    flow_shift: float = 10.0
    # UniPC sigma schedule: True=Karras (the checkpoint scheduler_config.json
    # default), False=linear-flow + flow_shift. ``None`` reads ``use_karras_sigmas``
    # from the checkpoint's ``scheduler/scheduler_config.json`` (falling back to True).
    use_karras_sigmas: bool | None = None
    decode_video: bool = False
    weight_strict: bool = False
    staged_backbone: bool = False
    lora_rank: int | None = None
    lora_alpha: float | None = None


@Engine.register
class Cosmos3PolicyEntry(Entry):
    """Cosmos3 action inference plugin (policy / forward_dynamics / inverse_dynamics)."""

    name: ClassVar[str] = "cosmos3_policy"
    args_cls: ClassVar[type[EntryArgs]] = Cosmos3PolicyArgs

    parallel_domains: ClassVar[frozenset[str]] = frozenset(
        {"cfg", "dense", "attention"}
    )

    @classmethod
    def validate_parallel(
        cls, parallel: ParallelConfig, replica_world_size: int | None = None
    ) -> None:
        super().validate_parallel(parallel, replica_world_size)
        validate_cosmos3_parallel(parallel, replica_world_size)

    def __init__(self) -> None:
        self.transformer: Cosmos3Transformer | None = None
        self.vae: Cosmos3WanVAE | None = None
        self.scheduler: Cosmos3RLScheduler | None = None
        self._adapter: Cosmos3LoRAUpdate | None = None
        self.decode_video = False

    def setup(self, args: Cosmos3PolicyArgs) -> None:  # type: ignore[override]
        """Build the transformer (+ optional VAE) and warm the policy scheduler."""
        if args.checkpoint_dir is None:
            raise ValueError(
                "Cosmos3PolicyArgs.checkpoint_dir is required (no random-weight debug "
                "path for a diffusion checkpoint this size)."
            )
        ckpt = Path(args.checkpoint_dir)
        eng = get_engine_config()
        device = eng.device.target
        dtype = eng.device.params_dtype
        self.decode_video = bool(args.decode_video)

        config = (
            args.config
            if args.config is not None
            else Cosmos3Config.from_checkpoint(ckpt)
        )
        plan = resolve_quant_plan(ckpt / "transformer")
        if args.lora_rank is None and args.lora_alpha is not None:
            raise ValueError("lora_alpha requires lora_rank")
        if args.lora_rank is not None:
            if (
                args.lora_rank <= 0
                or args.lora_alpha is None
                or not math.isfinite(args.lora_alpha)
                or args.lora_alpha <= 0
            ):
                raise ValueError(
                    "Cosmos3 LoRA requires positive rank and finite positive alpha"
                )
        if (args.staged_backbone or args.lora_rank is not None) and plan is not None:
            raise ValueError(
                "Cosmos3 staged rollout and LoRA merging require unquantized weights"
            )
        if args.staged_backbone and eng.runtime.use_cuda_graph:
            raise ValueError(
                "Staged Cosmos3 policy requires runtime.use_cuda_graph=False"
            )
        # Layer factories also read the engine device while constructing their weights.
        if args.staged_backbone:
            set_engine_config(eng.replace(device=replace(eng.device, target="cpu")))
        try:
            with use_quant_plan(plan):
                self.transformer = Cosmos3Transformer(
                    config,
                    params_dtype=dtype,
                    device="cpu" if args.staged_backbone else device,
                ).eval()
        finally:
            if args.staged_backbone:
                set_engine_config(eng)
        load_pretrained(
            self.transformer,
            ckpt / "transformer",
            remap=cosmos3_weight_remap,
            strict=args.weight_strict,
        )

        if self.decode_video:
            vae_config = load_config(ckpt / "vae", Cosmos3WanVAEConfig)
            self.vae = Cosmos3WanVAE(vae_config)
            load_pretrained(
                self.vae,
                ckpt / "vae",
                remap=cosmos3_vae_weight_remap,
                strict=args.weight_strict,
            )
            self.vae = self.vae.to(device=device, dtype=dtype).eval()

        use_karras = resolve_use_karras_sigmas(args.use_karras_sigmas, ckpt)
        self.scheduler = Cosmos3RLScheduler(
            self.transformer,
            vae=self.vae,
            device=device,
            flow_shift=args.flow_shift,
            use_karras_sigmas=use_karras,
            use_cuda_graph=eng.runtime.use_cuda_graph,
        )
        self.scheduler.setup()
        if args.staged_backbone:
            self.scheduler.runner.enable_staged_backbone()
        if args.lora_rank is not None:
            if self.scheduler.tp_size != 1 or self.scheduler.cfg_size != 1:
                raise ValueError(
                    "Cosmos3 LoRA updates require one rank per rollout replica"
                )
            self._adapter = Cosmos3LoRAUpdate(
                self.transformer, ckpt / "transformer", args.lora_rank, args.lora_alpha
            )
        logger.info_rank0(
            "Cosmos3 policy plugin ready (decode_video=%s, flow_shift=%s, "
            "use_karras_sigmas=%s).",
            self.decode_video,
            args.flow_shift,
            use_karras,
        )

    def step(
        self, request: Cosmos3ActionRequest
    ) -> torch.Tensor | dict[str, torch.Tensor]:  # type: ignore[override]
        """Run one action request.

        Returns the action ``[1, chunk, raw_action_dim]`` by default, or the full
        ``{"action", "video", "pixels"}`` dict when the plugin was built with
        ``decode_video=True``.
        """
        if self.scheduler is None:
            raise RuntimeError(
                "Cosmos3PolicyEntry.step called before setup; the scheduler is None."
            )
        out = self.scheduler.step(request, decode_video=self.decode_video)
        if self.decode_video:
            return out
        return out["action"]

    def rollout_step(
        self, request: Cosmos3ActionRequest, *, noise_level: float = 0.5
    ) -> dict[str, torch.Tensor]:
        """Return the raw action chunk and the final conditioned video latent for NFT replay."""
        if self.scheduler is None:
            raise RuntimeError("Set up the Cosmos3 policy before sampling rollouts")
        return self.scheduler.sample_train_actions(request, noise_level)

    def begin_weight_update(self) -> None:
        if self._adapter is None:
            raise RuntimeError(
                "Configure lora_rank and lora_alpha before streaming Cosmos3 adapters"
            )
        self._adapter.begin()

    def update_weights(
        self, weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]]
    ) -> None:
        self._adapter.apply(weights)

    def finish_weight_update(self) -> dict[str, int]:
        report = self._adapter.finish()
        self.scheduler.runner.invalidate_cache()
        return report

    def abort_weight_update(self) -> None:
        self._adapter.abort()

    def offload_rollout(self) -> None:
        """Move staged model weights to CPU between training and rollout phases."""
        self.scheduler.runner.offload_rollout()

    def close(self) -> None:
        self._adapter = None
        if self.scheduler is not None:
            self.scheduler.close()
        self.scheduler = None
        self.transformer = None
        self.vae = None

    def dump_targets(self) -> dict[str, torch.nn.Module]:  # type: ignore[override]
        """Expose the denoiser for engine-driven tensor dumping (empty pre-setup)."""
        if self.transformer is None:
            return {}
        return {"transformer": self.transformer}


__all__ = ["Cosmos3PolicyArgs", "Cosmos3PolicyEntry"]
