"""Engine plugin entry for the action-conditioned Wan2.2 world model."""

from __future__ import annotations

from typing import Any, ClassVar
from pathlib import Path
from dataclasses import dataclass

import torch

from phyai.utils import get_logger, load_config
from phyai.engine import Entry, Engine, EntryArgs
from phyai.weights import LoadReport, load_pretrained
from phyai.engine_config import ParallelConfig, get_engine_config
from phyai.models.wan22_wm.vae_wan22_wm import (
    Wan22WMVAERunner,
    build_wan22_wm_vae,
    load_wan22_wm_vae_weights,
)
from phyai.models.wan22_wm.modeling_wan22_wm import (
    Wan22WMDiT,
    wan22_wm_weight_remap,
)
from phyai.models.wan22_wm.pipeline_wan22_wm import Wan22WMPipeline
from phyai.models.wan22_wm.scheduler_wan22_wm import Wan22WMScheduler
from phyai.models.wan22_wm.model_runner_wan22_wm import Wan22WMRunner
from phyai.models.wan22_wm.configuration_wan22_wm import (
    Wan22WMConfig,
    Wan22WMVAEConfig,
)

logger = get_logger(__name__)


@dataclass
class Wan22WMArgs(EntryArgs):
    """Arguments for :class:`Wan22WMEntry`.

    Supports either a release directory ``checkpoint_dir`` (containing
    ``model-00001.safetensors`` and ``Wan2.2_VAE.pth``) or explicit paths via
    ``dit_checkpoint`` / ``vae_checkpoint`` (matching RLinf's ``model_path`` and
    ``VAE_path`` config fields).
    """

    checkpoint_dir: str | Path | None = None
    dit_checkpoint: str | Path | None = None
    vae_checkpoint: str | Path | None = None
    config: Wan22WMConfig | None = None
    vae_config: Wan22WMVAEConfig | None = None
    load_vae: bool = True
    vae_dtype: torch.dtype | None = None
    vae_use_cuda_graph: bool | None = None
    vae_max_batch_size: int | None = 8
    vae_cudnn_benchmark: bool = False
    attn_backend: str | None = None
    torch_compile: bool = False
    use_cuda_graph: bool = True
    max_cached_graphs: int = 4
    progress: bool = False


def _resolve_dit_source(args: Wan22WMArgs) -> Path:
    if args.dit_checkpoint is not None:
        path = Path(args.dit_checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"DiT checkpoint does not exist: {path}")
        return path
    if args.checkpoint_dir is None:
        raise ValueError(
            "Either Wan22WMArgs.checkpoint_dir or dit_checkpoint must be provided."
        )
    root = Path(args.checkpoint_dir)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
    if root.is_file():
        return root
    default_st = root / "model-00001.safetensors"
    if default_st.is_file():
        return default_st
    safetensors = sorted(root.glob("*.safetensors"))
    if safetensors:
        return root
    transformer_dir = root / "transformer"
    if transformer_dir.is_dir():
        return transformer_dir
    raise FileNotFoundError(f"No DiT safetensors found under {root}")


def _resolve_vae_source(args: Wan22WMArgs) -> Path:
    if args.vae_checkpoint is not None:
        path = Path(args.vae_checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"VAE checkpoint does not exist: {path}")
        return path
    if args.checkpoint_dir is None:
        raise ValueError(
            "Either Wan22WMArgs.checkpoint_dir or vae_checkpoint is required "
            "when load_vae=True."
        )
    root = Path(args.checkpoint_dir)
    for candidate in (root / "Wan2.2_VAE.pth", root / "vae"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find Wan2.2_VAE.pth or vae/ directory under {root}"
    )


@Engine.register
class Wan22WMEntry(Entry):
    """Registered PhyAI plugin entry for RLinf's Wan2.2 world model."""

    name: ClassVar[str] = "wan22_wm"
    args_cls: ClassVar[type[EntryArgs]] = Wan22WMArgs
    parallel_domains: ClassVar[frozenset[str]] = frozenset({"dense", "attention"})

    @classmethod
    def validate_parallel(
        cls, parallel: ParallelConfig, replica_world_size: int | None = None
    ) -> None:
        super().validate_parallel(parallel, replica_world_size)
        resolved = parallel.resolve(
            parallel.infer_replica_world_size()
            if replica_world_size is None
            else replica_world_size
        )
        if (
            resolved.dense.dp_size != 1
            or resolved.dense.sequence_parallel
            or resolved.attention.dp_size != 1
            or resolved.attention.cp_size != 1
            or resolved.attention.decode_cp_size != 1
            or resolved.attention.tp_size != resolved.dense.tp_size
        ):
            raise ValueError(
                "wan22_wm requires matching dense/attention TP, DP=CP=1, "
                "and no sequence parallelism."
            )

    def __init__(self) -> None:
        self.model: Wan22WMDiT | None = None
        self.pipeline: Wan22WMPipeline | None = None
        self.load_reports: dict[str, LoadReport] = {}

    def setup(self, args: Wan22WMArgs) -> None:
        dit_source = _resolve_dit_source(args)
        config = args.config
        if config is None:
            cfg_dir = dit_source if dit_source.is_dir() else dit_source.parent
            if (cfg_dir / "config.json").is_file():
                config = load_config(cfg_dir, Wan22WMConfig)
            else:
                config = Wan22WMConfig()

        engine = get_engine_config()
        self.model = Wan22WMDiT(
            config,
            params_dtype=engine.device.params_dtype,
            device=engine.device.target,
            attn_backend=args.attn_backend,
        ).eval()
        self.load_reports["model"] = load_pretrained(
            self.model,
            dit_source,
            remap=wan22_wm_weight_remap,
            strict=True,
            progress=args.progress,
        )

        vae_runner = None
        if args.load_vae:
            vae_source = _resolve_vae_source(args)
            vae_config = args.vae_config
            if vae_config is None:
                if vae_source.is_dir() and (vae_source / "config.json").is_file():
                    vae_config = load_config(vae_source, Wan22WMVAEConfig)
                else:
                    vae_config = Wan22WMVAEConfig()
            vae_dtype = (
                engine.device.params_dtype if args.vae_dtype is None else args.vae_dtype
            )
            vae = build_wan22_wm_vae(
                vae_config, dtype=vae_dtype, device=engine.device.target
            )
            self.load_reports["vae"] = load_wan22_wm_vae_weights(
                vae,
                vae_source,
                strict=True,
                progress=args.progress,
            )
            vae_graph = (
                args.use_cuda_graph
                if args.vae_use_cuda_graph is None
                else args.vae_use_cuda_graph
            ) and engine.runtime.use_cuda_graph
            vae_runner = Wan22WMVAERunner(
                vae,
                device=engine.device.target,
                dtype=vae_dtype,
                use_cuda_graph=vae_graph,
                max_cached_graphs=args.max_cached_graphs,
                max_batch_size=args.vae_max_batch_size,
                cudnn_benchmark=args.vae_cudnn_benchmark,
            )

        runner = Wan22WMRunner(
            self.model,
            torch_compile=args.torch_compile,
            use_cuda_graph=args.use_cuda_graph and engine.runtime.use_cuda_graph,
            max_cached_graphs=args.max_cached_graphs,
        )
        self.pipeline = Wan22WMPipeline(Wan22WMScheduler(runner), vae_runner)
        self.pipeline.setup()
        logger.info_rank0(
            "wan22_wm loaded; dit=%s%s",
            self.load_reports["model"].summary(),
            (
                f" | vae={self.load_reports['vae'].summary()}"
                if "vae" in self.load_reports
                else ""
            ),
        )

    def step(self, request: Any) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Wan22WMEntry.setup() must run before inference.")
        return self.pipeline.step(request)

    def offload(self) -> None:
        if self.pipeline is not None:
            self.pipeline.offload()

    def onload(self) -> None:
        if self.pipeline is not None:
            self.pipeline.onload()

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.close()
        self.pipeline = None
        self.model = None
        self.load_reports.clear()

    def dump_targets(self) -> dict[str, torch.nn.Module]:
        targets: dict[str, torch.nn.Module] = (
            {} if self.model is None else {"model": self.model}
        )
        if self.pipeline is not None and self.pipeline.vae is not None:
            targets["vae"] = self.pipeline.vae.vae
        return targets


__all__ = ["Wan22WMArgs", "Wan22WMEntry"]
