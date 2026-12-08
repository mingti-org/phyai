from __future__ import annotations

from dataclasses import dataclass

from enactive.core.config.optimizer import (
    OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT,
    normalize_optimizer_contract,
)
from enactive.core.config.precision import normalize_parameter_precision_overrides, resolve_precision_contract


def normalize_image_training_augmentation(value: str | None) -> str:
    mode = "random" if value is None else str(value).strip().lower()
    if mode not in {"random", "fixed_crop", "none"}:
        raise ValueError(f"image_training_augmentation must be random, fixed_crop, or none; got {value!r}")
    return mode


@dataclass(frozen=True)
class TrainerRuntimeConfig:
    """Family-neutral policies consumed by the concrete trainer."""

    cuda_graph_prefix_length: int | None = None
    periodic_cuda_empty_cache: bool = False
    empty_cuda_cache_before_log: bool = False
    enable_ddp_static_graph: bool = False
    enable_ddp_gradient_as_bucket_view: bool = False
    train_diagnostics_enabled: bool = False
    train_diagnostics_interval: int = 10
    train_diagnostics_norm_interval: int = 100
    train_diagnostics_max_source_metrics: int = 8
    train_diagnostics_spike_dump: bool = True
    train_diagnostics_spike_threshold: float = 50.0
    train_diagnostics_spike_mad_k: float = 6.0
    train_diagnostics_clip_dump_threshold: float = 0.0
    train_diagnostics_max_spike_dumps: int = 50
    train_diagnostics_spike_dump_all_ranks: bool = False
    train_diagnostics_output_dir: str | None = None
    train_diagnostics_update_sample_tensors_per_group: int = 4
    train_diagnostics_update_sample_elements: int = 2048
    train_diagnostics_log_mode: str = "minimal"
    train_diagnostics_write_full_metrics: bool = True
    train_diagnostics_ddp_rank_metrics_enabled: bool = True
    train_diagnostics_layer_metrics_enabled: bool = False
    train_diagnostics_layer_metrics_interval: int = 100
    train_diagnostics_layer_metrics_max_modules: int = 64
    train_diagnostics_layer_rank_max_dim: int = 256
    train_diagnostics_layer_rank_max_params: int = 32
    # 首 N 个 step 检查每个 requires_grad 参数是否收到过非零梯度，
    # 拦 DDP/FSDP 接线类静默 bug（如 adarms 参数被跳过）。0 = 关闭。
    train_diagnostics_grad_coverage_steps: int = 3
    optimizer_contract: str = OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT
    # Runtime owns training precision; portable export never selects a
    # computation or communication dtype.
    compute_precision: str | None = None
    parameter_precision: str | None = None
    reduction_precision: str | None = None
    export_precision: str | None = None
    parameter_precision_overrides: dict[str, str] | None = None
    # Optional optimizer-step EMA used for checkpoints whose reference trainer
    # publishes averaged inference parameters. FP32 accumulators are balanced
    # across model devices; periodic sidecars stay FP32 for exact resume.
    parameter_ema_decay: float | None = None
    # Keep DCP for exact resume while also exporting portable HF weights at
    # every periodic checkpoint. Only global rank zero writes safetensors.
    checkpoint_export_safetensors: bool = False
    checkpoint_export_max_shard_size: str = "5GB"
    optimizer_precision: str | None = None
    image_training_augmentation: str = "random"

    def __post_init__(self) -> None:
        prefix_length = self.cuda_graph_prefix_length
        if prefix_length is not None and (type(prefix_length) is not int or prefix_length <= 0):
            raise ValueError("cuda_graph_prefix_length must be a positive integer")
        object.__setattr__(
            self,
            "image_training_augmentation",
            normalize_image_training_augmentation(self.image_training_augmentation),
        )
        object.__setattr__(self, "optimizer_contract", normalize_optimizer_contract(self.optimizer_contract))
        overrides = normalize_parameter_precision_overrides(self.parameter_precision_overrides)
        compute, parameter, optimizer, reduction, export = resolve_precision_contract(
            self.compute_precision,
            self.parameter_precision,
            self.optimizer_precision,
            parameter_precision_overrides=overrides,
            requested_reduction=self.reduction_precision,
            requested_export=self.export_precision,
        )
        object.__setattr__(self, "compute_precision", compute)
        object.__setattr__(self, "parameter_precision", parameter)
        object.__setattr__(self, "optimizer_precision", optimizer)
        object.__setattr__(self, "reduction_precision", reduction)
        object.__setattr__(self, "export_precision", export)
        object.__setattr__(self, "parameter_precision_overrides", overrides)
        max_shard_size = str(self.checkpoint_export_max_shard_size).strip()
        if not max_shard_size:
            raise ValueError("checkpoint_export_max_shard_size must be non-empty")
        object.__setattr__(self, "checkpoint_export_max_shard_size", max_shard_size)


@dataclass(frozen=True)
class LossRuntimeConfig:
    """Optional named-loss policy shared by model outputs."""

    action_loss_weight: float = 1.0
    language_loss_weight: float = 1.0
    representation_loss_weight: float = 0.0
    reweight_action_loss: bool = False
